/**
 * Chat Route — Lead conversation endpoint with tool-calling interceptor.
 *
 * Architecture modeled on OpenClaw's agentic execution loop:
 *
 * 1. Main Loop (src/agents/pi-embedded-runner/run/attempt.ts)
 *    The core flow is:
 *      Setup → Create Tools → Create Session → Subscribe to Events →
 *      activeSession.prompt(text) → Event Loop → Handle Tool Calls →
 *      Collect Results → Return
 *
 * 2. Tool Execution (src/agents/pi-tool-definition-adapter.ts)
 *    When the LLM emits a tool call:
 *      - before_tool_call hook runs
 *      - tool.execute(toolCallId, params, signal, onUpdate)
 *      - Result is normalized to { content: [{ type, text }] }
 *      - after_tool_call hook fires
 *      - Result is fed back into conversation for next LLM turn
 *
 * 3. Multi-Turn Loop
 *    OpenClaw's session.prompt() internally loops: if the LLM response
 *    contains tool calls, it executes them and re-prompts the LLM with
 *    the results, continuing until the LLM produces a final text response.
 *    (This is managed by the pi-agent-core SDK.)
 *
 * Our adaptation implements this loop manually with native fetch() to
 * Gemini/Claude, since we're not using the OpenClaw SDK directly.
 * The loop runs for up to MAX_TOOL_ROUNDS iterations.
 */

import { NextRequest, NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";
import { buildHotContext } from "@/lib/ai/hot-context";
import { executeTool, type ToolCallInput, type ToolCallResult } from "@/lib/tools/tool-executor";
import { formatToolsForGemini, formatToolsForClaude } from "@/lib/tools/tool-schemas";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/** Max tool-call loop iterations before forcing a text response.
 * OpenClaw doesn't have a hard cap — the SDK loops until the LLM stops
 * emitting tool calls. We add a safety limit for the web context. */
const MAX_TOOL_ROUNDS = 10;

/** Which provider to use. In production, resolve from env/config. */
type LLMProvider = "gemini" | "claude";

// ---------------------------------------------------------------------------
// Route handler
// ---------------------------------------------------------------------------

export async function POST(
  request: NextRequest,
  { params }: { params: Promise<{ leadId: string }> },
) {
  const { leadId } = await params;
  const body = await request.json();
  const userMessage: string = body.message;
  const provider: LLMProvider = body.provider ?? "gemini";

  if (!userMessage?.trim()) {
    return NextResponse.json({ error: "Message is required" }, { status: 400 });
  }

  // 1. Build hot context (replaces buildLeadMemory)
  const { systemPrompt, leadSnapshot } = await buildHotContext(prisma, leadId);

  // 2. Initialize conversation history for this request
  const messages: ConversationMessage[] = [];

  // Load recent chat history from DB (last N messages for continuity)
  const recentMessages = await prisma.chatMessage.findMany({
    where: { leadId },
    orderBy: { createdAt: "desc" },
    take: 20,
    select: {
      role: true,
      content: true,
      toolCalls: true,
      toolResults: true,
    },
  });

  // Add history (reversed to chronological order)
  for (const msg of recentMessages.reverse()) {
    messages.push({
      role: msg.role as "user" | "assistant" | "tool",
      content: msg.content,
      toolCalls: msg.toolCalls as ToolCallFromLLM[] | null,
      toolResults: msg.toolResults as ToolResultForLLM[] | null,
    });
  }

  // Add the new user message
  messages.push({ role: "user", content: userMessage });

  // Save user message to DB
  await prisma.chatMessage.create({
    data: {
      leadId,
      role: "user",
      content: userMessage,
    },
  });

  // 3. Run the tool-calling loop
  //
  // This is our implementation of the agentic loop from
  // src/agents/pi-embedded-runner/run/attempt.ts. OpenClaw's version
  // uses activeSession.prompt() which internally loops tool calls.
  // We do it explicitly.

  let finalResponse = "";
  const allToolResults: ToolCallResult[] = [];

  for (let round = 0; round < MAX_TOOL_ROUNDS; round++) {
    // Call the LLM
    const llmResponse =
      provider === "claude"
        ? await callClaude(systemPrompt, messages)
        : await callGemini(systemPrompt, messages);

    // Check if the response contains tool calls
    if (!llmResponse.toolCalls || llmResponse.toolCalls.length === 0) {
      // No tool calls — this is the final text response
      finalResponse = llmResponse.text;
      break;
    }

    // Execute each tool call (mirrors OpenClaw's tool execution in the
    // event handler at src/agents/pi-embedded-subscribe.handlers.tools.ts)
    const roundResults: ToolResultForLLM[] = [];

    for (const toolCall of llmResponse.toolCalls) {
      const input: ToolCallInput = {
        name: toolCall.name,
        arguments: toolCall.arguments,
      };

      // Execute via our dispatcher (equivalent to OpenClaw's
      // toToolDefinitions().execute() wrapper)
      const result = await executeTool(prisma, leadId, input);
      allToolResults.push(result);

      roundResults.push({
        toolCallId: toolCall.id,
        name: toolCall.name,
        result: JSON.stringify(result.result),
      });
    }

    // Add assistant message with tool calls to conversation
    messages.push({
      role: "assistant",
      content: llmResponse.text,
      toolCalls: llmResponse.toolCalls,
    });

    // Add tool results to conversation (for next LLM turn)
    messages.push({
      role: "tool",
      content: "",
      toolResults: roundResults,
    });

    // If this was the last allowed round, append a text from the last call
    if (round === MAX_TOOL_ROUNDS - 1) {
      finalResponse =
        llmResponse.text ||
        "I've processed the information. Let me know if you need anything else.";
    }
  }

  // 4. Save the assistant response to DB
  await prisma.chatMessage.create({
    data: {
      leadId,
      role: "assistant",
      content: finalResponse,
      toolCalls: allToolResults.length > 0 ? allToolResults : undefined,
    },
  });

  // 5. Return response
  return NextResponse.json({
    message: finalResponse,
    toolResults: allToolResults.filter((r) => r.mutated),
    leadSnapshot,
  });
}

// ---------------------------------------------------------------------------
// LLM Provider Calls (native fetch, no LangChain)
// ---------------------------------------------------------------------------

type ToolCallFromLLM = {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
};

type ToolResultForLLM = {
  toolCallId: string;
  name: string;
  result: string;
};

type ConversationMessage = {
  role: "user" | "assistant" | "tool";
  content: string;
  toolCalls?: ToolCallFromLLM[] | null;
  toolResults?: ToolResultForLLM[] | null;
};

type LLMResponse = {
  text: string;
  toolCalls: ToolCallFromLLM[] | null;
};

// ---------------------------------------------------------------------------
// Gemini
// ---------------------------------------------------------------------------

async function callGemini(
  systemPrompt: string,
  messages: ConversationMessage[],
): Promise<LLMResponse> {
  const apiKey = process.env.GEMINI_API_KEY;
  const model = process.env.GEMINI_MODEL ?? "gemini-2.0-flash";

  // Build Gemini contents array
  const contents = messages.map((msg) => {
    if (msg.role === "tool" && msg.toolResults) {
      return {
        role: "function" as const,
        parts: msg.toolResults.map((tr) => ({
          functionResponse: {
            name: tr.name,
            response: JSON.parse(tr.result),
          },
        })),
      };
    }
    if (msg.role === "assistant" && msg.toolCalls?.length) {
      return {
        role: "model" as const,
        parts: [
          ...(msg.content ? [{ text: msg.content }] : []),
          ...msg.toolCalls.map((tc) => ({
            functionCall: {
              name: tc.name,
              args: tc.arguments,
            },
          })),
        ],
      };
    }
    return {
      role: msg.role === "assistant" ? ("model" as const) : ("user" as const),
      parts: [{ text: msg.content }],
    };
  });

  const response = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${apiKey}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        system_instruction: { parts: [{ text: systemPrompt }] },
        contents,
        tools: [formatToolsForGemini()],
      }),
    },
  );

  if (!response.ok) {
    const errText = await response.text();
    throw new Error(`Gemini API error ${response.status}: ${errText}`);
  }

  const data = await response.json();
  const candidate = data.candidates?.[0];
  const parts = candidate?.content?.parts ?? [];

  // Extract text and tool calls from response parts
  let text = "";
  const toolCalls: ToolCallFromLLM[] = [];

  for (const part of parts) {
    if (part.text) {
      text += part.text;
    }
    if (part.functionCall) {
      toolCalls.push({
        id: `gemini-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
        name: part.functionCall.name,
        arguments: part.functionCall.args ?? {},
      });
    }
  }

  return {
    text,
    toolCalls: toolCalls.length > 0 ? toolCalls : null,
  };
}

// ---------------------------------------------------------------------------
// Claude
// ---------------------------------------------------------------------------

async function callClaude(
  systemPrompt: string,
  messages: ConversationMessage[],
): Promise<LLMResponse> {
  const apiKey = process.env.ANTHROPIC_API_KEY;
  const model = process.env.CLAUDE_MODEL ?? "claude-sonnet-4-20250514";

  // Build Claude messages array
  const claudeMessages = messages.flatMap((msg) => {
    if (msg.role === "tool" && msg.toolResults) {
      return msg.toolResults.map((tr) => ({
        role: "user" as const,
        content: [
          {
            type: "tool_result" as const,
            tool_use_id: tr.toolCallId,
            content: tr.result,
          },
        ],
      }));
    }
    if (msg.role === "assistant" && msg.toolCalls?.length) {
      return [
        {
          role: "assistant" as const,
          content: [
            ...(msg.content ? [{ type: "text" as const, text: msg.content }] : []),
            ...msg.toolCalls.map((tc) => ({
              type: "tool_use" as const,
              id: tc.id,
              name: tc.name,
              input: tc.arguments,
            })),
          ],
        },
      ];
    }
    return [
      {
        role: msg.role === "assistant" ? ("assistant" as const) : ("user" as const),
        content: msg.content,
      },
    ];
  });

  const response = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-api-key": apiKey!,
      "anthropic-version": "2023-06-01",
    },
    body: JSON.stringify({
      model,
      max_tokens: 4096,
      system: systemPrompt,
      messages: claudeMessages,
      tools: formatToolsForClaude(),
    }),
  });

  if (!response.ok) {
    const errText = await response.text();
    throw new Error(`Claude API error ${response.status}: ${errText}`);
  }

  const data = await response.json();

  // Extract text and tool calls from response content blocks
  let text = "";
  const toolCalls: ToolCallFromLLM[] = [];

  for (const block of data.content ?? []) {
    if (block.type === "text") {
      text += block.text;
    }
    if (block.type === "tool_use") {
      toolCalls.push({
        id: block.id,
        name: block.name,
        arguments: block.input,
      });
    }
  }

  return {
    text,
    toolCalls: toolCalls.length > 0 ? toolCalls : null,
  };
}
