/**
 * Background Delta Extractor — processes new transcripts/documents to extract
 * structured data into the Lead record via tool calls.
 *
 * Architecture modeled on OpenClaw's background processing patterns:
 *
 * 1. Command Queue & Lane-Based Serialization (src/process/command-queue.ts)
 *    OpenClaw uses a lane-based queue where background tasks (cron, subagent,
 *    nested) run in dedicated lanes with configurable concurrency, separate
 *    from the main message processing lane. Tasks are fire-and-forget with
 *    Set<Promise> tracking for graceful shutdown.
 *
 * 2. Cron/Scheduled Job Execution (src/cron/ + src/gateway/server-cron.ts)
 *    When a cron job fires, it:
 *      - Enqueues in the "cron" lane: enqueueCommandInLane("cron", task)
 *      - Creates an isolated agent session
 *      - Runs the agent with the job payload
 *      - Delivers results via webhook/channel/mainSession
 *
 * 3. Memory Indexing Delta Processing (src/memory/)
 *    The MemoryIndexManager tracks session transcript changes incrementally:
 *      - File size tracked (lastSize)
 *      - New bytes accumulated (pendingBytes)
 *      - Only new content is chunked and embedded
 *      - Debounced sync (configurable interval)
 *
 * 4. Session Metadata Extraction (src/config/sessions/metadata.ts)
 *    On each inbound message, metadata is extracted fire-and-forget:
 *      - recordSessionMetaFromInbound() → session store update
 *      - updateLastRouteInBackground() → delivery context
 *
 * Our adaptation:
 *   - Triggered by POST /api/leads/[leadId]/extract after a new transcript
 *     is saved (replaces the buildLeadMemory() chain reaction)
 *   - Loads ONLY the new transcript + current lead DB record (delta approach)
 *   - Sends to Gemini with a "delta update" prompt
 *   - Intercepts tool calls to update only NEW facts
 *   - Does NOT rebuild the entire memory string
 */

import { NextRequest, NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";
import { executeTool, type ToolCallInput } from "@/lib/tools/tool-executor";
import { formatToolsForGemini } from "@/lib/tools/tool-schemas";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

/** Max extraction rounds (tool call loops) */
const MAX_EXTRACTION_ROUNDS = 5;

// ---------------------------------------------------------------------------
// Route handler
// ---------------------------------------------------------------------------

/**
 * POST /api/leads/[leadId]/extract
 *
 * Triggered after a new call transcript or document is added.
 * Instead of rebuilding the entire Lead.aiMemory string, this:
 *   1. Loads only the new content + current Lead fields
 *   2. Asks Gemini to identify ONLY new facts missing from the DB
 *   3. Executes tool calls to update individual fields
 *
 * This replaces the chain reaction in POST /api/leads/[leadId]/calls
 * that previously called buildLeadMemory() to regenerate everything.
 *
 * Body:
 *   - sourceType: "transcript" | "document"
 *   - sourceId: The ID of the new transcript/document
 *   - content?: Optional pre-loaded content (avoids extra DB read)
 */
export async function POST(
  request: NextRequest,
  { params }: { params: Promise<{ leadId: string }> },
) {
  const { leadId } = await params;
  const body = await request.json();
  const sourceType: "transcript" | "document" = body.sourceType;
  const sourceId: string = body.sourceId;

  if (!sourceType || !sourceId) {
    return NextResponse.json(
      { error: "sourceType and sourceId are required" },
      { status: 400 },
    );
  }

  // 1. Load the new content (the "delta")
  const newContent = await loadNewContent(prisma, sourceType, sourceId);
  if (!newContent) {
    return NextResponse.json(
      { error: "Source not found" },
      { status: 404 },
    );
  }

  // 2. Load the current lead record (what we already know)
  const currentLead = await prisma.lead.findUniqueOrThrow({
    where: { id: leadId },
    select: {
      id: true,
      fullName: true,
      email: true,
      phone: true,
      caseType: true,
      status: true,
      incidentDate: true,
      injuryDescription: true,
      atFaultPartyKnown: true,
      atFaultPartyName: true,
      insuranceClaim: true,
      insuranceCompany: true,
      policyNumber: true,
      medicalTreatment: true,
      medicalProvider: true,
      aiCaseNarrative: true,
    },
  });

  // 3. Build the delta extraction prompt
  //
  // This is a focused, one-shot extraction — NOT the full agentic conversation
  // loop. It mirrors OpenClaw's cron job pattern where an isolated agent session
  // is created with a specific payload and runs to completion
  // (src/gateway/server-cron.ts → runCronIsolatedAgentTurn).
  const systemPrompt = buildDeltaExtractionPrompt(currentLead);
  const userPrompt = buildDeltaUserPrompt(sourceType, newContent);

  // 4. Run the extraction loop
  const extractionResults = await runExtractionLoop(
    prisma,
    leadId,
    systemPrompt,
    userPrompt,
  );

  // 5. Optionally update the AI case narrative with the new information
  if (extractionResults.updatedFields.length > 0) {
    await updateCaseNarrative(prisma, leadId, sourceType, newContent, extractionResults);
  }

  // 6. Log the extraction run
  await prisma.activityLog.create({
    data: {
      leadId,
      action: "BACKGROUND_EXTRACTION",
      description: `Delta extraction from ${sourceType}:${sourceId} — updated ${extractionResults.updatedFields.length} fields`,
      metadata: {
        sourceType,
        sourceId,
        updatedFields: extractionResults.updatedFields,
        rounds: extractionResults.rounds,
      },
    },
  });

  return NextResponse.json({
    status: "ok",
    updatedFields: extractionResults.updatedFields,
    rounds: extractionResults.rounds,
  });
}

// ---------------------------------------------------------------------------
// Delta extraction prompt
// ---------------------------------------------------------------------------

/**
 * Builds the system prompt for delta extraction.
 *
 * Key design principle from OpenClaw's memory architecture: we give the LLM
 * the current known state so it can identify what's NEW. This mirrors how
 * OpenClaw's memory delta processing (src/memory/) only re-indexes new bytes
 * rather than re-processing everything.
 */
function buildDeltaExtractionPrompt(
  currentLead: Record<string, unknown>,
): string {
  const fieldSummary = Object.entries(currentLead)
    .filter(([key]) => key !== "id")
    .map(([key, val]) => `  ${key}: ${val === null ? "[EMPTY]" : JSON.stringify(val)}`)
    .join("\n");

  return [
    "You are a Legal Intake Data Extraction Agent.",
    "Your job is to read a new transcript or document and identify ONLY facts that are:",
    "  1. NEW — not already in the database",
    "  2. DIFFERENT — contradicting or updating existing data",
    "  3. RELEVANT — mapping to a specific database field",
    "",
    "Current database record for this lead:",
    fieldSummary,
    "",
    "Instructions:",
    "- Compare the new content against the current database values above.",
    "- For each NEW or CHANGED fact, emit an `update_lead_field` tool call.",
    "- Do NOT emit updates for fields that already have the correct value.",
    "- If no new facts are found, respond with a brief summary and no tool calls.",
    "- For the aiCaseNarrative field: append new findings, don't overwrite.",
    "- Always include a `reason` explaining what in the transcript prompted the update.",
    "",
    "Available fields: fullName, email, phone, caseType, incidentDate, injuryDescription,",
    "atFaultPartyKnown, atFaultPartyName, insuranceClaim, insuranceCompany, policyNumber,",
    "medicalTreatment, medicalProvider, aiCaseNarrative, status",
  ].join("\n");
}

function buildDeltaUserPrompt(
  sourceType: string,
  content: string,
): string {
  const label = sourceType === "transcript" ? "Call Transcript" : "Document Text";
  return [
    `New ${label}:`,
    "---",
    content,
    "---",
    "",
    "Analyze this content against the current database record.",
    "Emit update_lead_field tool calls for any NEW or CHANGED facts.",
  ].join("\n");
}

// ---------------------------------------------------------------------------
// Extraction loop
// ---------------------------------------------------------------------------

type ExtractionResults = {
  updatedFields: string[];
  rounds: number;
  narrative: string;
};

/**
 * Runs the tool-calling loop for background extraction.
 *
 * This is a simplified version of the chat route's agentic loop, optimized
 * for the extraction use case. Like OpenClaw's isolated cron agent sessions,
 * it runs to completion without maintaining persistent conversation state.
 */
async function runExtractionLoop(
  prisma: PrismaClient,
  leadId: string,
  systemPrompt: string,
  userPrompt: string,
): Promise<ExtractionResults> {
  const apiKey = process.env.GEMINI_API_KEY;
  const model = process.env.GEMINI_EXTRACTION_MODEL ?? "gemini-2.0-flash";

  const updatedFields: string[] = [];
  let narrative = "";
  let round = 0;

  // Conversation state for this extraction run
  type Part = { text: string } | { functionCall: { name: string; args: Record<string, unknown> } } | { functionResponse: { name: string; response: unknown } };
  type Content = { role: string; parts: Part[] };
  const contents: Content[] = [
    { role: "user", parts: [{ text: userPrompt }] },
  ];

  for (round = 0; round < MAX_EXTRACTION_ROUNDS; round++) {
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
      console.error(`Extraction Gemini error ${response.status}: ${errText}`);
      break;
    }

    const data = await response.json();
    const candidate = data.candidates?.[0];
    const parts = candidate?.content?.parts ?? [];

    // Check for tool calls
    const toolCallParts = parts.filter(
      (p: Record<string, unknown>) => p.functionCall,
    );

    if (toolCallParts.length === 0) {
      // No tool calls — extraction complete
      const textPart = parts.find((p: Record<string, unknown>) => p.text);
      narrative = textPart?.text ?? "";
      break;
    }

    // Add the model's response to conversation
    contents.push({ role: "model", parts });

    // Execute tool calls and collect results
    const resultParts: Part[] = [];

    for (const part of toolCallParts) {
      const fc = part.functionCall;
      const input: ToolCallInput = {
        name: fc.name,
        arguments: fc.args ?? {},
      };

      const result = await executeTool(prisma, leadId, input);

      if (result.mutated && !result.error) {
        const field = (input.arguments.field as string) ?? input.name;
        updatedFields.push(field);
      }

      resultParts.push({
        functionResponse: {
          name: fc.name,
          response: result.result,
        },
      });
    }

    // Add tool results to conversation
    contents.push({ role: "function", parts: resultParts });
  }

  return { updatedFields, rounds: round + 1, narrative };
}

// ---------------------------------------------------------------------------
// Case narrative updater
// ---------------------------------------------------------------------------

/**
 * Appends extraction findings to the AI case narrative.
 *
 * This is our version of OpenClaw's "memory flush" pattern
 * (src/auto-reply/reply/memory-flush.ts, src/auto-reply/reply/agent-runner-memory.ts).
 * Before context gets too large, OpenClaw asks the LLM to write "durable memories
 * to disk" into memory/YYYY-MM-DD.md. We do the equivalent: update the
 * aiCaseNarrative with a concise summary of what was extracted.
 */
async function updateCaseNarrative(
  prisma: PrismaClient,
  leadId: string,
  sourceType: string,
  _content: string,
  results: ExtractionResults,
): Promise<void> {
  const lead = await prisma.lead.findUnique({
    where: { id: leadId },
    select: { aiCaseNarrative: true },
  });

  const existingNarrative = lead?.aiCaseNarrative ?? "";
  const timestamp = new Date().toISOString().split("T")[0];
  const label = sourceType === "transcript" ? "call transcript" : "document";

  const appendix = [
    `\n\n---\n[${timestamp}] Extracted from new ${label}:`,
    `Updated fields: ${results.updatedFields.join(", ")}`,
    results.narrative ? `Summary: ${results.narrative.slice(0, 500)}` : "",
  ]
    .filter(Boolean)
    .join("\n");

  await prisma.lead.update({
    where: { id: leadId },
    data: {
      aiCaseNarrative: existingNarrative + appendix,
    },
  });
}

// ---------------------------------------------------------------------------
// Content loader
// ---------------------------------------------------------------------------

async function loadNewContent(
  prisma: PrismaClient,
  sourceType: "transcript" | "document",
  sourceId: string,
): Promise<string | null> {
  if (sourceType === "transcript") {
    const record = await prisma.callSummary.findUnique({
      where: { id: sourceId },
      select: { summary: true, transcript: true },
    });
    if (!record) return null;
    const parts: string[] = [];
    if (record.summary) parts.push(`Summary: ${record.summary}`);
    if (record.transcript) parts.push(`Transcript: ${record.transcript}`);
    return parts.join("\n\n");
  }

  if (sourceType === "document") {
    const record = await prisma.document.findUnique({
      where: { id: sourceId },
      select: { fileName: true, extractedText: true },
    });
    if (!record) return null;
    return `Document: ${record.fileName}\n\n${record.extractedText ?? "[No text extracted]"}`;
  }

  return null;
}

// ---------------------------------------------------------------------------
// Type helper for Prisma client in function signatures
// ---------------------------------------------------------------------------

type PrismaClient = typeof prisma;
