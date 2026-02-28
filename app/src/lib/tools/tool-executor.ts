/**
 * Tool Executor — dispatches LLM tool calls to their Prisma-backed handlers.
 *
 * Architecture modeled on OpenClaw's tool execution pipeline:
 *
 * 1. Tool Definition Adapter (src/agents/pi-tool-definition-adapter.ts:80-113)
 *    Wraps each tool's `execute()` with:
 *      - before_tool_call hook (validation, interception)
 *      - The actual execute(toolCallId, params, signal, onUpdate)
 *      - Result normalization to standard { content: [{ type, text }] } format
 *      - after_tool_call hook (audit, metrics)
 *
 * 2. Event Handler (src/agents/pi-embedded-subscribe.handlers.tools.ts)
 *    Tracks tool execution lifecycle:
 *      - tool_execution_start → record start time, emit events
 *      - tool_execution_end → extract errors, commit results, emit events
 *
 * 3. Result Sanitization (src/agents/pi-embedded-subscribe.tools.ts)
 *    - Truncates tool results at 8000 chars
 *    - Extracts error status from result fields
 *
 * Our adaptation:
 *   - Each tool has a typed executor function
 *   - The `executeTool()` dispatcher validates, routes, and normalizes results
 *   - Results include an audit trail (logged to ActivityLog)
 *   - Errors are caught and returned in-band (never thrown to the LLM loop)
 */

import type { PrismaClient } from "@prisma/client";
import {
  executeSearchLeadDocuments,
  executeGetLeadDocument,
} from "../ai/cold-storage";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type ToolCallInput = {
  name: string;
  arguments: Record<string, unknown>;
};

export type ToolCallResult = {
  name: string;
  result: unknown;
  error?: string;
  /** Whether this tool call mutated the database */
  mutated: boolean;
};

// ---------------------------------------------------------------------------
// Field validation — allowed fields and their types
// ---------------------------------------------------------------------------

const LEAD_FIELD_TYPES: Record<string, "string" | "boolean" | "date"> = {
  fullName: "string",
  email: "string",
  phone: "string",
  caseType: "string",
  incidentDate: "date",
  injuryDescription: "string",
  atFaultPartyKnown: "boolean",
  atFaultPartyName: "string",
  insuranceClaim: "boolean",
  insuranceCompany: "string",
  policyNumber: "string",
  medicalTreatment: "boolean",
  medicalProvider: "string",
  aiCaseNarrative: "string",
  status: "string",
};

// ---------------------------------------------------------------------------
// Main dispatcher
// ---------------------------------------------------------------------------

/**
 * Execute a single tool call.
 *
 * Mirrors OpenClaw's tool execution wrapper in
 * src/agents/pi-tool-definition-adapter.ts (the `execute` wrapper at line ~80):
 *
 *   1. Run before_tool_call hook → we validate field names/types
 *   2. Execute tool.execute(toolCallId, params) → our Prisma operations
 *   3. Normalize result → standard JSON format
 *   4. Run after_tool_call hook → our ActivityLog write
 *   5. Return result or error → never throw
 */
export async function executeTool(
  prisma: PrismaClient,
  leadId: string,
  toolCall: ToolCallInput,
): Promise<ToolCallResult> {
  try {
    switch (toolCall.name) {
      case "update_lead_field":
        return await executeUpdateLeadField(prisma, leadId, toolCall.arguments);

      case "create_task":
        return await executeCreateTask(prisma, leadId, toolCall.arguments);

      case "search_lead_documents":
        return await executeSearchDocuments(prisma, leadId, toolCall.arguments);

      case "get_lead_document":
        return await executeGetDocument(prisma, leadId, toolCall.arguments);

      default:
        return {
          name: toolCall.name,
          result: { error: `Unknown tool: ${toolCall.name}` },
          error: `Unknown tool: ${toolCall.name}`,
          mutated: false,
        };
    }
  } catch (err) {
    // OpenClaw's pattern: catch execution errors, return in-band
    // (src/agents/pi-tool-definition-adapter.ts:~105-112)
    const message = err instanceof Error ? err.message : String(err);
    return {
      name: toolCall.name,
      result: { status: "error", error: message },
      error: message,
      mutated: false,
    };
  }
}

// ---------------------------------------------------------------------------
// update_lead_field executor
// ---------------------------------------------------------------------------

async function executeUpdateLeadField(
  prisma: PrismaClient,
  leadId: string,
  args: Record<string, unknown>,
): Promise<ToolCallResult> {
  const field = args.field as string;
  const value = args.value;
  const reason = (args.reason as string) ?? "AI-extracted from conversation";

  // Validate field name
  const expectedType = LEAD_FIELD_TYPES[field];
  if (!expectedType) {
    return {
      name: "update_lead_field",
      result: {
        status: "error",
        error: `Invalid field "${field}". Allowed: ${Object.keys(LEAD_FIELD_TYPES).join(", ")}`,
      },
      error: `Invalid field: ${field}`,
      mutated: false,
    };
  }

  // Coerce and validate the value
  const coerced = coerceValue(value, expectedType);
  if (coerced.error) {
    return {
      name: "update_lead_field",
      result: { status: "error", error: coerced.error },
      error: coerced.error,
      mutated: false,
    };
  }

  // Execute the Prisma update
  await prisma.lead.update({
    where: { id: leadId },
    data: { [field]: coerced.value },
  });

  // Write audit trail (after_tool_call hook equivalent)
  await prisma.activityLog.create({
    data: {
      leadId,
      action: "AI_FIELD_UPDATE",
      description: `AI updated "${field}" to ${JSON.stringify(coerced.value)}. Reason: ${reason}`,
      metadata: {
        field,
        oldValue: null, // Could fetch before update for full audit
        newValue: coerced.value,
        reason,
        source: "chat_tool_call",
      },
    },
  });

  return {
    name: "update_lead_field",
    result: {
      status: "ok",
      field,
      value: coerced.value,
      message: `Successfully updated ${field}`,
    },
    mutated: true,
  };
}

// ---------------------------------------------------------------------------
// create_task executor
// ---------------------------------------------------------------------------

async function executeCreateTask(
  prisma: PrismaClient,
  leadId: string,
  args: Record<string, unknown>,
): Promise<ToolCallResult> {
  const title = args.title as string;
  const description = (args.description as string) ?? "";
  const priority = (args.priority as string) ?? "MEDIUM";
  const dueInDays = (args.dueInDays as number) ?? 7;

  const dueDate = new Date();
  dueDate.setDate(dueDate.getDate() + dueInDays);

  const task = await prisma.task.create({
    data: {
      leadId,
      title,
      description,
      priority,
      status: "PENDING",
      dueDate,
      source: "AI_GENERATED",
    },
    select: {
      id: true,
      title: true,
      priority: true,
      dueDate: true,
    },
  });

  // Audit trail
  await prisma.activityLog.create({
    data: {
      leadId,
      action: "AI_TASK_CREATED",
      description: `AI created task: "${title}" (priority: ${priority}, due: ${dueDate.toISOString().split("T")[0]})`,
      metadata: {
        taskId: task.id,
        title,
        priority,
        source: "chat_tool_call",
      },
    },
  });

  return {
    name: "create_task",
    result: {
      status: "ok",
      task: {
        id: task.id,
        title: task.title,
        priority: task.priority,
        dueDate: task.dueDate?.toISOString().split("T")[0],
      },
      message: `Task created: ${title}`,
    },
    mutated: true,
  };
}

// ---------------------------------------------------------------------------
// Cold-storage tool wrappers (non-mutating)
// ---------------------------------------------------------------------------

async function executeSearchDocuments(
  prisma: PrismaClient,
  leadId: string,
  args: Record<string, unknown>,
): Promise<ToolCallResult> {
  const result = await executeSearchLeadDocuments(prisma, leadId, {
    query: args.query as string,
    maxResults: args.maxResults as number | undefined,
    source: args.source as string | undefined,
  });

  return {
    name: "search_lead_documents",
    result,
    mutated: false,
  };
}

async function executeGetDocument(
  prisma: PrismaClient,
  leadId: string,
  args: Record<string, unknown>,
): Promise<ToolCallResult> {
  const result = await executeGetLeadDocument(prisma, leadId, {
    documentId: args.documentId as string,
    offset: args.offset as number | undefined,
    maxChars: args.maxChars as number | undefined,
  });

  return {
    name: "get_lead_document",
    result,
    mutated: false,
  };
}

// ---------------------------------------------------------------------------
// Value coercion
// ---------------------------------------------------------------------------

function coerceValue(
  value: unknown,
  expectedType: "string" | "boolean" | "date",
): { value: unknown; error?: string } {
  if (value === null || value === undefined) {
    return { value: null };
  }

  switch (expectedType) {
    case "string":
      return { value: String(value) };

    case "boolean": {
      if (typeof value === "boolean") return { value };
      if (typeof value === "string") {
        const lower = value.toLowerCase();
        if (lower === "true" || lower === "yes" || lower === "1") return { value: true };
        if (lower === "false" || lower === "no" || lower === "0") return { value: false };
      }
      return { error: `Cannot convert "${value}" to boolean` };
    }

    case "date": {
      if (typeof value === "string") {
        const date = new Date(value);
        if (Number.isNaN(date.getTime())) {
          return { error: `Invalid date: "${value}". Use YYYY-MM-DD format.` };
        }
        return { value: date };
      }
      return { error: `Expected date string, got ${typeof value}` };
    }

    default:
      return { value };
  }
}
