/**
 * Tool Schemas & Registry — defines all tools the LLM can call.
 *
 * Architecture modeled on OpenClaw's tool-catalog.ts (src/agents/tool-catalog.ts)
 * which maintains a centralized registry of all available tools with:
 *   - Schema definitions (TypeBox / JSON Schema)
 *   - Tool profiles (which tools are available in which context)
 *   - Section grouping (Files, Runtime, Web, Memory, etc.)
 *
 * And OpenClaw's pi-tools.ts (src/agents/pi-tools.ts) which instantiates
 * actual tool executors from the catalog, wiring up workspace context,
 * security policies, and provider-specific schema normalization.
 *
 * Our schemas follow the OpenAI/Gemini function-calling format since we're
 * using native fetch() to these providers (no LangChain).
 */

import {
  SEARCH_LEAD_DOCUMENTS_SCHEMA,
  GET_LEAD_DOCUMENT_SCHEMA,
} from "../ai/cold-storage";

// ---------------------------------------------------------------------------
// update_lead_field — the core data extraction tool
// ---------------------------------------------------------------------------

export const UPDATE_LEAD_FIELD_SCHEMA = {
  name: "update_lead_field",
  description:
    "Update a specific field on the current lead record when you learn new information. " +
    "Call this immediately when the client provides facts like dates, names, injury details, " +
    "insurance information, or any other case-relevant data.",
  parameters: {
    type: "object" as const,
    properties: {
      field: {
        type: "string" as const,
        enum: [
          "fullName",
          "email",
          "phone",
          "caseType",
          "incidentDate",
          "injuryDescription",
          "atFaultPartyKnown",
          "atFaultPartyName",
          "insuranceClaim",
          "insuranceCompany",
          "policyNumber",
          "medicalTreatment",
          "medicalProvider",
          "aiCaseNarrative",
          "status",
        ],
        description: "The lead field to update",
      },
      value: {
        description:
          "The new value. Use strings for text fields, booleans for yes/no fields, " +
          "ISO date strings (YYYY-MM-DD) for date fields.",
      },
      reason: {
        type: "string" as const,
        description: "Brief explanation of why this field is being updated (for audit trail)",
      },
    },
    required: ["field", "value", "reason"],
  },
} as const;

// ---------------------------------------------------------------------------
// create_task — create follow-up tasks
// ---------------------------------------------------------------------------

export const CREATE_TASK_SCHEMA = {
  name: "create_task",
  description:
    "Create a follow-up task for the legal team when action is needed. " +
    "Examples: 'Request medical records from Dr. Smith', 'Schedule follow-up call', " +
    "'Send retainer agreement'.",
  parameters: {
    type: "object" as const,
    properties: {
      title: {
        type: "string" as const,
        description: "Short description of the task",
      },
      description: {
        type: "string" as const,
        description: "Detailed task description",
      },
      priority: {
        type: "string" as const,
        enum: ["LOW", "MEDIUM", "HIGH", "URGENT"],
        description: "Task priority level",
      },
      dueInDays: {
        type: "number" as const,
        description: "Number of days from now until the task is due",
      },
    },
    required: ["title"],
  },
} as const;

// ---------------------------------------------------------------------------
// All tool schemas — for injection into LLM calls
// ---------------------------------------------------------------------------

/**
 * Returns the complete tool schema array formatted for the target LLM provider.
 *
 * OpenClaw normalizes schemas per-provider in src/agents/pi-tools.schema.ts:
 *   - Gemini: strips `additionalProperties` when `type` + `anyOf` present
 *   - OpenAI: forces top-level `type: "object"`
 *   - Anthropic: full JSON Schema draft 2020-12
 *
 * We handle this in the chat route when formatting the request.
 */
export function getAllToolSchemas() {
  return [
    UPDATE_LEAD_FIELD_SCHEMA,
    CREATE_TASK_SCHEMA,
    SEARCH_LEAD_DOCUMENTS_SCHEMA,
    GET_LEAD_DOCUMENT_SCHEMA,
  ];
}

/**
 * Format tools for Gemini's function calling API.
 */
export function formatToolsForGemini() {
  return {
    function_declarations: getAllToolSchemas().map((tool) => ({
      name: tool.name,
      description: tool.description,
      parameters: tool.parameters,
    })),
  };
}

/**
 * Format tools for Claude's tool_use API.
 */
export function formatToolsForClaude() {
  return getAllToolSchemas().map((tool) => ({
    name: tool.name,
    description: tool.description,
    input_schema: tool.parameters,
  }));
}
