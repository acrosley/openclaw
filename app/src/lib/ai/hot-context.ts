/**
 * Hot Context Builder — replaces the monolithic `buildLeadMemory()`.
 *
 * Architecture inspired by OpenClaw's system-prompt assembly
 * (src/agents/system-prompt.ts, src/agents/pi-embedded-runner/system-prompt.ts).
 *
 * OpenClaw splits context into two tiers:
 *   1. "Hot Context" — always injected into the system prompt: identity, workspace
 *      notes, bootstrap files, skills, memory recall instructions, runtime info.
 *      (see `buildAgentSystemPrompt()` in src/agents/system-prompt.ts:189)
 *   2. "Cold Storage" — only pulled on-demand via tools (`memory_search`,
 *      `memory_get` in src/agents/tools/memory-tool.ts). The LLM semantically
 *      searches MEMORY.md files and reads specific line ranges, never loading
 *      everything at once.
 *
 * This module implements Tier 1 for the Legal Intake CRM: a compact system
 * prompt that carries only the lead metadata, AI case narrative, and pending
 * task summaries. Raw transcripts and document text live in Tier 2 (cold-storage.ts).
 */

import type { PrismaClient } from "@prisma/client";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export type HotContext = {
  /** The assembled system-prompt string for the LLM */
  systemPrompt: string;
  /** Structured lead snapshot for tool-call reference */
  leadSnapshot: LeadSnapshot;
};

export type LeadSnapshot = {
  id: string;
  fullName: string;
  email: string | null;
  phone: string | null;
  status: string;
  caseType: string | null;
  assignedAttorney: string | null;
  incidentDate: string | null;
  injuryDescription: string | null;
  atFaultPartyKnown: boolean | null;
  atFaultPartyName: string | null;
  insuranceClaim: boolean | null;
  medicalTreatment: boolean | null;
  aiCaseNarrative: string | null;
  createdAt: Date;
  updatedAt: Date;
};

type TaskSummary = {
  id: string;
  title: string;
  status: string;
  dueDate: Date | null;
  assignee: string | null;
};

// ---------------------------------------------------------------------------
// Builder
// ---------------------------------------------------------------------------

/**
 * Builds the "Hot Context" system prompt for a lead chat session.
 *
 * Instead of OpenClaw's full `buildAgentSystemPrompt()` (which assembles
 * ~35KB of tooling/runtime/skill sections), we build a focused legal-intake
 * prompt containing only the three things the LLM needs in every turn:
 *   1. Lead metadata (name, contact, case type, status)
 *   2. AI Case Narrative (the running summary the AI maintains)
 *   3. Pending tasks (so the AI can reference obligations)
 *
 * Everything else — transcripts, documents, activity logs — is available
 * through the `search_lead_documents` and `get_lead_document` tools
 * (see cold-storage.ts), following OpenClaw's `memory_search` / `memory_get`
 * pattern (src/agents/tools/memory-tool.ts:40-139).
 */
export async function buildHotContext(
  prisma: PrismaClient,
  leadId: string,
): Promise<HotContext> {
  // Parallel fetch — only the data we actually need in every turn.
  const [lead, pendingTasks] = await Promise.all([
    prisma.lead.findUniqueOrThrow({
      where: { id: leadId },
      select: {
        id: true,
        fullName: true,
        email: true,
        phone: true,
        status: true,
        caseType: true,
        assignedAttorney: true,
        incidentDate: true,
        injuryDescription: true,
        atFaultPartyKnown: true,
        atFaultPartyName: true,
        insuranceClaim: true,
        medicalTreatment: true,
        aiCaseNarrative: true,
        createdAt: true,
        updatedAt: true,
      },
    }),
    prisma.task.findMany({
      where: { leadId, status: { not: "COMPLETED" } },
      select: {
        id: true,
        title: true,
        status: true,
        dueDate: true,
        assignee: true,
      },
      orderBy: { dueDate: "asc" },
      take: 20,
    }),
  ]);

  const leadSnapshot: LeadSnapshot = {
    id: lead.id,
    fullName: lead.fullName,
    email: lead.email,
    phone: lead.phone,
    status: lead.status,
    caseType: lead.caseType,
    assignedAttorney: lead.assignedAttorney,
    incidentDate: lead.incidentDate
      ? new Date(lead.incidentDate).toISOString().split("T")[0]
      : null,
    injuryDescription: lead.injuryDescription,
    atFaultPartyKnown: lead.atFaultPartyKnown,
    atFaultPartyName: lead.atFaultPartyName,
    insuranceClaim: lead.insuranceClaim,
    medicalTreatment: lead.medicalTreatment,
    aiCaseNarrative: lead.aiCaseNarrative,
    createdAt: lead.createdAt,
    updatedAt: lead.updatedAt,
  };

  const systemPrompt = assembleSystemPrompt(leadSnapshot, pendingTasks);

  return { systemPrompt, leadSnapshot };
}

// ---------------------------------------------------------------------------
// Prompt assembly
// ---------------------------------------------------------------------------

/**
 * Mirrors OpenClaw's section-based prompt assembly pattern where
 * `buildAgentSystemPrompt()` joins discrete sections:
 *   - Identity / Role
 *   - Memory Recall instructions (our "Cold Storage" tools)
 *   - Workspace context (our lead metadata)
 *   - Time / Date
 *   - Tooling summaries
 *
 * See: src/agents/system-prompt.ts — each `build*Section()` returns string[],
 * and they're joined at the end.
 */
function assembleSystemPrompt(
  lead: LeadSnapshot,
  tasks: TaskSummary[],
): string {
  const sections: string[] = [];

  // -- Identity section --
  sections.push(buildIdentitySection());

  // -- Lead metadata section (always hot) --
  sections.push(buildLeadSection(lead));

  // -- Case narrative section (always hot) --
  if (lead.aiCaseNarrative) {
    sections.push(buildNarrativeSection(lead.aiCaseNarrative));
  }

  // -- Pending tasks section (always hot) --
  if (tasks.length > 0) {
    sections.push(buildTasksSection(tasks));
  }

  // -- Memory recall instructions (tells LLM about cold-storage tools) --
  sections.push(buildMemoryRecallSection());

  // -- Tool-calling instructions --
  sections.push(buildToolInstructionsSection());

  return sections.join("\n\n");
}

function buildIdentitySection(): string {
  return [
    "# Role",
    "You are a Legal Intake AI Assistant for a personal injury law firm.",
    "You help intake coordinators gather case information from potential clients.",
    "You have access to tools that let you update the lead database and retrieve documents.",
    "Always be empathetic, professional, and thorough in gathering case details.",
  ].join("\n");
}

function buildLeadSection(lead: LeadSnapshot): string {
  const lines = [
    "# Current Lead",
    `Name: ${lead.fullName}`,
    `Status: ${lead.status}`,
  ];
  if (lead.email) lines.push(`Email: ${lead.email}`);
  if (lead.phone) lines.push(`Phone: ${lead.phone}`);
  if (lead.caseType) lines.push(`Case Type: ${lead.caseType}`);
  if (lead.assignedAttorney) lines.push(`Attorney: ${lead.assignedAttorney}`);
  if (lead.incidentDate) lines.push(`Incident Date: ${lead.incidentDate}`);
  if (lead.injuryDescription) lines.push(`Injury: ${lead.injuryDescription}`);
  if (lead.atFaultPartyKnown !== null) {
    lines.push(`At-Fault Party Known: ${lead.atFaultPartyKnown ? "Yes" : "No"}`);
  }
  if (lead.atFaultPartyName) lines.push(`At-Fault Party: ${lead.atFaultPartyName}`);
  if (lead.insuranceClaim !== null) {
    lines.push(`Insurance Claim Filed: ${lead.insuranceClaim ? "Yes" : "No"}`);
  }
  if (lead.medicalTreatment !== null) {
    lines.push(`Medical Treatment Received: ${lead.medicalTreatment ? "Yes" : "No"}`);
  }
  return lines.join("\n");
}

function buildNarrativeSection(narrative: string): string {
  return [
    "# AI Case Narrative",
    "This is the running summary of the case built from all prior interactions:",
    narrative,
  ].join("\n");
}

function buildTasksSection(tasks: TaskSummary[]): string {
  const taskLines = tasks.map((t) => {
    const due = t.dueDate
      ? ` (due: ${new Date(t.dueDate).toISOString().split("T")[0]})`
      : "";
    const assignee = t.assignee ? ` [${t.assignee}]` : "";
    return `- [${t.status}] ${t.title}${due}${assignee}`;
  });
  return ["# Pending Tasks", ...taskLines].join("\n");
}

/**
 * This mirrors OpenClaw's `buildMemorySection()` in src/agents/system-prompt.ts:37-63.
 * OpenClaw tells the LLM: "Before answering anything about prior work...
 * run memory_search... then use memory_get to pull only the needed lines."
 *
 * We do the same: tell the LLM about the cold-storage retrieval tools so it
 * knows to call them instead of expecting all data in context.
 */
function buildMemoryRecallSection(): string {
  return [
    "# Document & Transcript Recall",
    "You do NOT have full transcripts or documents in context.",
    "When you need details from call transcripts, uploaded documents, or activity logs:",
    "1. Use `search_lead_documents` with a natural language query to find relevant snippets.",
    "2. Use `get_lead_document` with a specific document ID to read its full content.",
    "Only retrieve what you need for the current question. Do not attempt to load everything.",
  ].join("\n");
}

function buildToolInstructionsSection(): string {
  return [
    "# Tool Usage",
    "When you learn a new fact during conversation (dates, names, injury details, etc.):",
    "- Emit an `update_lead_field` tool call to persist it to the database immediately.",
    "- Do NOT wait until the end of the conversation to update fields.",
    "- If the user provides information that maps to a known field, update it right away.",
    "- After updating, confirm the update naturally in your response.",
  ].join("\n");
}
