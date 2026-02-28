/**
 * Cold Storage Retrieval Tools — on-demand document/transcript access.
 *
 * Directly modeled on OpenClaw's `memory_search` and `memory_get` tools
 * (src/agents/tools/memory-tool.ts:40-139).
 *
 * OpenClaw's pattern:
 *   - `memory_search`: semantic search over MEMORY.md + memory/*.md files using
 *     embeddings (SQLite vector store, hybrid search with BM25 + cosine similarity).
 *     Returns top snippets with path + line ranges, capped by `maxInjectedChars`.
 *     (src/agents/tools/memory-tool.ts:40-98, src/agents/memory-search.ts)
 *
 *   - `memory_get`: safe snippet read with optional from/lines params. Used AFTER
 *     memory_search to pull only the specific lines needed, keeping context small.
 *     (src/agents/tools/memory-tool.ts:101-139)
 *
 * Our adaptation replaces the filesystem-based memory store with Prisma queries
 * against Document and CallSummary tables. The LLM calls these tools the same way
 * it would call OpenClaw's memory tools — search first, then retrieve specific items.
 */

import type { PrismaClient } from "@prisma/client";

// ---------------------------------------------------------------------------
// Types — Tool schemas for LLM function calling
// ---------------------------------------------------------------------------

/**
 * Schema definition for `search_lead_documents`.
 * Modeled on OpenClaw's MemorySearchSchema (src/agents/tools/memory-tool.ts:13-17):
 *   Type.Object({ query: Type.String(), maxResults: Type.Optional(Type.Number()) })
 */
export const SEARCH_LEAD_DOCUMENTS_SCHEMA = {
  name: "search_lead_documents",
  description:
    "Search call transcripts, uploaded documents, and activity logs for a lead. " +
    "Use this before answering questions about specific case details, prior conversations, " +
    "or document contents. Returns ranked snippets with document IDs for follow-up retrieval.",
  parameters: {
    type: "object" as const,
    properties: {
      query: {
        type: "string" as const,
        description: "Natural language search query (e.g., 'accident details', 'medical records')",
      },
      maxResults: {
        type: "number" as const,
        description: "Maximum number of results to return (default: 5)",
      },
      source: {
        type: "string" as const,
        enum: ["all", "transcripts", "documents", "activity"],
        description: "Filter by source type (default: all)",
      },
    },
    required: ["query"],
  },
} as const;

/**
 * Schema definition for `get_lead_document`.
 * Modeled on OpenClaw's MemoryGetSchema (src/agents/tools/memory-tool.ts:19-23):
 *   Type.Object({ path: Type.String(), from: Type.Optional(Type.Number()), lines: Type.Optional(Type.Number()) })
 */
export const GET_LEAD_DOCUMENT_SCHEMA = {
  name: "get_lead_document",
  description:
    "Retrieve the full content of a specific document or transcript by ID. " +
    "Use after search_lead_documents to read a specific item in full. " +
    "Supports optional offset/limit for large documents.",
  parameters: {
    type: "object" as const,
    properties: {
      documentId: {
        type: "string" as const,
        description: "The document or transcript ID from search results",
      },
      offset: {
        type: "number" as const,
        description: "Character offset to start reading from (default: 0)",
      },
      maxChars: {
        type: "number" as const,
        description: "Maximum characters to return (default: 8000)",
      },
    },
    required: ["documentId"],
  },
} as const;

// ---------------------------------------------------------------------------
// Search result types
// ---------------------------------------------------------------------------

export type DocumentSearchResult = {
  documentId: string;
  title: string;
  source: "transcript" | "document" | "activity";
  snippet: string;
  relevanceScore: number;
  createdAt: string;
};

// ---------------------------------------------------------------------------
// Tool executors
// ---------------------------------------------------------------------------

/**
 * Executes `search_lead_documents`.
 *
 * This is the CRM equivalent of OpenClaw's `memory_search` tool execution
 * (src/agents/tools/memory-tool.ts:55-97). OpenClaw's version:
 *   1. Gets the MemorySearchManager (embedding + vector store)
 *   2. Calls manager.search(query, { maxResults, minScore })
 *   3. Decorates results with citations
 *   4. Clamps results by maxInjectedChars budget
 *
 * Our simplified version uses SQL LIKE/ILIKE for text search. For production,
 * you'd replace this with pgvector embeddings or a dedicated search index.
 */
export async function executeSearchLeadDocuments(
  prisma: PrismaClient,
  leadId: string,
  params: { query: string; maxResults?: number; source?: string },
): Promise<{ results: DocumentSearchResult[] }> {
  const maxResults = params.maxResults ?? 5;
  const source = params.source ?? "all";
  const searchTerms = params.query.toLowerCase().split(/\s+/).filter(Boolean);

  const results: DocumentSearchResult[] = [];

  // Search transcripts (CallSummary)
  if (source === "all" || source === "transcripts") {
    const transcripts = await prisma.callSummary.findMany({
      where: {
        leadId,
        OR: searchTerms.map((term) => ({
          OR: [
            { summary: { contains: term, mode: "insensitive" as const } },
            { transcript: { contains: term, mode: "insensitive" as const } },
          ],
        })),
      },
      select: {
        id: true,
        summary: true,
        transcript: true,
        createdAt: true,
        callDate: true,
      },
      take: maxResults,
      orderBy: { callDate: "desc" },
    });

    for (const t of transcripts) {
      const text = t.summary || t.transcript || "";
      results.push({
        documentId: `transcript:${t.id}`,
        title: `Call transcript from ${t.callDate?.toISOString().split("T")[0] ?? "unknown date"}`,
        source: "transcript",
        snippet: buildSnippet(text, searchTerms, 300),
        relevanceScore: computeRelevanceScore(text, searchTerms),
        createdAt: t.createdAt.toISOString(),
      });
    }
  }

  // Search documents
  if (source === "all" || source === "documents") {
    const documents = await prisma.document.findMany({
      where: {
        leadId,
        OR: searchTerms.map((term) => ({
          OR: [
            { fileName: { contains: term, mode: "insensitive" as const } },
            { extractedText: { contains: term, mode: "insensitive" as const } },
          ],
        })),
      },
      select: {
        id: true,
        fileName: true,
        extractedText: true,
        createdAt: true,
      },
      take: maxResults,
      orderBy: { createdAt: "desc" },
    });

    for (const d of documents) {
      const text = d.extractedText || "";
      results.push({
        documentId: `document:${d.id}`,
        title: d.fileName,
        source: "document",
        snippet: buildSnippet(text, searchTerms, 300),
        relevanceScore: computeRelevanceScore(text, searchTerms),
        createdAt: d.createdAt.toISOString(),
      });
    }
  }

  // Search activity logs
  if (source === "all" || source === "activity") {
    const activities = await prisma.activityLog.findMany({
      where: {
        leadId,
        OR: searchTerms.map((term) => ({
          description: { contains: term, mode: "insensitive" as const },
        })),
      },
      select: {
        id: true,
        action: true,
        description: true,
        createdAt: true,
      },
      take: maxResults,
      orderBy: { createdAt: "desc" },
    });

    for (const a of activities) {
      results.push({
        documentId: `activity:${a.id}`,
        title: `Activity: ${a.action}`,
        source: "activity",
        snippet: a.description?.slice(0, 300) ?? "",
        relevanceScore: computeRelevanceScore(a.description ?? "", searchTerms),
        createdAt: a.createdAt.toISOString(),
      });
    }
  }

  // Sort by relevance and cap at maxResults (mirrors OpenClaw's
  // `clampResultsByInjectedChars` in src/agents/tools/memory-tool.ts:169-193)
  results.sort((a, b) => b.relevanceScore - a.relevanceScore);

  // Budget cap: keep total snippet chars under 8000 (like OpenClaw's maxInjectedChars)
  const MAX_INJECTED_CHARS = 8000;
  const clamped: DocumentSearchResult[] = [];
  let totalChars = 0;
  for (const r of results.slice(0, maxResults)) {
    if (totalChars + r.snippet.length > MAX_INJECTED_CHARS) {
      const remaining = MAX_INJECTED_CHARS - totalChars;
      if (remaining > 50) {
        clamped.push({ ...r, snippet: r.snippet.slice(0, remaining) + "..." });
      }
      break;
    }
    clamped.push(r);
    totalChars += r.snippet.length;
  }

  return { results: clamped };
}

/**
 * Executes `get_lead_document`.
 *
 * Mirrors OpenClaw's `memory_get` tool (src/agents/tools/memory-tool.ts:101-139):
 *   - Reads a specific file by path with optional from/lines offset
 *   - Returns the text content or an error
 *
 * Our version parses the composite ID (e.g., "transcript:abc123") and fetches
 * the full text with optional character offset/limit.
 */
export async function executeGetLeadDocument(
  prisma: PrismaClient,
  leadId: string,
  params: { documentId: string; offset?: number; maxChars?: number },
): Promise<{ documentId: string; title: string; text: string; totalChars: number }> {
  const offset = params.offset ?? 0;
  const maxChars = params.maxChars ?? 8000;

  const [type, id] = params.documentId.split(":", 2);

  if (type === "transcript") {
    const record = await prisma.callSummary.findFirstOrThrow({
      where: { id, leadId },
      select: {
        id: true,
        summary: true,
        transcript: true,
        callDate: true,
      },
    });

    // Return summary + transcript, with transcript as the "full" content
    const parts: string[] = [];
    if (record.summary) parts.push(`## Summary\n${record.summary}`);
    if (record.transcript) parts.push(`## Full Transcript\n${record.transcript}`);
    const fullText = parts.join("\n\n");

    return {
      documentId: params.documentId,
      title: `Call transcript from ${record.callDate?.toISOString().split("T")[0] ?? "unknown"}`,
      text: fullText.slice(offset, offset + maxChars),
      totalChars: fullText.length,
    };
  }

  if (type === "document") {
    const record = await prisma.document.findFirstOrThrow({
      where: { id, leadId },
      select: {
        id: true,
        fileName: true,
        extractedText: true,
      },
    });

    const fullText = record.extractedText || "[No extracted text available]";
    return {
      documentId: params.documentId,
      title: record.fileName,
      text: fullText.slice(offset, offset + maxChars),
      totalChars: fullText.length,
    };
  }

  if (type === "activity") {
    const record = await prisma.activityLog.findFirstOrThrow({
      where: { id, leadId },
      select: {
        id: true,
        action: true,
        description: true,
      },
    });

    const fullText = record.description || "[No description]";
    return {
      documentId: params.documentId,
      title: `Activity: ${record.action}`,
      text: fullText.slice(offset, offset + maxChars),
      totalChars: fullText.length,
    };
  }

  throw new Error(`Unknown document type: ${type}`);
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/** Build a context-aware snippet around the first matching term. */
function buildSnippet(text: string, terms: string[], maxLen: number): string {
  if (!text) return "";
  const lower = text.toLowerCase();
  let bestIndex = 0;
  for (const term of terms) {
    const idx = lower.indexOf(term);
    if (idx >= 0) {
      bestIndex = idx;
      break;
    }
  }
  const start = Math.max(0, bestIndex - Math.floor(maxLen / 4));
  const end = Math.min(text.length, start + maxLen);
  const snippet = text.slice(start, end).trim();
  const prefix = start > 0 ? "..." : "";
  const suffix = end < text.length ? "..." : "";
  return `${prefix}${snippet}${suffix}`;
}

/** Simple term-frequency relevance score. */
function computeRelevanceScore(text: string, terms: string[]): number {
  if (!text || terms.length === 0) return 0;
  const lower = text.toLowerCase();
  let score = 0;
  for (const term of terms) {
    let pos = 0;
    while (true) {
      const idx = lower.indexOf(term, pos);
      if (idx < 0) break;
      score += 1;
      pos = idx + term.length;
    }
  }
  // Normalize by text length to avoid biasing toward longer documents
  return score / Math.max(1, Math.sqrt(text.length / 100));
}
