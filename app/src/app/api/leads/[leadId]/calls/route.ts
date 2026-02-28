/**
 * Calls Route — receives new call transcripts and triggers delta extraction.
 *
 * This replaces the old flow where POST /api/leads/[leadId]/calls would:
 *   1. Save the transcript
 *   2. Call buildLeadMemory(leadId)  ← THE BOTTLENECK
 *   3. Rebuild the entire Lead.aiMemory string from ALL data
 *   4. Save the massive string to Lead.aiMemory
 *
 * New flow (modeled on OpenClaw's event-driven background processing):
 *   1. Save the transcript
 *   2. Fire-and-forget: trigger the delta extractor
 *      (like OpenClaw's trackBackgroundTask pattern from
 *       src/web/auto-reply/monitor/last-route.ts)
 *   3. Return immediately — extraction runs async
 *
 * The delta extractor (POST /api/leads/[leadId]/extract) only processes
 * the NEW transcript against the current DB state, updating individual
 * fields via tool calls instead of rebuilding everything.
 */

import { NextRequest, NextResponse } from "next/server";
import { prisma } from "@/lib/prisma";

export async function POST(
  request: NextRequest,
  { params }: { params: Promise<{ leadId: string }> },
) {
  const { leadId } = await params;
  const body = await request.json();

  // 1. Save the call transcript (same as before)
  const callSummary = await prisma.callSummary.create({
    data: {
      leadId,
      callDate: body.callDate ? new Date(body.callDate) : new Date(),
      duration: body.duration,
      direction: body.direction ?? "INBOUND",
      summary: body.summary,
      transcript: body.transcript,
      callerNumber: body.callerNumber,
      agentName: body.agentName,
    },
  });

  // 2. Log the activity
  await prisma.activityLog.create({
    data: {
      leadId,
      action: "CALL_LOGGED",
      description: `${body.direction ?? "Inbound"} call logged (${body.duration ?? 0}s)`,
      metadata: { callSummaryId: callSummary.id },
    },
  });

  // 3. Fire-and-forget: trigger background delta extraction
  //
  // This mirrors OpenClaw's pattern from src/web/auto-reply/monitor/last-route.ts:
  //   trackBackgroundTask(backgroundTasks, metaTask)
  //
  // The extraction runs asynchronously and updates individual lead fields
  // via tool calls. No more buildLeadMemory() chain reaction.
  //
  // In production, use a proper job queue (Bull, Inngest, Trigger.dev).
  // For now, we fire-and-forget with error logging.
  triggerDeltaExtraction(leadId, "transcript", callSummary.id).catch((err) => {
    console.error(
      `[extract] Background extraction failed for lead=${leadId} transcript=${callSummary.id}:`,
      err,
    );
  });

  // 4. Return immediately — don't block on extraction
  return NextResponse.json({
    status: "ok",
    callSummaryId: callSummary.id,
    message: "Call saved. Background extraction triggered.",
  });
}

// ---------------------------------------------------------------------------
// Background extraction trigger
// ---------------------------------------------------------------------------

/**
 * Triggers the delta extraction endpoint internally.
 *
 * In production you'd use:
 *   - A job queue (Bull/BullMQ, Inngest, Trigger.dev)
 *   - Or Next.js after() / waitUntil() for serverless
 *   - Or a direct function call if running in the same process
 *
 * This fetch-based approach works for both serverless and long-running servers.
 */
async function triggerDeltaExtraction(
  leadId: string,
  sourceType: "transcript" | "document",
  sourceId: string,
): Promise<void> {
  const baseUrl = process.env.NEXT_PUBLIC_APP_URL ?? "http://localhost:3000";

  const response = await fetch(`${baseUrl}/api/leads/${leadId}/extract`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      // In production, add an internal auth token here
      "x-internal-trigger": "true",
    },
    body: JSON.stringify({ sourceType, sourceId }),
  });

  if (!response.ok) {
    const errText = await response.text();
    throw new Error(`Delta extraction failed: ${response.status} ${errText}`);
  }
}
