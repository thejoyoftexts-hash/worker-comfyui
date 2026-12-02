import { NextResponse } from "next/server";
import { runPodRequest } from "@/lib/runpod";

type RouteContext = {
  params: Promise<{ id: string }>;
};

export async function GET(_request: Request, context: RouteContext) {
  const { id } = await context.params;
  if (!/^[a-zA-Z0-9_-]{1,128}$/.test(id)) {
    return NextResponse.json({ error: "Invalid job ID." }, { status: 400 });
  }

  try {
    const status = await runPodRequest<{ status?: string }>(
      `/status/${encodeURIComponent(id)}`
    );
    console.info("[InfiniteTalk UI] RunPod job status", {
      jobId: id,
      status: status.status ?? "UNKNOWN",
    });
    return NextResponse.json(status);
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Could not read RunPod job status.";
    console.error("[InfiniteTalk UI] RunPod status request failed", {
      jobId: id,
      error: error instanceof Error ? error.name : "UnknownError",
    });
    return NextResponse.json({ error: message }, { status: 502 });
  }
}
