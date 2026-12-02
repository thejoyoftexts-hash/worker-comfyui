import { NextResponse } from "next/server";
import { getRunPodConfig, runPodRequest } from "@/lib/runpod";

const MAX_MEDIA_BYTES = 6 * 1024 * 1024;
const ALLOWED_EXTENSIONS = {
  audio: new Set([".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"]),
  image: new Set([".png", ".jpg", ".jpeg", ".webp", ".bmp"]),
};

function extensionOf(filename: string): string {
  const lastDot = filename.lastIndexOf(".");
  return lastDot < 0 ? "" : filename.slice(lastDot).toLowerCase();
}

function errorResponse(message: string, status: number) {
  return NextResponse.json({ error: message }, { status });
}

export async function POST(request: Request) {
  const origin = request.headers.get("origin");
  if (origin) {
    try {
      const originUrl = new URL(origin);
      const requestHost = request.headers.get("host")?.toLowerCase();
      const forwardedProtocol = request.headers
        .get("x-forwarded-proto")
        ?.split(",")[0]
        .trim();
      const requestProtocol =
        forwardedProtocol ?? new URL(request.url).protocol.slice(0, -1);

      if (
        !requestHost ||
        originUrl.host.toLowerCase() !== requestHost ||
        originUrl.protocol.slice(0, -1) !== requestProtocol
      ) {
        return errorResponse("Cross-origin requests are not allowed.", 403);
      }
    } catch {
      return errorResponse("Invalid request origin.", 403);
    }
  }

  let form: FormData;
  try {
    form = await request.formData();
  } catch {
    return errorResponse("Could not read the upload form.", 400);
  }

  const audio = form.get("audio");
  const image = form.get("image");
  if (!(audio instanceof File) || !(image instanceof File)) {
    return errorResponse("Choose both an audio file and a starting image.", 400);
  }
  if (audio.size === 0 || image.size === 0) {
    return errorResponse("The selected audio or image file is empty.", 400);
  }
  if (!ALLOWED_EXTENSIONS.audio.has(extensionOf(audio.name))) {
    return errorResponse(
      "Use an MP3, WAV, M4A, FLAC, OGG, or AAC audio file.",
      400
    );
  }
  if (!ALLOWED_EXTENSIONS.image.has(extensionOf(image.name))) {
    return errorResponse(
      "Use a PNG, JPG, JPEG, WEBP, or BMP starting image.",
      400
    );
  }
  if (audio.size + image.size > MAX_MEDIA_BYTES) {
    return errorResponse(
      "Audio and image must be 6 MiB or smaller combined. Compress the audio or image and try again.",
      413
    );
  }

  const prompt = form.get("prompt");
  const chunkSeconds = Number(form.get("chunkSeconds") ?? 6);
  if (typeof prompt !== "string") {
    return errorResponse("Prompt must be text.", 400);
  }
  if (!Number.isFinite(chunkSeconds) || chunkSeconds < 2 || chunkSeconds > 12) {
    return errorResponse("Chunk duration must be between 2 and 12 seconds.", 400);
  }

  try {
    const config = getRunPodConfig();
    const [audioBuffer, imageBuffer] = await Promise.all([
      audio.arrayBuffer(),
      image.arrayBuffer(),
    ]);

    console.info("[InfiniteTalk UI] Submitting RunPod job", {
      endpointId: config.endpointId,
      audioBytes: audio.size,
      imageBytes: image.size,
      chunkSeconds,
    });

    const result = await runPodRequest<{ id?: string; status?: string }>(
      "/run",
      {
        method: "POST",
        body: JSON.stringify({
          input: {
            audio: {
              name: audio.name,
              data: Buffer.from(audioBuffer).toString("base64"),
            },
            image: {
              name: image.name,
              data: Buffer.from(imageBuffer).toString("base64"),
            },
            prompt,
            chunk_seconds: chunkSeconds,
          },
          policy: {
            executionTimeout: config.executionTimeoutMs,
          },
        }),
      }
    );

    if (!result.id) {
      throw new Error("RunPod did not return a job ID.");
    }

    console.info("[InfiniteTalk UI] RunPod accepted job", {
      jobId: result.id,
      status: result.status ?? "IN_QUEUE",
    });

    return NextResponse.json({
      jobId: result.id,
      status: result.status ?? "IN_QUEUE",
    });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Could not submit the RunPod job.";
    console.error("[InfiniteTalk UI] RunPod submission failed", {
      error: error instanceof Error ? error.name : "UnknownError",
    });
    return errorResponse(message, 502);
  }
}
