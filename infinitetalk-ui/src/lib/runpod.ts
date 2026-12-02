export type RunPodConfig = {
  endpointId: string;
  apiKey: string;
  executionTimeoutMs: number;
};

const DEFAULT_EXECUTION_TIMEOUT_MS = 4 * 60 * 60 * 1000;
const MAX_EXECUTION_TIMEOUT_MS = 7 * 24 * 60 * 60 * 1000;

export function getRunPodConfig(): RunPodConfig {
  const endpointId = process.env.RUNPOD_ENDPOINT_ID?.trim();
  const apiKey = process.env.RUNPOD_API_KEY?.trim();
  const timeoutSetting = process.env.RUNPOD_EXECUTION_TIMEOUT_MS;
  const executionTimeoutMs = timeoutSetting
    ? Number(timeoutSetting)
    : DEFAULT_EXECUTION_TIMEOUT_MS;

  if (!endpointId || !/^[a-zA-Z0-9_-]+$/.test(endpointId)) {
    throw new Error("Set a valid RUNPOD_ENDPOINT_ID in infinitetalk-ui/.env.local.");
  }
  if (!apiKey || apiKey.startsWith("replace_with_")) {
    throw new Error("Set RUNPOD_API_KEY in infinitetalk-ui/.env.local.");
  }
  if (
    !Number.isInteger(executionTimeoutMs) ||
    executionTimeoutMs < 5_000 ||
    executionTimeoutMs > MAX_EXECUTION_TIMEOUT_MS
  ) {
    throw new Error(
      "RUNPOD_EXECUTION_TIMEOUT_MS must be between 5000 and 604800000."
    );
  }

  return { endpointId, apiKey, executionTimeoutMs };
}

export async function runPodRequest<T>(
  path: string,
  init?: RequestInit
): Promise<T> {
  const { endpointId, apiKey } = getRunPodConfig();
  const headers = new Headers(init?.headers);
  headers.set("Authorization", `Bearer ${apiKey}`);
  headers.set("Content-Type", "application/json");

  const response = await fetch(
    `https://api.runpod.ai/v2/${encodeURIComponent(endpointId)}${path}`,
    {
      ...init,
      headers,
      cache: "no-store",
    }
  );
  const responseText = await response.text();
  let payload: unknown;

  try {
    payload = responseText ? JSON.parse(responseText) : {};
  } catch {
    throw new Error(
      `RunPod returned an unreadable response (HTTP ${response.status}).`
    );
  }

  if (!response.ok) {
    const message =
      typeof payload === "object" &&
      payload !== null &&
      "error" in payload &&
      typeof payload.error === "string"
        ? payload.error
        : `RunPod request failed with HTTP ${response.status}.`;
    throw new Error(message);
  }

  return payload as T;
}
