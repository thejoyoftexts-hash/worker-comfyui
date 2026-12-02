import { connection, NextResponse } from "next/server";

export async function GET() {
  await connection();
  const endpointId = process.env.RUNPOD_ENDPOINT_ID?.trim();
  const apiKey = process.env.RUNPOD_API_KEY?.trim();
  const configured = Boolean(
    endpointId && apiKey && !apiKey.startsWith("replace_with_")
  );

  return NextResponse.json(
    {
      configured,
      endpointId: endpointId || null,
    },
    { headers: { "Cache-Control": "no-store" } }
  );
}
