import { apiUrl } from "@/lib/api";

export async function POST(request: Request) {
  try {
    const upstream = await fetch(`${apiUrl}/ask/stream`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: await request.text(),
      signal: request.signal,
      cache: "no-store",
    });
    return new Response(upstream.body, {
      status: upstream.status,
      headers: {
        "content-type": upstream.headers.get("content-type") ?? "application/json",
        "cache-control": "no-cache, no-transform",
        "x-accel-buffering": "no",
      },
    });
  } catch {
    return Response.json(
      { detail: `The API isn't reachable at ${apiUrl}. Start it with fastapi dev.` },
      { status: 503 },
    );
  }
}
