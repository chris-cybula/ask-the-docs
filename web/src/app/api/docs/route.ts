import { apiUrl } from "@/lib/api";

export async function GET() {
  try {
    const upstream = await fetch(`${apiUrl}/docs/info`, { cache: "no-store" });
    return new Response(upstream.body, {
      status: upstream.status,
      headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return Response.json({ detail: `The API isn't reachable at ${apiUrl}.` }, { status: 503 });
  }
}
