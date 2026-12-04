import { apiUrl } from "@/lib/api";

export async function POST(request: Request, context: RouteContext<"/api/answers/[id]/feedback">) {
  const { id } = await context.params;
  if (!/^\d+$/.test(id)) {
    return Response.json({ detail: "There's no answer with that id." }, { status: 404 });
  }
  try {
    const upstream = await fetch(`${apiUrl}/answers/${id}/feedback`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: await request.text(),
      cache: "no-store",
    });
    return new Response(upstream.body, {
      status: upstream.status,
      headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
    });
  } catch {
    return Response.json({ detail: `The API isn't reachable at ${apiUrl}.` }, { status: 503 });
  }
}
