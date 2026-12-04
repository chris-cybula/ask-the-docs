export type Source = {
  number: number;
  id: string;
  url: string;
  trail: string[];
  snippet: string;
  rerank_score: number | null;
  cited: boolean;
};

export type Pipeline = {
  found: number;
  kept: number;
  threshold: number;
  search_ms: number;
  rerank_ms: number;
  answer_ms: number | null;
};

export type Usage = {
  input_tokens: number;
  output_tokens: number;
  cache_write_tokens: number;
  cache_read_tokens: number;
  cost_usd: number;
};

export type ClosestPage = {
  id: string;
  title: string;
  url: string;
  score: number | null;
};

export type DontKnowReason =
  "junk_question" | "below_threshold" | "model_said_not_covered" | "off_topic" | "no_citation";

export type FinalAnswer = {
  id: number | null;
  question: string;
  answer: string;
  model: string | null;
  prompt_version: string;
  sources: Source[];
  notes: string[];
  dont_know: DontKnowReason | null;
  closest: ClosestPage[];
  usage: Usage | null;
  pipeline: Pipeline | null;
};

export type StreamEvent =
  | { type: "sources"; sources: Source[]; notes: string[]; pipeline: Pipeline | null }
  | { type: "delta"; text: string }
  | { type: "done"; answer: FinalAnswer }
  | { type: "error"; detail: string };

export type DocsInfo = {
  name: string;
  commit: string;
  pages: number;
  chunks: number;
};

export type Vote = "up" | "down";

export const maxQuestionLength = 1000;

function detailText(body: unknown): string | null {
  if (typeof body !== "object" || body === null || !("detail" in body)) {
    return null;
  }
  const { detail } = body;
  if (typeof detail === "string") {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const first: unknown = detail[0];
    if (typeof first === "object" && first !== null && "msg" in first) {
      return String(first.msg);
    }
  }
  return null;
}

function parseEvent(block: string): StreamEvent | null {
  let name = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line.startsWith("event:")) {
      name = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      data.push(line.slice(5).trimStart());
    }
  }
  if (data.length === 0) {
    return null;
  }
  let payload: unknown;
  try {
    payload = JSON.parse(data.join("\n"));
  } catch {
    return { type: "error", detail: "The API sent a reply the app couldn't read." };
  }
  switch (name) {
    case "sources": {
      const sources = payload as { sources: Source[]; notes: string[]; pipeline: Pipeline | null };
      return { type: "sources", ...sources };
    }
    case "delta":
      return { type: "delta", text: (payload as { text: string }).text };
    case "done":
      return { type: "done", answer: payload as FinalAnswer };
    case "error":
      return { type: "error", detail: detailText(payload) ?? "Something went wrong." };
    default:
      return null;
  }
}

export async function askStream(
  question: string,
  signal: AbortSignal,
  onEvent: (event: StreamEvent) => void,
): Promise<void> {
  const response = await fetch("/api/ask", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ question }),
    signal,
  });
  if (!response.ok || !response.body) {
    const body: unknown = await response.json().catch(() => null);
    onEvent({ type: "error", detail: detailText(body) ?? `The API answered ${response.status}.` });
    return;
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    buffer = (buffer + value).replaceAll("\r\n", "\n");
    let end = buffer.indexOf("\n\n");
    while (end !== -1) {
      const event = parseEvent(buffer.slice(0, end));
      buffer = buffer.slice(end + 2);
      if (event) {
        onEvent(event);
      }
      end = buffer.indexOf("\n\n");
    }
  }
}

export async function sendFeedback(
  answerId: number,
  vote: Vote,
  comment: string | null,
): Promise<string | null> {
  try {
    const response = await fetch(`/api/answers/${answerId}/feedback`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ vote, comment }),
    });
    if (response.ok) {
      return null;
    }
    const body: unknown = await response.json().catch(() => null);
    return detailText(body) ?? `The API answered ${response.status}.`;
  } catch {
    return "The feedback couldn't be sent. Is the API running?";
  }
}

export async function getDocsInfo(): Promise<DocsInfo | null> {
  try {
    const response = await fetch("/api/docs");
    return response.ok ? ((await response.json()) as DocsInfo) : null;
  } catch {
    return null;
  }
}

const citationPattern = /\[(\d+(?:\s*,\s*\d+)*)\](?!\()/g;

const codePattern = /(```[\s\S]*?(?:```|$)|`[^`\n]*`)/;

export function linkCitations(markdown: string): string {
  return markdown
    .split(codePattern)
    .map((part, index) =>
      index % 2 === 1
        ? part
        : part.replace(citationPattern, (_marker, numbers: string) =>
            numbers
              .split(",")
              .map((number) => `[${number.trim()}](#source-${number.trim()})`)
              .join(""),
          ),
    )
    .join("");
}

export function citationOrder(markdown: string): number[] {
  const order: number[] = [];
  markdown.split(codePattern).forEach((part, index) => {
    if (index % 2 === 1) {
      return;
    }
    for (const match of part.matchAll(citationPattern)) {
      for (const number of match[1].split(",")) {
        const value = Number(number.trim());
        if (!order.includes(value)) {
          order.push(value);
        }
      }
    }
  });
  return order;
}
