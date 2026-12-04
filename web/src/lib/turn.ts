import type { FinalAnswer, Pipeline } from "@/lib/chat";

export type TurnStatus = "searching" | "writing" | "done" | "error" | "stopped";

export type Turn = {
  key: string;
  question: string;
  status: TurnStatus;
  text: string;
  notes: string[];
  pipeline: Pipeline | null;
  answer: FinalAnswer | null;
  error: string | null;
  askedAt: string;
};

export function newTurn(question: string): Turn {
  return {
    key: crypto.randomUUID(),
    question,
    status: "searching",
    text: "",
    notes: [],
    pipeline: null,
    answer: null,
    error: null,
    askedAt: new Date().toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }),
  };
}

export function chunkPath(id: string): string {
  const [path, anchor] = id.replace(/:\d+$/, "").split("#");
  const file = path.split("/").at(-1) ?? path;
  return anchor ? `${file}#${anchor}` : file;
}

export function pageFile(url: string): string {
  try {
    const last = new URL(url).pathname.split("/").filter(Boolean).at(-1) ?? url;
    return `${last}.md`;
  } catch {
    return url;
  }
}

export function plainSnippet(snippet: string): string {
  return snippet
    .replace(/```\w*/g, "")
    .split("`")
    .map((part, index) =>
      index % 2 === 1
        ? part
        : part
            .replace(/!?\[([^\]]*)\]\((?:[^()]|\([^)]*\))*\)/g, "$1")
            .replace(/(^|\W)(\*\*|__)(?=\S)(.*?\S)\2(?=\W|$)/g, "$1$3")
            .replace(/\*\*(?=\w)|(?<=\w)\*\*/g, "")
            .replace(/(^|[^\w*/])([*_])(?=[^\s*_])([^*_]*?[^\s*_/])\2(?=[^\w*]|$)/g, "$1$3"),
    )
    .join("");
}

export function score(value: number | null | undefined): string {
  return value === null || value === undefined ? "–" : value.toFixed(2);
}

export function seconds(milliseconds: number | null | undefined): string {
  if (milliseconds === null || milliseconds === undefined) {
    return "–";
  }
  return milliseconds < 1000
    ? `${Math.round(milliseconds)} ms`
    : `${(milliseconds / 1000).toFixed(1)} s`;
}

export function money(value: number | null | undefined): string {
  if (!value) {
    return "$0";
  }
  return `$${value.toFixed(4)}`;
}
