"use client";

import type { ReactNode } from "react";
import { Children, createContext, isValidElement, useContext, useState } from "react";
import type { Components } from "react-markdown";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { linkCitations } from "@/lib/chat";

type AnswerTextProps = {
  markdown: string;
  activeSource: number | null;
  onCite: (number: number | null) => void;
  writing?: boolean;
};

const languageNames: Record<string, string> = {
  cshtml: "razor",
  razor: "razor",
  cs: "c#",
  csharp: "c#",
  js: "javascript",
  ts: "typescript",
  sh: "shell",
  bash: "shell",
};

function textOf(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") {
    return String(node);
  }
  if (Array.isArray(node)) {
    return node.map(textOf).join("");
  }
  if (isValidElement<{ children?: ReactNode }>(node)) {
    return textOf(node.props.children);
  }
  return "";
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);

  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  }

  return (
    <button className="key-button" type="button" onClick={copy}>
      {copied ? "copied" : "copy"}
    </button>
  );
}

function CodeBlock({ children }: { children?: ReactNode }) {
  const child = Children.toArray(children)[0];
  const code = isValidElement<{ className?: string; children?: ReactNode }>(child) ? child : null;
  const language = code?.props.className?.replace("language-", "") ?? "";
  const text = textOf(code?.props.children ?? children).replace(/\n$/, "");
  const label = language ? `${languageNames[language] ?? language} · ${language}` : "code";
  const lines = text.split("\n");

  return (
    <div className="code-block">
      <div className="code-block__header">
        <span className="code-block__language">{label}</span>
        <CopyButton text={text} />
      </div>
      <pre className="code-block__body">
        <code className="code-block__code">
          {lines.map((line, index) => (
            <span className="code-block__line" key={index}>
              <span className="code-block__number" aria-hidden="true">
                {index + 1}
              </span>
              <span className="code-block__text">{line || " "}</span>
            </span>
          ))}
        </code>
      </pre>
    </div>
  );
}

function citationNumber(href: string | undefined): number | null {
  const match = href?.match(/^#source-(\d+)$/);
  return match ? Number(match[1]) : null;
}

type CitationState = {
  activeSource: number | null;
  onCite: (number: number | null) => void;
};

const CitationContext = createContext<CitationState>({ activeSource: null, onCite: () => {} });

function showSourceCard(number: number) {
  const cards = document.querySelectorAll(`[data-source-card="${number}"]`);
  const visible = Array.from(cards).find((card) => card.getClientRects().length > 0);
  visible?.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function Citation({ number }: { number: number }) {
  const { activeSource, onCite } = useContext(CitationContext);
  return (
    <button
      className={`citation${activeSource === number ? " citation--active" : ""}`}
      type="button"
      data-citation={number}
      aria-label={`Source ${number}`}
      onMouseEnter={() => onCite(number)}
      onMouseLeave={() => onCite(null)}
      onFocus={() => onCite(number)}
      onBlur={() => onCite(null)}
      onClick={() => {
        onCite(number);
        showSourceCard(number);
      }}
    >
      [{number}]
    </button>
  );
}

const plugins = [remarkGfm];

const components: Components = {
  p: ({ children }) => <p className="answer-text__paragraph">{children}</p>,
  strong: ({ children }) => <strong className="answer-text__strong">{children}</strong>,
  em: ({ children }) => <em className="answer-text__emphasis">{children}</em>,
  h1: ({ children }) => <h3 className="answer-text__heading">{children}</h3>,
  h2: ({ children }) => <h3 className="answer-text__heading">{children}</h3>,
  h3: ({ children }) => <h3 className="answer-text__heading">{children}</h3>,
  h4: ({ children }) => <h4 className="answer-text__heading">{children}</h4>,
  ul: ({ children }) => <ul className="answer-text__list">{children}</ul>,
  ol: ({ children }) => (
    <ol className="answer-text__list answer-text__list--numbered">{children}</ol>
  ),
  li: ({ children }) => <li className="answer-text__item">{children}</li>,
  blockquote: ({ children }) => <blockquote className="answer-text__quote">{children}</blockquote>,
  hr: () => <hr className="answer-text__rule" />,
  table: ({ children }) => (
    <div className="answer-text__table-wrap">
      <table className="answer-text__table">{children}</table>
    </div>
  ),
  th: ({ children }) => <th className="answer-text__cell answer-text__cell--head">{children}</th>,
  td: ({ children }) => <td className="answer-text__cell">{children}</td>,
  pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
  code: ({ children }) => <code className="answer-text__code">{children}</code>,
  a: ({ href, children }) => {
    const number = citationNumber(href);
    if (number === null) {
      return (
        <a className="answer-text__link" href={href} target="_blank" rel="noreferrer">
          {children}
        </a>
      );
    }
    return <Citation number={number} />;
  },
};

export function AnswerText({ markdown, activeSource, onCite, writing = false }: AnswerTextProps) {
  return (
    <CitationContext value={{ activeSource, onCite }}>
      <div className={`answer-text${writing ? " answer-text--writing" : ""}`}>
        <Markdown remarkPlugins={plugins} components={components}>
          {linkCitations(markdown)}
        </Markdown>
        {writing && <span className="answer-text__caret" aria-hidden="true" />}
      </div>
    </CitationContext>
  );
}
