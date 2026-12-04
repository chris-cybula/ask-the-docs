"use client";

import { useEffect } from "react";

import { AnswerText } from "@/components/answer-text";
import { Feedback } from "@/components/feedback";
import { PipelinePanel, TracePill } from "@/components/pipeline";
import { Sources } from "@/components/sources";
import type { DocsInfo, DontKnowReason } from "@/lib/chat";
import { isShortcut } from "@/lib/keyboard";
import type { Turn } from "@/lib/turn";

type TurnViewProps = {
  turn: Turn;
  docs: DocsInfo | null;
  activeSource: number | null;
  onCite: (number: number | null) => void;
  onRetry: (question: string) => void;
};

const dontKnowTitles: Record<DontKnowReason, string> = {
  junk_question: "Ask a question.",
  below_threshold: "I don't know.",
  model_said_not_covered: "I don't know.",
  no_citation: "I don't know.",
  off_topic: "Only Umbraco questions.",
};

function RetryButton({ onRetry }: { onRetry: () => void }) {
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (isShortcut(event, "r")) {
        onRetry();
      }
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [onRetry]);

  return (
    <button className="key-button" type="button" onClick={onRetry}>
      <kbd className="key-button__cap">r</kbd>
      try again
    </button>
  );
}

function Inline({ turn, docs, activeSource, onCite }: Omit<TurnViewProps, "onRetry">) {
  return (
    <div className="turn__inline">
      <Sources turn={turn} activeSource={activeSource} onHover={onCite} />
      <PipelinePanel turn={turn} docs={docs} />
    </div>
  );
}

export function TurnView({ turn, docs, activeSource, onCite, onRetry }: TurnViewProps) {
  const answer = turn.answer;
  const done = turn.status === "done" && answer !== null;

  return (
    <article className="turn">
      <div className="turn__question">
        <p className="turn__command">
          <span className="turn__prompt">❯</span> <span className="turn__verb">ask</span>{" "}
          <span className="turn__text">&ldquo;{turn.question}&rdquo;</span>
        </p>
        <span className="turn__time">{turn.askedAt}</span>
      </div>

      {turn.status === "searching" && (
        <div className="turn__head">
          <TracePill />
        </div>
      )}

      {turn.notes.length > 0 && (
        <ul className="turn__notes">
          {turn.notes.map((note) => (
            <li className="turn__note" key={note}>
              # {note}
            </li>
          ))}
        </ul>
      )}

      {turn.status === "writing" && (
        <AnswerText markdown={turn.text} activeSource={activeSource} onCite={onCite} writing />
      )}

      {turn.status === "stopped" && (
        <>
          {turn.text && (
            <AnswerText markdown={turn.text} activeSource={activeSource} onCite={onCite} />
          )}
          <p className="turn__stopped"># stopped. the answer above is incomplete.</p>
        </>
      )}

      {turn.status === "error" && (
        <div className="turn__error" role="alert">
          <p className="turn__error-title">✗ error</p>
          <p className="turn__error-text">{turn.error}</p>
          <RetryButton onRetry={() => onRetry(turn.question)} />
        </div>
      )}

      {done && answer.dont_know && (
        <>
          <div className="dont-know" role="status">
            <p className="dont-know__title">{dontKnowTitles[answer.dont_know]}</p>
            <p className="dont-know__text">{answer.answer}</p>
          </div>
          <Feedback answerId={answer.id} copyText={null} commentOnly />
        </>
      )}

      {done && !answer.dont_know && (
        <>
          <AnswerText markdown={answer.answer} activeSource={activeSource} onCite={onCite} />
          <Feedback answerId={answer.id} copyText={answer.answer} />
        </>
      )}

      {done && <Inline turn={turn} docs={docs} activeSource={activeSource} onCite={onCite} />}
    </article>
  );
}
