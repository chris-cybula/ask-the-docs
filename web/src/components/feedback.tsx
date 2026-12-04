"use client";

import type { FormEvent, KeyboardEvent as ReactKeyboardEvent } from "react";
import { useEffect, useId, useRef, useState } from "react";

import type { Vote } from "@/lib/chat";
import { sendFeedback } from "@/lib/chat";
import { isShortcut } from "@/lib/keyboard";

type FeedbackProps = {
  answerId: number | null;
  copyText: string | null;
  commentOnly?: boolean;
};

type SendState = "idle" | "sending" | "saved" | "failed";

export function Feedback({ answerId, copyText, commentOnly = false }: FeedbackProps) {
  const [vote, setVote] = useState<Vote | null>(null);
  const [asking, setAsking] = useState(false);
  const [comment, setComment] = useState("");
  const [state, setState] = useState<SendState>("idle");
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const commentId = useId();
  const commentBox = useRef<HTMLTextAreaElement>(null);
  const disabled = answerId === null || state === "sending";

  async function send(nextVote: Vote, nextComment: string | null) {
    if (answerId === null) {
      return;
    }
    setState("sending");
    const problem = await sendFeedback(answerId, nextVote, nextComment);
    setError(problem);
    setState(problem ? "failed" : "saved");
  }

  function choose(nextVote: Vote) {
    if (disabled || commentOnly) {
      return;
    }
    setVote(nextVote);
    if (nextVote === "down") {
      setAsking(true);
      return;
    }
    setAsking(false);
    void send("up", null);
  }

  function openComment() {
    if (!disabled) {
      setAsking(true);
    }
  }

  async function copy() {
    if (!copyText) {
      return;
    }
    try {
      await navigator.clipboard.writeText(copyText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  }

  useEffect(() => {
    if (asking) {
      commentBox.current?.focus();
    }
  }, [asking]);

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (isShortcut(event, "y")) {
        choose("up");
      } else if (isShortcut(event, "n")) {
        choose("down");
      } else if (isShortcut(event, "c") && commentOnly) {
        openComment();
      } else if (isShortcut(event, "c") && copyText) {
        void copy();
      }
    }
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  });

  function submit(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();
    setAsking(false);
    const text = comment.trim() || null;
    if (commentOnly && !text) {
      return;
    }
    void send("down", text);
  }

  function skip() {
    setAsking(false);
    if (!commentOnly) {
      void send("down", null);
    }
  }

  function onCommentKey(event: ReactKeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit();
    } else if (event.key === "Escape") {
      skip();
    }
  }

  return (
    <div className="feedback">
      <div className="feedback__row">
        <span className="feedback__label">{commentOnly ? "missed it?" : "rate:"}</span>
        {commentOnly ? (
          <button
            className="feedback__option"
            type="button"
            aria-expanded={asking}
            disabled={disabled}
            onClick={openComment}
          >
            [c] leave a comment
          </button>
        ) : (
          <>
            <button
              className={`feedback__option${vote === "up" ? " feedback__option--up" : ""}`}
              type="button"
              aria-pressed={vote === "up"}
              disabled={disabled}
              onClick={() => choose("up")}
            >
              [y] helpful
            </button>
            <button
              className={`feedback__option${vote === "down" ? " feedback__option--down" : ""}`}
              type="button"
              aria-pressed={vote === "down"}
              disabled={disabled}
              onClick={() => choose("down")}
            >
              [n] not helpful
            </button>
          </>
        )}
        {copyText && (
          <button className="feedback__option" type="button" onClick={copy}>
            {copied ? "[c] copied" : "[c] copy"}
          </button>
        )}
        <span
          className={`feedback__status${state === "failed" ? " feedback__status--failed" : ""}`}
          role="status"
        >
          {state === "saved" && !asking ? "saved" : ""}
          {state === "failed" ? error : ""}
        </span>
      </div>
      {asking && (
        <form className="feedback__form" onSubmit={submit}>
          <label className="feedback__question" htmlFor={commentId}>
            comment {!commentOnly && <span className="feedback__optional">(optional)</span>}{" "}
            <span className="feedback__prompt">❯</span>
          </label>
          <textarea
            className="feedback__comment"
            id={commentId}
            ref={commentBox}
            rows={2}
            maxLength={1000}
            placeholder={
              commentOnly
                ? "which page covers it, or what did you expect?"
                : "what were you looking for?"
            }
            value={comment}
            data-typing
            onChange={(event) => setComment(event.target.value)}
            onKeyDown={onCommentKey}
          />
          <div className="feedback__actions">
            <button className="key-button" type="button" onClick={skip}>
              <kbd className="key-button__cap">esc</kbd>
              {commentOnly ? "cancel" : "skip"}
            </button>
            <button className="key-button" type="submit">
              <kbd className="key-button__cap">⏎</kbd>
              send
            </button>
          </div>
        </form>
      )}
    </div>
  );
}
