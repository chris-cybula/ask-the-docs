"use client";

import type { FormEvent, KeyboardEvent as ReactKeyboardEvent } from "react";
import { useEffect, useRef, useState } from "react";

import { maxQuestionLength } from "@/lib/chat";

type ComposerProps = {
  busy: boolean;
  history: string[];
  onSend: (question: string) => void;
  onStop: () => void;
};

export function Composer({ busy, history, onSend, onStop }: ComposerProps) {
  const [value, setValue] = useState("");
  const [recall, setRecall] = useState<number | null>(null);
  const input = useRef<HTMLTextAreaElement>(null);
  const wasBusy = useRef(busy);
  const question = value.trim();

  useEffect(() => {
    const answerFinished = wasBusy.current && !busy;
    wasBusy.current = busy;
    const focusIsFree = document.activeElement === null || document.activeElement === document.body;
    if (answerFinished && focusIsFree) {
      input.current?.focus();
    }
  }, [busy]);

  useEffect(() => {
    if (!busy) {
      return;
    }
    function stopOnControlC(event: KeyboardEvent) {
      const selection = window.getSelection();
      if (
        event.ctrlKey &&
        event.key.toLowerCase() === "c" &&
        (!selection || selection.isCollapsed)
      ) {
        event.preventDefault();
        onStop();
      }
    }
    document.addEventListener("keydown", stopOnControlC);
    return () => document.removeEventListener("keydown", stopOnControlC);
  }, [busy, onStop]);

  function submit(event?: FormEvent<HTMLFormElement>) {
    event?.preventDefault();
    if (busy || !question) {
      return;
    }
    onSend(question);
    setValue("");
    setRecall(null);
  }

  function onKeyDown(event: ReactKeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
      return;
    }
    if (event.key === "ArrowUp" && history.length > 0 && (value === "" || recall !== null)) {
      event.preventDefault();
      const next = recall === null ? history.length - 1 : Math.max(0, recall - 1);
      setRecall(next);
      setValue(history[next]);
    } else if (event.key === "ArrowDown" && recall !== null) {
      event.preventDefault();
      const next = recall + 1;
      setRecall(next < history.length ? next : null);
      setValue(next < history.length ? history[next] : "");
    }
  }

  return (
    <form className="composer" onSubmit={submit}>
      <div className={`composer__box${busy ? " composer__box--busy" : ""}`}>
        <div className="composer__line">
          <span className="composer__prompt" aria-hidden="true">
            ❯
          </span>
          {busy ? (
            <span className="composer__waiting">waiting for the answer…</span>
          ) : (
            <textarea
              className="composer__input"
              ref={input}
              rows={1}
              maxLength={maxQuestionLength}
              placeholder="ask a question about the Umbraco 17 docs"
              aria-label="Your question"
              value={value}
              data-typing
              onChange={(event) => {
                setValue(event.target.value);
                setRecall(null);
              }}
              onKeyDown={onKeyDown}
            />
          )}
        </div>
        <div className="composer__meta">
          <span className="composer__count">
            {!busy && value.length > maxQuestionLength - 100
              ? `${value.length} / ${maxQuestionLength}`
              : ""}
          </span>
          {busy ? (
            <button
              className="composer__button composer__button--stop"
              type="button"
              onClick={onStop}
            >
              <svg className="composer__icon" viewBox="0 0 16 16" aria-hidden="true">
                <rect x="3.5" y="3.5" width="9" height="9" rx="1.5" fill="currentColor" />
              </svg>
              stop
            </button>
          ) : (
            <button
              className="composer__button composer__button--send"
              type="submit"
              disabled={!question}
            >
              <svg className="composer__icon" viewBox="0 0 16 16" aria-hidden="true">
                <path
                  d="M8 13V3.5M3.5 8 8 3.5 12.5 8"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
              send
            </button>
          )}
        </div>
      </div>
      <p className="composer__hint">answers can be wrong, so check the sources</p>
    </form>
  );
}
