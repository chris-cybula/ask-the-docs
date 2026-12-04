"use client";

import { useEffect, useState } from "react";

const title = "ask the Umbraco CMS 17 docs";
const lead =
  "Every answer comes from the docs, with links to the sections it used. When the docs don’t cover it, you get “I don’t know” instead of a guess.";
const total = title.length + lead.length;
const playedKey = "ask-the-docs:welcome-played";
const charsPerTick = 2;
const tickMs = 24;
const drawSeconds = 2.2;

const bookLines = [
  { y: 11.2, width: 5, delay: -0.56, amber: false },
  { y: 13.4, width: 4, delay: 0.04, amber: false },
  { y: 15.6, width: 5, delay: 0.64, amber: false },
  { y: 17.8, width: 3, delay: 1.24, amber: true },
  { y: 20, width: 4.5, delay: 1.84, amber: false },
];

type Phase = "waiting" | "typing" | "drawing" | "still";

let startedThisLoad = false;
let finishedThisLoad = false;

function alreadyPlayed(): boolean {
  try {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      return true;
    }
    return window.sessionStorage.getItem(playedKey) === "1";
  } catch {
    return false;
  }
}

function markPlayed() {
  try {
    window.sessionStorage.setItem(playedKey, "1");
  } catch {
    return;
  }
}

function Book({ drawing }: { drawing: boolean }) {
  return (
    <svg
      className={`welcome-book${drawing ? " welcome-book--drawing" : ""}`}
      viewBox="0 0 32 32"
      aria-hidden="true"
    >
      <path
        className="welcome-book__outline"
        d="M16 9c-2.5-1.6-5.5-2-9-1.6v15c3.5-.4 6.5 0 9 1.6 2.5-1.6 5.5-2 9-1.6v-15c-3.5-.4-6.5 0-9 1.6z"
        pathLength={1}
      />
      <path className="welcome-book__spine" d="M16 9v15" pathLength={1} />
      <g className="welcome-book__inside">
        <path className="welcome-book__prompt" d="M9.5 13.5l2.5 2-2.5 2" />
        <rect className="welcome-book__cursor" x="12.8" y="16.6" width="1.6" height="0.9" />
        {bookLines.map((line) => (
          <rect
            key={line.y}
            className={`welcome-book__line${line.amber ? " welcome-book__line--amber" : ""}`}
            x="18"
            y={line.y}
            width={line.width}
            height="0.6"
            rx="0.3"
            style={{ animationDelay: `${line.delay + (drawing ? drawSeconds : 0)}s` }}
          />
        ))}
      </g>
    </svg>
  );
}

export function Welcome() {
  const [phase, setPhase] = useState<Phase>("waiting");
  const [typed, setTyped] = useState(0);

  useEffect(() => {
    const still = finishedThisLoad || (!startedThisLoad && alreadyPlayed());
    if (!still) {
      startedThisLoad = true;
      markPlayed();
    }
    const timer = window.setTimeout(() => {
      setTyped(still ? total : 0);
      setPhase(still ? "still" : "typing");
    }, 0);
    return () => window.clearTimeout(timer);
  }, []);

  useEffect(() => {
    if (phase !== "typing") {
      return;
    }
    const timer = window.setInterval(() => {
      setTyped((count) => Math.min(count + charsPerTick, total));
    }, tickMs);
    return () => window.clearInterval(timer);
  }, [phase]);

  useEffect(() => {
    if (phase !== "typing" || typed < total) {
      return;
    }
    finishedThisLoad = true;
    const timer = window.setTimeout(() => setPhase("drawing"), 0);
    return () => window.clearTimeout(timer);
  }, [phase, typed]);

  const typing = phase === "typing";
  const titleText = title.slice(0, typed);
  const leadText = lead.slice(0, Math.max(0, typed - title.length));
  const caretInTitle = typing && typed < title.length;
  const caretInLead = typing && !caretInTitle;

  return (
    <div className="welcome" data-state={phase}>
      <p className="welcome__title">
        <span className="welcome__prompt">❯</span> {titleText}
        {caretInTitle && <span className="welcome__caret" aria-hidden="true" />}
      </p>
      {(leadText || caretInLead) && (
        <p className="welcome__lead">
          {leadText}
          {caretInLead && <span className="welcome__caret" aria-hidden="true" />}
        </p>
      )}
      {(phase === "drawing" || phase === "still") && <Book drawing={phase === "drawing"} />}
    </div>
  );
}
