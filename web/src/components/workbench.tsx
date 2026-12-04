"use client";

import { useCallback, useEffect, useRef, useState } from "react";

import { Composer } from "@/components/composer";
import { PipelineEmpty, PipelinePanel } from "@/components/pipeline";
import { Sources } from "@/components/sources";
import { TurnView } from "@/components/turn-view";
import { Welcome } from "@/components/welcome";
import type { DocsInfo, StreamEvent } from "@/lib/chat";
import { askStream, getDocsInfo } from "@/lib/chat";
import type { Turn } from "@/lib/turn";
import { newTurn } from "@/lib/turn";

const docsUrl = "https://docs.umbraco.com/umbraco-cms/17.latest";

function applyEvent(turn: Turn, event: StreamEvent): Turn {
  switch (event.type) {
    case "sources":
      return {
        ...turn,
        status: "writing",
        notes: event.notes,
        pipeline: event.pipeline,
      };
    case "delta":
      return { ...turn, status: "writing", text: turn.text + event.text };
    case "done":
      return {
        ...turn,
        status: "done",
        answer: event.answer,
        notes: event.answer.notes,
      };
    case "error":
      return { ...turn, status: "error", error: event.detail };
  }
}

function historyMeta(turn: Turn): { mark: string; text: string } {
  if (turn.status === "searching" || turn.status === "writing") {
    return { mark: "⠋", text: "streaming" };
  }
  if (turn.status === "error") {
    return { mark: "✗", text: `error · ${turn.askedAt}` };
  }
  if (turn.status === "stopped") {
    return { mark: "■", text: `stopped · ${turn.askedAt}` };
  }
  const cited = turn.answer?.sources.filter((source) => source.cited).length ?? 0;
  if (turn.answer?.dont_know || cited === 0) {
    return { mark: "?", text: `no answer · ${turn.askedAt}` };
  }
  return { mark: "✓", text: `${cited} source${cited === 1 ? "" : "s"} · ${turn.askedAt}` };
}

function Brand() {
  return <span className="brand">ask-the-docs</span>;
}

export function Workbench() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [activeKey, setActiveKey] = useState<string | null>(null);
  const [activeSource, setActiveSource] = useState<number | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [docs, setDocs] = useState<DocsInfo | null>(null);
  const [docsChecked, setDocsChecked] = useState(false);
  const controller = useRef<AbortController | null>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const followAnswer = useRef(true);

  const active = turns.find((turn) => turn.key === activeKey) ?? null;
  const busy = turns.some((turn) => turn.status === "searching" || turn.status === "writing");

  useEffect(() => {
    let current = true;
    void getDocsInfo().then((info) => {
      if (current) {
        setDocs(info);
        setDocsChecked(true);
      }
    });
    return () => {
      current = false;
    };
  }, []);

  useEffect(() => {
    const element = scroller.current;
    if (element && active?.status === "writing" && followAnswer.current) {
      element.scrollTop = element.scrollHeight;
    }
  }, [active?.text, active?.status]);

  useEffect(() => {
    if (!menuOpen) {
      return;
    }
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setMenuOpen(false);
      }
    }
    document.addEventListener("keydown", closeOnEscape);
    return () => document.removeEventListener("keydown", closeOnEscape);
  }, [menuOpen]);

  function update(key: string, change: (turn: Turn) => Turn) {
    setTurns((all) => all.map((turn) => (turn.key === key ? change(turn) : turn)));
  }

  async function ask(question: string) {
    const turn = newTurn(question);
    const abort = new AbortController();
    controller.current = abort;
    setTurns((all) => [...all, turn]);
    setActiveKey(turn.key);
    setActiveSource(null);
    setMenuOpen(false);
    followAnswer.current = true;
    try {
      await askStream(question, abort.signal, (event) =>
        update(turn.key, (current) => applyEvent(current, event)),
      );
      update(turn.key, (current) =>
        current.status === "searching" || current.status === "writing"
          ? { ...current, status: "error", error: "The answer stopped before it finished." }
          : current,
      );
    } catch (error) {
      const message =
        error instanceof TypeError
          ? "The app couldn't reach the API. Is it running?"
          : "Something went wrong while showing the answer.";
      update(turn.key, (current) =>
        abort.signal.aborted
          ? { ...current, status: "stopped" }
          : { ...current, status: "error", error: message },
      );
    } finally {
      if (controller.current === abort) {
        controller.current = null;
      }
    }
  }

  const stop = useCallback(() => {
    controller.current?.abort();
  }, []);

  function startNew() {
    setActiveKey(null);
    setActiveSource(null);
    setMenuOpen(false);
  }

  function open(key: string) {
    setActiveKey(key);
    setActiveSource(null);
    setMenuOpen(false);
  }

  const docsLine = docs
    ? `${docs.pages.toLocaleString("en-GB")} pages`
    : docsChecked
      ? "the API isn't reachable"
      : "checking…";

  return (
    <div
      className={`console${menuOpen ? " console--menu-open" : ""}`}
      data-state={menuOpen ? "menu-open" : "menu-closed"}
    >
      <header className="console__topbar">
        <button
          className="console__icon-button"
          type="button"
          aria-label={menuOpen ? "Close menu" : "Open menu"}
          aria-expanded={menuOpen}
          onClick={() => setMenuOpen(!menuOpen)}
        >
          {menuOpen ? "✕" : "☰"}
        </button>
        <Brand />
        <button
          className="console__icon-button"
          type="button"
          aria-label="New question"
          disabled={busy}
          onClick={startNew}
        >
          +
        </button>
      </header>

      <nav className={`sidebar${menuOpen ? " sidebar--open" : ""}`} aria-label="Questions">
        <div className="sidebar__brand">
          <Brand />
        </div>
        <a className="docs-card" href={docsUrl} target="_blank" rel="noreferrer">
          <span
            className={`docs-card__dot${docs ? " docs-card__dot--ok" : docsChecked ? " docs-card__dot--down" : ""}`}
          />
          <span className="docs-card__text">
            <span className="docs-card__name">umbraco-cms@17</span>
            <span className="docs-card__detail">{docsLine}</span>
          </span>
        </a>
        <button className="sidebar__new" type="button" disabled={busy} onClick={startNew}>
          <span className="sidebar__plus">+</span> new question
        </button>
        {turns.length > 0 && (
          <section className="sidebar__group">
            <h2 className="sidebar__label">today</h2>
            <ul className="sidebar__list">
              {[...turns].reverse().map((turn) => {
                const meta = historyMeta(turn);
                return (
                  <li className="sidebar__item" key={turn.key}>
                    <button
                      className={`history-item${turn.key === activeKey ? " history-item--active" : ""}`}
                      type="button"
                      disabled={busy && turn.key !== activeKey}
                      onClick={() => open(turn.key)}
                    >
                      <span className="history-item__title">{turn.question}</span>
                      <span className="history-item__meta">
                        {meta.mark} {meta.text}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </section>
        )}
      </nav>

      <main className="thread">
        <header className="thread__top">
          <h1 className="thread__title">{active ? active.question : "new question"}</h1>
        </header>
        <div
          className="thread__scroller"
          ref={scroller}
          aria-busy={busy}
          onScroll={() => {
            const element = scroller.current;
            if (element) {
              followAnswer.current =
                element.scrollHeight - element.scrollTop - element.clientHeight < 48;
            }
          }}
        >
          <div className="thread__column">
            {active ? (
              <TurnView
                key={active.key}
                turn={active}
                docs={docs}
                activeSource={activeSource}
                onCite={setActiveSource}
                onRetry={ask}
              />
            ) : (
              <Welcome />
            )}
          </div>
        </div>
        <div className="thread__composer">
          <Composer
            busy={busy}
            history={turns.map((turn) => turn.question)}
            onSend={ask}
            onStop={stop}
          />
        </div>
      </main>

      <aside className="inspector" aria-label="Sources and pipeline">
        <div className="inspector__sources">
          <Sources turn={active} activeSource={activeSource} onHover={setActiveSource} />
        </div>
        <div className="inspector__pipeline">
          {active ? <PipelinePanel turn={active} docs={docs} /> : <PipelineEmpty />}
        </div>
      </aside>
    </div>
  );
}
