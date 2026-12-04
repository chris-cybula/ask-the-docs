"use client";

import type { ClosestPage, Source } from "@/lib/chat";
import { citationOrder } from "@/lib/chat";
import type { Turn } from "@/lib/turn";
import { chunkPath, pageFile, plainSnippet, score } from "@/lib/turn";

type SourcesProps = {
  turn: Turn | null;
  activeSource: number | null;
  onHover: (number: number | null) => void;
};

function SourceRow({
  source,
  active,
  onHover,
}: {
  source: Source;
  active: boolean;
  onHover: (number: number | null) => void;
}) {
  return (
    <li
      className={`source-row${active ? " source-row--active" : ""}`}
      data-source-card={source.number}
      onMouseEnter={() => onHover(source.number)}
      onMouseLeave={() => onHover(null)}
    >
      <div className="source-row__head">
        <span className="source-row__number">[{source.number}]</span>
        <a className="source-row__link" href={source.url} target="_blank" rel="noreferrer">
          {chunkPath(source.id)}
        </a>
        <span className="source-row__score">{score(source.rerank_score)}</span>
      </div>
      <p className="source-row__trail">{source.trail.join(" › ")}</p>
      {source.snippet && (
        <p className="source-row__quote">&ldquo;{plainSnippet(source.snippet)}&rdquo;</p>
      )}
    </li>
  );
}

function PageRow({ label, url, value }: { label: string; url: string; value: number | null }) {
  return (
    <li className="page-row">
      <span className="page-row__dot" aria-hidden="true">
        ○
      </span>
      <a className="page-row__link" href={url} target="_blank" rel="noreferrer">
        {label}
      </a>
      <span className="page-row__bar" aria-hidden="true">
        <span className="page-row__fill" style={{ width: `${Math.round((value ?? 0) * 100)}%` }} />
      </span>
      <span className="page-row__score">{score(value)}</span>
    </li>
  );
}

function closestLabel(page: ClosestPage): string {
  const title = page.title.split(" › ").at(-1);
  return `${pageFile(page.url)}${title ? ` · ${title}` : ""}`;
}

function citedSources(turn: Turn): Source[] {
  const answer = turn.answer;
  if (!answer || answer.dont_know) {
    return [];
  }
  const byNumber = new Map(answer.sources.map((source) => [source.number, source]));
  return citationOrder(answer.answer)
    .map((number) => byNumber.get(number))
    .filter((source): source is Source => source !== undefined);
}

function Head({ count }: { count?: number }) {
  return (
    <header className="sources__head">
      <h2 className="sources__title">sources</h2>
      {count !== undefined && (
        <span className="sources__count">
          <span className="sources__count-value">{`${count} cited`}</span>
        </span>
      )}
    </header>
  );
}

function waitingNote(turn: Turn | null): string {
  if (turn?.status === "searching") {
    return "searching the docs…";
  }
  if (turn?.status === "writing") {
    return "writing the answer…";
  }
  return "the pages an answer comes from";
}

export function Sources({ turn, activeSource, onHover }: SourcesProps) {
  if (!turn?.answer) {
    return (
      <section className="sources" aria-label="Sources">
        <Head />
        <p className="sources__note">{waitingNote(turn)}</p>
      </section>
    );
  }

  const answer = turn.answer;
  const cited = citedSources(turn);

  if (answer.dont_know) {
    const nothingSent = answer.sources.length === 0;
    return (
      <section className="sources" aria-label="Sources">
        <Head count={0} />
        <p className="sources__note sources__note--lead">
          {answer.dont_know === "junk_question"
            ? "nothing was searched for this question."
            : answer.dont_know === "off_topic"
              ? "the question isn't about Umbraco, so no page applies."
              : nothingSent
                ? "No page scored 0.55 or more, so nothing was sent to the model. The closest pages:"
                : "The model read these pages, but none of them covered the question:"}
        </p>
        {nothingSent && answer.closest.length > 0 && (
          <ul className="sources__pages">
            {answer.closest.map((page) => (
              <PageRow
                key={page.url}
                label={closestLabel(page)}
                url={page.url}
                value={page.score}
              />
            ))}
          </ul>
        )}
        {!nothingSent && (
          <ul className="sources__pages">
            {answer.sources.map((source) => (
              <PageRow
                key={source.id}
                label={chunkPath(source.id)}
                url={source.url}
                value={source.rerank_score}
              />
            ))}
          </ul>
        )}
      </section>
    );
  }

  return (
    <section className="sources" aria-label="Sources">
      <Head count={cited.length} />
      <ul className="sources__list">
        {cited.map((source) => (
          <SourceRow
            key={source.id}
            source={source}
            active={activeSource === source.number}
            onHover={onHover}
          />
        ))}
      </ul>
    </section>
  );
}
