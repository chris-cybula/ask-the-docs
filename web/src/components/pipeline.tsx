import type { DocsInfo, FinalAnswer, Pipeline, Source } from "@/lib/chat";
import type { Turn, TurnStatus } from "@/lib/turn";
import { money, score, seconds } from "@/lib/turn";

type PanelProps = {
  turn: Turn;
  docs: DocsInfo | null;
};

function ScoreBar({
  label,
  value,
  threshold,
  unused = false,
}: {
  label: string;
  value: number | null;
  threshold: number;
  unused?: boolean;
}) {
  const passed = value !== null && value >= threshold;
  const labelState = unused
    ? " pipeline__score-label--unused"
    : passed
      ? " pipeline__score-label--cited"
      : "";
  return (
    <div className="pipeline__score">
      <span className={`pipeline__score-label${labelState}`}>{label}</span>
      <span className="pipeline__track">
        <span
          className={`pipeline__fill${passed ? " pipeline__fill--passed" : ""}`}
          style={{ width: `${Math.round((value ?? 0) * 100)}%` }}
        />
        <span className="pipeline__cutoff" style={{ left: `${threshold * 100}%` }} />
      </span>
      <span className="pipeline__score-value">{score(value)}</span>
    </div>
  );
}

function rerankScores(sources: Source[]) {
  return sources.map((source) => ({
    key: source.id,
    label: `[${source.number}]`,
    unused: !source.cited,
    value: source.rerank_score,
  }));
}

function totalMs(pipeline: Pipeline): number {
  return pipeline.search_ms + pipeline.rerank_ms + (pipeline.answer_ms ?? 0);
}

export function TracePill() {
  return (
    <span className="trace-pill">
      <span className="spinner" aria-hidden="true" />
      searching the docs…
    </span>
  );
}

export function PipelineEmpty({ status }: { status?: TurnStatus }) {
  const running = status === "searching" || status === "writing";
  return (
    <section className="pipeline" aria-label="Pipeline">
      <header className="pipeline__head">
        <h2 className="pipeline__title">pipeline</h2>
      </header>
      <p className="pipeline__empty">{running ? "running…" : "search → rerank → answer"}</p>
    </section>
  );
}

export function PipelinePanel({ turn, docs }: PanelProps) {
  const answer = turn.answer;
  const pipeline = answer?.pipeline ?? turn.pipeline;

  if (!answer || !pipeline) {
    return <PipelineEmpty status={turn.status} />;
  }

  const skipped = pipeline.kept === 0;
  const closestBest = answer.closest[0]?.score ?? null;
  const usage = answer.usage;

  return (
    <section className="pipeline" aria-label="Pipeline">
      <header className="pipeline__head">
        <h2 className="pipeline__title">pipeline</h2>
      </header>
      <ol className="pipeline__steps">
        <li className="pipeline__step">
          <span className="pipeline__mark pipeline__mark--ok">✓</span>
          <span className="pipeline__name">search</span>
          <span className="pipeline__detail">{`hybrid → ${pipeline.found} hits`}</span>
          <span className="pipeline__time">{seconds(pipeline.search_ms)}</span>
          <span className="pipeline__sub">
            {`vector + keyword${docs ? ` over ${docs.chunks.toLocaleString("en-GB")} chunks` : ""}`}
          </span>
        </li>
        <li className="pipeline__step">
          <span
            className={`pipeline__mark${skipped ? " pipeline__mark--failed" : " pipeline__mark--ok"}`}
          >
            {skipped ? "✗" : "✓"}
          </span>
          <span className="pipeline__name">rerank</span>
          <span className="pipeline__detail">
            {skipped
              ? `0 of ${pipeline.found} ≥ ${pipeline.threshold}`
              : `kept ${pipeline.kept} of ${pipeline.found}`}
          </span>
          <span className="pipeline__time">{seconds(pipeline.rerank_ms)}</span>
          <div className="pipeline__scores">
            {skipped ? (
              <ScoreBar label="best" value={closestBest} threshold={pipeline.threshold} />
            ) : (
              rerankScores(answer.sources).map((row) => (
                <ScoreBar
                  key={row.key}
                  label={row.label}
                  unused={row.unused}
                  value={row.value}
                  threshold={pipeline.threshold}
                />
              ))
            )}
          </div>
        </li>
        <li className="pipeline__step">
          <span
            className={`pipeline__mark${skipped ? " pipeline__mark--skipped" : " pipeline__mark--ok"}`}
          >
            {skipped ? "–" : "✓"}
          </span>
          <span className="pipeline__name">answer</span>
          <span className="pipeline__detail">
            {skipped ? "skipped · no model call" : (answer.model ?? "–")}
          </span>
          <span className="pipeline__time">{skipped ? "–" : seconds(pipeline.answer_ms)}</span>
          {usage && (
            <span className="pipeline__sub">
              {`${usage.input_tokens.toLocaleString("en-GB")} in / ${usage.output_tokens.toLocaleString("en-GB")} out`}
            </span>
          )}
        </li>
      </ol>
      <footer className="pipeline__total">
        <span className="pipeline__total-item">
          total <strong className="pipeline__total-value">{seconds(totalMs(pipeline))}</strong>
        </span>
        <span className="pipeline__total-item">
          cost <strong className="pipeline__total-value">{money(usage?.cost_usd)}</strong>
        </span>
        <span className="pipeline__total-item">
          threshold <strong className="pipeline__total-value">{pipeline.threshold}</strong>
        </span>
      </footer>
    </section>
  );
}
