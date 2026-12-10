import type { SentimentName } from "../model/classifier";
import { SENTIMENT_COLORS, pct } from "../lib/format";

type Part = { sentiment: SentimentName; probability: number };

/** One bar split into the three class probabilities, with a legend underneath. */
export function SplitBar({ parts }: { parts: Part[] }) {
  return (
    <div>
      <div className="flex h-3 overflow-hidden rounded-full bg-rule" role="img" aria-label={parts.map((p) => `${p.sentiment} ${pct(p.probability)}`).join(", ")}>
        {parts.map((p) => (
          <div
            key={p.sentiment}
            className="h-full transition-[width] duration-300 ease-out"
            style={{ width: `${p.probability * 100}%`, backgroundColor: SENTIMENT_COLORS[p.sentiment] }}
          />
        ))}
      </div>
      <dl className="mt-3 grid grid-cols-3 gap-2 text-sm">
        {parts.map((p) => (
          <div key={p.sentiment}>
            <dt className="flex items-center gap-1.5 text-sub">
              <span className="h-2 w-2 rounded-full" style={{ backgroundColor: SENTIMENT_COLORS[p.sentiment] }} />
              {p.sentiment}
            </dt>
            <dd className="mt-0.5 font-semibold tabular-nums text-ink">{pct(p.probability)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
