import type { SentimentName } from "../model/classifier";
import { SENTIMENT_COLORS, SENTIMENT_TINT } from "../lib/format";

export function SentimentBadge({ sentiment }: { sentiment: SentimentName }) {
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold text-ink"
      style={{ backgroundColor: SENTIMENT_TINT[sentiment] }}
    >
      <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: SENTIMENT_COLORS[sentiment] }} />
      {sentiment}
    </span>
  );
}
