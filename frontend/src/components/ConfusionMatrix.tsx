import type { SentimentName } from "../model/classifier";

export function ConfusionMatrix({ matrix, labels }: { matrix: number[][]; labels: SentimentName[] }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[440px] border-separate border-spacing-1.5 text-sm">
        <thead>
          <tr>
            <th className="w-28 pb-1 text-left text-xs font-medium text-sub">True ↓ / Predicted →</th>
            {labels.map((l) => (
              <th key={l} className="pb-1 text-center text-xs font-semibold text-ink">
                {l}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => {
            const total = row.reduce((a, b) => a + b, 0) || 1;
            return (
              <tr key={labels[i]}>
                <th className="text-left text-sm font-semibold text-ink">{labels[i]}</th>
                {row.map((v, j) => {
                  const share = v / total;
                  const rgb = i === j ? "47, 143, 91" : "210, 69, 47";
                  return (
                    <td
                      key={j}
                      className="h-16 rounded-lg text-center align-middle"
                      style={{ backgroundColor: `rgba(${rgb}, ${0.06 + share * 0.55})` }}
                    >
                      <span className="block text-base font-semibold tabular-nums text-ink">{v.toLocaleString("en-US")}</span>
                      <span className="block text-xs tabular-nums text-sub">{(share * 100).toFixed(0)}% of row</span>
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
