import { useMemo, useRef, useState } from "react";
import Papa from "papaparse";
import { ErrorState } from "../components/ErrorState";
import { LoadingState } from "../components/LoadingState";
import { SplitBar } from "../components/SplitBar";
import { SentimentBadge } from "../components/SentimentBadge";
import { useAsync } from "../hooks/useAsync";
import { loadClassifier, type SentimentClassifier, type SentimentName } from "../model/classifier";
import { num, pct } from "../lib/format";

const MAX_ROWS = 50_000;
const TEXT_COLUMN_GUESSES = ["text", "review", "reviews", "review_text", "content", "comment", "body"];
const SCORE_COLUMN_GUESSES = ["score", "rating", "stars", "star_rating"];

type Row = Record<string, string>;
type Result = { text: string; sentiment: SentimentName; confidence: number; actual?: SentimentName };

function scoreToSentiment(value: string): SentimentName | undefined {
  const n = Number(value);
  if (!Number.isFinite(n) || n < 1 || n > 5) return undefined;
  return n <= 2 ? "Negative" : n < 4 ? "Neutral" : "Positive";
}

function guess(columns: string[], candidates: string[]) {
  return columns.find((c) => candidates.includes(c.trim().toLowerCase())) ?? "";
}

export function BatchPage() {
  const { data: clf, error } = useAsync(loadClassifier);
  if (error) return <ErrorState message={error} />;
  if (!clf) return <LoadingState label="Loading the model into your browser" />;
  return <Batch clf={clf} />;
}

function Batch({ clf }: { clf: SentimentClassifier }) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [fileName, setFileName] = useState("");
  const [rows, setRows] = useState<Row[]>([]);
  const [columns, setColumns] = useState<string[]>([]);
  const [textCol, setTextCol] = useState("");
  const [scoreCol, setScoreCol] = useState("");
  const [results, setResults] = useState<Result[]>([]);
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<SentimentName | "All">("All");
  const [truncated, setTruncated] = useState(false);

  function reset() {
    setResults([]);
    setError(null);
    setFilter("All");
  }

  function ingest(data: Row[], fields: string[], name: string) {
    reset();
    setFileName(name);
    setTruncated(data.length > MAX_ROWS);
    setRows(data.slice(0, MAX_ROWS));
    setColumns(fields);
    setTextCol(guess(fields, TEXT_COLUMN_GUESSES) || fields[0] || "");
    setScoreCol(guess(fields, SCORE_COLUMN_GUESSES));
  }

  function parse(input: File | string, name: string) {
    Papa.parse<Row>(input, {
      header: true,
      skipEmptyLines: true,
      complete: (out: Papa.ParseResult<Row>) => {
        const fields = out.meta.fields ?? [];
        if (!fields.length || !out.data.length) {
          setError("The CSV needs a header row and at least one review.");
          return;
        }
        ingest(out.data, fields, name);
      },
      error: (err: Error) => setError(`Could not read the CSV: ${err.message}`),
    });
  }

  async function run() {
    if (!textCol) return;
    reset();
    const out: Result[] = [];
    const chunk = 1000;
    for (let i = 0; i < rows.length; i += chunk) {
      for (const row of rows.slice(i, i + chunk)) {
        const text = row[textCol] ?? "";
        if (!text.trim()) continue;
        const p = clf.predict(text);
        out.push({
          text,
          sentiment: p.sentiment,
          confidence: p.confidence,
          actual: scoreCol ? scoreToSentiment(row[scoreCol]) : undefined,
        });
      }
      setProgress(Math.min(1, (i + chunk) / rows.length));
      await new Promise((r) => setTimeout(r, 0)); // keep the page responsive
    }
    setProgress(null);
    if (!out.length) setError(`Column "${textCol}" has no text in it.`);
    setResults(out);
  }

  const summary = useMemo(() => {
    const counts: Record<SentimentName, number> = { Negative: 0, Neutral: 0, Positive: 0 };
    let labelled = 0;
    let correct = 0;
    let confidenceSum = 0;
    for (const r of results) {
      counts[r.sentiment] += 1;
      confidenceSum += r.confidence;
      if (r.actual) {
        labelled += 1;
        if (r.actual === r.sentiment) correct += 1;
      }
    }
    return {
      counts,
      accuracy: labelled ? correct / labelled : undefined,
      labelled,
      meanConfidence: results.length ? confidenceSum / results.length : undefined,
    };
  }, [results, clf]);

  const visible = useMemo(
    () => (filter === "All" ? results : results.filter((r) => r.sentiment === filter)).slice(0, 200),
    [results, filter],
  );

  function download() {
    const csv = Papa.unparse(
      results.map((r) => ({
        text: r.text,
        predicted_sentiment: r.sentiment,
        confidence: r.confidence.toFixed(4),
        ...(scoreCol ? { actual_sentiment: r.actual ?? "" } : {}),
      })),
    );
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `${fileName.replace(/\.csv$/i, "") || "reviews"}_sentiment.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div>
      <div className="max-w-3xl">
        <h1 className="h-page">Sort a whole pile of reviews at once.</h1>
        <p className="lede mt-3">
          Drop in a CSV with one review per row. The file stays on your computer: it is read and scored right here in
          the browser. If it also has a 1–5 star column, you will see how often the model agrees with the stars.
        </p>
      </div>

      <section className="sheet mt-8 p-6 sm:p-8">
        <input
          ref={inputRef}
          type="file"
          accept=".csv,text/csv"
          className="hidden"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (file) parse(file, file.name);
            e.target.value = "";
          }}
        />
        <div className="flex flex-wrap items-center gap-3">
          <button type="button" onClick={() => inputRef.current?.click()} className="btn-primary">
            Choose a CSV file
          </button>
          <button
            type="button"
            onClick={() =>
              fetch(`${import.meta.env.BASE_URL}sample_reviews.csv`)
                .then((res) => res.text())
                .then((csv) => parse(csv, "sample_reviews.csv"))
                .catch(() => setError("The sample file could not be loaded. Try choosing your own CSV."))
            }
            className="btn-quiet"
          >
            Use 12 sample reviews
          </button>
          {fileName ? (
            <span className="text-sm text-sub">
              {fileName}, {num(rows.length)} rows{truncated ? ` (first ${num(MAX_ROWS)} only)` : ""}
            </span>
          ) : null}
        </div>

        {error ? (
          <div className="mt-5">
            <ErrorState message={error} />
          </div>
        ) : null}

        {rows.length ? (
          <div className="mt-6 grid gap-4 border-t border-rule pt-6 sm:grid-cols-[1fr_1fr_auto] sm:items-end">
            <label className="text-sm">
              <span className="font-medium text-ink">Column with the review text</span>
              <select value={textCol} onChange={(e) => setTextCol(e.target.value)} className="field mt-1.5">
                {columns.map((c) => (
                  <option key={c}>{c}</option>
                ))}
              </select>
            </label>
            <label className="text-sm">
              <span className="font-medium text-ink">Column with star ratings (optional)</span>
              <select value={scoreCol} onChange={(e) => setScoreCol(e.target.value)} className="field mt-1.5">
                <option value="">No star column</option>
                {columns.map((c) => (
                  <option key={c}>{c}</option>
                ))}
              </select>
            </label>
            <button type="button" onClick={run} disabled={progress !== null} className="btn-primary">
              {progress !== null ? `Scoring… ${pct(progress, 0)}` : `Score ${num(rows.length)} reviews`}
            </button>
          </div>
        ) : null}
      </section>

      {results.length ? (
        <section className="mt-10 grid gap-10 lg:grid-cols-[minmax(0,0.8fr)_minmax(0,1.2fr)]">
          <div>
            <h2 className="h-section">{num(results.length)} reviews scored</h2>
            <div className="mt-5">
              <SplitBar
                parts={clf.labels.map((s) => ({ sentiment: s, probability: summary.counts[s] / results.length }))}
              />
            </div>
            <dl className="mt-8 space-y-4 text-sm">
              <div className="flex justify-between border-b border-rule pb-3">
                <dt className="text-sub">Average confidence</dt>
                <dd className="font-semibold tabular-nums">{pct(summary.meanConfidence)}</dd>
              </div>
              {summary.accuracy !== undefined ? (
                <div className="flex justify-between border-b border-rule pb-3">
                  <dt className="text-sub">Agrees with the star rating</dt>
                  <dd className="font-semibold tabular-nums">
                    {pct(summary.accuracy)} of {num(summary.labelled)}
                  </dd>
                </div>
              ) : null}
            </dl>
          </div>

          <div className="min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex gap-1 text-sm" role="radiogroup" aria-label="Filter by sentiment">
                {(["All", ...clf.labels] as const).map((f) => (
                  <button
                    key={f}
                    type="button"
                    role="radio"
                    aria-checked={filter === f}
                    onClick={() => setFilter(f)}
                    className={`rounded-full px-3 py-1 transition ${filter === f ? "bg-ink text-white" : "text-sub hover:text-ink"}`}
                  >
                    {f}
                  </button>
                ))}
              </div>
              <button type="button" onClick={download} className="btn-quiet py-1.5">
                Download results as CSV
              </button>
            </div>
            <div className="sheet mt-4 max-h-[32rem] overflow-auto">
              <table className="w-full text-left text-sm">
                <thead className="sticky top-0 bg-surface">
                  <tr className="border-b border-rule text-sub">
                    <th className="px-4 py-2.5 font-medium">Review</th>
                    <th className="px-2 py-2.5 font-medium">Model says</th>
                    {scoreCol ? <th className="px-4 py-2.5 font-medium">Stars say</th> : null}
                  </tr>
                </thead>
                <tbody>
                  {visible.map((r, i) => (
                    <tr key={i} className="border-b border-rule/60 align-top last:border-0">
                      <td className="max-w-md px-4 py-3 font-serif leading-6 text-ink">
                        <span className="line-clamp-3">{r.text}</span>
                      </td>
                      <td className="whitespace-nowrap px-2 py-3">
                        <SentimentBadge sentiment={r.sentiment} />
                        <span className="ml-1.5 text-xs tabular-nums text-sub">{pct(r.confidence, 0)}</span>
                      </td>
                      {scoreCol ? (
                        <td className="px-4 py-3">{r.actual ? <SentimentBadge sentiment={r.actual} /> : <span className="text-sub">–</span>}</td>
                      ) : null}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {results.length > visible.length ? (
              <p className="mt-3 text-sm text-sub">
                Showing {num(visible.length)} rows here. The download has all {num(results.length)}.
              </p>
            ) : null}
          </div>
        </section>
      ) : null}
    </div>
  );
}
