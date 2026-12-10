import { useMemo, useState } from "react";
import { ErrorState } from "../components/ErrorState";
import { LoadingState } from "../components/LoadingState";
import { ReviewEditor, type Mark } from "../components/ReviewEditor";
import { SplitBar } from "../components/SplitBar";
import { useAsync } from "../hooks/useAsync";
import { loadClassifier, type SentimentClassifier, type TermContribution } from "../model/classifier";
import { tokenizeWithOffsets } from "../model/preprocess";
import { SENTIMENT_COLORS, markerStyle, pct } from "../lib/format";

const examples = [
  { label: "A happy one", text: "Best coffee I have bought online. Rich and smooth, and it arrived fresh. Will order again!" },
  { label: "On the fence", text: "The flavor is okay, nothing special. A bit too sweet for me but my kids liked it." },
  { label: "A complaint", text: "Arrived stale and the bag was torn. Tasted awful, I would not buy this again." },
  { label: "Tricky negation", text: "Not bad at all, and not too salty either." },
];

export function PredictPage() {
  const { data: clf, error } = useAsync(loadClassifier);
  if (error) return <ErrorState message={error} />;
  if (!clf) return <LoadingState label="Loading the model into your browser" />;
  return <Predictor clf={clf} />;
}

function Predictor({ clf }: { clf: SentimentClassifier }) {
  const [text, setText] = useState(examples[0].text);
  const [lens, setLens] = useState<number | null>(null);

  // Prediction takes well under a millisecond, so it runs on every keystroke.
  const prediction = useMemo(() => (text.trim() ? clf.predict(text) : null), [clf, text]);
  const shown = lens ?? prediction?.label ?? 0;
  const explanation = useMemo(() => (prediction ? clf.explain(text, shown) : null), [clf, text, prediction, shown]);

  // Explanations are computed on cleaned text. Map them back onto what the
  // person typed when cleaning did not change the word sequence.
  const marks: Mark[] = useMemo(() => {
    if (!explanation) return [];
    const raw = tokenizeWithOffsets(text);
    const same =
      raw.length === explanation.tokens.length &&
      raw.every((t, i) => t.text.toLowerCase() === explanation.tokens[i].text.toLowerCase());
    return same ? raw.map((t, i) => ({ start: t.start, end: t.end, score: explanation.tokens[i].score })) : [];
  }, [explanation, text]);

  const sentiment = prediction?.sentiment;
  const termMax = explanation
    ? Math.max(...[...explanation.supporting, ...explanation.opposing].map((t) => Math.abs(t.weight)), 1e-9)
    : 1;
  const lensName = clf.labels[shown];

  return (
    <div>
      <div className="max-w-3xl">
        <h1 className="h-page">Type a food review and watch the model read it.</h1>
        <p className="lede mt-3">
          Words the model leans on light up as you type: green pushes toward the sentiment you are looking at, red
          pushes away from it. Everything runs in this tab.
        </p>
      </div>

      <div className="mt-8 grid gap-6 lg:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)] lg:items-start">
        <section className="sheet overflow-hidden shadow-[0_1px_0_#D9DFD6,0_24px_48px_-28px_rgba(31,42,36,0.25)]">
          <ReviewEditor
            value={text}
            onChange={(v) => {
              setText(v);
              setLens(null);
            }}
            marks={marks}
            placeholder="Paste or write a review of something you ate…"
          />
          <div className="flex flex-wrap items-center gap-2 border-t border-rule bg-paper/60 px-6 py-4 sm:px-8">
            <span className="mr-1 text-sm text-sub">Try</span>
            {examples.map((ex) => (
              <button
                key={ex.label}
                type="button"
                onClick={() => {
                  setText(ex.text);
                  setLens(null);
                }}
                className={`rounded-full border px-3 py-1 text-sm transition ${
                  text === ex.text ? "border-ink bg-ink text-white" : "border-rule bg-surface text-ink hover:border-sub"
                }`}
              >
                {ex.label}
              </button>
            ))}
            {text ? (
              <button type="button" onClick={() => setText("")} className="ml-auto text-sm text-sub underline-offset-4 hover:text-ink hover:underline">
                Clear
              </button>
            ) : null}
          </div>
        </section>

        <aside className="space-y-8 lg:pt-2" aria-live="polite">
          {prediction && sentiment ? (
            <>
              <div>
                <p className="text-sm text-sub">The model reads this as</p>
                <p className="mt-1 font-serif text-5xl font-semibold tracking-tight" style={{ color: SENTIMENT_COLORS[sentiment] }}>
                  {sentiment}
                </p>
                <p className="mt-2 text-sm text-sub">
                  {pct(prediction.confidence, 0)} probability
                  {prediction.confidence < 0.55 ? ", so it is genuinely unsure" : ""}
                </p>
                <div className="mt-5">
                  <SplitBar parts={prediction.probabilities} />
                </div>
                {prediction.knownFeatures < 3 ? (
                  <p className="mt-4 rounded-lg bg-neu-tint px-3 py-2 text-sm text-neu-deep">
                    Only {prediction.knownFeatures} known word{prediction.knownFeatures === 1 ? "" : "s"} so far. With
                    so little to go on the model falls back on how common each sentiment is. Write a full sentence or two.
                  </p>
                ) : null}
              </div>

              <div>
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h2 className="h-section">Why</h2>
                  <div className="flex gap-1 text-sm" role="radiogroup" aria-label="Explain which sentiment">
                    {clf.labels.map((label, k) => (
                      <button
                        key={label}
                        type="button"
                        role="radio"
                        aria-checked={k === shown}
                        onClick={() => setLens(k)}
                        className={`rounded-full px-2.5 py-0.5 transition ${k === shown ? "bg-ink text-white" : "text-sub hover:text-ink"}`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
                <p className="mt-1 text-sm text-sub">
                  Words and phrases weighed for <strong className="font-semibold text-ink">{lensName}</strong>.
                </p>
                {explanation ? (
                  <div className="mt-4 grid grid-cols-2 gap-6">
                    <Terms title={`Toward ${lensName}`} items={explanation.supporting} max={termMax} />
                    <Terms title={`Away from ${lensName}`} items={explanation.opposing} max={termMax} />
                  </div>
                ) : null}
                {explanation && !marks.length && (explanation.supporting.length || explanation.opposing.length) ? (
                  <p className="mt-4 text-xs text-sub">
                    In-text highlighting is off because cleaning changed this text (HTML or stray tags), but the lists
                    above still apply.
                  </p>
                ) : null}
              </div>
            </>
          ) : (
            <p className="font-serif text-2xl text-sub">Start typing and a verdict appears here.</p>
          )}
        </aside>
      </div>
    </div>
  );
}

function Terms({ title, items, max }: { title: string; items: TermContribution[]; max: number }) {
  return (
    <div>
      <h3 className="text-sm font-semibold text-ink">{title}</h3>
      {items.length ? (
        <ul className="mt-2 space-y-1.5">
          {items.slice(0, 6).map((t) => (
            <li key={t.term} className="flex items-baseline justify-between gap-2 text-sm">
              <span className="marker font-serif text-[0.95rem] text-ink" style={markerStyle(t.weight, max)}>
                {t.term}
              </span>
              <span className="tabular-nums text-xs text-sub">{t.weight > 0 ? "+" : "−"}{Math.abs(t.weight).toFixed(2)}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="mt-2 text-sm text-sub">Nothing here.</p>
      )}
    </div>
  );
}
