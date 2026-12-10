/**
 * In-browser sentiment classifier.
 *
 * Loads the JSON exported by ml/train.py (vocabulary, idf, coefficients) and
 * reproduces scikit-learn's TfidfVectorizer + linear model prediction, so no
 * Python server is needed at inference time.
 */
import { cleanText, tokenize, tokenizeWithOffsets } from "./preprocess";

export type SentimentName = "Negative" | "Neutral" | "Positive";

export type ExportedModel = {
  format_version: number;
  model_name: string;
  labels: SentimentName[];
  preprocess: {
    lowercase: boolean;
    token_pattern: string;
    ngram_range: [number, number];
    sublinear_tf: boolean;
    norm: "l2" | null;
    stop_words: string[];
  };
  proba: "softmax" | "ovr_normalized";
  terms: string[];
  idf: number[];
  coef: number[][];
  intercept: number[];
};

export type Prediction = {
  label: number;
  sentiment: SentimentName;
  confidence: number;
  probabilities: { sentiment: SentimentName; probability: number }[];
  cleanText: string;
  /** Number of review n-grams the model recognised. 0 means it only used its prior. */
  knownFeatures: number;
};

export type TermContribution = { term: string; weight: number };

export type TokenScore = {
  text: string;
  start: number;
  end: number;
  /** Signed contribution toward the explained class (0 for stop words / unknown words). */
  score: number;
};

export type Explanation = {
  sentiment: SentimentName;
  cleanText: string;
  tokens: TokenScore[];
  supporting: TermContribution[];
  opposing: TermContribution[];
};

type SparseVector = Map<number, number>;

export class SentimentClassifier {
  readonly name: string;
  readonly labels: SentimentName[];
  readonly vocabularySize: number;
  private readonly index: Map<string, number>;
  private readonly stopWords: Set<string>;

  constructor(private readonly model: ExportedModel) {
    if (model.format_version !== 1) {
      throw new Error(`Unsupported model format ${model.format_version}`);
    }
    this.name = model.model_name;
    this.labels = model.labels;
    this.vocabularySize = model.terms.length;
    this.index = new Map(model.terms.map((term, i) => [term, i]));
    this.stopWords = new Set(model.preprocess.stop_words);
  }

  /** Word n-grams after stop-word removal, exactly like sklearn's _word_ngrams. */
  private ngrams(tokens: string[]): string[] {
    const kept = tokens.filter((t) => !this.stopWords.has(t));
    const [minN, maxN] = this.model.preprocess.ngram_range;
    const out: string[] = [];
    for (let n = minN; n <= Math.min(maxN, kept.length); n += 1) {
      for (let i = 0; i + n <= kept.length; i += 1) {
        out.push(n === 1 ? kept[i] : kept.slice(i, i + n).join(" "));
      }
    }
    return out;
  }

  vectorize(clean: string): SparseVector {
    const counts: SparseVector = new Map();
    for (const gram of this.ngrams(tokenize(clean))) {
      const j = this.index.get(gram);
      if (j !== undefined) counts.set(j, (counts.get(j) ?? 0) + 1);
    }
    let norm = 0;
    for (const [j, tf] of counts) {
      const w = (this.model.preprocess.sublinear_tf ? 1 + Math.log(tf) : tf) * this.model.idf[j];
      counts.set(j, w);
      norm += w * w;
    }
    if (this.model.preprocess.norm === "l2" && norm > 0) {
      const scale = 1 / Math.sqrt(norm);
      for (const [j, w] of counts) counts.set(j, w * scale);
    }
    return counts;
  }

  private decision(x: SparseVector): number[] {
    return this.model.coef.map((row, k) => {
      let z = this.model.intercept[k];
      for (const [j, v] of x) z += row[j] * v;
      return z;
    });
  }

  private probabilities(z: number[]): number[] {
    if (this.model.proba === "softmax") {
      const m = Math.max(...z);
      const e = z.map((v) => Math.exp(v - m));
      const s = e.reduce((a, b) => a + b, 0);
      return e.map((v) => v / s);
    }
    // sklearn SGDClassifier / OvR: sigmoid per class, then normalise.
    const p = z.map((v) => 1 / (1 + Math.exp(-v)));
    const s = p.reduce((a, b) => a + b, 0);
    return s > 0 ? p.map((v) => v / s) : p.map(() => 1 / p.length);
  }

  predict(raw: string): Prediction {
    const clean = cleanText(raw);
    const x = this.vectorize(clean);
    const probs = this.probabilities(this.decision(x));
    let label = 0;
    for (let k = 1; k < probs.length; k += 1) if (probs[k] > probs[label]) label = k;
    return {
      label,
      sentiment: this.labels[label],
      confidence: probs[label],
      probabilities: probs.map((p, k) => ({ sentiment: this.labels[k], probability: p })),
      cleanText: clean,
      knownFeatures: x.size,
    };
  }

  /**
   * Linear attribution: each n-gram contributes tfidf_j * coef[class][j] to the
   * class score. Token scores add their unigram contribution plus half of each
   * bigram they belong to, which is what the highlighter colours.
   */
  explain(raw: string, classIndex?: number, topK = 8): Explanation {
    const clean = cleanText(raw);
    const k = classIndex ?? this.predict(raw).label;
    const x = this.vectorize(clean);
    const row = this.model.coef[k];
    const contribution = (gram: string) => {
      const j = this.index.get(gram);
      return j === undefined ? 0 : (x.get(j) ?? 0) * row[j];
    };

    const display = tokenizeWithOffsets(clean);
    const lowered = display.map((t) => t.text.toLowerCase());
    const tokens: TokenScore[] = display.map((t) => ({ ...t, score: 0 }));

    // Positions (in `display`) of tokens that survive stop-word removal.
    const keptPos = lowered.flatMap((t, i) => (this.stopWords.has(t) ? [] : [i]));
    const [minN, maxN] = this.model.preprocess.ngram_range;
    // Each distinct n-gram has one tf-idf weight; split its contribution
    // evenly over every place it occurs and every token inside it.
    const spans = new Map<string, number[][]>();
    for (let n = minN; n <= maxN; n += 1) {
      for (let i = 0; i + n <= keptPos.length; i += 1) {
        const span = keptPos.slice(i, i + n);
        const gram = span.map((p) => lowered[p]).join(" ");
        const list = spans.get(gram);
        if (list) list.push(span);
        else spans.set(gram, [span]);
      }
    }
    const terms = new Map<string, number>();
    for (const [gram, occurrences] of spans) {
      const c = contribution(gram);
      if (c === 0) continue;
      terms.set(gram, c);
      for (const span of occurrences) {
        for (const p of span) tokens[p].score += c / span.length / occurrences.length;
      }
    }

    const ranked = [...terms.entries()].map(([term, weight]) => ({ term, weight }));
    return {
      sentiment: this.labels[k],
      cleanText: clean,
      tokens,
      supporting: ranked.filter((t) => t.weight > 0).sort((a, b) => b.weight - a.weight).slice(0, topK),
      opposing: ranked.filter((t) => t.weight < 0).sort((a, b) => a.weight - b.weight).slice(0, topK),
    };
  }
}

let cached: Promise<SentimentClassifier> | null = null;

export function loadClassifier(url = `${import.meta.env.BASE_URL}model/model.json`): Promise<SentimentClassifier> {
  cached ??= fetch(url)
    .then((res) => {
      if (!res.ok) throw new Error(`Could not load model (${res.status}). Run ml/train.py first.`);
      // Static hosts fall back to index.html for missing files, so check the type.
      if (!res.headers.get("content-type")?.includes("json")) throw new Error("Model files not found. Run `python ml/train.py --data Reviews.csv` to create frontend/public/model/model.json.");
      return res.json() as Promise<ExportedModel>;
    })
    .then((model) => new SentimentClassifier(model))
    .catch((err) => {
      cached = null;
      throw err;
    });
  return cached;
}
