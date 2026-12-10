import type { SentimentName } from "./classifier";

export type ClassReportEntry = {
  precision: number;
  recall: number;
  "f1-score": number;
  support: number;
};

export type EvaluationMetrics = {
  accuracy: number;
  balanced_accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  confusion_matrix: number[][];
  classification_report: Record<string, ClassReportEntry | number>;
  roc_auc_ovr_macro?: number;
  pr_auc_macro?: number;
};

export type CompactMetrics = {
  accuracy: number;
  balanced_accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  roc_auc_ovr_macro?: number;
  pr_auc_macro?: number;
  per_class_f1: Record<SentimentName, number>;
};

export type ModelEntry = {
  role: "baseline" | "candidate";
  deployable: boolean;
  description: string;
  validation: CompactMetrics;
  test: CompactMetrics;
};

export type ModelMetadata = {
  trained_at: string;
  dataset: { name: string; file: string; origin: string };
  label_names: Record<string, SentimentName>;
  label_rule: Record<SentimentName, string>;
  dataset_summary: {
    original_rows: number;
    duplicate_text_rows_removed: number;
    duplicate_text_groups_with_conflicting_scores: number;
    rows_after_preprocessing: number;
    sampled: boolean;
    score_counts_after_dedup: Record<string, number>;
    label_counts: Record<string, number>;
    label_percent: Record<string, number>;
    text_length_words: { median: number; p95: number };
  };
  split: {
    train_rows: number;
    validation_rows: number;
    train_rows_for_final_model: number;
    test_rows: number;
  };
  preprocessing: Record<string, string>;
  vectorizer: {
    type: string;
    ngram_range: [number, number];
    max_features: number;
    min_df: number;
    max_df: number;
    sublinear_tf: boolean;
    stop_words: string;
    kept_negations: string[];
    vocabulary_size: number;
  };
  models: Record<string, ModelEntry>;
  selection_rule: string;
  selected_model: string;
  test_metrics: EvaluationMetrics;
  stop_word_ablation: {
    model: string;
    keep_negations: CompactMetrics;
    full_sklearn_stop_words: CompactMetrics;
  };
  learning_curve: {
    train_size: number[];
    train_mean: number[];
    train_std: number[];
    validation_mean: number[];
    validation_std: number[];
  } | null;
  top_features: Record<SentimentName, { term: string; weight: number }[]>;
  error_examples: { text: string; actual: SentimentName; predicted: SentimentName; confidence: number }[];
  model_file_bytes: number;
};

let cached: Promise<ModelMetadata> | null = null;

export function loadMetadata(url = `${import.meta.env.BASE_URL}model/metadata.json`): Promise<ModelMetadata> {
  cached ??= fetch(url)
    .then((res) => {
      if (!res.ok) throw new Error(`Could not load model metadata (${res.status}).`);
      // Static hosts fall back to index.html for missing files, so check the type.
      if (!res.headers.get("content-type")?.includes("json")) throw new Error("Model metadata not found. Run `python ml/train.py --data Reviews.csv` to create it.");
      return res.json() as Promise<ModelMetadata>;
    })
    .catch((err) => {
      cached = null;
      throw err;
    });
  return cached;
}
