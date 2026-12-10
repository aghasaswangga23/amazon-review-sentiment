import type { SentimentName } from "../model/classifier";

export function pct(value: number | undefined, digits = 1) {
  if (value === undefined || Number.isNaN(value)) return "-";
  return `${(value * 100).toFixed(digits)}%`;
}

export function num(value: number | undefined) {
  if (value === undefined || Number.isNaN(value)) return "-";
  return value.toLocaleString("en-US");
}

export const SENTIMENT_COLORS: Record<SentimentName, string> = {
  Negative: "#D2452F",
  Neutral: "#C99A1E",
  Positive: "#2F8F5B",
};

export const SENTIMENT_TINT: Record<SentimentName, string> = {
  Negative: "#F9E3DE",
  Neutral: "#F6EDCF",
  Positive: "#E3F1E8",
};

/** Marker colour for a signed contribution: toward the class (green) or away (red). */
export function markerStyle(score: number, max: number) {
  const strength = Math.min(1, Math.abs(score) / (max || 1));
  const rgb = score > 0 ? "47, 143, 91" : "210, 69, 47";
  return { backgroundColor: `rgba(${rgb}, ${0.1 + strength * 0.42})` };
}

export const MODEL_LABELS: Record<string, string> = {
  majority_class: "Majority class",
  multinomial_nb: "Multinomial Naive Bayes",
  logreg: "Logistic Regression",
  logreg_balanced: "Logistic Regression, balanced",
  sgd_log_loss_balanced: "SGD logistic, balanced",
  linear_svc_balanced: "Linear SVM, balanced",
};

const RGB: Record<SentimentName, string> = {
  Negative: "210, 69, 47",
  Neutral: "201, 154, 30",
  Positive: "47, 143, 91",
};

/** Marker in a class's own colour, for lists of that class's strongest words. */
export function classMarker(sentiment: SentimentName, strength: number) {
  return { backgroundColor: `rgba(${RGB[sentiment]}, ${0.12 + Math.min(1, strength) * 0.38})` };
}
