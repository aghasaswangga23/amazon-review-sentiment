"""
Train, evaluate and export the Amazon food review sentiment model.

Pipeline
--------
raw review text
  -> cleaning (HTML unescape, strip tags, drop stray "br" tokens, collapse whitespace)
  -> deduplication on cleaned text
  -> 3-class label from star score (1-2 Negative, 3 Neutral, 4-5 Positive)
  -> stratified train / validation / test split (64 / 16 / 20)
  -> TF-IDF (unigrams + bigrams, English stop words, sublinear tf)
  -> baselines + candidate linear models, compared on validation macro F1
  -> best deployable model refit on train+validation, scored once on test
  -> export to JSON so the model runs in the browser (no Python server)

Outputs (default: ../frontend/public/model)
  model.json      vocabulary, idf weights, coefficients, intercepts
  metadata.json   dataset summary, model comparison, test metrics, learning curve,
                  top features per class, example errors
and ../frontend/tests/parity_cases.json, which the TypeScript test suite uses to
check that browser predictions match scikit-learn.

Usage
-----
  python ml/train.py --data path/to/Reviews.csv
  python ml/train.py --data path/to/Reviews.csv --sample 60000   # quick run
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import label_binarize
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
LABEL_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}
LABELS = [0, 1, 2]
TOKEN_PATTERN = r"(?u)\b\w\w+\b"

# scikit-learn's English stop-word list removes negations, which makes
# "not good" look exactly like "good". Keep them; train.py also runs an
# ablation with the full list so the effect is measured, not assumed.
NEGATIONS = frozenset(
    {"not", "no", "nor", "never", "nothing", "none", "nobody", "neither", "nowhere", "cannot"}
)
STOP_WORDS = sorted(ENGLISH_STOP_WORDS - NEGATIONS)

VECTORIZER_PARAMS = dict(
    lowercase=True,
    token_pattern=TOKEN_PATTERN,
    stop_words=STOP_WORDS,
    ngram_range=(1, 2),
    max_features=20_000,
    min_df=5,
    max_df=0.95,
    sublinear_tf=True,
    norm="l2",
    dtype=np.float64,
)

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

# Tricky inputs that the browser tokenizer must handle exactly like scikit-learn.
PARITY_EDGE_CASES = [
    "",
    "   ",
    "a",
    "Great!!! Great!!! GREAT!!!",
    "I&#39;m not sure &amp; it&#x27;s &quot;fine&quot; I guess",
    "<b>Not</b> good.<br /><br />Would NOT buy again.br",
    "brown bread, broken box, brbr and br.",
    "Café crème brûlée tasted naïve—très bien",
    "snake_case_words and 2x 100% 3.5oz",
    "don't won't can't isn't",
    "The the the the coffee coffee coffee",
    "Délicieux! 美味しい 맛있어요 очень вкусно",
]

_TAG_RE = re.compile(r"<[^>]+>")
_BR_RE = re.compile(r"(?i)(?<![\w])br(?![\w])")
_WS_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Keep this identical to cleanText() in frontend/src/model/preprocess.ts."""
    text = html.unescape(str(text))
    text = _TAG_RE.sub(" ", text)
    text = _BR_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def score_to_label(score: int) -> int:
    if score <= 2:
        return 0
    if score == 3:
        return 1
    return 2


def load_dataset(path: Path, sample: int | None) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(path, usecols=["Score", "Text"])
    original_rows = len(df)

    df = df.dropna(subset=["Text", "Score"])
    df["Score"] = df["Score"].astype(int)
    df["clean"] = df["Text"].map(clean_text)
    df = df[df["clean"].str.len() > 0]

    # Identical review text posted under several products is common in this
    # dataset (variants of one listing). Keep one copy so the same text cannot
    # land in both train and test.
    conflicting = int((df.groupby("clean")["Score"].nunique() > 1).sum())
    before = len(df)
    df = df.drop_duplicates(subset="clean", keep="first").reset_index(drop=True)
    duplicates_removed = before - len(df)

    if sample and sample < len(df):
        df, _ = train_test_split(
            df,
            train_size=sample,
            stratify=df["Score"],
            random_state=RANDOM_STATE,
        )
        df = df.reset_index(drop=True)

    df["label"] = df["Score"].map(score_to_label)

    label_counts = df["label"].value_counts().sort_index()
    summary = {
        "original_rows": int(original_rows),
        "duplicate_text_rows_removed": int(duplicates_removed),
        "duplicate_text_groups_with_conflicting_scores": conflicting,
        "rows_after_preprocessing": int(len(df)),
        "sampled": bool(sample),
        "score_counts_after_dedup": {
            str(k): int(v) for k, v in df["Score"].value_counts().sort_index().items()
        },
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "label_percent": {
            str(k): round(float(v) / len(df) * 100, 2) for k, v in label_counts.items()
        },
        "text_length_words": {
            "median": int(df["clean"].str.split().str.len().median()),
            "p95": int(df["clean"].str.split().str.len().quantile(0.95)),
        },
    }
    return df, summary


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def build_models() -> dict[str, dict]:
    """name -> {estimator, role, deployable}.

    deployable = linear model with calibrated-ish probabilities that can be
    exported as (coef, intercept) and run in the browser.
    """
    return {
        "majority_class": dict(
            estimator=DummyClassifier(strategy="most_frequent"),
            role="baseline",
            deployable=False,
            description="Always predicts the most common class (Positive).",
        ),
        "multinomial_nb": dict(
            estimator=MultinomialNB(alpha=0.5),
            role="baseline",
            deployable=False,
            description="Classic text-classification baseline.",
        ),
        "logreg": dict(
            estimator=LogisticRegression(max_iter=2000, C=4.0, random_state=RANDOM_STATE),
            role="baseline",
            deployable=True,
            proba="softmax",
            description="Plain logistic regression, no class weighting.",
        ),
        "logreg_balanced": dict(
            estimator=LogisticRegression(
                max_iter=2000, C=4.0, class_weight="balanced", random_state=RANDOM_STATE
            ),
            role="candidate",
            deployable=True,
            proba="softmax",
            description="Logistic regression with balanced class weights.",
        ),
        "sgd_log_loss_balanced": dict(
            estimator=SGDClassifier(
                loss="log_loss",
                alpha=2e-6,
                class_weight="balanced",
                max_iter=50,
                tol=1e-4,
                random_state=RANDOM_STATE,
            ),
            role="candidate",
            deployable=True,
            proba="ovr_normalized",
            description="SGD-trained logistic model with balanced class weights.",
        ),
        "linear_svc_balanced": dict(
            estimator=LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE),
            role="candidate",
            deployable=False,
            description="Linear SVM; strong but gives no probabilities, so not deployed.",
        ),
    }


def scores_for(estimator, X) -> np.ndarray | None:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    return None


def evaluate(y_true, y_pred, y_score) -> dict:
    report = classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        target_names=[LABEL_NAMES[i] for i in LABELS],
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "classification_report": report,
    }
    if y_score is not None and np.ndim(y_score) == 2 and np.unique(y_pred).size > 1:
        y_bin = label_binarize(y_true, classes=LABELS)
        try:
            metrics["roc_auc_ovr_macro"] = float(
                roc_auc_score(y_true, y_score, multi_class="ovr", average="macro")
                if np.allclose(np.sum(y_score, axis=1), 1)
                else roc_auc_score(y_bin, y_score, average="macro")
            )
            metrics["pr_auc_macro"] = float(average_precision_score(y_bin, y_score, average="macro"))
        except ValueError:
            pass
    return metrics


def compact(metrics: dict) -> dict:
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "roc_auc_ovr_macro", "pr_auc_macro"]
    out = {k: round(metrics[k], 4) for k in keys if k in metrics}
    out["per_class_f1"] = {
        LABEL_NAMES[i]: round(metrics["classification_report"][LABEL_NAMES[i]]["f1-score"], 4)
        for i in LABELS
    }
    return out


def learning_curve(model_factory, X_train, y_train, X_val, y_val, fractions, repeats=3):
    rng = np.random.default_rng(RANDOM_STATE)
    n = X_train.shape[0]
    sizes, tr_mean, tr_std, va_mean, va_std = [], [], [], [], []
    for frac in fractions:
        size = max(int(n * frac), 500)
        tr_scores, va_scores = [], []
        for _ in range(repeats if frac < 1.0 else 1):
            idx = rng.choice(n, size=size, replace=False) if frac < 1.0 else np.arange(n)
            model = model_factory()
            model.fit(X_train[idx], y_train[idx])
            tr_scores.append(f1_score(y_train[idx], model.predict(X_train[idx]), average="macro"))
            va_scores.append(f1_score(y_val, model.predict(X_val), average="macro"))
        sizes.append(int(size))
        tr_mean.append(round(float(np.mean(tr_scores)), 4))
        tr_std.append(round(float(np.std(tr_scores)), 4))
        va_mean.append(round(float(np.mean(va_scores)), 4))
        va_std.append(round(float(np.std(va_scores)), 4))
    return {
        "metric": "macro_f1",
        "train_size": sizes,
        "train_mean": tr_mean,
        "train_std": tr_std,
        "validation_mean": va_mean,
        "validation_std": va_std,
    }


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def sig(x: float, digits: int = 7) -> float:
    return float(f"{x:.{digits}g}")


def export_model(vectorizer: TfidfVectorizer, model, proba: str, name: str) -> dict:
    vocab = vectorizer.vocabulary_
    terms = [""] * len(vocab)
    for term, idx in vocab.items():
        terms[idx] = term
    coef = np.asarray(model.coef_)
    return {
        "format_version": 1,
        "model_name": name,
        "labels": [LABEL_NAMES[i] for i in LABELS],
        "preprocess": {
            "cleaning": "html_unescape > strip_tags > drop_br_tokens > collapse_whitespace",
            "lowercase": True,
            "token_pattern": TOKEN_PATTERN,
            "ngram_range": list(vectorizer.ngram_range),
            "sublinear_tf": bool(vectorizer.sublinear_tf),
            "norm": vectorizer.norm,
            "stop_words": STOP_WORDS,
        },
        "proba": proba,
        "terms": terms,
        "idf": [sig(v) for v in vectorizer.idf_],
        "coef": [[sig(v) for v in row] for row in coef],
        "intercept": [sig(v) for v in np.asarray(model.intercept_)],
    }


def top_features(vectorizer, model, k=15) -> dict:
    terms = np.array(vectorizer.get_feature_names_out())
    coef = np.asarray(model.coef_)
    out = {}
    for i in LABELS:
        order = np.argsort(coef[i])[::-1][:k]
        out[LABEL_NAMES[i]] = [
            {"term": str(terms[j]), "weight": round(float(coef[i, j]), 4)} for j in order
        ]
    return out


def error_examples(texts, y_true, y_pred, proba, per_pair=2, max_chars=320) -> list[dict]:
    """A few misclassified test reviews for the error-analysis section."""
    rng = np.random.default_rng(RANDOM_STATE)
    out = []
    pairs = [(1, 2), (1, 0), (2, 0), (0, 2), (2, 1), (0, 1)]
    for t, p in pairs:
        idx = np.where((y_true == t) & (y_pred == p))[0]
        idx = [i for i in idx if 60 <= len(texts[i]) <= max_chars]
        for i in rng.permutation(idx)[:per_pair] if idx else []:
            out.append(
                {
                    "text": texts[i],
                    "actual": LABEL_NAMES[t],
                    "predicted": LABEL_NAMES[p],
                    "confidence": round(float(proba[i, p]), 4),
                }
            )
    return out


def render_results_markdown(meta: dict) -> str:
    pct = lambda v: f"{v * 100:.2f}%"
    names = {
        "majority_class": "Majority class",
        "multinomial_nb": "Multinomial Naive Bayes",
        "logreg": "Logistic Regression",
        "logreg_balanced": "Logistic Regression (balanced)",
        "sgd_log_loss_balanced": "SGD Logistic (balanced)",
        "linear_svc_balanced": "Linear SVM (balanced)",
    }
    lines = [
        f"Results from `ml/train.py` ({meta['trained_at']}), held-out test set of "
        f"{meta['split']['test_rows']:,} reviews.",
        "",
        "| Model | Role | Val macro F1 | Test macro F1 | Test accuracy | Neutral F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, m in meta["models"].items():
        label = names.get(name, name)
        if name == meta["selected_model"]:
            label = f"**{label} (deployed)**"
        lines.append(
            f"| {label} | {m['role']} | {pct(m['validation']['macro_f1'])} | {pct(m['test']['macro_f1'])} "
            f"| {pct(m['test']['accuracy'])} | {pct(m['test']['per_class_f1']['Neutral'])} |"
        )
    t = meta["test_metrics"]
    lines += [
        "",
        "Deployed model, per class (test):",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for c in LABEL_NAMES.values():
        r = t["classification_report"][c]
        lines.append(
            f"| {c} | {pct(r['precision'])} | {pct(r['recall'])} | {pct(r['f1-score'])} | {int(r['support']):,} |"
        )
    ab = meta["stop_word_ablation"]
    lines += [
        "",
        f"Balanced accuracy {pct(t['balanced_accuracy'])}"
        + (f", ROC-AUC (OvR macro) {pct(t['roc_auc_ovr_macro'])}" if "roc_auc_ovr_macro" in t else "")
        + ".",
        "",
        f"Stop-word ablation ({names.get(ab['model'], ab['model'])}, validation macro F1): "
        f"keep negations {pct(ab['keep_negations']['macro_f1'])} vs default list "
        f"{pct(ab['full_sklearn_stop_words']['macro_f1'])}.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="Path to Reviews.csv")
    parser.add_argument("--out", type=Path, default=root / "frontend" / "public" / "model")
    parser.add_argument("--parity-out", type=Path, default=root / "frontend" / "tests" / "parity_cases.json")
    parser.add_argument("--sample", type=int, default=None, help="Train on a stratified sample of N rows")
    parser.add_argument("--skip-learning-curve", action="store_true")
    parser.add_argument(
        "--model",
        default=None,
        help="Deploy this model instead of the automatic pick (must be deployable)",
    )
    args = parser.parse_args()

    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    df, dataset_summary = load_dataset(args.data, args.sample)
    log(f"Loaded {len(df):,} reviews after cleaning and deduplication")

    X_text = df["clean"].to_numpy()
    y = df["label"].to_numpy()
    X_trv, X_test, y_trv, y_test = train_test_split(
        X_text, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_trv, y_trv, test_size=0.20, stratify=y_trv, random_state=RANDOM_STATE
    )
    log(f"Split: train {len(y_tr):,} / validation {len(y_val):,} / test {len(y_test):,}")

    # --- Model selection on the validation set -------------------------------
    vec = TfidfVectorizer(**VECTORIZER_PARAMS)
    Xtr = vec.fit_transform(X_tr)
    Xval = vec.transform(X_val)
    log(f"TF-IDF fitted: {Xtr.shape[1]:,} features")

    specs = build_models()
    validation = {}
    for name, spec in specs.items():
        est = spec["estimator"]
        est.fit(Xtr, y_tr)
        m = evaluate(y_val, est.predict(Xval), scores_for(est, Xval))
        validation[name] = m
        log(f"  {name:<24} val macro F1 {m['macro_f1']:.4f}  acc {m['accuracy']:.4f}")

    deployable = [n for n, s in specs.items() if s["deployable"]]
    selected = max(deployable, key=lambda n: validation[n]["macro_f1"])
    if args.model:
        if args.model not in deployable:
            raise SystemExit(f"--model must be one of {deployable}")
        selected = args.model
    log(f"Selected model: {selected}")

    # Ablation: same model, full scikit-learn stop-word list (drops negations).
    from sklearn.base import clone

    ab_vec = TfidfVectorizer(**{**VECTORIZER_PARAMS, "stop_words": "english"})
    ab_est = clone(specs[selected]["estimator"]).fit(ab_vec.fit_transform(X_tr), y_tr)
    ab_val = ab_vec.transform(X_val)
    ablation = {
        "model": selected,
        "metric_set": "validation",
        "keep_negations": compact(validation[selected]),
        "full_sklearn_stop_words": compact(
            evaluate(y_val, ab_est.predict(ab_val), scores_for(ab_est, ab_val))
        ),
    }
    log(
        f"Ablation macro F1: keep negations {ablation['keep_negations']['macro_f1']:.4f} "
        f"vs drop negations {ablation['full_sklearn_stop_words']['macro_f1']:.4f}"
    )

    learning = None
    if not args.skip_learning_curve:
        template = specs[selected]["estimator"]
        learning = learning_curve(
            lambda: clone(template), Xtr, y_tr, Xval, y_val, [0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
        )
        log("Learning curve done")

    # --- Refit on train+validation, score every model once on test ---------
    final_vec = TfidfVectorizer(**VECTORIZER_PARAMS)
    Xtrv = final_vec.fit_transform(X_trv)
    Xte = final_vec.transform(X_test)

    test_results = {}
    final_models = {}
    for name, spec in build_models().items():
        est = spec["estimator"]
        est.fit(Xtrv, y_trv)
        final_models[name] = est
        test_results[name] = evaluate(y_test, est.predict(Xte), scores_for(est, Xte))
    log("Refit on train+validation and scored on test")

    final = final_models[selected]
    test_proba = final.predict_proba(Xte)
    test_pred = final.predict(Xte)
    test_metrics = test_results[selected]
    log(
        f"TEST  {selected}: acc {test_metrics['accuracy']:.4f}  "
        f"macro F1 {test_metrics['macro_f1']:.4f}  balanced acc {test_metrics['balanced_accuracy']:.4f}"
    )

    # --- Export -----------------------------------------------------------------
    args.out.mkdir(parents=True, exist_ok=True)
    model_json = export_model(final_vec, final, specs[selected]["proba"], selected)
    (args.out / "model.json").write_text(json.dumps(model_json, separators=(",", ":")))

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "ml/train.py",
        "random_state": RANDOM_STATE,
        "dataset": {
            "name": "Amazon Fine Food Reviews",
            "file": args.data.name,
            "origin": "Stanford SNAP (McAuley & Leskovec, WWW 2013), mirrored on Kaggle",
        },
        "task": "multiclass",
        "label_names": {str(i): LABEL_NAMES[i] for i in LABELS},
        "label_rule": {"Negative": "1-2 stars", "Neutral": "3 stars", "Positive": "4-5 stars"},
        "dataset_summary": dataset_summary,
        "split": {
            "test_size": 0.20,
            "validation_size_within_train": 0.20,
            "stratified": True,
            "train_rows": int(len(y_tr)),
            "validation_rows": int(len(y_val)),
            "train_rows_for_final_model": int(len(y_trv)),
            "test_rows": int(len(y_test)),
        },
        "preprocessing": {
            "html_unescape": "Decode entities such as &quot; and &amp;",
            "strip_tags": "Replace HTML tags (mostly <br />) with spaces",
            "drop_br_tokens": "Remove leftover standalone 'br' tokens",
            "collapse_whitespace": "Normalise runs of whitespace",
            "deduplicate": "Drop repeated review texts (same text posted on several listings)",
        },
        "vectorizer": {
            "type": "TfidfVectorizer",
            "ngram_range": list(VECTORIZER_PARAMS["ngram_range"]),
            "max_features": VECTORIZER_PARAMS["max_features"],
            "min_df": VECTORIZER_PARAMS["min_df"],
            "max_df": VECTORIZER_PARAMS["max_df"],
            "sublinear_tf": VECTORIZER_PARAMS["sublinear_tf"],
            "stop_words": "scikit-learn English list minus negations",
            "kept_negations": sorted(NEGATIONS),
            "vocabulary_size": len(final_vec.vocabulary_),
        },
        "models": {
            name: {
                "role": spec["role"],
                "deployable": spec["deployable"],
                "description": spec["description"],
                "validation": compact(validation[name]),
                "test": compact(test_results[name]),
            }
            for name, spec in specs.items()
        },
        "selection_rule": (
            f"Manually chosen with --model {args.model}"
            if args.model
            else "Highest validation macro F1 among deployable (probabilistic linear) models"
        ),
        "selected_model": selected,
        "test_metrics": test_metrics,
        "stop_word_ablation": ablation,
        "learning_curve": learning,
        "top_features": top_features(final_vec, final),
        "error_examples": error_examples(X_test, y_test, test_pred, test_proba),
        "model_file_bytes": (args.out / "model.json").stat().st_size,
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2))

    # Parity fixtures: raw texts + sklearn probabilities, for the TS tests.
    rng = np.random.default_rng(RANDOM_STATE)
    pick = rng.choice(len(X_test), size=min(300, len(X_test)), replace=False)
    raw_lookup = dict(zip(df["clean"], df["Text"]))
    cases = [
        {
            "text": raw_lookup[X_test[i]],
            "proba": [round(float(p), 8) for p in test_proba[i]],
            "label": int(test_pred[i]),
        }
        for i in pick
    ]
    for text in PARITY_EDGE_CASES:
        X_edge = final_vec.transform([clean_text(text)])
        p = final.predict_proba(X_edge)[0]
        cases.append(
            {"text": text, "proba": [round(float(v), 8) for v in p], "label": int(np.argmax(p))}
        )
    args.parity_out.parent.mkdir(parents=True, exist_ok=True)
    args.parity_out.write_text(json.dumps({"model_name": selected, "cases": cases}))

    results_md = render_results_markdown(metadata)
    (Path(__file__).resolve().parent / "results.md").write_text(results_md)

    log(f"Wrote {args.out / 'model.json'} ({metadata['model_file_bytes'] / 1e6:.2f} MB)")
    log(f"Wrote {args.out / 'metadata.json'}")
    log(f"Wrote {args.parity_out} ({len(cases)} cases)")
    log("Wrote ml/results.md (paste its tables into the README)")


if __name__ == "__main__":
    main()
