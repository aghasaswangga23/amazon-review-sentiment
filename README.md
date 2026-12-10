# Tastebud: Amazon food review sentiment

Classify food reviews as **Negative**, **Neutral** or **Positive**, see **which words drove each prediction**, and score a **whole CSV** of reviews at once. The model runs entirely in the browser, so there is no server to host and no text ever leaves the page.

**Live demo:** https://YOUR-APP.vercel.app &nbsp;·&nbsp; **Stack:** Python, scikit-learn, TypeScript, React, Vite, Tailwind CSS, Recharts, Vitest, Vercel

![Try it page: words highlighted as you type](docs/try-it.png)
![How it performs: training report](docs/report.png)

---

## 1. Problem

Online food sellers get far more reviews than anyone can read. Star ratings are coarse, and the useful part (what customers liked or complained about) is in the text. Keyword rules like "contains *bad*" fail on "not bad at all" and do not scale to new phrasing.

**Why NLP:** the signal is in free text, the volume is too large to read by hand, and labelled data already exists (star ratings). A supervised text classifier can learn how wording maps to sentiment and then apply it to text with no rating, such as support tickets or social posts.

## 2. Dataset

**Amazon Fine Food Reviews**: about 568k reviews (1999–2012) collected by McAuley & Leskovec, Stanford SNAP ([paper](https://dl.acm.org/doi/10.1145/2488388.2488466)), redistributed on Kaggle ([`arhamrumi/amazon-product-reviews`](https://www.kaggle.com/datasets/arhamrumi/amazon-product-reviews)). Only the `Text` and `Score` columns are used; user IDs and profile names are ignored. The raw CSV is not committed. Check the Kaggle page for license terms.

| Stars | Label |
| --- | --- |
| 1–2 | Negative |
| 3 | Neutral |
| 4–5 | Positive |

**Limitations of the data**

- **Heavily imbalanced.** After deduplication 78% of reviews are Positive, 14.5% Negative and only 7.6% Neutral.
- **Noisy labels.** Stars and text often disagree (positive wording with 3 stars, complaints with 4 stars).
- **Narrow domain.** English only, food only, written before 2013.
- **Duplicates.** The same review text appears under several product variants. These are removed *before* splitting so no text lands in both train and test.

## 3. Pipeline

```
raw text ─► clean ─► deduplicate ─► label from stars ─► stratified split 64/16/20
        ─► TF-IDF (1–2 grams, 20k features, sublinear tf, negations kept)
        ─► 3 baselines + 3 candidates, ranked on validation macro F1
        ─► best deployable model refit on train+val, scored once on test
        ─► exported to JSON ─► loaded and run in the browser (TypeScript)
```

| Step | Choice | Why |
| --- | --- | --- |
| Cleaning | HTML-unescape, strip `<br />` tags, drop stray `br` tokens, collapse whitespace | The raw text is full of HTML artefacts |
| Features | TF-IDF, unigrams + bigrams | Bigrams catch phrases like "not fresh" and "highly recommend" |
| Stop words | scikit-learn's English list **minus negations** (`not`, `no`, `never`, …) | The default list deletes "not", so "not good" becomes "good". An ablation measures the effect |
| Imbalance | `class_weight="balanced"` on candidates | Stops the model from ignoring Neutral |
| Main metric | **Macro F1** | Always predicting "Positive" is about 78% accurate and useless |

### Baselines and candidates

| Model | Role |
| --- | --- |
| Majority class | Baseline: the "do nothing" floor |
| Multinomial Naive Bayes | Baseline: classic text classifier |
| Logistic Regression | Baseline: same features, no class weighting |
| Logistic Regression (balanced) | Candidate |
| SGD Logistic (balanced) | Candidate |
| Linear SVM (balanced) | Candidate, reported but not deployable (no probabilities) |

## 4. Results

The same numbers, with charts, are on the app's **How it performs** page. Re-running `python ml/train.py` regenerates them in `ml/results.md`.

<!-- RESULTS:START -->
Results from `ml/train.py` (2026-12-10T09:38:37+00:00), held-out test set of 78,627 reviews.

| Model | Role | Val macro F1 | Test macro F1 | Test accuracy | Neutral F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Majority class | baseline | 29.20% | 29.20% | 77.95% | 0.00% |
| Multinomial Naive Bayes | baseline | 54.08% | 53.83% | 84.24% | 10.67% |
| Logistic Regression | baseline | 65.21% | 65.30% | 87.10% | 29.65% |
| Logistic Regression (balanced) | candidate | 64.11% | 64.16% | 79.93% | 34.49% |
| **SGD Logistic (balanced) (deployed)** | candidate | 67.56% | 67.70% | 85.78% | 37.52% |
| Linear SVM (balanced) | candidate | 67.02% | 67.02% | 85.32% | 36.45% |

Deployed model, per class (test):

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative | 70.10% | 74.63% | 72.29% | 11,396 |
| Neutral | 36.38% | 38.74% | 37.52% | 5,945 |
| Positive | 94.15% | 92.42% | 93.28% | 61,286 |

Balanced accuracy 68.60%, ROC-AUC (OvR macro) 91.32%.

Stop-word ablation (SGD Logistic (balanced), validation macro F1): keep negations 67.56% vs default list 66.10%.

**Key findings**

- **It beats every baseline on the metric that matters.** Macro F1 is 67.7% against 29.2% for always-Positive and 53.8% for Naive Bayes. Plain Logistic Regression has the best raw accuracy (87.1%) but finds far fewer Neutral reviews.
- **Keeping negations helps (+1.46 macro F1 points).** The model learns phrases such as *not recommend* (Negative), *not bad* (Neutral) and *not disappointed* (Positive), which the default stop-word list would have erased.
- **Neutral is the bottleneck.** F1 is 37.5% there, against 72.3% for Negative and 93.3% for Positive. 3-star reviews mix praise and complaints, and they make up only 7.6% of the data.
- **More data would help a little.** Validation macro F1 is still rising at full size (59.8% → 67.6% from 12.6k to 252k reviews), but the curve is flattening. The bigger gains would come from better features (context-aware models) rather than more rows.
- **30.8% of the raw rows were duplicate texts** (175,320 of 568,454). Removing them before splitting keeps test scores honest.
<!-- RESULTS:END -->

The How it performs page also shows the confusion matrix, the top weighted terms per class, a learning curve, and real misclassified reviews. Many of those "errors" are cases where the star rating and the wording disagree.

## 5. The app

| Page | What it does |
| --- | --- |
| **Try it** | The text box highlights words **as you type**: green pushes toward a sentiment, red away. Shows the verdict, class probabilities and the strongest words, switchable per class |
| **Batch** | Upload a CSV, pick the text column, get a sentiment breakdown and a downloadable CSV. If the file has a star column, it reports agreement with the stars |
| **How it performs** | Baselines vs candidates, EDA, per-class metrics, confusion matrix, top features, stop-word ablation, learning curve, error analysis |
| **About** | Problem, dataset, design trade-offs, privacy |

### How in-browser inference works

`ml/train.py` exports the vocabulary, IDF weights, coefficients and intercepts to `model.json`. `frontend/src/model/` re-implements scikit-learn's tokenizer, n-gram builder, sublinear TF-IDF with L2 normalisation, and the model's probability function in TypeScript.

**Correctness is tested, not assumed.** Training also writes `parity_cases.json`: 300 test reviews plus tricky edge cases (HTML entities, accents, CJK, underscores, empty input), each with scikit-learn's probabilities. The Vitest suite checks the browser model reproduces them to 5 decimal places.

**Explanations are exact.** Because the model is linear, each n-gram adds `tfidf × weight` to a class score. Token highlights split each n-gram's contribution across its words. A test checks they sum to the model's actual score.

## 6. Trade-offs and limitations

- **Linear model vs transformer.** A fine-tuned transformer (e.g. DistilBERT) would likely improve Neutral F1. In exchange, this model is about 1 MB, predicts in under 1 ms, works offline, costs nothing to host, and is fully explainable. That is the right trade for this app, but not for every product.
- **Bag of n-grams.** It cannot model word order beyond two words, sarcasm, or long-range negation ("I wanted to love this, but…").
- **Label noise caps performance.** Training targets come from stars, not human sentiment annotation.
- **Domain shift.** Expect weaker results on non-food products, other languages, or modern slang.
- **Balanced weights** raise Neutral and Negative recall at some cost to Positive precision.

**Next steps:** a DistilBERT comparison, threshold tuning for Neutral, and a small hand-labelled set to measure label noise.

## 7. Run it yourself

**Train** (Python 3.10+, takes a few minutes on the full dataset):

```bash
pip install -r ml/requirements.txt
# download Reviews.csv from Kaggle (see Dataset), then:
python ml/train.py --data path/to/Reviews.csv
# quick experiment on a sample:  --sample 60000
```

This writes `frontend/public/model/model.json`, `metadata.json`, `frontend/tests/parity_cases.json` and `ml/results.md`.

**App:**

```bash
cd frontend
npm install
npm test          # parity + preprocessing tests
npm run dev       # http://localhost:5173
```

**Deploy to Vercel:** import the repo, set **Root Directory** to `frontend` (the framework is detected as Vite). No environment variables are needed.

## Repository layout

```
ml/
  train.py            data → features → model comparison → JSON export
  requirements.txt
frontend/
  public/model/       exported model + metadata (generated)
  src/model/          TypeScript TF-IDF + classifier + explanations
  src/pages/          Try it, Batch, How it performs, About
  tests/              parity and preprocessing tests (Vitest)
.github/workflows/    CI: tests + build on every push
```

## Origin

This started as a team project for an NLP course at BINUS University. This repository is my independent rebuild and extension. The training pipeline, baselines and ablation, in-browser inference, explanations, batch analysis and tests are new.

## Author

**Muhammad Aghas Aswangga Nazira Kumala**, Computer Science (Intelligent Systems), BINUS University
[LinkedIn](https://www.linkedin.com/in/YOUR-LINKEDIN) · [GitHub](https://github.com/aghasaswangga23)

## License

Code: MIT (see `LICENSE`). The dataset is not included and keeps its own terms.
