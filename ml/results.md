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
