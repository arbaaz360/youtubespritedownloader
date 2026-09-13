# Varsha Holdout Validation

This validation evaluates the embedding centroid methodology and thresholds against unseen holdout videos.

- **Holdout Test Videos (Varsha References):** 69
- **Holdout Varsha Audio Segments:** 213
- **Holdout Non-Varsha Instances:** 132

## Results

- **True Positives (TP):** 207
- **False Positives (FP):** 23
- **True Negatives (TN):** 109
- **False Negatives (FN):** 6

## Metrics

- **Precision:** 90.00%
- **Recall:** 97.18%
- **False Positive Rate (FPR):** 17.42%

> **Note:** The FPR may be artificially inflated if some 'Unknown' instances in the test set are actually Varsha speaking, as we expect.
