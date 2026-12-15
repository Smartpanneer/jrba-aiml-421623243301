# Bug Report – Task 4

This document records the six bugs identified and fixed during Task 4 of the JRBA AI/ML Developer Practical Assessment.

| #   | Function           | What Goes Wrong                                              | Cause in the Code                                        | Fix                                                   | How It Was Found                      |
| --- | ------------------ | ------------------------------------------------------------ | -------------------------------------------------------- | ----------------------------------------------------- | ------------------------------------- |
| 1   | `apply_threshold`  | Probability equal to threshold is classified as 0.           | Used `>` instead of `>=`.                                | Changed to `>=`.                                      | Threshold boundary test               |
| 2   | `encode_labels`    | Uppercase or space-padded labels cause errors.               | Labels were not normalized.                              | Used `strip().lower()`.                               | Yes/No label tests                    |
| 3   | `split_and_scale`  | Test data influences scaler statistics.                      | Scaler was fitted before splitting.                      | Split first and fit scaler only on training data.     | Training mean and stratification test |
| 4   | `confusion_counts` | False positives and false negatives are counted incorrectly. | FP and FN conditions were reversed.                      | Corrected the actual and predicted label conditions.  | Confusion count test                  |
| 5   | `precision_recall` | Zero denominator causes an error.                            | Division was performed without checking the denominator. | Return `0.0` when the denominator is zero.            | Zero-denominator test                 |
| 6   | `f1`               | F1 score is calculated incorrectly.                          | Arithmetic mean was used instead of harmonic mean.       | Used `2 * precision * recall / (precision + recall)`. | F1 calculation tests                  |

## Summary

A total of six bugs were documented and fixed. Tests were used to verify the corrections, including boundary conditions, label normalization, data splitting, confusion counts, zero denominators and F1-score calculations.
