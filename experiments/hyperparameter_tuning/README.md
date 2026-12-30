# CI failure predictor experiment

Keep the production model. Both classifiers made the same ten decisions on the final partition. Each flagged all ten runs, including eight successful ones. The observed validation gain came from one extra failure identified in the first six-run validation block. The other three eligible blocks had the same confusion matrices for both forests. Two positive examples in the holdout give a limited estimate of recall.

## Comparison

The columns below are percentages. Failure is the positive class. Zero is reported when precision is undefined.

```text
Mean validation              Accuracy   Precision   Recall      F1
Production configuration        79.17       45.83    33.33   35.23
Selected candidate              83.33       70.83    58.33   60.23
Training majority               58.33        0.00     0.00    0.00

Final chronological holdout  Accuracy   Precision   Recall      F1
Saved production model          20.00       20.00   100.00   33.33
Selected candidate              20.00       20.00   100.00   33.33
Training majority               80.00        0.00     0.00    0.00
```

The existing binary artifact defines a split after the first 39 of 49 local runs, sorted by UTC timestamp then run ID. Its tree values, thresholds and feature indices matched a fresh fit on the prefix. The last ten rows start at 2026-10-02 14:48:55 UTC. This reuses the original benchmark, so the test set is independent of this search but was previously evaluated by the project.

The standalone experiment used the existing median imputer and all 33 columns. Each fold fit its transformations and estimator on its training prefix only. Validation used the next six rows after prefixes of 9, 15, 21 and 33. The 27-row split had only failures in validation, so all models skipped that fold. Every row remained in the dataset. The baseline learned the majority from each training prefix. The application uses probability at least 0.5 for an alert. The threshold was fixed.

All 72 configurations were ranked by unweighted mean fold F1, then accuracy and recall. Nine matched the best metrics. The first in deterministic grid order used 100 trees, maximum depth 3, minimum split size 2, minimum leaf size 1, balanced class weights and seed 42. The reference used 300 trees, unlimited depth and balanced_subsample. The selected fit used all 39 training rows. Its holdout probabilities were computed once.

## Feature review

- No duplicate run IDs, commit SHAs, or exact input vectors. The 49 recorded outcomes match their conclusions. No outcome, category, status, conclusion or duration column enters the estimator. Recomputed file counts, extension counts, flags and start-ordered historical counts matched the stored formulas. Row-wise extraction and batch extraction agreed on all rows.
- In src/prediction/data_collector.py, previous_failure_count and recent_failure_count both sum the last ten outcomes. similar_previous_failures adds two overlapping sets. On 24 rows this exceeds the distinct prior failures matching either branch or workflow by 1 to 13. The collector deduplicates after accumulating history, so a duplicated API input could affect subsequent counts even if the CSV is unique.
- Historical replay uses earlier starts, while live collection requests completed runs and stops at the first matching SHA. Outcomes from overlapping runs may be unavailable at scoring time. Later rows use earlier results inside the same evaluation window, as in a rolling replay. The recorded duration uses the last update, which falls after the following start for 38 rows. All 15 locally matched generator completion records predate the next start, so update time cannot prove overlap. A fully time-accurate replay requires reliable completion timestamps.
- The manual dashboard divides the recent count by ten even with a short history. The collector divides by the available window length. The extractor also treats nonempty strings as true, including a textual false. These CSV flags were parsed as booleans. Eight inputs were constant during training. No feature definition was changed.

## Files

The backup directory holds both original classifiers and their metadata. The candidate directory holds only the separate binary model and matching metrics JSON. The existing predictor loaded it successfully using a training row. selection.json records the locked ranking, all folds and the data checksum. holdout.json preserves every test prediction and outcome. audit.json stores the feature checks, with zero-based indices. evaluate.py and audit.py are isolated scripts. No deployment step is included.
