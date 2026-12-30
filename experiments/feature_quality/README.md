# Feature quality and failure alert thresholds

**Keep the current production model.** After correction, every learned model still predicted failure on all ten previously inspected test runs. The selected forest ranked both failures above the successful runs, but its lowest probability was 62%. Changing the threshold on these ten outcomes would contaminate the evaluation.

## Comparison

Failure is positive. A failure alert requires probability at least the cutoff. Scores are percentages. Confusion matrices use actual rows and predicted columns in success, failure order. Precision is scored as zero when there are no alerts.

```text
Validation       Cutoff   Acc.    Prec.   Recall   F1      [[TN,FP],[FN,TP]]
original         0.48    83.33   70.83   58.33   60.23    [[13,1],[3,7]]
optimized        0.50    83.33   70.83   58.33   60.23    [[13,1],[3,7]]
corrected_RF     0.41    83.33   70.83   58.33   60.23    [[13,1],[3,7]]
corrected_LR     0.31    83.33   70.83   58.33   60.23    [[13,1],[3,7]]
static_RF        0.33    83.33   70.83   58.33   60.23    [[13,1],[3,7]]
static_LR        0.45    75.00   68.75   48.33   54.17    [[13,1],[5,5]]
majority         0.50    58.33    0.00    0.00    0.00    [[14,0],[10,0]]

Exploratory test Cutoff   Acc.    Prec.   Recall   F1      [[TN,FP],[FN,TP]]
original         0.48    20.00   20.00  100.00   33.33    [[0,8],[0,2]]
optimized        0.50    20.00   20.00  100.00   33.33    [[0,8],[0,2]]
corrected_RF     0.41    20.00   20.00  100.00   33.33    [[0,8],[0,2]]
corrected_LR     0.31    20.00   20.00  100.00   33.33    [[0,8],[0,2]]
static_RF        0.33    20.00   20.00  100.00   33.33    [[0,8],[0,2]]
static_LR        0.45    20.00   20.00  100.00   33.33    [[0,8],[0,2]]
majority         0.50    80.00    0.00    0.00    0.00    [[8,0],[2,0]]
```

Validation percentages are unweighted fold means. Matrices pool the 24 out-of-fold predictions. Each model used identical rows. The original and optimized references used their existing 33 inputs, with clones fitted from scratch for validation. Their original 0.50 cutoffs gave validation F1 of 35.23% and 60.23% respectively. The corrected forest at 0.50 gave 50.00%. The original and optimized forests also made identical test classifications at the unchanged 0.50 cutoff.

## Selection protocol

The prior experiment's dataset checksum and split timestamp matched. The first 39 rows by UTC start and run ID supplied training. Four expanding prefixes (9, 15, 21, 33) each preceded six validation runs. As before, the 27-row prefix was skipped because its validation window contained only failures. Those rows remain in later training. This omission limits the estimate during failure streaks.

Corrected models use only confirmed earlier results. Static models omit all nine history columns. Both new forests use the original 300-tree settings. LR uses median imputation, StandardScaler and default regularized logistic regression with max_iter 2000. Each new model removed constant and exactly identical columns using its own training prefix only. The corrected forest retained 12, 12, 13 and 17 columns in the folds and 18 on all 39 rows. The majority class was learned from training only.

The search scored 51 thresholds (0.30 through 0.80 in 0.01 steps) on validation only. Original histories have uncertain availability, so the two unchanged forests served as references only. Corrected RF, corrected LR and static RF tied on mean F1, accuracy and recall. The nearest cutoff to 0.50 resolved the tie in favor of corrected RF at 0.41. The choice was written to locked.json before the final ten runs were evaluated. No threshold sweep on the holdout.

## History audit

The collector increments branch and workflow counts independently for each failure and adds them in _compute_history_features. For run 33322344708, prior run 33308939214 matched both criteria. The stored sum of six represents five distinct prior failures in start order. After applying the completion restriction, only four can be verified. Across 24 of 49 rows the sum exceeded the start-ordered union by 1–13. The source has unique run IDs. The collector also deduplicates after accumulation, so repeated API inputs could distort later counts. Both previous_failure_count and recent_failure_count sum the same ten-run window.

The experiment keys earlier failures by run ID and computes the union of branch and workflow matches. The last ten confirmed completions supply the recent window. The generator recorded updatedAt after observing a terminal state as completed_at for 15 matching runs, checked against SHA and conclusion. These timestamps are proxies for known completion. The other 34 lack reliable completion evidence and never enter corrected history. All rows retain their labels. The CSV duration uses last update, which may be far later than completion. The 15 matched runs all precede the test period, so verified history is sparse and stale. The availability of every training label at each historical fold boundary cannot be established. This is a retrospective comparison.

## Exploratory failure probabilities in chronological order (%)

```text
Run ID       Actual   Original   Tuned  CorrRF  CorrLR  NoHistRF NoHistLR Majority
37022513558  Failure   93.00   91.17   87.67   87.46   85.04   85.45    0.00
37029529277  Success   75.33   77.54   62.00   87.43   66.56   85.40    0.00
37045842304  Success   80.00   84.72   76.33   93.44   76.78   82.55    0.00
37056106577  Success   88.00   87.94   79.33   74.13   74.63   56.04    0.00
37057958671  Success   87.00   85.44   83.00   74.13   76.81   56.04    0.00
37059356467  Success   85.67   84.71   83.00   74.13   76.81   56.04    0.00
37062656218  Success   80.67   77.52   83.00   74.13   76.81   56.04    0.00
37065751784  Success   78.33   74.02   83.00   74.13   76.81   56.04    0.00
37096747451  Success   77.33   79.54   75.33   93.48   74.35   82.73    0.00
37100694493  Failure   78.67   75.61   92.33   93.50   94.00   82.80    0.00
```

Full precision probabilities and actual labels are in validation.json and exploratory.json. history.json records prior IDs and overlaps. Experimental joblib bundles contain the fitted pipeline, retained columns, input type, split and cutoff. Use study.py for the required feature reconstruction. These are offline experiments only.
