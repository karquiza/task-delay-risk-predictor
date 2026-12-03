# Outputs

Results written by the notebooks in `notebooks/`. All files are CSV. "Seed" is one of the 10 random task splits in `data/splits/`.

## Checklist baseline

| File | Notebook | Contents |
|---|---|---|
| `checklist_baseline_validation.csv` | `baseline_notebook_validation.ipynb` | Rule-of-thumb checklist on the validation tasks, one row per seed: recall, precision, share flagged and share late among the top 20% |
| `checklist_baseline_test.csv` | `baseline_notebook_test.ipynb` | The same measures on the test tasks |

## Model evaluation

| File | Notebook | Contents |
|---|---|---|
| `gp26_10seed_val_results.csv` | `ML_Model_for_PM.ipynb` | Logistic regression and kNN on the validation tasks, one row per model and seed: AUC, threshold, recall, precision, precision at the checklist's recall, top 20% late share |
| `gp26_10seed_results.csv` | `ML_Model_for_PM.ipynb` | The same measures on the test tasks |
| `gp26_lr_risk_tiers_10seed.csv` | `ML_Model_for_PM.ipynb` | Logistic regression predictions for every test row and seed: actual outcome, predicted probability of being late, and Low / Medium / High tier |

## Stress test

| File | Notebook | Contents |
|---|---|---|
| `gp26_stresstest_predictions.csv` | `Stresstest.ipynb` | The stress-test dataset (1,340 rows, about 50% late) with the model's predicted probability and tier for each row |
| `gp26_stresstest_summary.csv` | `Stresstest.ipynb` | Stress-test results: AUC, recall and precision for the model and the checklist, precision at the checklist's recall, top 20% late share |

## Final evaluation (used in the report)

| File | Notebook | Contents |
|---|---|---|
| `final_evaluation_summary.csv` | `final_evaluation.ipynb` | Mean results for the model and the checklist against the success criteria, with the number of seeds where each was met |
| `final_evaluation_by_seed.csv` | `final_evaluation.ipynb` | The same results for each seed |
| `stress_test_summary_with_checklist.csv` | `final_evaluation.ipynb` | Stress-test results for the model and the checklist side by side |
| `consistency_by_category.csv` | `final_evaluation.ipynb` | Recall and precision for the model and the checklist by task category |
| `feature_importance.csv` | `final_evaluation.ipynb` | Logistic regression coefficient and odds ratio for each of the 9 features, with a plain-language explanation |
| `rsfs_model_vs_checklist.csv` | `final_evaluation.ipynb` | Each open RSFS task's model rating and reason, and whether the checklist flags it |

## Ratings for Jira

| File | Notebook | Contents |
|---|---|---|
| `delay_risk_ratings.csv` | `delay_risk_sheet_generation.ipynb` | Delay risk (Low / Medium / High) and reason for the 45 open RSFS tasks, loaded into Jira by `load_ratings_to_jira.ipynb` |
