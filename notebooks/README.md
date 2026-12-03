# Notebooks

Google Colab notebooks for the checklist baseline, the models, the evaluation and the Jira load. Each notebook has an **Open in Colab** badge at the top. They read data from `data/` and write results to `outputs/`.

The synthetic data and the splits are made by scripts, not notebooks: `src/generate_synthetic_v3.py` creates `data/Synthetic_Data_V3.csv`, and `src/make_splits.py` creates the 60/20/20 task splits in `data/splits/` for the 10 seeds.

## Run order

| # | Notebook | What it does | Main outputs (`outputs/`) |
|---|---|---|---|
| 1 | `baseline_notebook_validation.ipynb` | Applies the rule-of-thumb risk checklist to the validation tasks | `checklist_baseline_validation.csv` |
| 2 | `baseline_notebook_test.ipynb` | Applies the same checklist to the test tasks | `checklist_baseline_test.csv` |
| 3 | `ML_Model_for_PM.ipynb` | Trains and compares kNN and logistic regression over 10 seeds; sets the recall threshold and the Low / Medium / High cut-offs; measures on the test tasks | `gp26_10seed_results.csv`, `gp26_10seed_val_results.csv`, `gp26_lr_risk_tiers_10seed.csv` |
| 4 | `Stresstest.ipynb` | Repeats the evaluation on the stress-test dataset (about 50% late) | `gp26_stresstest_predictions.csv`, `gp26_stresstest_summary.csv` |
| 5 | `delay_risk_sheet_generation.ipynb` | Trains the final model on all v3 rows and rates the open RSFS tasks, with a reason for each Medium and High task | `delay_risk_ratings.csv` |
| 6 | `load_ratings_to_jira.ipynb` | Writes the ratings to the Delay Risk and Delay Risk Reason fields in Jira, after a dry run | Jira fields (no file) |
| 7 | `final_evaluation.ipynb` | Summarises the results for the report: model vs checklist by seed, stress test, consistency by task category, feature importance, RSFS comparison | `final_evaluation_summary.csv`, `final_evaluation_by_seed.csv`, `stress_test_summary_with_checklist.csv`, `consistency_by_category.csv`, `feature_importance.csv`, `rsfs_model_vs_checklist.csv` |

## Notes

- **Jira access:** notebook 6 reads the Jira email and API token from Colab Secrets (`JIRA_EMAIL`, `JIRA_TOKEN`). Never type the token into a cell.
- **Test data:** the test tasks are used only to measure results, never to train or tune.
- **For PMs:** to rate a new Jira export without running these notebooks, use the quick-run notebook in [`demo/`](../demo/README.md).
