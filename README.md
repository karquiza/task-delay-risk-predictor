# Task Delay Risk Predictor

A machine-learning tool that rates open project tasks as **Low, Medium or High delay risk**, with a short reason for Medium and High tasks, so the project manager gets an early warning before a task slips. The ratings are written to two Jira fields, Delay Risk and Delay Risk Reason, and shown on a Jira dashboard.

MAI 104 – Group 10 · Fall 2026

## Results

A logistic regression model trained on synthetic data generated from the Retail Sales Forecasting (RSF) project plan was compared with a rule-of-thumb risk checklist (mean of 10 random splits, test data):

- **Recall:** 71.6% of late tasks found (target 70%)
- **Precision at the checklist's recall:** 38.9% vs 32.3% for the checklist, higher in 10 of 10 splits
- **Share late among the top 20% highest-risk tasks:** 50.0% vs 28.0% (75.0% vs 50.7% on the stress test)
- **RSFS Jira space:** 45 open tasks rated: 7 High, 11 Medium, 27 Low

Results come from simulated data only; a pilot on real projects is recommended before use.

## Repository structure

| Folder | Contents |
| --- | --- |
| `data/` | Synthetic task datasets (v2, v3 and the v3 stress test), the RSFS Jira export and mapped files, and the train/validation/test splits for 10 seeds |
| `src/` | Python scripts: synthetic data generator, splits, RSFS mapping, delay reasons and the Jira update client |
| `notebooks/` | Google Colab notebooks: checklist baseline, models, evaluation, stress test, ratings and the Jira load |
| `outputs/` | Model results, evaluation summaries, the ratings imported into Jira, and figures |
| `demo/` | PM prototypes: the Colab quick-run notebook and the web prototype, with the model file they use |
| `docs/` | Project documents, Jira reports and Confluence pages (see [`docs/README.md`](docs/README.md)) |
| `.github/workflows/` | Publishes `demo/` to GitHub Pages |

## How to use

- **Rate a Jira project (PM):** open [`demo/PM_Quick_Run.ipynb`](https://colab.research.google.com/github/karquiza/task-delay-risk-predictor/blob/main/demo/PM_Quick_Run.ipynb) in Colab, upload a Jira CSV export and run the steps in order. Setup and troubleshooting are in the User Manual (`docs/01-ProjectDocuments/UserManual_v1.00.docx`) and [`demo/README.md`](demo/README.md).
- **Try the web prototype:** open `demo/index.html` on the repository's GitHub Pages site. It rates the same export in the browser and lets you try what-if changes; it does not write to Jira.
- **Reproduce the analysis:** open a notebook from `notebooks/` in Google Colab (**File → Open notebook → GitHub**) and run the cells in order. Python packages are listed in `requirements.txt`.

## Team

- Karen Junsay – Project Manager and Documentation Lead
- Matthew Jones – AI / Data Specialist
