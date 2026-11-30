# Demo: PM interfaces for the Task Delay Risk Predictor (GP-46)

Two ways to use the final model without running the research notebooks.

| File | What it is |
| --- | --- |
| `PM_Quick_Run.ipynb` | **Working proof of concept.** A Colab notebook that wraps the model: project settings as form fields, upload a Jira CSV export, see colour-coded ratings with reasons, download them, then dry-run and load them into Jira. [Open in Colab](https://colab.research.google.com/github/karquiza/task-delay-risk-predictor/blob/main/demo/PM_Quick_Run.ipynb) |
| `index.html` | **Browser-based UI prototype** of a company-wide web app, published with GitHub Pages. Uses the same model and gives the same ratings; includes a what-if panel and CSV downloads. Does not write to Jira. |
| `delay_risk_tool.py` | The rating engine used by the notebook: converts a raw Jira export into the model's nine features, rates tasks, writes reasons, and loads ratings into Jira for any project key. |
| `delay_risk_model.json` | The deployed model's weights and Low / Medium / High cut-offs, trained on all of `data/Synthetic_Data_V3.csv`. Rebuild with `build_model()` in `delay_risk_tool.py`. |

Both interfaces give the same rating as `outputs/delay_risk_ratings.csv` for all 45 RSFS tasks when given `data/rsfs_tasks_mapped_v3.csv`.

The notebook also uses `src/jira_update.py` (unchanged) for the Jira connection. GitHub Pages publishes this folder through `.github/workflows/pages.yml`.
