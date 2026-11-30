"""Task Delay Risk Predictor: rate open Jira tasks from a standard Jira CSV export.

Used by demo/PM_Quick_Run.ipynb. The same rules are mirrored in demo/index.html
(the browser-based UI prototype on GitHub Pages), so both give the same ratings for the same file.

    model = load_model("demo/delay_risk_model.json")
    tasks, check = jira_export_to_features(pd.read_csv("export.csv"), as_of="2027-03-12")
    rated = rate(tasks, model)

`build_model()` re-creates the model file from the synthetic training data, the same way
notebooks/delay_risk_sheet_generation.ipynb trains the deployed model.
"""
import json

import numpy as np
import pandas as pd

FEATURES = [
    "Story_Points", "Is_Milestone_Gate", "External_Dependency", "Assignee_Active_Workload_SP",
    "Assignee_Experience_Years", "Upstream_Delay_Days", "Num_Predecessors", "Open_Predecessors",
    "Slack_Days",
]
SLACK_CAP = 30                 # same cap as the v3 generator: no predecessor = 30 days of slack
DEFAULT_EXPERIENCE = 4.6       # training-data median; Jira does not record experience
DONE = {"done", "closed", "resolved"}


# ---------------------------------------------------------------- model

def build_model(train_csv, out_json=None):
    """Train the deployed model on all synthetic data and save its weights as JSON."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    df = pd.read_csv(train_csv)
    y = df["Late"] if "Late" in df else (df["Risk_Outcome"] != "On_Time").astype(int)
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ]).fit(df[FEATURES], y)
    low, high = np.quantile(pipe.predict_proba(df[FEATURES])[:, 1], [0.50, 0.80])
    scale, clf = pipe.named_steps["scale"], pipe.named_steps["clf"]
    model = {
        "features": FEATURES,
        "mean": [round(float(v), 6) for v in scale.mean_],
        "scale": [round(float(v), 6) for v in scale.scale_],
        "coef": [round(float(v), 6) for v in clf.coef_[0]],
        "intercept": round(float(clf.intercept_[0]), 6),
        "low_cut": round(float(low), 6),
        "high_cut": round(float(high), 6),
        "trained_on": "Synthetic_Data_V3.csv (all rows), class_weight=balanced",
    }
    if out_json:
        with open(out_json, "w") as f:
            json.dump(model, f, indent=2)
    return model


def load_model(path_or_url):
    """Load the model JSON from a file path or a URL."""
    if str(path_or_url).startswith("http"):
        import requests
        return requests.get(path_or_url, timeout=30).json()
    with open(path_or_url) as f:
        return json.load(f)


# ---------------------------------------------------------------- Jira export -> features

def _cols(df, prefix):
    """Jira repeats a column name once per value (Labels, Labels.1, ...)."""
    return [c for c in df.columns if c == prefix or c.startswith(prefix + ".")]


def _values(row, cols):
    return [str(row[c]).strip() for c in cols if pd.notna(row[c]) and str(row[c]).strip()]


def _date(series):
    for fmt in ("%d/%b/%y %I:%M %p", "%d/%b/%Y %I:%M %p", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        d = pd.to_datetime(series, format=fmt, errors="coerce")
        if d.notna().sum() >= series.notna().sum() * 0.8 and d.notna().any():
            return d
    return pd.to_datetime(series, errors="coerce")


def _first(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None


def is_mapped(df):
    """True if the file already has the 9 model features (e.g. data/rsfs_tasks_mapped_v3.csv)."""
    return all(f in df.columns for f in FEATURES)


def jira_export_to_features(jira, as_of, gate_labels=("gate",), external_labels=("external",),
                            experience=DEFAULT_EXPERIENCE):
    """Turn a standard Jira CSV export ("Export > CSV (all fields)") into model features.

    Returns (open_tasks, check) where check is a dict of counts the PM should look at.
    """
    as_of = pd.Timestamp(as_of)
    gate_labels = {s.strip().lower() for s in gate_labels if s.strip()}
    external_labels = {s.strip().lower() for s in external_labels if s.strip()}

    key = _first(jira, ["Issue key", "Key"])
    sp_col = _first(jira, ["Custom field (Story point estimate)", "Custom field (Story Points)",
                           "Story point estimate", "Story Points"])
    start_col = _first(jira, ["Custom field (Start date)", "Start date"])
    due_col = _first(jira, ["Due date", "Due Date"])
    cat_col = _first(jira, ["Status Category", "Status category"])
    if key is None:
        raise ValueError("This file has no 'Issue key' column. Export from Jira with CSV (all fields).")

    label_cols = _cols(jira, "Labels")
    pred_cols = _cols(jira, "Inward issue link (Blocks)")

    t = pd.DataFrame({
        "Issue_Key": jira[key].astype(str),
        "Task_Name": jira.get("Summary", ""),
        "Issue_Type": jira.get("Issue Type", "Task"),
        "Assignee": jira.get("Assignee", pd.Series([None] * len(jira))),
        "Story_Points": pd.to_numeric(jira[sp_col], errors="coerce") if sp_col else np.nan,
        "Start": _date(jira[start_col]) if start_col else pd.NaT,
        "Due": _date(jira[due_col]) if due_col else pd.NaT,
    })
    status = (jira[cat_col] if cat_col else jira.get("Status", "")).astype(str).str.lower()
    t["Done"] = status.isin(DONE)
    labels = [[v.lower() for v in _values(r, label_cols)] for _, r in jira.iterrows()]
    t["Is_Milestone_Gate"] = [int(bool(gate_labels & set(ls))) for ls in labels]
    t["External_Dependency"] = [int(bool(external_labels & set(ls))) for ls in labels]
    t["Predecessors"] = [_values(r, pred_cols) for _, r in jira.iterrows()]

    done = dict(zip(t["Issue_Key"], t["Done"]))
    due = dict(zip(t["Issue_Key"], t["Due"]))
    start = t["Start"].fillna(as_of)

    # Predecessors: links to tasks outside the export are counted, but can't be checked.
    t["Num_Predecessors"] = t["Predecessors"].map(len)
    t["Open_Predecessors"] = t["Predecessors"].map(lambda ps: sum(1 for p in ps if not done.get(p, False)))

    # Upstream delay: days the latest open predecessor is already past its due date.
    def upstream(ps):
        late = [(as_of - due[p]).days for p in ps
                if p in due and not done.get(p, False) and pd.notna(due[p])]
        return max([0] + late)
    t["Upstream_Delay_Days"] = t["Predecessors"].map(upstream)

    # Slack: days between the predecessors' latest due date and this task's start.
    def slack(i, ps):
        dues = [due[p] for p in ps if p in due and pd.notna(due[p])]
        if not dues:
            return SLACK_CAP
        return int(min(SLACK_CAP, max(0, (start.iloc[i] - max(dues)).days - 1)))
    t["Slack_Days"] = [slack(i, ps) for i, ps in enumerate(t["Predecessors"])]

    # Workload: story points of the assignee's other tasks active on the day this task starts.
    sp = t["Story_Points"].fillna(0)
    def workload(i):
        who = t["Assignee"].iloc[i]
        if pd.isna(who) or not str(who).strip():
            return 0.0
        s = start.iloc[i]
        same = (t["Assignee"] == who) & (t.index != t.index[i])
        active = same & (start <= s) & (t["Due"].fillna(s) >= s)
        return float(sp[active].sum())
    t["Assignee_Active_Workload_SP"] = [workload(i) for i in range(len(t))]

    t["Story_Points"] = sp
    t["Assignee_Experience_Years"] = experience

    open_t = t[~t["Done"] & (t["Issue_Type"].astype(str).str.lower() != "epic")].copy()
    check = {
        "rows_in_file": len(t),
        "open_tasks": len(open_t),
        "no_story_points": int(open_t["Story_Points"].eq(0).sum()),
        "no_due_date": int(open_t["Due"].isna().sum()),
        "no_start_date": int(open_t["Start"].isna().sum()),
        "no_assignee": int(open_t["Assignee"].isna().sum()),
        "milestone_gates": int(open_t["Is_Milestone_Gate"].sum()),
        "external_dependencies": int(open_t["External_Dependency"].sum()),
        "with_predecessors": int((open_t["Num_Predecessors"] > 0).sum()),
    }
    return open_t.reset_index(drop=True), check


# ---------------------------------------------------------------- rating

def probability(X, model):
    z = (np.asarray(X, float) - model["mean"]) / model["scale"]
    return 1 / (1 + np.exp(-(z @ np.asarray(model["coef"]) + model["intercept"])))


def level(p, model):
    return "High" if p >= model["high_cut"] else "Medium" if p >= model["low_cut"] else "Low"


def _reason_text(feature, x):
    return {
        "Story_Points": f"large scope ({x['Story_Points']:g} SP)",
        "Is_Milestone_Gate": "milestone gate",
        "External_Dependency": "external dependency",
        "Assignee_Active_Workload_SP": f"heavy workload ({x['Assignee_Active_Workload_SP']:g} SP)",
        "Upstream_Delay_Days": f"{x['Upstream_Delay_Days']:g}d upstream delay",
        "Open_Predecessors": f"{x['Open_Predecessors']:g} open predecessor"
                             + ("" if x["Open_Predecessors"] == 1 else "s"),
        "Slack_Days": "no slack" if x["Slack_Days"] == 0 else f"little slack ({x['Slack_Days']:g}d)",
    }.get(feature)


def reason(x, model, top_n=3):
    """Top features pushing this task's risk up. Experience is never shown as a reason."""
    z = (np.array([x[f] for f in FEATURES], float) - model["mean"]) / model["scale"]
    contrib = z * np.asarray(model["coef"])
    order = np.argsort(-contrib)
    out = [_reason_text(FEATURES[i], x) for i in order if contrib[i] > 0.1]
    out = [r for r in out if r][:top_n]
    return ", ".join(out)


def rate(tasks, model):
    """Add Risk (0 to 1), Delay risk (Low/Medium/High) and Reason (Medium and High only)."""
    out = tasks.copy()
    out["Risk"] = probability(out[FEATURES], model)
    out["Delay risk"] = [level(p, model) for p in out["Risk"]]
    out["Reason"] = [reason(r, model) if lv != "Low" else ""
                     for (_, r), lv in zip(out.iterrows(), out["Delay risk"])]
    return out.sort_values("Risk", ascending=False).reset_index(drop=True)


def ratings_for_jira(rated):
    """The 3-column file that notebooks/load_ratings_to_jira.ipynb and jira_update.py expect."""
    return rated.rename(columns={"Issue_Key": "Issue key"})[["Issue key", "Delay risk", "Reason"]]


# ---------------------------------------------------------------- Jira write-back

def load_to_jira(jira, ratings, project_key, risk_field, reason_field=None, dry_run=True):
    """Write Delay Risk (and Delay Risk Reason) for each row of `ratings` into Jira.

    `jira` is a JiraClient from src/jira_update.py. Same behaviour as update_ratings() there,
    but for any project key instead of RSFS only. Dry run by default: prints, changes nothing.
    """
    r = ratings_for_jira(ratings) if "Issue_Key" in ratings else ratings.copy()
    r = r.fillna("")
    prefix = f"{project_key.strip().upper()}-"
    wrong = r[~r["Issue key"].str.upper().str.startswith(prefix)]
    if len(wrong):
        raise ValueError(f"{len(wrong)} keys are not in project {project_key}: {wrong['Issue key'].head(5).tolist()}")
    if r["Issue key"].duplicated().any():
        raise ValueError("Duplicate Issue keys in the ratings.")
    if not r["Delay risk"].isin(["Low", "Medium", "High"]).all():
        raise ValueError("Ratings must be Low, Medium or High.")

    print(("DRY RUN: nothing will change." if dry_run else "APPLYING CHANGES.") + f" {len(r)} tasks.\n")
    done, failed = 0, []
    for _, row in r.iterrows():
        key, rating, why = row["Issue key"], row["Delay risk"], str(row.get("Reason", ""))
        fields = {risk_field: {"value": rating}}
        if reason_field:
            fields[reason_field] = why[:255] if why else None
        if dry_run:
            print(f"  would set {key}: {rating}" + (f" | {why}" if why else ""))
            continue
        try:
            jira.set_fields(key, fields)
            done += 1
            print(f"  updated {key}: {rating}")
        except Exception as e:
            failed.append(key)
            print(f"  FAILED {key}: {e}")
    if not dry_run:
        print(f"\nUpdated {done} of {len(r)}; failed: {failed if failed else 'none'}")
    return failed
