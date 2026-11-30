"""One-line reasons for Delay Risk ratings (GP-34).

For each Medium or High task, explains the rating with the 2-3 task and plan factors that
push its risk up the most, in plain words a PM can act on, e.g.
"High: needs an outside party, large task (28 SP), no buffer after predecessors".

How it works:
  1. For logistic regression, each feature adds (coefficient x scaled value) to the task's
     log-odds of being late. A positive amount pushes the task towards Late.
  2. The positive contributions are ranked, largest first.
  3. A factor is shown only if its plain-language description is true for the task
     (e.g. "large task" only at 8 SP or more), and at most `top_n` are shown.

Reasons describe the task and the plan only. Assignee experience is never used (it is a
person attribute), and neither is the number of predecessors (its negative coefficient
would give confusing reasons such as "depends on 1 task").

Usage (in a notebook, after scoring the RSFS tasks):

    import sys
    sys.path.append("<path to the repo or Drive folder>/src")
    from delay_reasons import add_reasons

    ratings_df["Reason"] = add_reasons(
        model=final_lr,                      # fitted Pipeline: "prep" ColumnTransformer + "clf" LogisticRegression
        tasks=df_target,                     # the RSFS tasks that were scored (feature columns)
        tiers=target_tiers,                  # "Low" / "Medium" / "High" for each task, same order as `tasks`
        feature_names=num_cols + bin_cols,   # same order as the ColumnTransformer
        workload_high=df_v3["Assignee_Active_Workload_SP"].quantile(0.75),
    )
"""

import pandas as pd

# Features a reason may use (task and plan only)
REASON_FEATURES = [
    "External_Dependency",
    "Is_Milestone_Gate",
    "Slack_Days",
    "Upstream_Delay_Days",
    "Open_Predecessors",
    "Story_Points",
    "Assignee_Active_Workload_SP",
]


def describe(feature, value, workload_high):
    """Return the reason text if it is true for this task, otherwise None.

    `value` is this task's value for `feature`, e.g. 20 for Story_Points or 1 for External_Dependency.
    """
    if feature == "External_Dependency" and value == 1:
        return "needs an outside party"
    if feature == "Is_Milestone_Gate" and value == 1:
        return "approval gate"
    if feature == "Slack_Days" and value <= 2:
        return "no buffer after predecessors" if value == 0 else f"only {int(value)} day(s) of buffer"
    if feature == "Upstream_Delay_Days" and value > 0:
        return f"predecessor already {int(value)} day(s) late"
    if feature == "Open_Predecessors" and value >= 1:
        return f"{int(value)} predecessor(s) not finished"
    if feature == "Story_Points" and value >= 8:
        return f"large task ({value:g} SP)"
    if feature == "Assignee_Active_Workload_SP" and value >= workload_high:
        return f"owner already has {value:g} SP of other active work"
    return None


def contributions(model, X, feature_names):
    """Each feature's contribution to the log-odds: coefficient x transformed value."""
    Z = model.named_steps["prep"].transform(X)
    coefs = model.named_steps["clf"].coef_[0]
    return pd.DataFrame(Z * coefs, columns=feature_names, index=X.index)


def reason_text(row, contrib_row, tier, workload_high, top_n=3):
    """Reason for one task; empty for Low."""
    if tier == "Low":
        return ""
    ranked = contrib_row[REASON_FEATURES].sort_values(ascending=False)
    parts = []
    for feature, c in ranked.items():
        text = describe(feature, row[feature], workload_high)
        if c > 0 and text:
            parts.append(text)
    parts = parts[:top_n]
    return f"{tier}: " + (", ".join(parts) if parts else "several small factors combined")


def add_reasons(model, tasks, tiers, feature_names, workload_high, top_n=3):
    """Return a list of reasons, one per task, in the same order as `tasks`."""
    X = tasks[feature_names]
    contrib = contributions(model, X, feature_names)
    return [
        reason_text(tasks.loc[i], contrib.loc[i], tier, workload_high, top_n)
        for i, tier in zip(tasks.index, tiers)
    ]
