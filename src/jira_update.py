"""Write Delay Risk ratings and reasons from the ratings file into Jira (GP-35).

Reads outputs/delay_risk_ratings.csv (columns: "Issue key", "Delay risk", and optionally
"Reason") and updates each RSFS work item through the Jira Cloud REST API:
  * Delay Risk (select field)          -> Low / Medium / High
  * Delay risk reason (short text)     -> the one-line reason (empty for Low)

Runs as a DRY RUN by default: it prints what it would change and changes nothing.
Call with dry_run=False to apply.

Usage in Colab:

    import sys, os
    sys.path.append(os.path.join(PROJECT_DIR, "src"))
    from google.colab import userdata
    from jira_update import JiraClient, update_ratings

    jira = JiraClient(
        site="https://mai104-fall26-gr10.atlassian.net",
        email=userdata.get("JIRA_EMAIL"),        # stored in Colab Secrets, never in the notebook
        token=userdata.get("JIRA_TOKEN"),
    )
    reason_field = jira.find_field_id("Delay risk reason")   # None if the field does not exist yet
    update_ratings(jira, os.path.join(OUTPUT_DIR, "delay_risk_ratings.csv"),
                   risk_field="customfield_10076", reason_field=reason_field, dry_run=True)
"""

import time

import pandas as pd
import requests

VALID_RATINGS = {"Low", "Medium", "High"}


class JiraClient:
    """Minimal Jira Cloud REST client (basic auth with an API token)."""

    def __init__(self, site, email, token):
        if not email or not token:
            raise ValueError("Missing Jira email or API token (add them to Colab Secrets).")
        self.site = site.rstrip("/")
        self.session = requests.Session()
        self.session.auth = (email, token)
        self.session.headers.update({"Accept": "application/json", "Content-Type": "application/json"})

    def find_field_id(self, name):
        """Return the id (e.g. 'customfield_10077') of the field with this exact name, or None."""
        r = self.session.get(f"{self.site}/rest/api/3/field", timeout=30)
        r.raise_for_status()
        matches = [f["id"] for f in r.json() if f.get("name", "").strip().lower() == name.strip().lower()]
        if len(matches) > 1:
            print(f"Warning: {len(matches)} fields are named '{name}': {matches}. Using the first.")
        return matches[0] if matches else None

    def get_fields(self, key, field_ids):
        """Current values of the given fields for one work item."""
        r = self.session.get(f"{self.site}/rest/api/3/issue/{key}",
                             params={"fields": ",".join(field_ids)}, timeout=30)
        r.raise_for_status()
        return r.json()["fields"]

    def set_fields(self, key, fields):
        """Update fields on one work item. Raises on failure."""
        r = self.session.put(f"{self.site}/rest/api/3/issue/{key}",
                             json={"fields": fields}, params={"notifyUsers": "false"}, timeout=30)
        if r.status_code == 400 and "notifyUsers" in r.text:      # not allowed for non-admins: retry without it
            r = self.session.put(f"{self.site}/rest/api/3/issue/{key}", json={"fields": fields}, timeout=30)
        if r.status_code == 429:                                   # rate limited: wait and retry once
            time.sleep(int(r.headers.get("Retry-After", 5)))
            r = self.session.put(f"{self.site}/rest/api/3/issue/{key}", json={"fields": fields}, timeout=30)
        if r.status_code >= 300:
            raise RuntimeError(f"{key}: HTTP {r.status_code} {r.text[:300]}")


def load_ratings(path):
    """Read and check the ratings file."""
    ratings = pd.read_csv(path).fillna("")
    for col in ["Issue key", "Delay risk"]:
        if col not in ratings.columns:
            raise ValueError(f"Ratings file has no '{col}' column: {list(ratings.columns)}")
    bad = ratings[~ratings["Delay risk"].isin(VALID_RATINGS)]
    if len(bad):
        raise ValueError(f"Unexpected ratings: {bad['Delay risk'].unique().tolist()}")
    if not ratings["Issue key"].str.startswith("RSFS-").all():
        raise ValueError("Every Issue key must be an RSFS key (e.g. RSFS-57). Did GP-28 score the RSFS tasks?")
    if ratings["Issue key"].duplicated().any():
        raise ValueError("Duplicate Issue keys in the ratings file.")
    return ratings


def update_ratings(jira, path, risk_field="customfield_10076", reason_field=None, dry_run=True):
    """Set Delay Risk (and the reason, if reason_field is given) for every row of the ratings file."""
    ratings = load_ratings(path)
    print(f"{len(ratings)} work items in {path}")
    print(ratings["Delay risk"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0).to_string())
    if reason_field is None:
        print("No reason field given: only Delay Risk will be updated.")
    print("DRY RUN: nothing will change.\n" if dry_run else "APPLYING CHANGES.\n")

    done, failed = 0, []
    for _, row in ratings.iterrows():
        key, rating = row["Issue key"], row["Delay risk"]
        reason = str(row.get("Reason", "")) if reason_field else None
        fields = {risk_field: {"value": rating}}
        if reason_field:
            fields[reason_field] = reason[:255] if reason else None    # short text holds 255 characters

        if dry_run:
            print(f"  would set {key}: {rating}" + (f" | {reason}" if reason else ""))
            continue
        try:
            jira.set_fields(key, fields)
            done += 1
            print(f"  updated {key}: {rating}")
        except Exception as e:
            failed.append(key)
            print(f"  FAILED {e}")

    if not dry_run:
        print(f"\nUpdated {done} of {len(ratings)}; failed: {failed if failed else 'none'}")
    return failed
