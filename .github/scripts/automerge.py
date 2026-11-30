#!/usr/bin/env python3
"""Mechanical PR auto-merge sweep (fail-closed).

Merges exactly two classes of PR and NOTHING else:
  1. Dependabot *minor/patch GROUP* bumps (branch-pattern matched) - the
     semver guarantee comes from the dependabot.yml group config itself.
     Individual bumps, multi-package bumps and majors are NOT merged here;
     they keep going through the security lane / manual review.
  2. PRs labelled `mechanical` whose changed files are ALL allowlisted
     (.github/**, docs/**, *.md, .gitignore, LICENSE) - the fan-out-clone tier.

Fail-closed guards:
  - `security` or `deploy-now` labelled PRs are never touched.
  - Requires >=1 check run on the head SHA, all completed with
    conclusion success/skipped/neutral. Zero CI or any red => skip.
  - Requires mergeable=true; merges by exact head SHA (squash).
  - Max 5 merges per sweep; the rest merge on the next hourly run.
  - Every decision is printed: the run log is the audit trail.

Deploys are untouched: this workflow never dispatches deploys; merged
main rides the nightly release train like any other merge.
"""
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.github.com"
REPO = os.environ["REPO"]
TOKEN = os.environ["GH_TOKEN"]
DRY_RUN = os.environ.get("DRY_RUN", "") == "1"
MAX_MERGES = 5

GROUP_BRANCH_RE = re.compile(
    r"^dependabot/\S+/(minor-and-patch|minor-deps|patch-deps)-[0-9a-f]{8,}$"
)
BOT_AUTHORS = {"dependabot[bot]"}
SKIP_LABELS = {"security", "deploy-now"}
ALLOW_FILE_RE = re.compile(r"^(\.github/|docs/|.*\.md$|\.gitignore$|LICENSE$)")


def call(path, method="GET", body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        API + path,
        method=method,
        data=data,
        headers={
            "Authorization": "Bearer " + TOKEN,
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "User-Agent": "auto-merge-sweep",
        },
    )
    try:
        with urllib.request.urlopen(req) as r:
            raw = r.read().decode()
            return (json.loads(raw) if raw.strip() else {}), r.status
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw[:200]}
        return parsed, e.code


def classify(pr):
    """Return (reason, is_mechanical)."""
    labels = {l["name"].lower() for l in pr.get("labels", [])}
    if labels & SKIP_LABELS:
        return "skip: security/deploy-now label", False
    author = pr["user"]["login"]
    branch = pr["head"]["ref"]
    if author in BOT_AUTHORS:
        if GROUP_BRANCH_RE.match(branch):
            return "mechanical: dependabot minor/patch group", True
        return "skip: dependabot but not a minor/patch group branch", False
    if "mechanical" in labels:
        files, st = call("/repos/%s/pulls/%s/files?per_page=100" % (REPO, pr["number"]))
        if st != 200:
            return "skip: could not read PR files", False
        bad = [f["filename"] for f in files if not ALLOW_FILE_RE.match(f["filename"])]
        if bad:
            return "skip: mechanical label but non-allowlisted files: %s" % bad[:3], False
        return "mechanical: label + all files allowlisted", True
    return "skip: not mechanical (no label, not a group bump)", False


def checks_green(sha):
    runs, st = call("/repos/%s/commits/%s/check-runs?per_page=100" % (REPO, sha))
    if st != 200:
        return False, "skip: check-runs unreadable"
    crs = runs.get("check_runs", [])
    if not crs:
        return False, "skip: no check runs on head SHA (fail closed)"
    bad = [
        c["name"]
        for c in crs
        if c["status"] != "completed" or c["conclusion"] not in ("success", "skipped", "neutral")
    ]
    if bad:
        return False, "skip: checks not green: %s" % bad[:3]
    return True, "ok: %d check runs all green" % len(crs)


def main():
    print("auto-merge sweep for %s (dry_run=%s)" % (REPO, DRY_RUN))
    merged = 0
    page = 1
    prs = []
    while page <= 3:
        batch, st = call("/repos/%s/pulls?state=open&per_page=100&page=%d" % (REPO, page))
        if st != 200 or not batch:
            break
        prs.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    print("open PRs considered: %d" % len(prs))
    for pr in prs:
        n, title = pr["number"], pr["title"][:70]
        reason, mechanical = classify(pr)
        if not mechanical:
            print("PR#%s: %s | %s" % (n, reason, title))
            continue
        if merged >= MAX_MERGES:
            print("PR#%s: mechanical but merge cap reached this sweep; next hour will pick it up | %s" % (n, title))
            continue
        if pr.get("mergeable") is not True:
            print("PR#%s: skip: mergeable=%s (conflict or not yet computed) | %s" % (n, pr.get("mergeable"), title))
            continue
        green, greason = checks_green(pr["head"]["sha"])
        if not green:
            print("PR#%s: %s | %s" % (n, greason, title))
            continue
        if DRY_RUN:
            print("PR#%s: WOULD MERGE (dry run) | %s" % (n, title))
            continue
        res, st = call(
            "/repos/%s/pulls/%s/merge" % (REPO, n),
            method="PUT",
            body={"sha": pr["head"]["sha"], "merge_method": "squash"},
        )
        if st == 200:
            merged += 1
            print("PR#%s: MERGED | %s" % (n, title))
            ref = urllib.parse.quote(pr["head"]["ref"], safe="")
            _, dst = call("/repos/%s/git/refs/heads/%s" % (REPO, ref), method="DELETE")
            print("  branch delete: %s" % ("ok" if dst in (200, 204) else "http %s (dependabot cleans up)" % dst))
        else:
            print("PR#%s: merge failed http %s: %s | %s" % (n, st, str(res.get("message"))[:120], title))
    print("sweep done: %d merged" % merged)


if __name__ == "__main__":
    main()
