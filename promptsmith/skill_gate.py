"""Skill gate — turn `skill --check` into a CI gate a team can pin down.

v1.35.0 graded the exported skill. v1.37.0 graded a whole folder.
This one pins the pass line in a file and prints the automation that
enforces it, so the check runs the same way on every machine and every
push:

    promptsmith skill --check skills/ --min-score 80
    promptsmith skill --check --config .promptsmith/skill-gate.json
    promptsmith skill --gate            -> prints the GitHub Actions
                                           workflow + pre-commit hook

A gate config is plain JSON — no new syntax to learn:

    {"min_score": 80, "paths": ["skills/"], "shallow": false}

`min_score` is the line every checked skill must clear (0-100, default
70 — the same good line `--fail` has always used). `paths` is the list
of skill files and folders the config checks when no path is given on
the command line. `shallow` takes only each folder's own SKILL.md.
`drift` lists installed copies of the PromptSmith skill the gate also
keeps fresh — every path is diffed against the fresh export, so a
stale vendored copy fails the gate the same way a weak skill does:

    {"min_score": 80, "paths": ["skills/"],
     "drift": ["skills/promptsmith/SKILL.md"]}

Leave `drift` out and the printed automation still guards the copy
`skill --out skills/` installs — `skills/promptsmith/SKILL.md` — so
the drift step is there from the first paste, no config needed. Pin
`"drift": []` (or pass `--no-drift` to `skill --gate`) to opt out.
The default lives only in the printed workflow and hook, where it is
reviewed before it is copied in: `skill --check --config` diffs
exactly the copies the config lists, never a surprise extra.

Grading and checking never write. The one exception is explicit:
`skill --gate --check --fix` re-exports every stale or missing guarded
copy in place, then re-runs the gate so the verdict describes the
state after the fix. Add `--dry-run` to preview that repair first —
every copy `--fix` would re-export is named, nothing is written, and
the verdict still describes the state as it stands. Add `--backup`
and every existing copy `--fix` overwrites is first kept beside it
as `<path>.bak` (the same naming `skill-enhance --in-place` uses),
so a hand-edited vendored copy is never lost to the repair; a
missing copy has nothing to back up. And `--restore` undoes that
repair: each guarded copy is put back byte-for-byte from its
`<path>.bak` (kept, not deleted, so the undo can be repeated or
inspected), then the gate re-runs — a restored hand edit will
usually drift again, and the verdict says so honestly. Add
`--dry-run` to preview the restore first. `skill-enhance` is
still the command that fixes a weak skill's content.
"""

import json
import os
import shlex

from .skill_check import GOOD_LINE

DEFAULT_MIN_SCORE = GOOD_LINE
CONFIG_KEYS = ("min_score", "paths", "shallow", "drift")
# Where `skill --out skills/` installs the exported skill — the copy
# the printed gate automation guards when no drift list is pinned.
DEFAULT_DRIFT_PATHS = ["skills/promptsmith/SKILL.md"]


def default_config():
    """The gate config with nothing pinned — the historical defaults.

    `drift` is None when unpinned: the printed automation then guards
    DEFAULT_DRIFT_PATHS, while an explicit [] opts out everywhere.
    """
    return {"min_score": DEFAULT_MIN_SCORE, "paths": [], "shallow": False,
            "drift": None}


def load_gate_config(path):
    """Read a gate config file, validating every field.

    Missing keys fall back to the defaults, so `{"min_score": 80}` is a
    complete config. Anything malformed raises ValueError with a plain
    message — a gate that silently misreads its own line would be worse
    than no gate at all.
    """
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except OSError as e:
        raise ValueError(f"can't read gate config {path}: {e}")
    except json.JSONDecodeError as e:
        raise ValueError(f"gate config {path} is not valid JSON: {e}")
    if not isinstance(raw, dict):
        raise ValueError(f"gate config {path} must be a JSON object, "
                         f"not {type(raw).__name__}")
    unknown = sorted(set(raw) - set(CONFIG_KEYS))
    if unknown:
        raise ValueError(f"gate config {path} has unknown key(s): "
                         f"{', '.join(unknown)}")
    config = default_config()
    if "min_score" in raw:
        score = raw["min_score"]
        if isinstance(score, bool) or not isinstance(score, int):
            raise ValueError("gate config min_score must be a whole "
                             f"number, not {score!r}")
        if not 0 <= score <= 100:
            raise ValueError("gate config min_score must be 0-100, "
                             f"not {score}")
        config["min_score"] = score
    if "paths" in raw:
        paths = raw["paths"]
        if (not isinstance(paths, list)
                or any(not isinstance(p, str) for p in paths)):
            raise ValueError("gate config paths must be a list of "
                             f"strings, not {paths!r}")
        config["paths"] = list(paths)
    if "shallow" in raw:
        if not isinstance(raw["shallow"], bool):
            raise ValueError("gate config shallow must be true or "
                             f"false, not {raw['shallow']!r}")
        config["shallow"] = raw["shallow"]
    if "drift" in raw:
        drift = raw["drift"]
        if (not isinstance(drift, list)
                or any(not isinstance(p, str) for p in drift)):
            raise ValueError("gate config drift must be a list of "
                             f"strings, not {drift!r}")
        config["drift"] = list(drift)
    return config


def gate_summary(summary, min_score):
    """The pass/fail verdict for a folder check at a given line.

    `summary` is a `check_folder` result; `below` lists the skills
    under the line (at the default 70 this is exactly `below_70`).
    An empty folder passes — there is nothing to fail it.
    """
    below = [r["file"] for r in summary["files"]
             if r["score"] < min_score]
    return {
        "min_score": min_score,
        "count": summary["count"],
        "average": summary["average"],
        "below": below,
        "passed": not below,
    }


def gate_payload(summary, min_score):
    """Machine-readable envelope: the folder report plus the verdict."""
    from .skill_check import check_folder_payload
    payload = check_folder_payload(summary)
    payload["gate"] = gate_summary(summary, min_score)
    return payload


def check_drift(paths):
    """Diff every installed skill in `paths` against the fresh export.

    One result per path — the `diff_skill` result plus an "error" key
    (None when the file read fine). A missing or unreadable copy is
    reported as drifted with its error, never a crash: a vendored copy
    the gate cannot read is a stale install, not a passing one.
    """
    from .skills import diff_skill
    results = []
    for path in paths:
        try:
            result = diff_skill(path)
        except FileNotFoundError:
            from .skills import _skill_version
            results.append({
                "path": path,
                "installed_version": None,
                "current_version": _skill_version(),
                "drifted": True,
                "added": [],
                "removed": [],
                "changed": [],
                "error": f"no skill file at {path}",
            })
            continue
        except (OSError, UnicodeDecodeError) as e:
            # Unreadable includes not-UTF-8: a corrupted vendored
            # copy is drift to repair (with --backup keeping its
            # exact bytes), never a crash.
            from .skills import _skill_version
            results.append({
                "path": path,
                "installed_version": None,
                "current_version": _skill_version(),
                "drifted": True,
                "added": [],
                "removed": [],
                "changed": [],
                "error": f"cannot read {path}: {e}",
            })
            continue
        result["error"] = None
        results.append(result)
    return results


def drift_summary(results):
    """The pass/fail verdict for a drift check.

    `drifted` lists the installed copies that differ from the fresh
    export; `errors` lists the ones that could not be read at all.
    An empty list passes — there is nothing to fail it.
    """
    drifted = [r["path"] for r in results if r["drifted"]]
    errors = [r["path"] for r in results if r.get("error")]
    return {
        "count": len(results),
        "drifted": drifted,
        "errors": errors,
        "passed": not drifted and not errors,
    }


def drift_payload(results):
    """Machine-readable envelope: the per-path drift results plus the
    verdict."""
    from .skills import skill_diff_payload
    payload = {
        "results": [skill_diff_payload(r) for r in results],
        "drift": drift_summary(results),
    }
    for entry, result in zip(payload["results"], results):
        if result.get("error"):
            entry["error"] = result["error"]
    return payload


def resolve_gate_drift(config_drift=None, cli_drift=(), no_drift=False):
    """The exact copies the printed gate guards, as one list.

    Unpinned (config_drift=None) guards DEFAULT_DRIFT_PATHS; a pinned
    list is used as-is (pinned [] opts out); --no-drift guards none;
    CLI copies join the base, deduplicated in order. This is the one
    rule both the printed automation and `skill --gate --check` use,
    so the local run and CI guard exactly the same copies.
    """
    if no_drift and cli_drift:
        raise ValueError("--drift and --no-drift disagree")
    if no_drift:
        return []
    paths = list(DEFAULT_DRIFT_PATHS) if config_drift is None \
        else list(config_drift)
    for path in cli_drift:
        if path not in paths:
            paths.append(path)
    return paths


def check_gate(config_drift=None, cli_drift=(), no_drift=False):
    """Run the gate's drift half now instead of printing its wiring.

    Diffs every guarded copy against the fresh export; a missing or
    unreadable copy counts as drifted with its error, never a crash.
    """
    paths = resolve_gate_drift(config_drift, cli_drift, no_drift)
    results = check_drift(paths)
    return {"paths": paths, "results": results,
            "summary": drift_summary(results)}


def fix_drift_detailed(paths, backup=False):
    """Re-export every stale or missing copy in `paths`, in place.

    In-sync copies are untouched (mtime included). Parents are
    created for a missing copy. A copy that cannot be written — a
    folder where a file belongs, a read-only path — lands in
    `fix_errors`, never a crash. With `backup`, an existing copy is
    first copied byte-for-byte to `<path>.bak`; if that backup
    cannot be written the copy is left alone and the failure lands
    in `fix_errors` — the repair never destroys the only copy of a
    hand-edited file. A missing copy has nothing to back up.
    Returns (fixed, fix_errors, backups).
    """
    from .skills import render_skill
    fixed, fix_errors, backups = [], [], []
    for result in check_drift(paths):
        if not result["drifted"]:
            continue
        path = result["path"]
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if backup and os.path.isfile(path):
                with open(path, "rb") as f:
                    previous = f.read()
                with open(path + ".bak", "wb") as f:
                    f.write(previous)
                backups.append(path + ".bak")
            with open(path, "w", encoding="utf-8") as f:
                f.write(render_skill())
        except OSError as e:
            fix_errors.append({"path": path, "error": str(e)})
            continue
        fixed.append(path)
    return fixed, fix_errors, backups


def fix_drift(paths):
    """Re-export stale or missing copies; (fixed, fix_errors).

    The long-standing two-value form, kept for existing callers —
    `fix_drift_detailed` is the same repair with the opt-in
    `.bak` backup of each overwritten copy.
    """
    fixed, fix_errors, _ = fix_drift_detailed(paths)
    return fixed, fix_errors


def fix_gate(config_drift=None, cli_drift=(), no_drift=False,
             backup=False):
    """Fix the gate's guarded copies, then re-run the gate.

    The returned check describes the state AFTER the fix, plus
    `fixed` (copies re-exported) and `fix_errors` (copies that
    could not be written, still drifted in the verdict). With
    `backup`, it also carries `backups` — the `.bak` file kept
    beside every existing copy the fix overwrote.
    """
    paths = resolve_gate_drift(config_drift, cli_drift, no_drift)
    fixed, fix_errors, backups = fix_drift_detailed(
        paths, backup=backup)
    check = check_gate(config_drift, cli_drift, no_drift)
    check["fixed"] = fixed
    check["fix_errors"] = fix_errors
    if backup:
        check["backups"] = backups
    return check


def gate_check_payload(check):
    """Machine-readable envelope for a `skill --gate --check` run."""
    payload = drift_payload(check["results"])
    envelope = {"ok": check["summary"]["passed"],
                "paths": check["paths"],
                "drifted": check["summary"]["drifted"],
                "errors": check["summary"]["errors"],
                "results": payload["results"],
                "drift": payload["drift"]}
    if "fixed" in check:
        envelope["fixed"] = check["fixed"]
        envelope["fix_errors"] = check["fix_errors"]
    if "backups" in check:
        envelope["backups"] = check["backups"]
    if "would_fix" in check:
        envelope["would_fix"] = check["would_fix"]
        envelope["dry_run"] = True
    if "would_backup" in check:
        envelope["would_backup"] = check["would_backup"]
    if "restored" in check:
        envelope["restored"] = check["restored"]
        envelope["restore_errors"] = check["restore_errors"]
    if "would_restore" in check:
        envelope["would_restore"] = check["would_restore"]
        envelope["restore_errors"] = check["restore_errors"]
        envelope["dry_run"] = True
    return envelope


def restore_drift(paths):
    """Put each guarded copy back from its `<path>.bak`, byte-for-byte.

    The undo for `--fix --backup`: the `.bak` is kept (never
    deleted), so the restore can be repeated or inspected. A copy
    already identical to its `.bak` is untouched. A missing `.bak`
    or an unwritable copy lands in `restore_errors`, never a
    crash — there is nothing safe to restore from. Returns
    (restored, restore_errors).
    """
    restored, restore_errors = [], []
    for path in paths:
        backup_path = path + ".bak"
        try:
            with open(backup_path, "rb") as f:
                previous = f.read()
            current = None
            if os.path.isfile(path):
                with open(path, "rb") as f:
                    current = f.read()
            if current == previous:
                continue
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(path, "wb") as f:
                f.write(previous)
        except FileNotFoundError:
            restore_errors.append({
                "path": path,
                "error": f"no backup at {backup_path} — nothing "
                         "to restore from (run --fix --backup "
                         "first, or the copy was never repaired)"})
            continue
        except OSError as e:
            restore_errors.append({"path": path, "error": str(e)})
            continue
        restored.append(path)
    return restored, restore_errors


def restore_gate(config_drift=None, cli_drift=(), no_drift=False):
    """Restore the gate's guarded copies, then re-run the gate.

    The returned check describes the state AFTER the restore, plus
    `restored` and `restore_errors`. A restored hand edit usually
    drifts from the fresh export again — the verdict reports that
    honestly instead of pretending the undo made the gate pass.
    """
    paths = resolve_gate_drift(config_drift, cli_drift, no_drift)
    restored, restore_errors = restore_drift(paths)
    check = check_gate(config_drift, cli_drift, no_drift)
    check["restored"] = restored
    check["restore_errors"] = restore_errors
    return check


def preview_restore_gate(config_drift=None, cli_drift=(),
                         no_drift=False):
    """What --restore would put back, without writing a byte.

    `would_restore` names every copy whose `.bak` differs from it;
    copies with no `.bak` land in `restore_errors` so the preview
    names the same blockers the real restore would hit.
    """
    paths = resolve_gate_drift(config_drift, cli_drift, no_drift)
    check = check_gate(config_drift, cli_drift, no_drift)
    would_restore, restore_errors = [], []
    for path in paths:
        backup_path = path + ".bak"
        try:
            with open(backup_path, "rb") as f:
                previous = f.read()
            current = None
            if os.path.isfile(path):
                with open(path, "rb") as f:
                    current = f.read()
        except FileNotFoundError:
            restore_errors.append({
                "path": path,
                "error": f"no backup at {backup_path} — nothing "
                         "to restore from (run --fix --backup "
                         "first, or the copy was never repaired)"})
            continue
        except OSError as e:
            restore_errors.append({"path": path, "error": str(e)})
            continue
        if current != previous:
            would_restore.append(path)
    check["would_restore"] = would_restore
    check["restore_errors"] = restore_errors
    check["dry_run"] = True
    return check


def preview_fix_gate(config_drift=None, cli_drift=(), no_drift=False,
                     backup=False):
    """What --fix would repair, without writing a byte.

    The check describes the state as it stands — a stale or missing
    copy still fails the gate — plus `would_fix`, the exact copies
    `--fix` would re-export, so the repair can be reviewed (or a CI
    job can report it) before anything on disk changes. With
    `backup`, it also carries `would_backup` — the `.bak` file
    each existing overwritten copy would be kept as (a missing
    copy would get none).
    """
    check = check_gate(config_drift, cli_drift, no_drift)
    check["would_fix"] = [r["path"] for r in check["results"]
                          if r["drifted"]]
    check["dry_run"] = True
    if backup:
        check["would_backup"] = [path + ".bak"
                                 for path in check["would_fix"]
                                 if os.path.isfile(path)]
    return check


def format_gate_preview(check):
    """What --fix would repair, then the gate verdict as it stands."""
    lines = [f"  {path}: would re-export (was stale or missing)"
             for path in check.get("would_fix", [])]
    lines += [f"  {path}: would keep the previous copy here"
              for path in check.get("would_backup", [])]
    if lines:
        lines.append("Dry run — nothing written. Re-run without "
                     "--dry-run to apply the fix.")
    lines.append(format_gate_check(check))
    return "\n".join(lines)


def format_gate_fix(check):
    """What --fix repaired (or could not), then the gate verdict."""
    lines = []
    for path in check.get("fixed", []):
        lines.append(f"  {path}: re-exported (was stale or missing)")
    for path in check.get("backups", []):
        lines.append(f"  {path}: previous copy kept here")
    for entry in check.get("fix_errors", []):
        lines.append(f"  {entry['path']}: could not fix — "
                     f"{entry['error']}")
    if lines:
        lines.append(format_gate_check(check))
        return "\n".join(lines)
    return format_gate_check(check)


def format_gate_restore_preview(check):
    """What --restore would put back, then the verdict as it stands."""
    lines = [f"  {path}: would restore from {path}.bak"
             for path in check.get("would_restore", [])]
    for entry in check.get("restore_errors", []):
        lines.append(f"  {entry['path']}: could not restore — "
                     f"{entry['error']}")
    if check.get("would_restore"):
        lines.append("Dry run — nothing written. Re-run without "
                     "--dry-run to apply the restore.")
    if lines:
        lines.append(format_gate_check(check))
        return "\n".join(lines)
    return format_gate_check(check)


def format_gate_restore(check):
    """What --restore put back (or could not), then the verdict."""
    lines = [f"  {path}: restored from {path}.bak"
             for path in check.get("restored", [])]
    for entry in check.get("restore_errors", []):
        lines.append(f"  {entry['path']}: could not restore — "
                     f"{entry['error']}")
    if lines:
        lines.append(format_gate_check(check))
        return "\n".join(lines)
    return format_gate_check(check)


def format_gate_check(check):
    """One line per guarded copy plus the Gate: PASS/FAIL verdict."""
    if not check["results"]:
        return ("No installed copies guarded — nothing to check.\n"
                "Gate: PASS")
    lines = []
    for r in check["results"]:
        if r.get("error"):
            lines.append(f"  {r['path']}: missing — {r['error']}")
        elif r["drifted"]:
            changed = (len(r["added"]) + len(r["removed"])
                       + len(r["changed"]))
            lines.append(
                f"  {r['path']}: drifted "
                f"(installed {r['installed_version']}, "
                f"current {r['current_version']}, "
                f"{changed} section(s) differ)")
        else:
            lines.append(f"  {r['path']}: in sync "
                         f"({r['current_version']})")
    verdict = "PASS" if check["summary"]["passed"] else "FAIL"
    lines.append(f"Gate: {verdict}")
    return "\n".join(lines)


def render_workflow(min_score, paths, drift=None):
    """A GitHub Actions workflow that gates a skills folder on push.

    Installs PromptSmith from the repo itself and runs the folder check
    with --fail, so a weak skill blocks the PR instead of shipping.
    `paths` is one command per path — a config with several folders
    gates each of them. A second step runs the same check with
    --summary and appends the Markdown to the run summary, so the
    result is readable without opening the log — `if: always()` so it
    posts even when the gate fails the run. A third step writes the
    same check as SARIF and uploads it with codeql-action/upload-sarif,
    so the findings show as code-scanning alerts on the skill files —
    also `if: always()`, and one file per path so several folders do
    not overwrite each other's report. A fourth step writes the same
    check as JUnit XML and publishes it with
    mikepenz/action-junit-report, so CI test viewers show each finding
    as a failed test case — also `if: always()`, one file per path,
    and that step needs `checks: write` permission on the workflow
    (or `annotate_only: true` for forks and read-only tokens).
    `drift` is one more step per installed copy: `skill --diff <path>
    --fail`, so a vendored PromptSmith skill that went stale since its
    install blocks the PR the same way a weak skill does — the fix is
    a reinstall (`skill --out DIR`), not a code change. `drift=None`
    (unpinned) guards DEFAULT_DRIFT_PATHS; an explicit [] prints no
    drift step at all.
    """
    if not paths:
        paths = ["skills/"]
    drift = list(DEFAULT_DRIFT_PATHS) if drift is None else list(drift)
    checks = "\n".join(
        f"      - run: promptsmith skill --check {shlex.quote(p)} --fail "
        f"--min-score {min_score} --annotations" for p in paths)
    drift_steps = "\n".join(
        f"      - run: promptsmith skill --diff {shlex.quote(p)} --fail" for p in drift)
    summaries = "\n".join(
        f"      - run: promptsmith skill --check {shlex.quote(p)} --summary "
        f"--min-score {min_score} >> $GITHUB_STEP_SUMMARY\n"
        f"        if: always()" for p in paths)
    sarif_steps = []
    for i, p in enumerate(paths):
        # One file per path — several paths must not overwrite each
        # other's report before the upload step reads it.
        filename = ("promptsmith-sarif.json" if len(paths) == 1
                    else f"promptsmith-sarif-{i}.json")
        sarif_steps.append(
            f"      - run: promptsmith skill --check {shlex.quote(p)} --sarif "
            f"--min-score {min_score} > {filename}\n"
            f"        if: always()\n"
            f"      - uses: github/codeql-action/upload-sarif@v3\n"
            f"        if: always()\n"
            f"        with:\n"
            f"          sarif_file: {filename}")
    sarifs = "\n".join(sarif_steps)
    junit_steps = []
    for i, p in enumerate(paths):
        # One file per path — same reason as the SARIF files above.
        filename = ("promptsmith-junit.xml" if len(paths) == 1
                    else f"promptsmith-junit-{i}.xml")
        junit_steps.append(
            f"      - run: promptsmith skill --check {shlex.quote(p)} --junit "
            f"--min-score {min_score} > {filename}\n"
            f"        if: always()\n"
            f"      - uses: mikepenz/action-junit-report@v6\n"
            f"        if: always()\n"
            f"        with:\n"
            f"          report_paths: '{filename}'")
    junits = "\n".join(junit_steps)
    drift_comment = (
        "# --diff checks each vendored PromptSmith skill against the "
        "fresh\n"
        "# export, so a stale install blocks the run the same way a "
        "weak\n"
        "# skill does.\n" if drift_steps else ""
    )
    drift_block = f"{drift_steps}\n" if drift_steps else ""
    return (
        "# Skill gate — generated by `promptsmith skill --gate`.\n"
        "# Copy this file to .github/workflows/skill-gate.yml in the\n"
        "# repo that holds your skills. It fails the run when any\n"
        f"# skill scores below {min_score}, and --annotations puts\n"
        "# each finding inline on the pull request, on the skill\n"
        "# file it belongs to. --summary appends the same check as\n"
        "# Markdown to the run summary, so the result reads without\n"
        "# opening the log. --sarif writes the same check as a SARIF\n"
        "# report and uploads it, so the findings show as code-\n"
        "# scanning alerts on the skill files. --junit writes the\n"
        "# same check as a JUnit XML report and publishes it, so CI\n"
        "# test viewers show each finding as a failed test case —\n"
        "# that step needs `checks: write` permission on the\n"
        "# workflow (or annotate_only: true for forks).\n"
        "name: skill-gate\n\n"
        "on:\n"
        "  push:\n"
        "    paths:\n"
        "      - '**/SKILL.md'\n"
        "  pull_request:\n"
        "    paths:\n"
        "      - '**/SKILL.md'\n\n"
        "jobs:\n"
        "  skill-gate:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - uses: actions/checkout@v4\n"
        "      - uses: actions/setup-python@v5\n"
        "        with:\n"
        "          python-version: '3.12'\n"
        "      - run: pip install .\n"
        f"{checks}\n"
        f"{drift_comment}{drift_block}"
        f"{summaries}\n"
        f"{sarifs}\n"
        f"{junits}\n"
    )


def render_precommit_hook(min_score, paths, drift=None):
    """A pre-commit hook that gates the same folders before a commit.

    Install with: copy the printed text to .git/hooks/pre-commit and
    `chmod +x` it. It only runs when a SKILL.md is staged, so unrelated
    commits stay fast. `drift` adds one `skill --diff <path> --fail`
    line per installed copy, so a stale vendored skill blocks the
    commit the same way a weak skill does. `drift=None` (unpinned)
    guards DEFAULT_DRIFT_PATHS; an explicit [] prints no drift line.
    """
    if not paths:
        paths = ["skills/"]
    drift = list(DEFAULT_DRIFT_PATHS) if drift is None else list(drift)
    checks = "\n".join(
        f"  promptsmith skill --check {shlex.quote(p)} --fail "
        f"--min-score {min_score} || exit 1" for p in paths)
    drift_lines = "\n".join(
        f"  promptsmith skill --diff {shlex.quote(p)} --fail || exit 1" for p in drift)
    body = checks + (f"\n{drift_lines}" if drift_lines else "")
    return (
        "#!/bin/sh\n"
        "# Skill gate — generated by `promptsmith skill --gate`.\n"
        "# Blocks the commit when a staged skill scores below "
        f"{min_score}.\n"
        "if git diff --cached --name-only | grep -q 'SKILL.md$'; then\n"
        f"{body}\n"
        "fi\n"
    )
