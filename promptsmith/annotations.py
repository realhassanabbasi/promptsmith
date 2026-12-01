"""GitHub annotations — `skill --check` findings as workflow commands.

A folder check prints a table a human reads; in CI nobody reads the
table — the weak skill ships anyway. `--annotations` prints the same
findings as GitHub workflow commands, so each one shows inline on the
pull request, on the skill file it belongs to:

    ::warning file=skills/weak-one/SKILL.md,title=promptsmith: weak-one 41/100 (weak) — weakest: instructions::No frontmatter — the skill will not load in Claude Code.

A skill below the pass line is an `::error`, one above it but still
imperfect is a `::warning`; a skill at 100/100 prints nothing — there
is nothing to point at.

No `line=` is emitted on purpose: the rubric's "Vague line N" numbers
count lines in the skill body (after the frontmatter block), not lines
in the file, so a line number here would point at the wrong line.
GitHub still attaches the annotation to the file, which is the part a
reviewer needs.

    promptsmith skill --check skills/ --annotations
    promptsmith skill --check one/SKILL.md --annotations --fail
    promptsmith skill --check --config skill-gate.json --annotations

`skill --gate` prints a workflow that already passes --annotations,
so the gate's PRs carry the findings without any extra step.

With `--json` the lines are not printed — they go in the payload's
"annotations" key instead, so stdout stays pure JSON for dashboards.
"""

import os

# GitHub workflow-command escaping (docs.github.com/en/actions/reference/
# workflow-commands-for-github-actions): %, CR and LF in every value;
# : and , too, inside a property value — they separate properties.
_DATA_ESCAPES = (("%", "%25"), ("\r", "%0D"), ("\n", "%0A"))
_PROP_ESCAPES = _DATA_ESCAPES + ((":", "%3A"), (",", "%2C"))


def _escape(text, escapes):
    for old, new in escapes:
        text = text.replace(old, new)
    return text


def escape_data(text):
    """Escape a workflow-command message (the part after `::`)."""
    return _escape(str(text), _DATA_ESCAPES)


def escape_property(text):
    """Escape a workflow-command property value (`file=`, `title=`)."""
    return _escape(str(text), _PROP_ESCAPES)


def annotation_lines(result, path, min_score):
    """One workflow-command line per finding in a check result.

    `result` is a `check_skill_file` dict (file, score, grade, parts,
    findings, weakest); `path` is the skill's path as it appears in
    the repo, so the annotation lands on the right file. Returns a
    list of strings, each one a complete `::warning`/`::error` line.
    A perfect skill returns [] — nothing to annotate.
    """
    findings = result.get("findings") or []
    if result["score"] >= 100:
        # Perfect on the rubric — nothing to point at. (The references
        # scorer leaves one informational finding even at 100 when a
        # skill mentions no files; that is not a defect.)
        return []
    if not findings:
        return []
    level = "error" if result["score"] < min_score else "warning"
    title = (f"promptsmith: {os.path.basename(path)} "
             f"{result['score']}/100 ({result['grade']}) — "
             f"weakest: {result['weakest']}")
    return [
        f"::{level} file={escape_property(path)},"
        f"title={escape_property(title)}::{escape_data(finding)}"
        for finding in findings
    ]


def annotations_for_folder(summary, folder, min_score):
    """Annotation lines for every skill in a `check_folder` summary.

    Each result's file is relative to the folder it was checked under,
    so the path is rejoined here — `skills/weak-one/SKILL.md` — the
    path the PR actually shows.
    """
    lines = []
    for result in summary["files"]:
        lines.extend(annotation_lines(
            result, os.path.join(folder, result["file"]), min_score))
    return lines


def annotations_for_file(result, path, min_score):
    """Annotation lines for one checked skill file, at its given path."""
    return annotation_lines(result, path, min_score)


def annotations_for_config(payloads, paths, min_score):
    """Annotation lines for a `--config` run's payloads, in path order.

    `payloads` are the per-path results `_cmd_skill_check_config`
    collects (folder payloads from `gate_payload`, single-file dicts
    from `check_skill_file`); `paths` are the config's paths in the
    same order. A folder payload's files are relative to its folder,
    a single-file payload's `file` is just its basename — so the
    config path is rejoined for folders and used as-is for files.
    """
    lines = []
    for payload, path in zip(payloads, paths):
        if "files" in payload:
            for p in payload["files"]:
                lines.extend(annotation_lines(
                    {"file": p["file"], "score": p["score"],
                     "grade": p["grade"], "parts": p["parts"],
                     "findings": p["findings"], "weakest": p["weakest"]},
                    os.path.join(path, p["file"]), min_score))
        else:
            lines.extend(annotation_lines(payload, path, min_score))
    return lines
