"""SARIF report — `skill --check` findings as a SARIF 2.1.0 document.

A failing gate tells you *that* a skill is weak, `--annotations` tells
you *where* inline on the PR, `--summary` tells you *what* in the PR
body. None of them puts the findings where a reviewer triages code
quality — GitHub code scanning. `--sarif` prints the same check as a
SARIF report, so the findings show on the skill files natively:

    promptsmith skill --check skills/ --sarif > promptsmith-sarif.json

Upload it with the codeql-action/upload-sarif step the workflow
`skill --gate` prints, and every finding appears as a code-scanning
alert on the skill file it belongs to. With `--json` the document
goes in the payload's "sarif" key instead of stdout, so dashboards
still get pure JSON.

One rule per rubric part (frontmatter, instructions, examples,
workflow, references, constraints), one result per finding, with the
level taken from the finding's part score: below the pass line is an
`error`, below 90 a `warning`, the rest a `note`. A skill at 100/100
produces no results — there is nothing to point at. (The references
scorer leaves one informational finding even at 100 when a skill
mentions no files; that is not a defect.)

No `region` is emitted on purpose — the same reason as annotations:
the rubric's "Vague line N" numbers count lines in the skill body
(after the frontmatter block), not lines in the file, so a line
number here would point at the wrong line. A result still carries
its file, which is the part code scanning needs; a finding without a
file line is valid SARIF.

`--sarif` owns stdout: without `--json` it prints ONLY the SARIF
document, no grade table — the table would corrupt the file the
scanner reads. Combine it with `--annotations` or `--summary` only
under `--json`, where all three live in the payload. `--fail` still
exits 1 below the line.
"""

import os

SARIF_VERSION = "2.1.0"
SARIF_SCHEMA = "https://json.schemastore.org/sarif-2.1.0.json"
TOOL_NAME = "PromptSmith"
TOOL_URI = "https://github.com/realhassanabbasi/promptsmith"
PARTS = ("frontmatter", "instructions", "examples",
         "workflow", "references", "constraints")

_RULE_TEXT = {
    "frontmatter": (
        "Frontmatter is present and specific",
        "The --- block exists, names the skill, and carries one specific "
        "description sentence — without it the skill will not load."),
    "instructions": (
        "Instructions are numbered, imperative steps",
        "The skill tells the agent what to do in numbered steps with "
        "imperative verbs, in enough words to follow, without vague "
        "filler lines."),
    "examples": (
        "Examples show real input and output",
        "The skill shows at least one real input -> output pair with "
        "concrete detail — a number, a name, a file — not a placeholder."),
    "workflow": (
        "Workflow has ordered steps, a decision point, a stuck rule",
        "The skill numbers its steps, says what to do when a step "
        "branches, and says what to do when a step fails."),
    "references": (
        "Referenced files exist",
        "Every file path the skill mentions exists next to it — a broken "
        "reference sends the agent to a file that is not there."),
    "constraints": (
        "Constraints are explicit",
        "The skill states what it must and must not do — at least two "
        "explicit rules, not a vague promise."),
}


def level_for_part(part_score, min_score):
    """The SARIF level for a finding in a part scoring `part_score`.

    Below the pass line the team pinned is an error; a part that
    passes but is still short of 90 is a warning; the rest is a note.
    """
    if part_score < min_score:
        return "error"
    if part_score < 90:
        return "warning"
    return "note"


def _rules():
    """The six rubric parts as SARIF rules, one per part."""
    rules = []
    for part in PARTS:
        short, full = _RULE_TEXT[part]
        rules.append({
            "id": f"promptsmith-{part}",
            "name": part,
            "shortDescription": {"text": short},
            "fullDescription": {"text": full},
            "help": {"text": "Fix with `promptsmith skill-enhance "
                             "<file>` — it rewrites the weak part and "
                             "leaves the original untouched."},
            "defaultConfiguration": {"level": "warning"},
        })
    return rules


def _tagged(result):
    """A result's findings tagged by part, in rubric order.

    Check results carry "tagged_findings" (see skill_check); a
    hand-built result without them falls back to the weakest part —
    the tag is approximate there, never invented per finding.
    """
    tagged = result.get("tagged_findings")
    if tagged:
        return tagged
    return [{"part": result["weakest"], "finding": finding}
            for finding in result.get("findings") or []]


def _results(entries, min_score):
    """SARIF results for (result, path) pairs, in the order given.

    `entries` is a list of (check-result dict, repo path) tuples. A
    skill at 100/100 contributes nothing — nothing to point at.
    """
    results = []
    for result, path in entries:
        if result["score"] >= 100:
            continue
        for tagged in _tagged(result):
            part = tagged["part"]
            results.append({
                "ruleId": f"promptsmith-{part}",
                "level": level_for_part(result["parts"][part], min_score),
                "message": {"text": tagged["finding"]},
                "locations": [{
                    "physicalLocation": {
                        "artifactLocation": {"uri": path},
                    },
                }],
            })
    return results


def _document(results, passed, min_score, version):
    """The SARIF 2.1.0 envelope around a results list."""
    return {
        "$schema": SARIF_SCHEMA,
        "version": SARIF_VERSION,
        "runs": [{
            "tool": {
                "driver": {
                    "name": TOOL_NAME,
                    "version": version,
                    "semanticVersion": version,
                    "informationUri": TOOL_URI,
                    "rules": _rules(),
                },
            },
            "results": results,
            "properties": {
                "minScore": min_score,
                "passed": passed,
            },
        }],
    }


def sarif_for_file(result, path, min_score, version):
    """A SARIF document for one checked skill file, at its given path."""
    results = _results([(result, path)], min_score)
    return _document(results, result["score"] >= min_score,
                     min_score, version)


def sarif_for_folder(summary, folder, min_score, version):
    """A SARIF document for every skill in a `check_folder` summary.

    Each result's file is relative to the folder it was checked under,
    so the path is rejoined here — `skills/weak-one/SKILL.md` — the
    path code scanning shows.
    """
    entries = [(result, os.path.join(folder, result["file"]))
               for result in summary["files"]]
    results = _results(entries, min_score)
    passed = all(r["score"] >= min_score for r in summary["files"])
    return _document(results, passed, min_score, version)


def sarif_for_config(payloads, paths, min_score, version):
    """A SARIF document for a `--config` run's payloads, in path order.

    `payloads` are the per-path results `_cmd_skill_check_config`
    collects (folder payloads from `gate_payload`, single-file dicts
    from `check_skill_file`); `paths` are the config's paths in the
    same order. A folder payload's files are relative to its folder,
    a single-file payload's `file` is just its basename — so the
    config path is rejoined for folders and used as-is for files.
    """
    entries = []
    passed = True
    for payload, path in zip(payloads, paths):
        if "files" in payload:
            for result in payload["files"]:
                entries.append((result,
                                os.path.join(path, result["file"])))
                if result["score"] < min_score:
                    passed = False
        else:
            entries.append((payload, path))
            if payload["score"] < min_score:
                passed = False
    results = _results(entries, min_score)
    return _document(results, passed, min_score, version)
