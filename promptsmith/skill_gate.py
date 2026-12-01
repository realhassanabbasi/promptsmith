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

Nothing here writes or rewrites a skill — the gate only grades and
reports. `skill-enhance` is still the command that fixes what it finds.
"""

import json

from .skill_check import GOOD_LINE

DEFAULT_MIN_SCORE = GOOD_LINE
CONFIG_KEYS = ("min_score", "paths", "shallow")


def default_config():
    """The gate config with nothing pinned — the historical defaults."""
    return {"min_score": DEFAULT_MIN_SCORE, "paths": [], "shallow": False}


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


def render_workflow(min_score, paths):
    """A GitHub Actions workflow that gates a skills folder on push.

    Installs PromptSmith from the repo itself and runs the folder check
    with --fail, so a weak skill blocks the PR instead of shipping.
    `paths` is one command per path — a config with several folders
    gates each of them. A second step runs the same check with
    --summary and appends the Markdown to the run summary, so the
    result is readable without opening the log — `if: always()` so it
    posts even when the gate fails the run.
    """
    if not paths:
        paths = ["skills/"]
    checks = "\n".join(
        f"      - run: promptsmith skill --check {p} --fail "
        f"--min-score {min_score} --annotations" for p in paths)
    summaries = "\n".join(
        f"      - run: promptsmith skill --check {p} --summary "
        f"--min-score {min_score} >> $GITHUB_STEP_SUMMARY\n"
        f"        if: always()" for p in paths)
    return (
        "# Skill gate — generated by `promptsmith skill --gate`.\n"
        "# Copy this file to .github/workflows/skill-gate.yml in the\n"
        "# repo that holds your skills. It fails the run when any\n"
        f"# skill scores below {min_score}, and --annotations puts\n"
        "# each finding inline on the pull request, on the skill\n"
        "# file it belongs to. --summary appends the same check as\n"
        "# Markdown to the run summary, so the result reads without\n"
        "# opening the log.\n"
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
        f"{summaries}\n"
    )


def render_precommit_hook(min_score, paths):
    """A pre-commit hook that gates the same folders before a commit.

    Install with: copy the printed text to .git/hooks/pre-commit and
    `chmod +x` it. It only runs when a SKILL.md is staged, so unrelated
    commits stay fast.
    """
    if not paths:
        paths = ["skills/"]
    checks = "\n".join(
        f"  promptsmith skill --check {p} --fail "
        f"--min-score {min_score} || exit 1" for p in paths)
    return (
        "#!/bin/sh\n"
        "# Skill gate — generated by `promptsmith skill --gate`.\n"
        "# Blocks the commit when a staged skill scores below "
        f"{min_score}.\n"
        "if git diff --cached --name-only | grep -q 'SKILL.md$'; then\n"
        f"{checks}\n"
        "fi\n"
    )
