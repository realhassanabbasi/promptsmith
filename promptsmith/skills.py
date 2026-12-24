"""Agent skill export: package PromptSmith's rubric AND its improvement loop.

Agent skills (Claude Code, Codex, Cursor) are small SKILL.md instruction
packs. This module renders one from PromptSmith's REAL scoring, comparison
and enhancement pipeline — nothing invented, nothing hardcoded twice.

It also grades its own output: `check_skill()` scores the rendered skill
on the same 6-part rubric `skill-enhance` applies to any SKILL.md, and
`enhance_own_skill()` runs the skill-enhancer over the render. The skill
PromptSmith exports should pass the rubric PromptSmith teaches.
"""

import os

from . import scorer
from .enhancer import FORMATS, REQUIREMENTS, ROLES
from .improve import improve_prompt, what_improved
from .skill_enhance import enhance_skill, grade as skill_grade, score_skill

SKILL_NAME = "promptsmith"

# The worked example is produced by the real improve() pipeline at render
# time, so the skill always shows genuine output, never a mockup.
EXAMPLE_ROUGH = "help me write an essay about climate change"


def _skill_version():
    """The tool's own version, stamped into the exported skill's
    frontmatter — imported lazily because __init__ imports this module
    before __version__ is defined."""
    from . import __version__

    return __version__


def _split_sections(text):
    """Split a SKILL.md into {heading: body} on its `## ` headings.

    Text before the first heading is kept under "" so a missing or
    renamed heading still shows up as a change, not a silent drop.
    """
    sections = {"": []}
    current = ""
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
        else:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def _without_version_line(text):
    """The render with its `version:` frontmatter line removed.

    The version stamp is already compared on its own — leaving it in
    the section text would report every version bump as a phantom
    change to the pre-heading section.
    """
    lines = []
    for line in text.splitlines():
        if line.startswith("version:"):
            continue
        lines.append(line)
    return "\n".join(lines)


def _installed_version(text):
    """The `version:` line from a skill's frontmatter, or None."""
    if not text.startswith("---\n"):
        return None
    frontmatter = text.split("---", 2)[1]
    for line in frontmatter.splitlines():
        if line.startswith("version:"):
            return line.split(":", 1)[1].strip() or None
    return None


def diff_skill(path, name=SKILL_NAME):
    """Diff an installed SKILL.md against the fresh export.

    Skills are installed once and go stale as the tool moves on — the
    version stamp and the section-by-section diff name exactly what
    changed since the install, so a stale copy is caught before it
    ships. Returns {"path", "installed_version", "current_version",
    "drifted", "added", "removed", "changed"} where added/removed/
    changed are sorted heading lists. Raises FileNotFoundError when
    the installed file is missing — a missing skill is not "in sync".
    """
    with open(path, encoding="utf-8") as f:
        installed = f.read()
    fresh = render_skill(name)
    installed_sections = _split_sections(_without_version_line(installed))
    fresh_sections = _split_sections(_without_version_line(fresh))
    added = sorted(h for h in fresh_sections if h not in installed_sections)
    removed = sorted(h for h in installed_sections if h not in fresh_sections)
    changed = sorted(
        h for h in fresh_sections
        if h in installed_sections and fresh_sections[h] != installed_sections[h]
    )
    installed_version = _installed_version(installed)
    current_version = _skill_version()
    drifted = bool(
        added or removed or changed or installed_version != current_version
    )
    return {
        "path": path,
        "installed_version": installed_version,
        "current_version": current_version,
        "drifted": drifted,
        "added": added,
        "removed": removed,
        "changed": changed,
    }


def skill_diff_payload(result):
    """Machine-readable envelope for a skill-drift result."""
    return {
        "path": result["path"],
        "installed_version": result["installed_version"],
        "current_version": result["current_version"],
        "drifted": result["drifted"],
        "added": result["added"],
        "removed": result["removed"],
        "changed": result["changed"],
    }


def _checks_section():
    return (
        "## The 5 checks (20 points each, 100 total)\n\n"
        "Score any prompt with these before writing the final version:\n\n"
        "1. **Clarity** — does the prompt open with a clear action verb? "
        "(`write`, `explain`, `analyze`, `compare`, `summarize`, `create`, "
        "`generate`, `draft`, `list`, `describe`, `teach`, `debug`, `design`…). "
        "Verb first = full marks; verb buried = partial; no action = near zero.\n\n"
        "2. **Context** — is there background for the model to work with? "
        "Roughly: 40+ words full marks, 20+ strong, 10+ partial, under 10 "
        "means 'add 2–3 sentences of background: who it's for, what you tried'.\n\n"
        "3. **Specificity** — concrete details: numbers, names, versions, "
        "and connector words (`for`, `about`, `using`, `with`, `in`) that "
        "tie the task to something real.\n\n"
        "4. **Output format** — state what the answer should look like: "
        "`bullets`, `table`, `list`, `code`, `json`, `steps`, `examples`, "
        "`summary`, `outline`. No format hint = near zero.\n\n"
        "5. **Guardrails** — at least one: tone, length limit, or an honesty "
        "rule like 'if unsure, say so instead of guessing'.\n\n"
        "Grades: 85+ excellent · 70+ good · 50+ okay · below 50 weak.\n"
    )


def _roles_section():
    lines = ["## Intent roles", "", "Pick the role that matches the task, then enforce its format:"]
    for intent in sorted(ROLES):
        reqs = REQUIREMENTS.get(intent, "").replace("\n", " ")
        lines.append(f"\n### {intent}")
        lines.append(f"Role: {ROLES[intent]}")
        lines.append(f"Format: {FORMATS.get(intent, '')}")
        if reqs:
            lines.append(f"Requirements: {reqs}")
    # scorer-grade bands come from the real grade() thresholds
    lines.append("\n### Low confidence rule")
    lines.append(
        "If you are not sure which intent fits, fall back to the generic "
        "`chat` role and answer directly. A confident wrong guess is worse "
        "than an honest generic answer."
    )
    return "\n".join(lines) + "\n"


def _workflow_section():
    return (
        "## The improvement loop\n\n"
        "Scoring alone is not the point. Run every prompt through this loop:\n\n"
        "1. **Score the draft** with the 5 checks above. Write down every "
        "check below full marks — that list is your repair plan.\n\n"
        "2. **Rebuild in one pass**: intent role → Task → Context "
        "(2–3 sentences) → Requirements → Output format → Guardrail "
        "('say when unsure'). Fix the weak checks first; do not rewrite "
        "the checks that already score full marks.\n\n"
        "3. **Prove it got better**: score the rebuild on the same 5 checks "
        "and demand a positive margin (rebuilt − draft, in points). If the "
        "margin is zero or negative, do not ship it — fix the single check "
        "with the biggest gap and re-score. A rewrite that only *looks* "
        "better but scores the same is a wasted rewrite.\n\n"
        "3b. **Inspect the rewrite**: diff the draft against the rebuild "
        "word by word. The changed words should map to the weak checks from "
        "step 1 — if untouched checks also changed, the rewrite added noise "
        "instead of focus.\n\n"
        "4. **Keep the good ones**: save named prompts with version history. "
        "Every re-save keeps the before→after scores on the record, so the "
        "version list is a scoreboard: last score, best score, and the "
        "improvement (Δ) since the first version.\n\n"
        "5. **Track over time**: log scores for repeated prompts and watch "
        "the trend — improving, steady, or slipping. A slipping prompt "
        "means the task drifted; rebuild it. `batch --log` logs a whole "
        "file at once, so a bulk run feeds the same trends as single "
        "`score --log` runs.\n\n"
        "6. **Guard the library**: re-score every saved prompt against the "
        "best score it ever recorded. A negative delta means the prompt "
        "regressed — re-pass it (rebuild, prove, re-save) before shipping. "
        "Run the guard in CI so regressions block automatically.\n\n"
        "With the PromptSmith CLI installed, start with `init` (a project folder with two worked demo prompts), then the loop maps to commands: "
        "`score` → `improve` → `compare` (+`diff` for the word changes) → "
        "`save` / `library` (list with `--tags` to filter by tag; `tags` "
        "lists every tag with its counts, so you filter by a tag that "
        "exists instead of guessing one; re-saving "
        "an exact duplicate is refused unless `--force` is given — a "
        "duplicate adds no information) → `report` → "
        "`stats` (the whole picture: totals across history and library; "
        "`--tags` scopes it to one tag, history runs counting when their "
        "prompt text matches a tagged saved version) → "
        "`check` (the regression guard; `--tags` scopes it to one tag, so CI can guard just the production prompts) → "
        "`audit` (the library health check — the same prompt saved under "
        "two names, keepers whose best version is still weak, names with "
        "no tags, prompts never run through `--improve`; `--fail` exits 1 "
        "in CI) → "
        "`doctor` (the folder-integrity check — corrupt or half-written "
        "lines in the score-history and library files in the project's "
        ".promptsmith folder, stray files in the folder; `--fix` drops "
        "the bad lines after writing "
        "a `.bak` backup, `--fail` exits 1 in CI) → "
        "`skill-enhance` (score and rewrite a SKILL.md part by part — "
        "frontmatter, instructions, examples, workflow, file references, "
        "constraints; `--dry-run` previews it, the default writes "
        "the enhanced skill next to the original and leaves the original "
        "untouched, "
        "`--in-place` overwrites only after a `.bak` backup; a weak skill "
        "that cannot prove a gain stays as it is) → "
        "`skill --check` with a folder grades the whole collection the same way, read-only, before it ships; a gate config pins the pass line and the folders to check, and `skill --gate` prints the workflow and pre-commit hook that enforce it in CI) → "
        "`refresh` (re-run the enhancer over every saved prompt — a rebuild "
        "that beats the recorded best is saved as a new version, "
        "`--dry-run` previews it; the library upgrades itself instead of "
        "going stale) → "
        "`prune` (keep only the best N versions of every saved name and "
        "drop history records older than 30 days — `--dry-run` previews "
        "it, `--keep 1` keeps just the best; refresh grows the library, "
        "prune keeps it lean) → "
        "`rollback` (restore any saved version as a new one — history is never rewritten) → "
        "`search` (find a saved prompt by word or tag before rebuilding it) → "
        "`delete` (remove a prompt or one version — the rest keeps its "
        "numbers) → "
        "`rename` (give a saved prompt a better name — every version moves, "
        "numbers kept, never merged onto an existing name) → "
        "`export` (share the library as Markdown or JSON; `--tags` shares "
        "only the tagged versions) → "
        "`import` (bring a shared JSON export back in — duplicates skipped, "
        "scores preserved). "
        "Measure the prompt's token load with `tokens` and budget its API "
        "cost with `cost` before shipping. "
        "The workflow above works without the tool too.\n\n"
        "The skill grades itself too: `skill --check` scores this exported "
        "skill on the same 6-part rubric `skill-enhance` uses (frontmatter, "
        "instructions, examples, workflow, references, constraints) and "
        "names every weak part — if this skill ever scores below 70, fix "
        "the finding before installing it. Pass a folder to `skill --check` "
        "and it grades every skill under it the same way — one table, "
        "folder average, weakest and best — so a whole skills collection "
        "is checked before it ships. `--fail` exits 1 in CI when the "
        "score is below 70, and `--enhance` prints or installs the "
        "improved version. Pin the pass line in a gate config and let CI "
        "enforce it: `skill --check` takes a minimum score and a list of "
        "folders from a config file, and `skill --gate` prints the "
        "ready-to-paste workflow and pre-commit hook that run the check "
        "on every push. In CI, `--annotations` prints GitHub "
        "`::warning`/`::error` lines for every finding, so each weak "
        "part shows inline on the pull request next to the skill file "
        "it belongs to, and `--summary` prints the same check as "
        "Markdown — a score table, the weakest skills and their top "
        "findings — ready to paste into a PR body; the workflow "
        "`skill --gate` prints appends it to the run summary itself. "
        "And `--sarif` prints the same check as a SARIF 2.1.0 report "
        "— one rule per rubric part, one result per finding — so "
        "GitHub code scanning shows each finding on the skill file it "
        "belongs to; the workflow `skill --gate` prints uploads it "
        "with the codeql-action/upload-sarif step. And `--junit` "
        "prints the same check as a JUnit XML report — one test suite "
        "per skill file, one test case per rubric part, each finding "
        "a failure — so CI test viewers show each finding as a failed "
        "test case; the workflow `skill --gate` prints publishes it "
        "with the mikepenz/action-junit-report step. "
        "And `skill --diff PATH` compares an installed skill against "
        "the fresh export — added, removed and changed sections, plus "
        "the version stamp — so a stale install is caught before it "
        "ships; pass `--fail` and it exits 1 when the installed copy "
        "drifted, so CI can block on it. A gate config can list "
        "installed copies under `drift`, and `skill --check --config` "
        "diffs each one as part of the gate — a stale vendored copy "
        "fails the gate the same way a weak skill does — and "
        "`skill --gate` prints the `skill --diff <path> --fail` step "
        "for each one in the workflow and the pre-commit hook, so the "
        "drift check runs on every push. With no config at all, "
        "`skill --gate` still prints that step for the default "
        "installed copy (the promptsmith folder under your skills "
        "folder), so a stale "
        "vendored skill is caught from the first paste — pin "
        "`\"drift\": []` in the config, or pass `--no-drift`, to "
        "opt out. Guard extra copies without a config by repeating "
        "`--drift <path>` on `skill --gate` — each one joins the "
        "default copy in the printed workflow and hook. The same "
        "flag on `skill --check` diffs each named copy against the "
        "fresh export right now — a stale copy fails `--fail` the "
        "same way a weak skill does, so the local check and the "
        "printed CI gate guard exactly the same copies. And "
        "`skill --gate --check` runs that gate locally in one "
        "command — config folders graded, every guarded copy "
        "diffed, exit 1 on a weak skill or a stale or missing "
        "copy — so you can prove the gate passes before CI does. "
        "Add `--fix` and it re-exports every stale or missing "
        "guarded copy in place, then re-runs the gate, so the "
        "verdict describes the state after the repair — and add "
        "`--dry-run` to preview that repair first: every copy "
        "`--fix` would re-export is named, nothing is written. "
        "Add `--backup` and each existing copy the fix overwrites "
        "is kept beside it with a `.bak` suffix first, so local "
        "edits to a vendored copy survive the repair. And "
        "`skill --gate --check --restore` undoes that repair: "
        "each guarded copy is put back byte-for-byte from its "
        "`.bak` (kept, not deleted), `--dry-run` previews it, "
        "and the gate verdict then describes the restored state "
        "honestly — a restored hand edit usually drifts again.\n"
    )


def _example_section():
    result = improve_prompt(EXAMPLE_ROUGH)
    top = what_improved(result["deltas"], top=3)
    gains = ", ".join(f"{check} +{delta}" for check, delta in top)
    return (
        "## Worked example (real output)\n\n"
        f'Input: "{EXAMPLE_ROUGH}"\n\n'
        f"Output: scored {result['before']['score']}/100 ({scorer.grade(result['before']['score'])}) → "
        f"improved {result['after']['score']}/100 ({scorer.grade(result['after']['score'])}), "
        f"margin +{result['margin']} points, intent `{result['intent']}` "
        f"(confidence {result['confidence']}).\n\n"
        f"Biggest gains: {gains}.\n\n"
        "```\n" + result["enhanced"] + "\n```\n"
    )


def render_skill(name=SKILL_NAME):
    """Render the skill as SKILL.md markdown text."""
    frontmatter = (
        "---\n"
        f"name: {name}\n"
        f"version: {_skill_version()}\n"
        "description: Score prompts 0-100, then run the improvement loop — "
        "rebuild, prove the gain, version the result — on a 5-check rubric "
        "(clarity, context, specificity, format, guardrails) with "
        "intent-specific roles.\n"
        "---\n"
    )
    body = (
        "\n# PromptSmith — prompt engineering skill\n\n"
        "Use this skill whenever you write or improve a prompt for an LLM. "
        "Apply the checks first, then rebuild the prompt.\n\n"
        + _checks_section()
        + "\n"
        + _roles_section()
        + "\n"
        + _workflow_section()
        + "\n"
        + _example_section()
        + "\n## Rebuild recipe\n\n"
        "1. Score the draft with the 5 checks above; note what's missing.\n"
        "2. Pick the intent role (or fall back to `chat`).\n"
        "3. Rebuild: role line → Task → Context (2–3 sentences) → "
        "Requirements → Output format → Guardrail ('say when unsure').\n"
        "4. Re-score mentally: the rebuilt prompt should gain 20+ points.\n"
    )
    return frontmatter + body


def write_skill(directory, name=SKILL_NAME, text=None):
    """Write <directory>/<name>/SKILL.md (the layout agent CLIs expect).

    `text` overrides the render — `skill --out DIR --enhance` uses it to
    install the improved version instead of the raw render. Returns the
    path of the written file.
    """
    skill_dir = os.path.join(os.path.expanduser(directory), name)
    os.makedirs(skill_dir, exist_ok=True)
    path = os.path.join(skill_dir, "SKILL.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_skill(name) if text is None else text)
    return path


def check_skill(name=SKILL_NAME, base_dir=None):
    """Score the skill this tool exports, on the skill-enhance rubric.

    Returns {"score", "grade", "parts", "findings", "text"} — the same
    6-part scoring skill-enhance applies to any SKILL.md, run against
    the render of this tool's own skill. The exported skill should pass
    its own rubric; when it does not, the findings name the fix.
    """
    text = render_skill(name)
    score, parts, findings = score_skill(text, base_dir)
    return {"score": score, "grade": skill_grade(score), "parts": parts,
            "findings": findings, "text": text}


def enhance_own_skill(name=SKILL_NAME, base_dir=None):
    """Run skill-enhance over the skill this tool exports.

    Returns the enhance_skill() result dict (before/after/gain, per-part
    scores, changes, still-vague lines, enhanced text). A skill that
    already scores full marks comes back unchanged — gain 0, no changes —
    which is the result the self-check should show most days.
    """
    return enhance_skill(render_skill(name), base_dir, name_hint=name)


def skill_check_payload(result):
    """Machine-readable envelope for the self-check result."""
    return {
        "score": result["score"],
        "grade": result["grade"],
        "parts": result["parts"],
        "findings": result["findings"],
    }
