"""Skill check — grade one skill file, or a whole folder of skills, on the
skill-enhance rubric. Read-only: nothing is written, nothing is rewritten.
`skill-enhance` is the command that fixes what this one finds.

`promptsmith skill --check skills/`  -> table: every SKILL.md, its score,
                                        grade and weakest part; folder
                                        average, weakest/best, below 70
`promptsmith skill --check one/SKILL.md` -> the one file's part scores
`promptsmith skill --check`          -> the skill this tool exports
                                        (the self-check from v1.35.0)
`--shallow` -> only the folder's own SKILL.md, not the subfolders'
`--fail`    -> exit 1 when any checked skill is below 70 (the good line)

The same 6-part scoring `skill-enhance` applies to any SKILL.md, run
against files that already exist — so a maintainer can gate a whole
skills collection in CI before it ships, without rewriting anything.
"""

import os

from .batch_skill import find_skill_files
from .skill_enhance import grade as skill_grade, score_skill_tagged

GOOD_LINE = 70
PARTS = ("frontmatter", "instructions", "examples",
         "workflow", "references", "constraints")


def weakest_part(parts):
    """The lowest-scoring part name (first one wins on a tie)."""
    return min(PARTS, key=lambda p: parts[p])


def check_skill_file(path, folder=None):
    """Score one SKILL.md on the 6-part rubric.

    `folder` is the folder the file was found under — the result's "file"
    is then the path relative to it, the way the batch report shows it.
    Returns {"file", "score", "grade", "parts", "findings",
    "tagged_findings", "weakest"}. `tagged_findings` is the same list
    with each finding tagged by the rubric part that raised it — SARIF
    needs the tag (one rule per part); the plain "findings" list is
    unchanged for every other consumer.
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()
    score, parts, tagged = score_skill_tagged(
        text, os.path.dirname(os.path.abspath(path)))
    findings = [t["finding"] for t in tagged]
    relative = (os.path.relpath(path, folder) if folder
                else os.path.basename(path))
    return {"file": relative, "score": score, "grade": skill_grade(score),
            "parts": parts, "findings": findings,
            "tagged_findings": tagged, "weakest": weakest_part(parts)}


def check_folder(folder, recursive=True):
    """Score every SKILL.md under folder, read-only.

    Unreadable files are skipped with a warning, never a crash — the same
    rule batch skill-enhance uses. Returns a summary dict: per-file
    results, counts, folder average, weakest/best skill by score, skills
    still below 70, and any files skipped as unreadable.
    """
    files = find_skill_files(folder, recursive=recursive)
    results = []
    skipped = []
    for path in files:
        try:
            results.append(check_skill_file(path, folder=folder))
        except (OSError, UnicodeDecodeError) as e:
            skipped.append({"file": os.path.relpath(path, folder),
                            "error": str(e)})
            continue
    count = len(results)
    if count:
        average = round(sum(r["score"] for r in results) / count)
        weakest = min(results, key=lambda r: r["score"])
        best = max(results, key=lambda r: r["score"])
    else:
        average = 0
        weakest = best = None
    below_70 = [r["file"] for r in results if r["score"] < GOOD_LINE]
    return {
        "folder": folder,
        "recursive": recursive,
        "files": results,
        "skipped": skipped,
        "count": count,
        "average": average,
        "weakest": ({"file": weakest["file"], "score": weakest["score"]}
                    if weakest else None),
        "best": ({"file": best["file"], "score": best["score"]}
                 if best else None),
        "below_70": below_70,
    }


def check_folder_payload(summary):
    """Machine-readable envelope for the folder check result."""
    return {
        "folder": summary["folder"],
        "recursive": summary["recursive"],
        "count": summary["count"],
        "average": summary["average"],
        "weakest": summary["weakest"],
        "best": summary["best"],
        "below_70": summary["below_70"],
        "skipped": summary["skipped"],
        "files": [
            {
                "file": r["file"],
                "score": r["score"],
                "grade": r["grade"],
                "parts": r["parts"],
                "weakest": r["weakest"],
                "findings": r["findings"],
                "tagged_findings": r["tagged_findings"],
            }
            for r in summary["files"]
        ],
    }
