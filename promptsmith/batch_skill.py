"""Batch skill-enhance — score and rewrite every skill in a folder.

Skill collections are how agent skills actually ship: a folder of
`<name>/SKILL.md` files (Claude Code, Codex, Cursor, and the 400-skill
bundles on GitHub all use this layout). `skill-enhance` grades one file;
this module grades the whole folder in one pass, so a maintainer can see
which skills are weak, which are already excellent, and what the folder
gained overall — then write the enhanced versions with one flag.

`promptsmith skill-enhance skills/`  -> report only, writes nothing
`promptsmith skill-enhance skills/ --write`    -> SKILL.enhanced.md per skill
`promptsmith skill-enhance skills/ --in-place` -> overwrite, .bak per skill
`--shallow`                           -> only the folder's own SKILL.md,
                                         not the ones in subfolders
`--fail`                              -> exit 1 when any skill's AFTER
                                         score is below 70 (the good line)

Discovery rules (the standard skill-folder layout, nothing invented):

- a skill is a file named exactly `SKILL.md`.
- recursive by default: `skills/py-helper/SKILL.md` and
  `skills/py-helper/SKILL.md` both count; so does a bare
  `skills/SKILL.md` at the top.
- hidden folders are skipped (`.git`, `.promptsmith`, `.venv`,
  `__pycache__`, `node_modules`) — a skill folder never lives there.
- an unreadable file is skipped with a warning, never a crash: one bad
  file must not hide the other twenty.

The report is honest the way `enhance` is: scores come from the same
`score_skill` rubric, the rewrite is the same `enhance_skill` rewrite, and
the folder average is the plain mean of the skills found — never padded
by counting a skill twice.
"""

import os

from .skill_enhance import enhance_skill_file

SKIP_DIRS = {".git", ".promptsmith", ".venv", "__pycache__",
             "node_modules", ".hg", ".svn"}


def find_skill_files(folder, recursive=True):
    """Every SKILL.md under folder, sorted by path.

    Recursive by default; --shallow only looks at folder's own SKILL.md.
    Hidden folders are skipped. Returns absolute paths.
    """
    folder = os.path.abspath(folder)
    found = []
    if recursive:
        for root, dirs, files in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            if "SKILL.md" in files:
                found.append(os.path.join(root, "SKILL.md"))
    else:
        candidate = os.path.join(folder, "SKILL.md")
        if os.path.isfile(candidate):
            found.append(candidate)
    return sorted(found)


def enhance_folder(folder, recursive=True, write=False, in_place=False):
    """Score + enhance every skill under folder.

    Default is a dry-run report: nothing is written. `write=True` writes
    each enhanced skill as SKILL.enhanced.md next to its original;
    `in_place=True` overwrites each original after a .bak backup (the
    same safety rule the single-file command uses).

    Returns a summary dict: per-file results (each is the
    `enhance_skill_file` result), counts, folder averages, total gain,
    weakest/best skill by AFTER score, skills still below 70, and any
    files skipped as unreadable.
    """
    files = find_skill_files(folder, recursive=recursive)
    results = []
    skipped = []
    for path in files:
        try:
            result = enhance_skill_file(path, in_place=in_place,
                                        dry_run=not (write or in_place))
        except (OSError, UnicodeDecodeError) as e:
            skipped.append({"file": path, "error": str(e)})
            continue
        result["relative"] = os.path.relpath(path, folder)
        results.append(result)
    count = len(results)
    if count:
        avg_before = round(sum(r["before"] for r in results) / count)
        avg_after = round(sum(r["after"] for r in results) / count)
        total_gain = sum(r["gain"] for r in results)
        weakest = min(results, key=lambda r: r["after"])
        best = max(results, key=lambda r: r["after"])
    else:
        avg_before = avg_after = total_gain = 0
        weakest = best = None
    below_70 = [r["relative"] for r in results if r["after"] < 70]
    return {
        "folder": folder,
        "recursive": recursive,
        "files": results,
        "skipped": skipped,
        "count": count,
        "avg_before": avg_before,
        "avg_after": avg_after,
        "total_gain": total_gain,
        "weakest": ({"file": weakest["relative"], "after": weakest["after"]}
                    if weakest else None),
        "best": ({"file": best["relative"], "after": best["after"]}
                 if best else None),
        "below_70": below_70,
        "written": [r["written"] for r in results if r["written"]],
    }


def batch_skill_payload(summary):
    """Machine-readable envelope for the batch result.

    The enhanced text is left out per file (the single-file payload keeps
    it; a folder of skills would bloat the JSON) — with --write the
    enhanced files are on disk next to the originals.
    """
    return {
        "folder": summary["folder"],
        "recursive": summary["recursive"],
        "count": summary["count"],
        "avg_before": summary["avg_before"],
        "avg_after": summary["avg_after"],
        "total_gain": summary["total_gain"],
        "weakest": summary["weakest"],
        "best": summary["best"],
        "below_70": summary["below_70"],
        "skipped": summary["skipped"],
        "written": summary["written"],
        "files": [
            {
                "file": r["relative"],
                "before": r["before"],
                "after": r["after"],
                "gain": r["gain"],
                "changes": len(r["changes"]),
                "still_vague": len(r["still_vague"]),
                "written": r["written"],
                "backup": r["backup"],
            }
            for r in summary["files"]
        ],
    }
