"""Lint prompt files kept in a repo: score each one, fail below a bar.

Teams keep prompts in git next to the code. `check` guards the saved
library; `lint` guards those files, so CI can fail a pull request that
weakens a prompt the same way it fails one that breaks a test.
"""

import os

from .scorer import grade, score_prompt

DEFAULT_MIN = 70
PROMPT_SUFFIXES = (".md", ".txt", ".prompt")


def find_prompt_files(paths):
    """Expand files/folders into a sorted, de-duplicated file list.

    Folders are walked recursively for .md/.txt/.prompt files; hidden
    folders (.git, .promptsmith, ...) are skipped. Explicit files are
    taken as given, whatever their suffix. Missing paths raise
    FileNotFoundError naming the path.
    """
    found = []
    seen = set()
    for path in paths:
        if os.path.isfile(path):
            candidates = [path]
        elif os.path.isdir(path):
            candidates = []
            for root, dirs, files in os.walk(path):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for name in sorted(files):
                    if name.lower().endswith(PROMPT_SUFFIXES):
                        candidates.append(os.path.join(root, name))
        else:
            raise FileNotFoundError(path)
        for candidate in candidates:
            key = os.path.realpath(candidate)
            if key not in seen:
                seen.add(key)
                found.append(candidate)
    return found


def lint_file(path, minimum=DEFAULT_MIN):
    """Score one prompt file. Unreadable/empty files fail, never crash."""
    result = {"path": path, "min": minimum}
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        result.update(score=None, grade=None, breakdown=None,
                      feedback=[], passed=False,
                      error=f"unreadable: {exc.__class__.__name__}")
        return result
    if not text.strip():
        result.update(score=None, grade=None, breakdown=None,
                      feedback=["File is empty — there is no prompt to score."],
                      passed=False, error="empty")
        return result
    total, breakdown, feedback = score_prompt(text)
    weakest = min(breakdown, key=lambda k: breakdown[k])
    result.update(score=total, grade=grade(total), breakdown=breakdown,
                  feedback=feedback, weakest=weakest,
                  passed=total >= minimum, error=None)
    return result


def lint_paths(paths, minimum=DEFAULT_MIN):
    """Lint every prompt file under paths. Returns a summary dict."""
    if not 0 <= minimum <= 100:
        raise ValueError("minimum must be between 0 and 100")
    files = find_prompt_files(paths)
    results = [lint_file(path, minimum) for path in files]
    scored = [r["score"] for r in results if r["score"] is not None]
    failed = [r for r in results if not r["passed"]]
    return {
        "min": minimum,
        "files": results,
        "total": len(results),
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "average": round(sum(scored) / len(scored), 1) if scored else None,
        "ok": bool(results) and not failed,
    }


def lint_payload(summary):
    """JSON-ready payload (the summary already is; copy the top level)."""
    return dict(summary)


def format_lint(summary):
    """Plain-text report: one line per file, fixes under the failures."""
    lines = [f"Linting {summary['total']} prompt file(s), "
             f"minimum {summary['min']}/100"]
    for r in summary["files"]:
        if r["error"] and r["score"] is None:
            lines.append(f"  FAIL  {r['path']}  ({r['error']})")
        elif r["passed"]:
            lines.append(f"  PASS  {r['path']}  {r['score']}/100 ({r['grade']})")
        else:
            lines.append(f"  FAIL  {r['path']}  {r['score']}/100 ({r['grade']})"
                         f"  weakest: {r['weakest']} "
                         f"{r['breakdown'][r['weakest']]}/20")
        if not r["passed"]:
            for fix in r["feedback"]:
                lines.append(f"        • {fix}")
    if summary["total"] == 0:
        lines.append("  No prompt files found (.md, .txt, .prompt).")
    average = summary["average"]
    lines.append(f"{summary['passed']}/{summary['total']} passed"
                 + (f", average {average}/100" if average is not None else "")
                 + f" — {'OK' if summary['ok'] else 'BELOW THE BAR'}")
    return "\n".join(lines)
