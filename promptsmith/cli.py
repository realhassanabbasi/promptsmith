"""Command line interface. `python -m promptsmith --help` to start."""

import argparse
import json
import os
import sys

from . import __version__, enhance
from .annotations import (annotations_for_config, annotations_for_file,
                          annotations_for_folder)
from .audit import DEFAULT_WEAK, audit_library, audit_payload
from .check import check_library, check_name, check_payload
from .classifier import predict_intent
from .compare import compare_prompts
from .cost import MODEL_PRICES, cost_report
from .delete import delete_entry
from .diff import diff_payload, diff_stats, render_diff
from .doctor import doctor_fix, doctor_payload, doctor_report
from .export import export_json, export_markdown
from .importing import import_file
from .history import load_history, log_score, trend, verdict
from .improve import improve_prompt, what_improved
from .init import init_project
from .lint import DEFAULT_MIN as LINT_DEFAULT_MIN
from .lint import format_lint, lint_paths
from .library import (entries_for, filter_by_tags, library_path,
                      load_library, save_entry, summarize, tag_summary)
from .prune import (DEFAULT_HISTORY_DAYS, DEFAULT_KEEP, prune_history,
                    prune_library, prune_payload)
from .refresh import refresh_library, refresh_name, refresh_payload
from .rename import rename_entry
from .rollback import rollback_entry
from .search import search_library
from .scorer import grade, score_prompt
from .batch_skill import batch_skill_payload, enhance_folder, find_skill_files
from .skill_check import check_folder, check_skill_file
from .skill_gate import (DEFAULT_DRIFT_PATHS, DEFAULT_MIN_SCORE,
                         check_drift, check_gate, drift_payload,
                         fix_drift_detailed, fix_gate, format_gate_check,
                         format_gate_fix, format_gate_preview,
                         format_gate_restore,
                         format_gate_restore_preview,
                         gate_check_payload, preview_fix_gate,
                         preview_restore_gate, restore_drift,
                         restore_gate,
                         resolve_gate_drift,
                         drift_summary, gate_payload, gate_summary,
                         load_gate_config, render_precommit_hook,
                         render_workflow)
from .skill_enhance import enhance_skill_file, skill_enhance_payload
from .skills import (SKILL_NAME, check_skill, diff_skill, enhance_own_skill,
                    render_skill, skill_check_payload, skill_diff_payload,
                    write_skill)
from .summary import (summary_for_config, summary_for_file,
                      summary_for_folder)
from .sarif import sarif_for_config, sarif_for_file, sarif_for_folder
from .junit import junit_for_config, junit_for_file, junit_for_folder
from .stats import stats_payload
from .templates import TEMPLATES, names, placeholders, render
from .tokens import estimate_tokens, token_report
from .cost import MODEL_PRICES, cost_report

# tiny color helpers, no dependencies needed
def _c(code, text):
    if not sys.stdout.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def bold(t): return _c("1", t)
def green(t): return _c("32", t)
def yellow(t): return _c("33", t)
def cyan(t): return _c("36", t)


def _score_payload(prompt):
    total, breakdown, feedback = score_prompt(prompt)
    return {
        "prompt": prompt,
        "score": total,
        "grade": grade(total),
        "breakdown": breakdown,
        "feedback": feedback,
    }


def cmd_score(args):
    payload = _score_payload(args.prompt)
    if args.log:
        intent, _ = predict_intent(args.prompt)
        log_score(payload["prompt"], payload["score"],
                  payload["grade"], payload["breakdown"], intent=intent)
    if args.json:
        print(json.dumps(payload, indent=2))
        return
    total, breakdown, feedback = (payload["score"], payload["breakdown"],
                                  payload["feedback"])
    print(f"\n{bold('Prompt score:')} {total}/100 ({grade(total)})\n")
    for k, v in breakdown.items():
        bar = "█" * (v // 2) + "░" * (10 - v // 2)
        print(f"  {k:12} {bar} {v:>3}/20")
    if feedback:
        print(f"\n{bold('How to improve:')}")
        for f in feedback:
            print(f"  • {f}")
    print()


def cmd_enhance(args):
    result = enhance(args.prompt)
    if args.json:
        print(json.dumps({
            "prompt": args.prompt,
            "intent": result["intent"],
            "confidence": round(result["confidence"], 3),
            "before": result["before"],
            "after": result["after"],
            "gain": result["gain"],
            "enhanced": result["prompt"],
        }, indent=2))
        return
    print(f"\n{bold('Detected intent:')} {cyan(result['intent'])} "
          f"(confidence {result['confidence']})")
    print(f"{bold('Score:')} {yellow(str(result['before']))} → "
          f"{green(str(result['after']))}  (+{result['gain']})\n")
    print(bold("— Enhanced prompt (copy everything below) —") + "\n")
    print(result["prompt"])
    print()
    if args.diff:
        _print_change_block(args.prompt, result["prompt"])
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            f.write(result["prompt"])
        print(f"Saved to {args.save}\n")


def cmd_batch(args):
    """Score every prompt in a file (one per line), optionally enhancing each."""
    try:
        with open(args.file, encoding="utf-8") as f:
            prompts = [line.strip() for line in f if line.strip()]
    except OSError as e:
        print(f"Error: can't read {args.file}: {e}", file=sys.stderr)
        sys.exit(1)
    if not prompts:
        print("No prompts found — the file needs one prompt per line.")
        return

    results = []
    for text in prompts:
        entry = _score_payload(text)
        if args.enhance:
            r = enhance(text)
            entry.update({
                "intent": r["intent"],
                "after": r["after"],
                "gain": r["gain"],
                "enhanced": r["prompt"],
            })
        results.append(entry)

    avg = sum(e["score"] for e in results) / len(results)
    worst = min(results, key=lambda e: e["score"])
    summary = {
        "count": len(results),
        "average_score": round(avg, 1),
        "weakest_prompt": worst["prompt"],
        "weakest_score": worst["score"],
    }
    if args.enhance:
        summary["average_after"] = round(
            sum(e["after"] for e in results) / len(results), 1)
        summary["average_gain"] = round(
            sum(e["gain"] for e in results) / len(results), 1)

    if args.log:
        logged = 0
        for e in results:
            intent = e.get("intent") or predict_intent(e["prompt"])[0]
            log_score(e["prompt"], e["score"], e["grade"],
                      e["breakdown"], intent=intent)
            logged += 1
            if args.enhance:
                # mirror improve --log: the enhanced rewrite is its own run
                total, breakdown, _ = score_prompt(e["enhanced"])
                log_score(e["enhanced"], total, grade(total),
                          breakdown, intent=intent)
                logged += 1
    if args.json:
        print(json.dumps({"prompts": results, "summary": summary}, indent=2))
        return

    print(f"\n{bold(f'Scored {len(results)} prompts from {args.file}')}\n")
    for i, e in enumerate(results, 1):
        short = e["prompt"][:52] + ("…" if len(e["prompt"]) > 52 else "")
        extra = f"  → {e['after']} ({e['gain']:+d})" if args.enhance else ""
        print(f"  {i:>2}. {e['score']:>3}/100 ({e['grade']:8}) {short}{extra}")
    print(f"\n{bold('Average:')} {avg:.1f}/100")
    print(f"{bold('Weakest:')} \"{worst['prompt'][:60]}\" ({worst['score']}/100)")
    if args.enhance:
        print(f"{bold('Enhanced average:')} {summary['average_after']}/100"
              f"  (avg gain {summary['average_gain']:+.0f})")
        out = args.file + ".enhanced.md"
        with open(out, "w", encoding="utf-8") as f:
            for i, e in enumerate(results, 1):
                f.write(f"## {i}. {e['prompt']}\n\n{e['enhanced']}\n\n---\n\n")
        print(f"{bold('Enhanced prompts saved to:')} {out}")
    if args.log:
        print(f"{bold('Logged:')} {logged} run(s) to "
              f".promptsmith/history.jsonl")
    print()


def _read_prompt_file(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError as e:
        print(f"Error: can't read {path}: {e}", file=sys.stderr)
        sys.exit(1)


def _print_change_block(before, after):
    """Show what changed, word by word, between two prompt texts."""
    stats = diff_stats(before, after)
    print(f"{bold('What changed:')} {stats['words_before']} → "
          f"{stats['words_after']} words "
          f"({green('+' + str(stats['added']))} / "
          f"{yellow('-' + str(stats['removed']))})\n")
    print(render_diff(before, after, color=sys.stdout.isatty()))
    print()


def cmd_diff(args):
    """Show the word-level changes between two prompt files."""
    a = _read_prompt_file(args.file_a)
    b = _read_prompt_file(args.file_b)
    if not a or not b:
        print("Both files need at least one prompt in them.", file=sys.stderr)
        sys.exit(1)
    if args.json:
        print(json.dumps({
            "a": args.file_a, "b": args.file_b,
            **diff_payload(a, b),
        }, indent=2))
        return
    print(f"\n{bold('Diff:')} {args.file_a}  →  {args.file_b}\n")
    _print_change_block(a, b)


def cmd_compare(args):
    """Score two prompt files against each other, check by check."""
    a = _read_prompt_file(args.file_a)
    b = _read_prompt_file(args.file_b)
    if not a or not b:
        print("Both files need at least one prompt in them.", file=sys.stderr)
        sys.exit(1)
    result = compare_prompts(a, b)
    if args.log:
        intent_a, _ = predict_intent(a)
        intent_b, _ = predict_intent(b)
        log_score(a, result["a"]["score"], result["a"]["grade"],
                  result["a"]["breakdown"], intent=intent_a)
        log_score(b, result["b"]["score"], result["b"]["grade"],
                  result["b"]["breakdown"], intent=intent_b)
    if args.json:
        print(json.dumps(result, indent=2))
        return

    ra, rb = result["a"], result["b"]
    print(f"\n{bold('Compare:')} {args.file_a}  vs  {args.file_b}\n")
    for name, text, side in (("A", a, ra), ("B", b, rb)):
        short = text[:54] + ("…" if len(text) > 54 else "")
        print(f"  {name}: {side['score']:>3}/100 ({side['grade']:9})  \"{short}\"")
    if result["winner"] == "tie":
        print(f"\n{bold('Verdict:')} dead heat — same score.")
    else:
        print(f"\n{bold('Verdict:')} {green(result['winner'].upper())} wins "
              f"by {result['margin']} points.")

    print(f"\n  {'check':12} {'A':>4} {'B':>4} {'delta':>6}")
    for check, delta in result["deltas"].items():
        print(f"  {check:12} {ra['breakdown'][check]:>4} "
              f"{rb['breakdown'][check]:>4} {delta:>+5}")

    losers = {"a": ("B", rb), "b": ("A", ra)}
    if result["winner"] in losers:
        name, side = losers[result["winner"]]
        if side["feedback"]:
            print(f"\n{bold(f'Fix {name} first:')}")
            for f in side["feedback"]:
                print(f"  • {f}")
    else:
        for name, side in (("A", ra), ("B", rb)):
            if side["feedback"]:
                print(f"\n{bold(f'{name} could still fix:')}")
                for f in side["feedback"]:
                    print(f"  • {f}")
    if args.diff:
        _print_change_block(a, b)
    print()


def cmd_improve(args):
    """Score, enhance, and re-score one prompt in a single step."""
    result = improve_prompt(args.prompt)
    if args.log:
        log_score(args.prompt, result["before"]["score"],
                  result["before"]["grade"], result["before"]["breakdown"],
                  intent=result["intent"])
        log_score(result["enhanced"], result["after"]["score"],
                  result["after"]["grade"], result["after"]["breakdown"],
                  intent=result["intent"])
    if args.json:
        payload = {
            "prompt": result["prompt"],
            "intent": result["intent"],
            "confidence": result["confidence"],
            "before": result["before"],
            "after": result["after"],
            "deltas": result["deltas"],
            "margin": result["margin"],
            "enhanced": result["enhanced"],
        }
        if args.diff:
            payload["diff"] = diff_payload(args.prompt, result["enhanced"])
        print(json.dumps(payload, indent=2))
        return

    before, after = result["before"], result["after"]
    print(f"\n{bold('Detected intent:')} {cyan(result['intent'])} "
          f"(confidence {result['confidence']})")
    print(f"{bold('Score:')} {yellow(str(before['score']))} "
          f"({before['grade']}) → {green(str(after['score']))} "
          f"({after['grade']})  (+{result['margin']})\n")

    print(f"  {'check':12} {'before':>6} {'after':>6} {'delta':>6}")
    for check, delta in result["deltas"].items():
        print(f"  {check:12} {before['breakdown'][check]:>6} "
              f"{after['breakdown'][check]:>6} {delta:>+6}")

    gains = what_improved(result["deltas"])
    if gains:
        print(f"\n{bold('What improved:')} "
              + ", ".join(f"{k} (+{v})" for k, v in gains))

    print(f"\n{bold('— Improved prompt (copy everything below) —')}\n")
    print(result["enhanced"])
    print()
    if args.diff:
        _print_change_block(args.prompt, result["enhanced"])
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            f.write(result["enhanced"])
        print(f"Saved to {args.save}\n")


def cmd_report(args):
    records = load_history()
    if not records:
        print("No score history yet — run `promptsmith score \"...\" --log` "
              "to start tracking.")
        return
    rows = trend(records)
    if args.json:
        print(json.dumps(rows, indent=2))
        return

    arrows = {"improving": "▲", "slipping": "▼",
              "steady": "▬", "baseline": "—"}
    print(f"\n{bold('Score history')} — {len(records)} runs, "
          f"{len(rows)} prompt(s) tracked\n")
    print(f"  {'prompt':42} {'runs':>4} {'avg':>5} {'best':>4} "
          f"{'last':>4} {'Δ':>4}  {'trend':6}  verdict")
    for r in rows:
        short = r["prompt"][:40] + ("…" if len(r["prompt"]) > 40 else "")
        v = verdict(r)
        print(f"  {short:42} {r['runs']:>4} {r['average']:>5.1f} "
              f"{r['best']:>4} {r['last']:>4} {r['delta']:>+4}  "
              f"{r['spark']:6}  {v} {arrows[v]}")
    print()


def cmd_stats(args):
    """One global view: history totals + library totals.

    With --tags, both halves are scoped to the tag (see stats_payload);
    a tag no saved prompt carries prints an honest miss message with the
    saved tags, exactly like `library`/`check`/`export --tags`.
    """
    wanted = [t.strip() for t in (args.tags.split(",") if args.tags else [])
              if t.strip()]
    if wanted:
        lib_records = load_library()
        if not filter_by_tags(lib_records, wanted) and (
                lib_records or load_history()):
            known = []
            for r in lib_records:
                for t in r.get("tags") or []:
                    if t not in known:
                        known.append(t)
            print(f"No saved prompts carry tag(s): {', '.join(wanted)}.")
            if known:
                print(f"Saved tags: {', '.join(known)}.")
            return
    payload = stats_payload(tags=wanted)
    if not payload["has_data"]:
        print("No data yet — run `promptsmith score \"...\" --log` or "
              "`promptsmith save NAME \"...\"` to start tracking.")
        return
    if args.json:
        print(json.dumps(payload, indent=2))
        return
    h, lib = payload["history"], payload["library"]
    scope = f" — tag(s): {', '.join(wanted)}" if wanted else ""
    print(f"\n{bold('Project stats')}{scope}\n")
    print(f"  Score history — {h['runs']} runs, {h['prompts']} prompt(s) tracked")
    if h["runs"]:
        print(f"    average {h['average']:.1f}   best {h['best']} "
              f"({h['best_prompt']})   worst {h['worst']} ({h['worst_prompt']})")
        for intent, row in h["by_intent"].items():
            print(f"    {intent}: {row['runs']} runs, avg {row['average']:.1f}")
    print(f"  Library — {lib['names']} name(s), {lib['versions']} version(s)")
    if lib["names"]:
        print(f"    best {lib['best']} ({lib['best_name']})")
    print()


def cmd_save(args):
    """Score (optionally improve) a prompt and save it to the library."""
    tags = [t.strip() for t in args.tags.split(",")] if args.tags else []
    try:
        record = save_entry(args.name, args.prompt, tags=tags,
                            enhance_it=args.improve, force=args.force)
    except ValueError as e:
        print(f"Save refused: {e}")
        sys.exit(1)
    if args.json:
        print(json.dumps(record, indent=2))
        return
    ver = f"v{record['version']}"
    print(f"\n{bold('Saved:')} {cyan(args.name)} {ver} — "
          f"{record['score']}/100 ({record['grade']})")
    if record["enhanced"]:
        print(f"{bold('Improved version saved too:')} "
              f"{record['before_score']}/100 → {record['score']}/100.")
        short = record["enhanced"][:90]
        print(f"  \"{short}{'…' if len(record['enhanced']) > 90 else ''}\"")
    if record["tags"]:
        print(f"{bold('Tags:')} {', '.join(record['tags'])}")
    print(f"{bold('Library:')} {library_path()}\n")


def cmd_search(args):
    """Find saved prompts by word or tag; one row per matching name."""
    tags = [t.strip() for t in (args.tags.split(",") if args.tags else [])
            if t.strip()]
    rows = search_library(args.query, tags=tags)
    if args.json:
        print(json.dumps({"query": args.query, "tags": tags,
                          "results": rows}, indent=2))
        return
    if not rows:
        print(f"No saved prompts match \"{args.query}\".")
        print("Run `promptsmith library` to see everything saved.")
        return
    print(f"\n{bold('Search results')} — {len(rows)} match(es) "
          f"for \"{args.query}\"\n")
    print(f"  {'name':24} {'ver':>4} {'last':>4} {'best':>4}  "
          f"{'matched':8}  tags")
    for r in rows:
        tags_s = ", ".join(r["tags"]) or "—"
        print(f"  {r['name'][:24]:24} {r['versions']:>4} {r['last']:>4} "
              f"{r['best']:>4}  {', '.join(r['matched']):8}  {tags_s}")
    print()


def cmd_library(args):
    records = load_library()
    if not records:
        print("Library is empty — run `promptsmith save NAME \"...\"` "
              "to add your first prompt.")
        return
    wanted = [t.strip() for t in (args.tags.split(",") if args.tags else [])
              if t.strip()]
    if args.name:
        versions = entries_for(args.name, records)
        if not versions:
            print(f"No saved prompt named \"{args.name}\".")
            return
        if wanted:
            name_tags = []
            for v in versions:
                for t in v.get("tags") or []:
                    if t not in name_tags:
                        name_tags.append(t)
            if not any(t.lower() in [w.lower() for w in wanted]
                       for t in name_tags):
                print(f"No versions of \"{args.name}\" carry tag(s): "
                      f"{', '.join(wanted)}.")
                return
        if args.json:
            print(json.dumps(versions, indent=2))
            return
        print(f"\n{bold(args.name)} — {len(versions)} version(s)\n")
        print(f"  {'ver':>3} {'score':>5} {'grade':9} saved")
        for v in versions:
            ts = (v.get("ts") or "")[:10]
            print(f"  v{v['version']} {v['score']:>4}/100 "
                  f"({v['grade']:8}) {ts}")
            short = v["prompt"][:64] + ("…" if len(v["prompt"]) > 64 else "")
            print(f"       \"{short}\"")
            if v.get("enhanced"):
                e = v["enhanced"]
                short_e = e[:64] + ("…" if len(e) > 64 else "")
                print(f"       → improved: \"{short_e}\"")
        print()
        return
    rows = summarize(records)
    if wanted:
        rows = filter_by_tags(rows, wanted)
        if not rows:
            known = []
            for r in summarize(records):
                for t in r["tags"]:
                    if t not in known:
                        known.append(t)
            print(f"No saved prompts carry tag(s): {', '.join(wanted)}.")
            if known:
                print(f"Saved tags: {', '.join(known)}.")
            return
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    arrows = {"improving": "▲", "slipping": "▼", "steady": "▬"}
    shown_versions = sum(r["versions"] for r in rows)
    print(f"\n{bold('Prompt library')} — {shown_versions} version(s), "
          f"{len(rows)} prompt(s) saved\n")
    print(f"  {'name':24} {'ver':>4} {'last':>4} {'best':>4} "
          f"{'Δ':>4}  tags")
    for r in rows:
        arrow = arrows["improving"] if r["delta"] > 0 else \
            arrows["slipping"] if r["delta"] < 0 else arrows["steady"]
        tags = ", ".join(r["tags"]) or "—"
        print(f"  {r['name'][:24]:24} {r['versions']:>4} {r['last']:>4} "
              f"{r['best']:>4} {r['delta']:>+4}{arrow}  {tags}")
    print()


def cmd_tags(args):
    rows = tag_summary()
    if not rows:
        print("No tags yet — save a prompt with --tags to start tagging.")
        return
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    total = sum(r["versions"] for r in rows)
    print(f"\n{bold('Tags')} — {total} tagged version(s), "
          f"{len(rows)} tag(s)\n")
    print(f"  {'tag':24} {'names':>5} {'versions':>8} {'best':>4}")
    for r in rows:
        best = f"{r['best']}/100" if r["best"] is not None else "—"
        print(f"  {r['tag'][:24]:24} {r['names']:>5} {r['versions']:>8} "
              f"{best:>4}")
    print()


def cmd_rollback(args):
    """Restore a saved version as a new version (history never rewritten)."""
    try:
        result = rollback_entry(args.name, version=args.to)
    except ValueError as e:
        print(f"Rollback refused: {e}")
        sys.exit(1)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    short = result["restored"][:64] + ("…" if len(result["restored"]) > 64 else "")
    print(f"\n{bold('Rolled back:')} {cyan(args.name)} "
          f"v{result['from_version']} → v{result['to_version']} — "
          f"{result['score']}/100 ({result['grade']})")
    print(f"  \"{short}\"")
    print(f"{bold('Library:')} {library_path()}\n")


def cmd_delete(args):
    """Remove a saved prompt or one of its versions from the library."""
    try:
        result = delete_entry(args.name, version=args.version)
    except ValueError as e:
        print(f"Delete refused: {e}")
        sys.exit(1)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    vers = ", ".join(f"v{v}" for v in result["deleted_versions"])
    if result["remaining_versions"]:
        left = ", ".join(f"v{v}" for v in result["remaining_versions"])
        print(f"\n{bold('Deleted:')} {cyan(args.name)} {vers} — "
              f"{left} still saved.\n")
    else:
        print(f"\n{bold('Deleted:')} {cyan(args.name)} {vers} — "
              f"nothing left under that name.\n")


def cmd_rename(args):
    """Rename a saved prompt — every version moves, numbers kept."""
    try:
        result = rename_entry(args.old, args.new)
    except ValueError as e:
        print(f"Rename refused: {e}")
        sys.exit(1)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    vers = ", ".join(f"v{v}" for v in result["versions"])
    print(f"\n{bold('Renamed:')} {cyan(args.old)} → {cyan(args.new)} — "
          f"{result['renamed']} version(s) ({vers}) moved.\n")


def cmd_prune(args):
    """Keep the best versions per name; drop old history records."""
    try:
        do_library = not args.history_only
        do_history = not args.library_only
        if args.library_only and args.history_only:
            do_library = do_history = True
        library_rows = []
        history_result = None
        if do_library:
            library_rows = prune_library(keep=args.keep,
                                         dry_run=args.dry_run)
        if do_history:
            history_result = prune_history(days=args.history_days,
                                           dry_run=args.dry_run)
    except ValueError as e:
        print(f"Prune refused: {e}")
        sys.exit(1)
    if args.json:
        print(json.dumps(prune_payload(library_rows, history_result),
                         indent=2))
        return
    if do_library and not library_rows and do_history and \
            history_result is not None and \
            history_result["dropped"] == 0 and history_result["kept"] == 0:
        print("Nothing to prune — the library and the history are "
              "both empty.")
        return
    if do_library:
        if not library_rows:
            print("Library is empty — run `promptsmith save NAME \"...\"` "
                  "to add your first prompt.")
        else:
            dry = " (dry run — nothing deleted)" if args.dry_run else ""
            dropped = sum(r["dropped"] for r in library_rows)
            print(f"\n{bold('Library prune')} — {len(library_rows)} "
                  f"name(s), {dropped} version(s) dropped{dry}\n")
            print(f"  {'name':24} {'kept':>12} {'dropped':>12}")
            for r in library_rows:
                kept = ", ".join(f"v{v}" for v in r["kept_versions"])
                dropped_vs = (", ".join(f"v{v}"
                                        for v in r["dropped_versions"])
                              or "—")
                print(f"  {r['name'][:24]:24} {kept:>12} "
                      f"{dropped_vs:>12}")
            print()
    if do_history:
        if history_result["dropped"] == 0 and history_result["kept"] == 0:
            print("No score history yet — run `promptsmith score \"...\" "
                  "--log` to start tracking.\n")
        else:
            dry = " (dry run — nothing deleted)" if args.dry_run else ""
            print(f"History: dropped {history_result['dropped']} "
                  f"record(s) older than {args.history_days} day(s), "
                  f"{history_result['kept']} kept{dry}.\n")


def cmd_check(args):
    """Re-score the saved library against its own history; flag regressions."""
    records = load_library()
    if not records:
        print("Library is empty — run `promptsmith save NAME \"...\"` "
              "to add your first prompt.")
        return
    wanted = [t.strip() for t in (args.tags.split(",") if args.tags else [])
              if t.strip()]
    if args.name:
        result = check_name(args.name, records)
        if result is None:
            print(f"No saved prompt named \"{args.name}\".")
            return
        if wanted and not any(t.lower() in [w.lower() for w in wanted]
                               for t in result["tags"]):
            print(f"No versions of \"{args.name}\" carry tag(s): "
                  f"{', '.join(wanted)}.")
            return
        results = [result]
    else:
        results = check_library(records, tags=wanted)
        if wanted and not results:
            known = []
            for r in check_library(records):
                for t in r["tags"]:
                    if t not in known:
                        known.append(t)
            print(f"No saved prompts carry tag(s): {', '.join(wanted)}.")
            if known:
                print(f"Saved tags: {', '.join(known)}.")
            return
    if args.json:
        print(json.dumps(check_payload(results), indent=2))
    else:
        verdict_marks = {"regressed": "▼", "steady": "▬", "improved": "▲"}
        print(f"\n{bold('Prompt health')} — {len(results)} checked "
              f"(re-scored against recorded best)\n")
        print(f"  {'name':24} {'ver':>4} {'now':>4} {'best':>4} "
              f"{'Δ':>4}  verdict")
        for r in results:
            mark = verdict_marks[r["verdict"]]
            delta = f"{r['delta']:+d}{mark}"
            print(f"  {r['name'][:24]:24} {r['versions']:>4} "
                  f"{r['current']:>4} {r['best']:>4} {delta:>5}  "
                  f"{r['verdict']}")
        print()
        regressed = [r for r in results if r["verdict"] == "regressed"]
        if regressed:
            print(f"{bold(f'{len(regressed)} regressed')} — re-pass "
                  f"them before shipping: improve, verify, re-save.\n")
    if args.fail_on_regression and \
            any(r["verdict"] == "regressed" for r in results):
        sys.exit(1)


def cmd_audit(args):
    """Find duplicates, weak keepers, untagged and never-improved prompts."""
    records = load_library()
    if not records:
        print("Library is empty — run `promptsmith save NAME \"...\"` "
              "to add your first prompt.")
        return
    result = audit_library(records, weak_threshold=args.weak)
    if args.json:
        print(json.dumps(audit_payload(result), indent=2))
    else:
        print(f"\n{bold('Library audit')} — {result['names']} name(s), "
              f"{result['versions']} version(s), "
              f"{result['issues']} issue(s)\n")
        if result["duplicates"]:
            print("  Duplicates — same prompt saved under two names:")
            for d in result["duplicates"]:
                names = ", ".join(d["names"])
                print(f"    {names} ({d['versions']} versions)")
                print(f"      \"{d['preview'][:70]}"
                      f"{'...' if len(d['preview']) > 70 else ''}\"")
                print("      Fix: keep one name — "
                      f"`promptsmith delete {' / '.join(d['names'][1:])}`")
            print()
        if result["weak"]:
            print(f"  Weak keepers — best version below {args.weak}/100:")
            for w in result["weak"]:
                print(f"    {w['name'][:24]:24} best {w['best']:>3}/100 "
                      f"({w['versions']} version(s))")
            print("      Fix: `promptsmith improve \"...\"`, then "
                  "`save` the rebuild.\n")
        if result["untagged"]:
            print("  Untagged — no tag on any version:")
            for u in result["untagged"]:
                print(f"    {u['name'][:24]:24} ({u['versions']} version(s))")
            print("      Fix: re-save the keeper with `--tags a,b`.\n")
        if result["never_improved"]:
            print("  Never improved — no version saved via --improve:")
            for n in result["never_improved"]:
                print(f"    {n['name'][:24]:24} ({n['versions']} version(s))")
            print("      Fix: `promptsmith save NAME \"...\" --improve`.\n")
        if result["issues"] == 0:
            print("  Library looks healthy — no duplicates, no weak "
                  "keepers, every name tagged and improved.\n")
    if args.fail and result["issues"] > 0:
        sys.exit(1)


def cmd_doctor(args):
    """Check the .promptsmith data folder for damage; repair with --fix."""
    report = doctor_report()
    if not report["folder_exists"]:
        print("No .promptsmith folder yet — run "
              "`promptsmith score \"...\" --log` or "
              "`promptsmith save NAME \"...\"` to create one.")
        return
    if args.fix:
        fixed = doctor_fix()
        for f in fixed["fixed"]:
            print(f"Fixed {f['file']} — dropped {f['dropped']} bad "
                  f"line(s), kept {f['kept']}, backup at "
                  f".promptsmith/{f['backup']}")
        if fixed["fixed"]:
            print()
        report = doctor_report()
    if args.json:
        print(json.dumps(doctor_payload(report), indent=2))
    else:
        print(f"\n{bold('Folder check')} — .promptsmith\n")
        print(f"  {'file':14} {'lines':>5} {'valid':>5} "
              f"{'corrupt':>7} {'incomplete':>10}")
        for row in report["files"]:
            if not row["exists"]:
                print(f"  {row['file']:14} (missing — created on first use)")
                continue
            print(f"  {row['file']:14} {row['lines']:>5} "
                  f"{row['valid']:>5} {row['corrupt']:>7} "
                  f"{row['incomplete']:>10}")
            for n in row["corrupt_lines"]:
                print(f"    line {n}: not valid JSON")
            for n in row["incomplete_lines"]:
                print(f"    line {n}: record is missing a required field")
        if report["stray"]:
            print("\n  Stray files — not part of the data folder:")
            for name in report["stray"]:
                print(f"    {name}")
            print("    Fix: move or delete them yourself — doctor never "
                  "deletes files.\n")
        if report["issues"] == 0:
            print("\n  Folder looks healthy — every line is a complete "
                  "record.\n")
        else:
            print(f"\n  {report['issues']} issue(s) — re-run with --fix to "
                  "drop the bad lines (a .bak backup is written first).\n")
    if args.fail and report["issues"] > 0:
        sys.exit(1)


def cmd_refresh(args):
    """Re-improve every saved prompt; save better rebuilds as new versions."""
    records = load_library()
    if not records:
        print("Library is empty — run `promptsmith save NAME \"...\"` "
              "to add your first prompt.")
        return
    wanted = [t.strip() for t in (args.tags.split(",") if args.tags else [])
              if t.strip()]
    if args.name:
        result = refresh_name(args.name, records, dry_run=args.dry_run)
        if result is None:
            print(f"No saved prompt named \"{args.name}\".")
            return
        if wanted and not any(t.lower() in [w.lower() for w in wanted]
                               for t in result["tags"]):
            print(f"No versions of \"{args.name}\" carry tag(s): "
                  f"{', '.join(wanted)}.")
            return
        results = [result]
    else:
        results = refresh_library(records, tags=wanted,
                                  dry_run=args.dry_run)
        if wanted and not results:
            known = []
            for r in refresh_library(records, dry_run=True):
                for t in r["tags"]:
                    if t not in known:
                        known.append(t)
            print(f"No saved prompts carry tag(s): {', '.join(wanted)}.")
            if known:
                print(f"Saved tags: {', '.join(known)}.")
            return
    if args.json:
        print(json.dumps(refresh_payload(results), indent=2))
        return
    verdict_marks = {"improved": "▲", "unchanged": "▬"}
    dry = " (dry run — nothing saved)" if args.dry_run else ""
    print(f"\n{bold('Library refresh')} — {len(results)} refreshed{dry}\n")
    print(f"  {'name':24} {'ver':>4} {'best':>4} {'now':>4} "
          f"{'Δ':>4}  verdict")
    for r in results:
        mark = verdict_marks[r["verdict"]]
        delta = f"{r['delta']:+d}{mark}"
        saved = (f" — saved as v{r['saved_version']}"
                 if r["saved_version"] else "")
        print(f"  {r['name'][:24]:24} {r['versions']:>4} "
              f"{r['before']:>4} {r['after']:>4} {delta:>5}  "
              f"{r['verdict']}{saved}")
    print()
    improved = [r for r in results if r["verdict"] == "improved"]
    if improved and not args.dry_run:
        print(f"{bold(f'{len(improved)} improved')} — new versions saved; "
              f"the library just got better on its own.\n")
    elif improved:
        print(f"{bold(f'{len(improved)} would improve')} — re-run without "
              f"--dry-run to save them as new versions.\n")


def cmd_templates(args):
    if args.show:
        print(f"\n{bold(args.show)} — {TEMPLATES[args.show]['about']}")
        print(f"Placeholders: {', '.join(placeholders(args.show))}\n")
        vals = dict.fromkeys(placeholders(args.show), "")
        filled = {k: input(f"  {k}: ").strip() or f"{{{k}}}" for k in placeholders(args.show)}
        print(f"\n{bold('— Your prompt —')}\n")
        print(render(args.show, **filled))
        print()


def _resolve_min_score(args, config):
    """The pass line: CLI --min-score wins, then the gate config, then 70."""
    if args.min_score is not None:
        if not 0 <= args.min_score <= 100:
            print("Error: --min-score must be 0-100.", file=sys.stderr)
            sys.exit(1)
        return args.min_score
    if config is not None:
        return config["min_score"]
    return DEFAULT_MIN_SCORE


def cmd_skill(args):
    config = None
    if args.config is not None:
        if not args.check and not args.gate:
            print("Error: --config only works with --check or --gate.",
                  file=sys.stderr)
            sys.exit(1)
        try:
            config = load_gate_config(args.config)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
    if args.min_score is not None and not args.check and not args.gate:
        print("Error: --min-score only works with --check or --gate.",
              file=sys.stderr)
        sys.exit(1)
    if getattr(args, "fix", False) and not (args.gate and args.check):
        print("Error: --fix only works with --gate --check — it "
              "re-exports stale or missing guarded copies in place, "
              "then re-runs the gate. Plain --check stays read-only.",
              file=sys.stderr)
        sys.exit(1)
    if getattr(args, "restore", False) and not (
            args.gate and args.check):
        print("Error: --restore only works with --gate --check "
              "— it puts each guarded copy back byte-for-byte "
              "from its <path>.bak, undoing a --fix --backup, "
              "then re-runs the gate. Plain --check stays "
              "read-only.",
              file=sys.stderr)
        sys.exit(1)
    if getattr(args, "restore", False) and (
            getattr(args, "fix", False)
            or getattr(args, "backup", False)):
        print("Error: --restore undoes a repair, so it does not "
              "combine with --fix or --backup — restore first, "
              "review the verdict, then fix again if you still "
              "want the fresh export.",
              file=sys.stderr)
        sys.exit(1)
    if getattr(args, "dry_run", False) and not (
            args.gate and args.check
            and (getattr(args, "fix", False)
                 or getattr(args, "restore", False))):
        print("Error: --dry-run only works with --gate --check "
              "--fix or --gate --check --restore — it previews "
              "the repair or the restore, naming every copy it "
              "would touch, and writes nothing.",
              file=sys.stderr)
        sys.exit(1)
    if getattr(args, "backup", False) and not (
            args.gate and args.check
            and getattr(args, "fix", False)):
        print("Error: --backup only works with --gate --check "
              "--fix — it keeps each existing copy --fix "
              "overwrites beside it as <path>.bak, so a "
              "hand-edited vendored copy is never lost to the "
              "repair. With --dry-run it previews those backups "
              "and writes nothing.",
              file=sys.stderr)
        sys.exit(1)
    if args.no_drift and not args.gate:
        print("Error: --no-drift only works with --gate — it drops "
              "the drift step from the printed workflow and hook. "
              "A local --check diffs only the copies you name with "
              "--drift, so there is nothing to drop.",
              file=sys.stderr)
        sys.exit(1)
    if args.drift and not args.gate and not args.check:
        print("Error: --drift only works with --gate or --check — "
              "with --gate it adds an installed copy to the drift "
              "steps in the printed workflow and hook; with --check "
              "it diffs that copy against the fresh export right now.",
              file=sys.stderr)
        sys.exit(1)
    if args.drift and args.no_drift:
        print("Error: --drift and --no-drift disagree — --drift adds "
              "copies to guard, --no-drift guards none.",
              file=sys.stderr)
        sys.exit(1)
    if args.drift and any(not path.strip() for path in args.drift):
        print("Error: --drift needs a non-empty path.",
              file=sys.stderr)
        sys.exit(1)
    if args.annotations and not args.check:
        print("Error: --annotations only works with --check on a file "
              "or folder.", file=sys.stderr)
        sys.exit(1)
    if args.summary and not args.check:
        print("Error: --summary only works with --check on a file "
              "or folder.", file=sys.stderr)
        sys.exit(1)
    if args.sarif and not args.check:
        print("Error: --sarif only works with --check on a file "
              "or folder.", file=sys.stderr)
        sys.exit(1)
    if args.sarif and (args.annotations or args.summary) \
            and not args.json:
        # --sarif owns stdout (pure JSON for the scanner) — the table,
        # the annotation lines and the Markdown would corrupt it.
        print("Error: --sarif prints pure JSON — combine it with "
              "--annotations or --summary only under --json, where all "
              "three live in the payload.", file=sys.stderr)
        sys.exit(1)
    if args.junit and not args.check:
        print("Error: --junit only works with --check on a file "
              "or folder.", file=sys.stderr)
        sys.exit(1)
    if args.sarif and args.junit and not args.json:
        # Both own stdout — each prints its own document.
        print("Error: --sarif and --junit each print their own "
              "document — combine them only under --json, where both "
              "live in the payload.", file=sys.stderr)
        sys.exit(1)
    if args.junit and (args.annotations or args.summary) \
            and not args.json:
        # --junit owns stdout (pure XML for the report action) — the
        # table, the annotation lines and the Markdown would corrupt it.
        print("Error: --junit prints pure XML — combine it with "
              "--annotations or --summary only under --json, where all "
              "three live in the payload.", file=sys.stderr)
        sys.exit(1)
    if args.diff:
        if (args.check or args.gate or args.enhance or args.out
                or args.annotations or args.summary or args.sarif
                or args.junit or args.shallow):
            print("Error: --diff compares an installed skill against "
                  "the fresh export — it doesn't combine with --check, "
                  "--gate, --enhance, --out, --annotations, --summary, "
                  "--sarif, --junit or --shallow.", file=sys.stderr)
            sys.exit(1)
        if args.path is None:
            print("Error: --diff needs the installed skill's path — "
                  "`promptsmith skill --diff path/to/SKILL.md`.",
                  file=sys.stderr)
            sys.exit(1)
        _cmd_skill_diff(args, args.path)
        return
    min_score = _resolve_min_score(args, config)
    if args.gate:
        if (args.path is not None or args.enhance or args.out
                or (args.check and (args.annotations or args.summary
                                    or args.sarif or args.junit))
                or (not args.check and (args.annotations or args.summary
                                        or args.sarif or args.junit))):
            print("Error: --gate prints the CI workflow and pre-commit "
                  "hook — it doesn't combine with --enhance, --out, "
                  "--annotations, --summary, --sarif, --junit or a "
                  "path. Add --check to run the gate locally instead "
                  "of printing it.",
                  file=sys.stderr)
            sys.exit(1)
        paths = config["paths"] if config is not None else []
        # Unpinned drift (no config, or a config without the key)
        # guards the default installed copy; --no-drift and a
        # pinned "drift": [] both opt out; CLI copies join the base.
        drift = resolve_gate_drift(
            config["drift"] if config is not None else None,
            args.drift, args.no_drift)
        if args.check:
            # Run the gate now, exactly as printed: config paths are
            # graded at the pass line and every guarded copy diffed;
            # a weak skill or a stale/missing copy exits 1.
            if paths:
                effective = dict(config, drift=drift)
                args.drift = []
                args.fail = True
                _cmd_skill_check_config(args, effective, min_score)
                return
            if getattr(args, "restore", False) and getattr(
                    args, "dry_run", False):
                check = preview_restore_gate(
                    config["drift"] if config is not None else None,
                    args.drift, args.no_drift)
            elif getattr(args, "restore", False):
                check = restore_gate(
                    config["drift"] if config is not None else None,
                    args.drift, args.no_drift)
            elif getattr(args, "fix", False) and getattr(
                    args, "dry_run", False):
                check = preview_fix_gate(
                    config["drift"] if config is not None else None,
                    args.drift, args.no_drift,
                    backup=getattr(args, "backup", False))
            elif getattr(args, "fix", False):
                check = fix_gate(
                    config["drift"] if config is not None else None,
                    args.drift, args.no_drift,
                    backup=getattr(args, "backup", False))
            else:
                check = check_gate(
                    config["drift"] if config is not None else None,
                    args.drift, args.no_drift)
            if args.json:
                print(json.dumps(gate_check_payload(check), indent=2))
            elif getattr(args, "restore", False) and getattr(
                    args, "dry_run", False):
                print(format_gate_restore_preview(check))
            elif getattr(args, "restore", False):
                print(format_gate_restore(check))
            elif getattr(args, "dry_run", False):
                print(format_gate_preview(check))
            elif getattr(args, "fix", False):
                print(format_gate_fix(check))
            else:
                print(format_gate_check(check))
            if not check["summary"]["passed"] or check.get(
                    "restore_errors"):
                sys.exit(1)
            return
        print(render_workflow(min_score, paths, drift))
        print(render_precommit_hook(min_score, paths, drift))
        return
    if args.path is not None:
        if not args.check:
            print("Error: a path only works with --check — pass "
                  "`skill --check <path>` to grade a skill file or "
                  "a folder of skills.", file=sys.stderr)
            sys.exit(1)
        if args.enhance or args.out:
            print("Error: --enhance and --out only work on the exported "
                  "skill — use `skill-enhance` to rewrite a file or "
                  "folder.", file=sys.stderr)
            sys.exit(1)
        _cmd_skill_check_path(args, args.path, min_score)
        return
    if config is not None and (config["paths"] or config["drift"]
                               or args.drift):
        _cmd_skill_check_config(args, config, min_score)
        return
    if args.annotations:
        print("Error: --annotations needs a file or folder to annotate "
              "— pass a path to `skill --check`, or list folders in a "
              "gate config. The exported skill has no file in the repo.",
              file=sys.stderr)
        sys.exit(1)
    if args.summary:
        print("Error: --summary needs a file or folder to summarize "
              "— pass a path to `skill --check`, or list folders in a "
              "gate config. The exported skill has no file in the repo.",
              file=sys.stderr)
        sys.exit(1)
    if args.sarif:
        print("Error: --sarif needs a file or folder to report on "
              "— pass a path to `skill --check`, or list folders in a "
              "gate config. The exported skill has no file in the repo.",
              file=sys.stderr)
        sys.exit(1)
    if args.junit:
        print("Error: --junit needs a file or folder to report on "
              "— pass a path to `skill --check`, or list folders in a "
              "gate config. The exported skill has no file in the repo.",
              file=sys.stderr)
        sys.exit(1)
    checked = enhanced = None
    if args.check or args.enhance:
        checked = check_skill()
        if args.enhance:
            enhanced = enhance_own_skill()
    # --check --drift: diff each named installed copy against the
    # fresh export right now — the local twin of the drift step
    # `skill --gate --drift` prints for CI, no config needed.
    drift_results = check_drift(args.drift) if args.drift else []
    drift_failed = not drift_summary(drift_results)["passed"]
    if args.check:
        if args.json:
            payload = skill_check_payload(checked)
            if drift_results:
                payload["drift"] = drift_payload(drift_results)
            if enhanced is not None:
                payload["enhanced"] = enhanced["enhanced"]
            print(json.dumps(payload, indent=2))
        else:
            print(f"\n{bold('Skill self-check')} — the skill this tool "
                  f"exports, scored on the skill-enhance rubric\n")
            for part in ("frontmatter", "instructions", "examples",
                         "workflow", "references", "constraints"):
                value = checked["parts"][part]
                bar = "█" * (value // 10) + "░" * (10 - value // 10)
                print(f"  {part:12} {bar} {value:>3}/100")
            print(f"\n{bold('Skill score:')} "
                  f"{green(str(checked['score']))}  "
                  f"({checked['grade']})\n")
            if checked["score"] < 100:
                print(bold("Findings — fix by hand:"))
                for finding in checked["findings"]:
                    print(f"  • {finding}")
                print()
            else:
                print("No findings — the exported skill passes every "
                      "part.\n")
            if enhanced is not None:
                print(f"{bold('Enhanced skill')} — {enhanced['before']} → "
                      f"{enhanced['after']}  (+{enhanced['gain']})\n")
                if enhanced["changes"]:
                    print(bold("What changed:"))
                    for change in enhanced["changes"]:
                        print(f"  • {change}")
                    print()
            for result in drift_results:
                _print_drift(result["path"], result)
        if args.fail and (checked["score"] < min_score
                          or drift_failed):
            sys.exit(1)
    if args.out:
        path = write_skill(args.out, text=(enhanced["enhanced"]
                                           if enhanced is not None else None))
        print(f"\n{bold('Skill written to:')} {path}\n")
        print("Install for Claude Code: copy it under ~/.claude/skills/")
        print("It also works with Codex and Cursor's skill folders.\n")
    elif enhanced is not None:
        print(enhanced["enhanced"])
    elif not args.check:
        print(render_skill())


def _print_folder_check(path, summary, gate):
    """The grade table for one folder, shared by --check and --config."""
    print(f"\n{bold('Skill check')} — {path} "
          f"({summary['count']} skills)\n")
    width = max(len(r["file"]) for r in summary["files"])
    print(f"  {'skill':<{width}}  score  grade     weakest")
    for r in summary["files"]:
        weakest = r["weakest"] if r["score"] < 100 else "—"
        print(f"  {r['file']:<{width}}  {r['score']:>5}  "
              f"{r['grade']:<9} {weakest}")
    print(f"\n{bold('Folder average:')} {summary['average']}  "
          f"(good line: {gate['min_score']})\n")
    if summary["weakest"]:
        print(f"Weakest: {summary['weakest']['file']} "
              f"({summary['weakest']['score']}/100)")
    if summary["best"]:
        print(f"Best:    {summary['best']['file']} "
              f"({summary['best']['score']}/100)")
    if gate["below"]:
        print(f"\nBelow {gate['min_score']}: {', '.join(gate['below'])}")
    if summary["skipped"]:
        print(bold("\nSkipped (unreadable):"))
        for s in summary["skipped"]:
            print(f"  • {s['file']}: {s['error']}")
    print()


def _print_file_check(path, result):
    """The part bars for one skill file, shared by --check and --config."""
    print(f"\n{bold('Skill check')} — {path}\n")
    for part in ("frontmatter", "instructions", "examples",
                 "workflow", "references", "constraints"):
        value = result["parts"][part]
        bar = "█" * (value // 10) + "░" * (10 - value // 10)
        print(f"  {part:12} {bar} {value:>3}/100")
    print(f"\n{bold('Skill score:')} "
          f"{green(str(result['score']))}  "
          f"({result['grade']})\n")
    if result["score"] < 100:
        print(bold("Findings — fix by hand:"))
        for finding in result["findings"]:
            print(f"  • {finding}")
        print()
    else:
        print("No findings — the skill passes every part.\n")


def _print_drift(path, result):
    """The drift report for one installed skill, shared by --diff and
    the gate config's drift check."""
    installed = result["installed_version"] or "(no version stamp)"
    print(f"\n{bold('Skill drift')} — {path}\n")
    print(f"  Installed version: {installed}")
    print(f"  Current version:   {result['current_version']}\n")
    for heading in result["added"]:
        print(f"  + added section: {heading}")
    for heading in result["removed"]:
        print(f"  - removed section: {heading}")
    for heading in result["changed"]:
        print(f"  ~ changed section: {heading}")
    if result["added"] or result["removed"] or result["changed"]:
        print()
    if result.get("error"):
        print(f"  {result['error']}\n")
    if result["drifted"]:
        print("Drifted — reinstall with `promptsmith skill --out DIR` "
              "to bring the installed copy up to date.\n")
    else:
        print("In sync — the installed skill matches the fresh "
              "export.\n")


def _cmd_skill_diff(args, path):
    """Compare an installed SKILL.md against the fresh export.

    Read-only: nothing is written. A section added, removed or changed,
    or a version stamp behind the current one, is drift — printed as
    one line per section, with the installed and current versions up
    top. --fail exits 1 when the installed copy drifted, so CI can
    block on a stale install; --json prints the payload instead.
    """
    try:
        result = diff_skill(path)
    except FileNotFoundError:
        print(f"Error: no skill file at {path} — pass the installed "
              "SKILL.md to compare.", file=sys.stderr)
        sys.exit(1)
    except OSError as e:
        print(f"Error: cannot read {path}: {e}", file=sys.stderr)
        sys.exit(1)
    if args.json:
        print(json.dumps(skill_diff_payload(result), indent=2))
    else:
        _print_drift(path, result)
    if result["drifted"] and args.fail:
        sys.exit(1)


def _cmd_skill_check_path(args, path, min_score):
    """Grade a skill file or a folder of skills, read-only.

    A folder is graded skill by skill on the same 6-part rubric
    `skill-enhance` uses; a single file gets its part scores. Nothing is
    written — run `skill-enhance` on what this finds. --fail exits 1 when
    any checked skill is below the pass line (70 by default, --min-score
    or --config to move it), so CI can gate a whole collection.
    """
    if not os.path.exists(path):
        print(f"Error: no such file or folder: {path}", file=sys.stderr)
        sys.exit(1)
    # Copies named with --drift are diffed against the fresh export
    # alongside the grading — a stale vendored copy fails the same
    # way a weak skill does, no gate config needed.
    drift_results = check_drift(args.drift) if args.drift else []
    drift_failed = not drift_summary(drift_results)["passed"]
    if os.path.isdir(path):
        summary = check_folder(path, recursive=not args.shallow)
        if not summary["count"]:
            print(f"No skill files found under {path} — expected "
                  "<name>/SKILL.md files.")
            return
        gate = gate_summary(summary, min_score)
        lines = (annotations_for_folder(summary, path, min_score)
                 if args.annotations else [])
        text = (summary_for_folder(summary, min_score)
                if args.summary else None)
        report = (sarif_for_folder(summary, path, min_score, __version__)
                  if args.sarif else None)
        junit_report = (junit_for_folder(summary, path, min_score)
                        if args.junit else None)
        if args.json:
            payload = gate_payload(summary, min_score)
            if drift_results:
                payload["drift"] = drift_payload(drift_results)
            if args.annotations:
                payload["annotations"] = lines
            if args.summary:
                payload["summary"] = text
            if report is not None:
                payload["sarif"] = report
            if junit_report is not None:
                payload["junit"] = junit_report
            print(json.dumps(payload, indent=2))
        elif report is not None:
            # --sarif owns stdout: the table would corrupt the file
            # the scanner reads, so only the report is printed.
            print(json.dumps(report, indent=2))
        elif junit_report is not None:
            # --junit owns stdout: the table would corrupt the file
            # the report action reads, so only the report is printed.
            print(junit_report)
        else:
            _print_folder_check(path, summary, gate)
            for result in drift_results:
                _print_drift(result["path"], result)
        if lines and not args.json:
            # With --json the lines live in the payload instead — printing
            # them after the JSON would corrupt stdout for dashboards.
            print("\n".join(lines))
        if text and not args.json:
            # Same rule as annotations: the summary lives in the
            # payload under --json, never after it on stdout.
            print(f"\n{text}")
        if args.fail and (gate["below"] or drift_failed):
            sys.exit(1)
        return
    if args.shallow:
        print("Error: --shallow only works on a folder.", file=sys.stderr)
        sys.exit(1)
    try:
        result = check_skill_file(path)
    except (OSError, UnicodeDecodeError) as e:
        print(f"Error: can't read {path}: {e}", file=sys.stderr)
        sys.exit(1)
    lines = (annotations_for_file(result, path, min_score)
             if args.annotations else [])
    text = (summary_for_file(result, path, min_score)
            if args.summary else None)
    report = (sarif_for_file(result, path, min_score, __version__)
              if args.sarif else None)
    junit_report = (junit_for_file(result, path, min_score)
                    if args.junit else None)
    if args.json:
        payload = {**result, "min_score": min_score,
                   "passed": result["score"] >= min_score}
        if drift_results:
            payload["drift"] = drift_payload(drift_results)
        if args.annotations:
            payload["annotations"] = lines
        if args.summary:
            payload["summary"] = text
        if report is not None:
            payload["sarif"] = report
        if junit_report is not None:
            payload["junit"] = junit_report
        print(json.dumps(payload, indent=2))
    elif report is not None:
        # --sarif owns stdout: pure JSON for the scanner, no part bars.
        print(json.dumps(report, indent=2))
    elif junit_report is not None:
        # --junit owns stdout: pure XML for the report action, no part
        # bars.
        print(junit_report)
    else:
        _print_file_check(path, result)
        for drift_result in drift_results:
            _print_drift(drift_result["path"], drift_result)
    if lines and not args.json:
        print("\n".join(lines))
    if text and not args.json:
        print(f"\n{text}")
    if args.fail and (result["score"] < min_score or drift_failed):
        sys.exit(1)


def _cmd_skill_check_config(args, config, min_score):
    """Grade every path a gate config lists, in the order it lists them.

    Missing paths are reported and skipped, never a crash — a config
    that names a folder that moved should still grade the paths that
    exist. --fail exits 1 when any checked skill is below the line.
    A config `drift` list is diffed against the fresh export as well —
    a stale vendored copy fails the gate the same way a weak skill
    does, and --fail exits 1 on drift too.
    """
    # --gate --check --fix: repair guarded copies BEFORE grading,
    # so a config folder containing the vendored copy grades the
    # fresh export, not the stale one it just replaced.
    fixed, fix_errors, would_fix = [], [], []
    backups, would_backup = [], []
    restored, restore_errors, would_restore = [], [], []
    if getattr(args, "restore", False):
        _restore_paths = list(config["drift"] or [])
        for _p in args.drift:
            if _p not in _restore_paths:
                _restore_paths.append(_p)
        if getattr(args, "dry_run", False):
            _preview = preview_restore_gate(
                config["drift"], args.drift, False)
            would_restore = _preview["would_restore"]
            restore_errors = _preview["restore_errors"]
        else:
            # Restore BEFORE grading, so a config folder holding
            # the vendored copy grades the restored hand edit.
            restored, restore_errors = restore_drift(
                _restore_paths)
    if getattr(args, "fix", False):
        _fix_paths = list(config["drift"] or [])
        for _p in args.drift:
            if _p not in _fix_paths:
                _fix_paths.append(_p)
        if getattr(args, "dry_run", False):
            # Preview only: name the copies --fix would re-export,
            # write nothing, grade the state as it stands.
            would_fix = [r["path"] for r in check_drift(_fix_paths)
                         if r["drifted"]]
            if getattr(args, "backup", False):
                would_backup = [p + ".bak" for p in would_fix
                                if os.path.isfile(p)]
        else:
            fixed, fix_errors, backups = fix_drift_detailed(
                _fix_paths,
                backup=getattr(args, "backup", False))
    shallow = args.shallow or config["shallow"]
    all_below = []
    payloads = []
    checked_paths = []
    any_checked = False
    # --sarif/--junit own stdout (pure JSON/XML for the scanner and
    # the report action) — the per-path tables and the verdict line
    # stay silent, same as the path check.
    report_only = (args.sarif or args.junit) and not args.json
    for path in config["paths"]:
        if not os.path.exists(path):
            print(f"Warning: gate config lists {path}, but it doesn't "
                  "exist — skipped.", file=sys.stderr)
            continue
        if os.path.isdir(path):
            summary = check_folder(path, recursive=not shallow)
            if not summary["count"]:
                print(f"No skill files found under {path} — expected "
                      "<name>/SKILL.md files.")
                continue
            any_checked = True
            gate = gate_summary(summary, min_score)
            all_below.extend(gate["below"])
            payloads.append(gate_payload(summary, min_score))
            checked_paths.append(path)
            if not args.json and not report_only:
                _print_folder_check(path, summary, gate)
        else:
            if shallow:
                print("Error: --shallow only works on a folder.",
                      file=sys.stderr)
                sys.exit(1)
            try:
                result = check_skill_file(path)
            except (OSError, UnicodeDecodeError) as e:
                print(f"Error: can't read {path}: {e}", file=sys.stderr)
                sys.exit(1)
            any_checked = True
            if result["score"] < min_score:
                all_below.append(result["file"])
            payloads.append({**result, "min_score": min_score,
                             "passed": result["score"] >= min_score})
            checked_paths.append(path)
            if not args.json and not report_only:
                _print_file_check(path, result)
    lines = (annotations_for_config(payloads, checked_paths, min_score)
             if args.annotations else [])
    text = (summary_for_config(payloads, checked_paths, min_score)
            if args.summary else None)
    report = (sarif_for_config(payloads, checked_paths, min_score,
                               __version__)
              if args.sarif else None)
    junit_report = (junit_for_config(payloads, checked_paths, min_score)
                    if args.junit else None)
    # Copies named on the CLI join the config's pinned list (or
    # stand alone when the config pins none), deduplicated in order
    # — the same rule `skill --gate --drift` prints into the
    # workflow, run locally instead.
    drift_paths = list(config["drift"] or [])
    for path in args.drift:
        if path not in drift_paths:
            drift_paths.append(path)
    drift_results = check_drift(drift_paths)
    drift = drift_summary(drift_results)
    drift_failed = not drift["passed"]
    if drift_results:
        any_checked = True
        if not args.json and not report_only:
            for result in drift_results:
                _print_drift(result["path"], result)
    passed = (not all_below and not drift_failed
              and not restore_errors)
    if args.json:
        envelope = {"min_score": min_score,
                    "passed": passed,
                    "below": all_below,
                    "checks": payloads}
        if drift_results:
            envelope["drift"] = drift_payload(drift_results)
        if getattr(args, "restore", False) and getattr(
                args, "dry_run", False):
            envelope["would_restore"] = would_restore
            envelope["restore_errors"] = restore_errors
            envelope["dry_run"] = True
        elif getattr(args, "restore", False):
            envelope["restored"] = restored
            envelope["restore_errors"] = restore_errors
        if getattr(args, "fix", False) and getattr(
                args, "dry_run", False):
            envelope["would_fix"] = would_fix
            envelope["dry_run"] = True
            if getattr(args, "backup", False):
                envelope["would_backup"] = would_backup
        elif getattr(args, "fix", False):
            envelope["fixed"] = fixed
            envelope["fix_errors"] = fix_errors
            if getattr(args, "backup", False):
                envelope["backups"] = backups
        if args.annotations:
            envelope["annotations"] = lines
        if args.summary:
            envelope["summary"] = text
        if report is not None:
            envelope["sarif"] = report
        if junit_report is not None:
            envelope["junit"] = junit_report
        print(json.dumps(envelope, indent=2))
    elif report is not None:
        print(json.dumps(report, indent=2))
    elif junit_report is not None:
        print(junit_report)
    elif (any_checked or fixed or fix_errors or would_fix
            or restored or restore_errors or would_restore):
        for path in would_fix:
            print(f"  {path}: would re-export "
                  f"(was stale or missing)")
        for path in would_backup:
            print(f"  {path}: would keep the previous copy here")
        if would_fix:
            print("Dry run — nothing written. Re-run without "
                  "--dry-run to apply the fix.")
        for path in fixed:
            print(f"  {path}: re-exported (was stale or missing)")
        for path in backups:
            print(f"  {path}: previous copy kept here")
        for entry in fix_errors:
            print(f"  {entry['path']}: could not fix — "
                  f"{entry['error']}")
        for path in would_restore:
            print(f"  {path}: would restore from {path}.bak")
        if would_restore:
            print("Dry run — nothing written. Re-run without "
                  "--dry-run to apply the restore.")
        for path in restored:
            print(f"  {path}: restored from {path}.bak")
        for entry in restore_errors:
            print(f"  {entry['path']}: could not restore — "
                  f"{entry['error']}")
        if drift_failed:
            print(f"Drifted: {', '.join(drift['drifted'])}")
            if drift["errors"]:
                print(f"Unreadable: {', '.join(drift['errors'])}")
        print(f"{bold('Gate verdict:')} "
              f"{'PASS' if passed else 'FAIL'}  "
              f"(every skill at or above {min_score})\n")
    if lines and not args.json:
        print("\n".join(lines))
    if text and not args.json:
        print(f"\n{text}")
    if args.fail and (all_below or drift_failed
                      or restore_errors):
        sys.exit(1)


def cmd_skill_enhance(args):
    """Score a skill file part by part, then rewrite the weak parts.

    A folder path batches instead: every SKILL.md under it is scored and
    enhanced in one pass. With no path, SKILL.md in this folder wins; if
    there is none but skill folders live here, the whole folder batches.
    """
    path = args.file
    if path is None:
        if os.path.isfile("SKILL.md"):
            path = "SKILL.md"
        elif find_skill_files("."):
            path = "."
        else:
            print("No SKILL.md in this folder — pass the file path.",
                  file=sys.stderr)
            sys.exit(1)
    if os.path.isdir(path):
        _cmd_skill_enhance_batch(args, path)
        return
    if args.write or args.shallow:
        print("Error: --write and --shallow only work on a folder.",
              file=sys.stderr)
        sys.exit(1)
    try:
        result = enhance_skill_file(path, output=args.output,
                                    in_place=args.in_place,
                                    dry_run=args.dry_run)
    except (OSError, UnicodeDecodeError) as e:
        print(f"Error: can't read {path}: {e}", file=sys.stderr)
        sys.exit(1)
    if args.json:
        payload = skill_enhance_payload(result)
        payload.update({"file": path, "written": result["written"],
                        "backup": result["backup"],
                        "dry_run": args.dry_run})
        print(json.dumps(payload, indent=2))
    else:
        print(f"\n{bold('Skill enhance')} — {path}\n")
        for part in ("frontmatter", "instructions", "examples",
                     "workflow", "references", "constraints"):
            before = result["parts_before"][part]
            after = result["parts_after"][part]
            bar = "█" * (before // 10) + "░" * (10 - before // 10)
            move = (f" → {after}" if after != before else "")
            print(f"  {part:12} {bar} {before:>3}/100{move}")
        print(f"\n{bold('Skill score:')} {yellow(str(result['before']))} → "
              f"{green(str(result['after']))}  (+{result['gain']}) "
              f"({grade(result['before'])} → {grade(result['after'])})\n")
        if result["changes"]:
            print(bold("What changed:"))
            for change in result["changes"]:
                print(f"  • {change}")
            print()
        if result["still_vague"]:
            print(bold("Still vague — fix by hand:"))
            for number, line in result["still_vague"]:
                print(f"  • line {number}: {line}")
            print()
        if args.dry_run:
            print("Dry run — nothing written. Re-run without --dry-run "
                  "to write the enhanced skill.\n")
        elif result["written"]:
            if args.in_place:
                print(f"Written in place: {result['written']} "
                      f"(backup at {result['backup']})\n")
            else:
                print(f"Written to: {result['written']} "
                      "(original untouched)\n")
    if args.fail and result["before"] < 70:
        sys.exit(1)


def _cmd_skill_enhance_batch(args, folder):
    """Score + enhance every SKILL.md under a folder, one report.

    Default is a dry-run report: nothing is written. --write writes each
    enhanced skill as SKILL.enhanced.md next to its original; --in-place
    overwrites each original after a .bak backup. --fail exits 1 when any
    skill's AFTER score is still below 70.
    """
    if args.output:
        print("Error: --output only works on a single skill file.",
              file=sys.stderr)
        sys.exit(1)
    summary = enhance_folder(folder, recursive=not args.shallow,
                             write=args.write, in_place=args.in_place)
    if not summary["count"]:
        print(f"No skill files found under {folder} — expected "
              "<name>/SKILL.md files.")
        return
    if args.json:
        payload = batch_skill_payload(summary)
        payload["dry_run"] = not (args.write or args.in_place)
        print(json.dumps(payload, indent=2))
    else:
        print(f"\n{bold('Skill enhance — batch')} — {folder} "
              f"({summary['count']} skills)\n")
        width = max(len(r["relative"]) for r in summary["files"])
        print(f"  {'skill':<{width}}  before  after  gain  changes")
        for r in summary["files"]:
            print(f"  {r['relative']:<{width}}  {r['before']:>6}  "
                  f"{r['after']:>5}  {r['gain']:>+4}  {len(r['changes'])}")
        print(f"\n{bold('Folder average:')} "
              f"{yellow(str(summary['avg_before']))} → "
              f"{green(str(summary['avg_after']))}  "
              f"(+{summary['total_gain']} total)\n")
        if summary["weakest"]:
            print(f"Weakest: {summary['weakest']['file']} "
                  f"({summary['weakest']['after']}/100)")
        if summary["best"]:
            print(f"Best:    {summary['best']['file']} "
                  f"({summary['best']['after']}/100)")
        if summary["below_70"]:
            print(f"\nStill below 70: "
                  f"{', '.join(summary['below_70'])}")
        if summary["skipped"]:
            print(bold("\nSkipped (unreadable):"))
            for s in summary["skipped"]:
                print(f"  • {s['file']}: {s['error']}")
        print()
        if args.in_place:
            print(f"Written in place: {len(summary['written'])} skills "
                  f"(.bak backup next to each)\n")
        elif args.write:
            print(f"Written: {len(summary['written'])} enhanced skills "
                  f"(originals untouched)\n")
        else:
            print("Dry run — nothing written. Re-run with --write to "
                  "save the enhanced skills, or --in-place to replace "
                  "the originals (a .bak backup is written first).\n")
    if args.fail and summary["below_70"]:
        sys.exit(1)


def cmd_interactive(_args):
    print(bold("\nLet's build your prompt together.\n"))
    goal = input("What do you want the AI to do? ").strip()
    if not goal:
        print("Nothing to enhance — bye!")
        return
    intent, conf = predict_intent(goal)
    print(f"\nSounds like a {cyan(intent)} task (confidence {conf}).")
    ctx = input("Any background or context? (press Enter to skip) ").strip()
    fmt = input("How should the answer look? (bullets/table/code/steps, Enter=auto) ").strip()
    raw = goal + (f" Context: {ctx}." if ctx else "") + (f" Answer as {fmt}." if fmt else "")
    result = enhance(raw, intent=intent, confidence=conf)
    print(f"\n{bold('Score:')} {yellow(str(result['before']))} → {green(str(result['after']))}\n")
    print(bold("— Your engineered prompt —") + "\n")
    print(result["prompt"])
    print()


def cmd_tokens(args):
    report = token_report(args.prompt, args.model)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    share_pct = report["context_share"] * 100
    print(f"\n{bold('Tokens:')} ~{report['tokens']} "
          f"({report['words']} words, {report['characters']} chars)\n")
    print(f"  Model: {report['model']} "
          f"(window {report['context_window']:,} tokens)")
    print(f"  Context used: {share_pct:.2f}%\n")
    print(f"  {yellow('Note:')} heuristic estimate (~4 chars/token).")
    print(f"  Use a real tokenizer for exact counts.\n")


def cmd_cost(args):
    if args.prices:
        print(f"\n{bold('Snapshot prices')} (USD per 1M tokens):\n")
        for name in sorted(MODEL_PRICES):
            p = MODEL_PRICES[name]
            print(f"  {name:<18} ${p['input']:<7.2f} in / ${p['output']:<7.2f} out"
                  f"  (checked {p['checked']})")
        print(f"\n  {yellow('Note:')} snapshot checked 2026-10-19 — verify with the")
        print(f"  provider before budgeting. Use --in-price/--out-price")
        print(f"  to pass your own rates.\n")
        return
    try:
        report = cost_report(args.prompt, model=args.model, calls=args.calls,
                             out_ratio=args.out_ratio, in_price=args.in_price,
                             out_price=args.out_price)
    except ValueError as e:
        print(f"\n{bold('Error:')} {e}\n")
        sys.exit(2)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    rate_line = (f"${report['in_price_per_1m']:.2f} in / "
                 f"${report['out_price_per_1m']:.2f} out per 1M"
                 + (", custom rates" if report["prices_custom"]
                    else f", checked {report['prices_checked']}"))
    print(f"\n{bold('Cost:')} ~${report['cost_per_call_usd']:.6f} per call "
          f"({report['tokens']} in + {report['out_tokens_estimate']} out tokens)\n")
    print(f"  Model: {report['model']} ({rate_line})")
    print(f"  Output assumed: {report['out_ratio']}x input length "
          f"(--out-ratio to change)")
    print(f"  Budget: {report['calls']:,} calls ~ ${report['budget_usd']:.4f}\n")
    print(f"  {yellow('Note:')} tokens are the offline heuristic; prices are a")
    print(f"  2026-10-19 snapshot — verify with the provider before budgeting.\n")


def cmd_export(args):
    records = load_library()
    wanted = [t.strip() for t in (args.tags.split(",") if args.tags else [])
              if t.strip()]
    if args.name:
        versions = entries_for(args.name, records)
        if not versions:
            print(f"No saved prompt named \"{args.name}\".")
            return
        if wanted and not filter_by_tags(versions, wanted):
            print(f"No versions of \"{args.name}\" carry tag(s): "
                  f"{', '.join(wanted)}.")
            return
    elif wanted and records:
        if not filter_by_tags(records, wanted):
            known = []
            for r in records:
                for t in r.get("tags") or []:
                    if t not in known:
                        known.append(t)
            print(f"No saved prompts carry tag(s): {', '.join(wanted)}.")
            if known:
                print(f"Saved tags: {', '.join(known)}.")
            return
    if args.format == "json":
        out = export_json(records, args.name, wanted)
    else:
        out = export_markdown(records, args.name, wanted)
    if out is None:
        print(f"No saved prompt named \"{args.name}\".")
        return
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(out + "\n")
        print(f"Exported to {args.output}")
        return
    print(out)


def cmd_import(args):
    try:
        report = import_file(args.file)
    except FileNotFoundError:
        print(f"No such file: {args.file}")
        sys.exit(1)
    except ValueError as e:
        print(f"Import refused: {e}")
        sys.exit(1)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    if report["imported"] == 0:
        print(f"Nothing new to import "
              f"({report['skipped']} skipped as duplicates).")
        return
    names = ", ".join(report["names"])
    print(f"Imported {report['imported']} prompt version(s) "
          f"into: {names} "
          f"({report['skipped']} skipped as duplicates).")


def cmd_lint(args):
    """Score prompt files in a repo; exit 1 when any is below --min."""
    try:
        summary = lint_paths(args.paths, minimum=args.min)
    except FileNotFoundError as exc:
        print(f"No such file or folder: {exc.args[0]}")
        sys.exit(1)
    except ValueError as exc:
        print(str(exc))
        sys.exit(1)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print()
        print(format_lint(summary))
        print()
    if not summary["ok"]:
        sys.exit(1)


def cmd_init(args):
    result = init_project(args.dir, bare=args.bare, force=args.force)
    if args.json:
        payload = dict(result)
        payload["seeds"] = [
            {k: s[k] for k in ("name", "score", "grade", "before_score",
                               "tags", "version")}
            for s in result["seeds"]
        ]
        print(json.dumps(payload, indent=2))
        return
    if result["status"] == "already":
        print(result["message"])
        return
    print(f"\n{bold('PromptSmith project ready:')} {cyan(result['target'])}\n")
    for f in result["files"]:
        print(f"  {green('created')}  {f}")
    if result["seeds"]:
        print(f"\n{bold('Seed prompts (real scores, from the local scorer):')}")
        for s in result["seeds"]:
            if s["enhanced"]:
                line = (f"  {cyan(s['name'])} — {s['before_score']} → "
                        f"{s['score']}/100 ({s['grade']})")
            else:
                line = f"  {cyan(s['name'])} — {s['score']}/100 ({s['grade']})"
            print(line)
    print(f"\n{bold('Next steps (in this folder):')}")
    print("  promptsmith library demo-engineered   # the worked example")
    print("  promptsmith check                     # the regression guard")
    print("  promptsmith save my-prompt \"...\"        # save your own\n")


def build_parser():
    p = argparse.ArgumentParser(
        prog="promptsmith",
        description="Turn rough prompts into engineered ones. Offline, zero dependencies.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="Score a prompt 0-100 with feedback")
    s.add_argument("prompt", help="The prompt text in quotes")
    s.add_argument("--json", action="store_true",
                   help="Print the score as machine-readable JSON")
    s.add_argument("--log", action="store_true",
                   help="Append this run to .promptsmith/history.jsonl")
    s.set_defaults(func=cmd_score)

    e = sub.add_parser("enhance", help="Rewrite a rough prompt into an engineered one")
    e.add_argument("prompt", help="The prompt text in quotes")
    e.add_argument("--save", metavar="FILE", help="Also save the result to a file")
    e.add_argument("--diff", action="store_true",
                   help="Also show what the rewrite changed, word by word")
    e.add_argument("--json", action="store_true",
                   help="Print the result as machine-readable JSON")
    e.set_defaults(func=cmd_enhance)

    b = sub.add_parser("batch", help="Score every prompt in a file (one per line)")
    b.add_argument("file", help="Text file with one prompt per line")
    b.add_argument("--json", action="store_true",
                   help="Print results as machine-readable JSON")
    b.add_argument("--enhance", action="store_true",
                   help="Also enhance each prompt; saves FILE.enhanced.md")
    b.add_argument("--log", action="store_true",
                   help="Append every scored run to .promptsmith/history.jsonl"
                   " (with --enhance, the enhanced rewrite logs as its own run)")
    b.set_defaults(func=cmd_batch)

    t = sub.add_parser("templates", help="Browse and fill ready-made prompt templates")
    t.add_argument("--show", metavar="NAME", choices=names(), help="Fill a template step by step")
    t.set_defaults(func=cmd_templates)

    i = sub.add_parser("interactive", help="Build a prompt through guided questions")
    i.set_defaults(func=cmd_interactive)

    k = sub.add_parser("skill", help="Generate an installable agent skill (SKILL.md)")
    k.add_argument("path", nargs="?", default=None,
                   help="With --check: a skill file or a folder of "
                        "<name>/SKILL.md skills to grade (default: the "
                        "skill this tool exports)")
    k.add_argument("--out", metavar="DIR",
                   help="Write DIR/promptsmith/SKILL.md instead of printing")
    k.add_argument("--check", action="store_true",
                   help="Score the exported skill on the skill-enhance "
                        "rubric instead of printing it — or pass a path "
                        "to grade a skill file or a whole folder")
    k.add_argument("--enhance", action="store_true",
                   help="Print (or, with --out, install) the skill-enhance "
                        "rewrite of the exported skill")
    k.add_argument("--shallow", action="store_true",
                   help="With --check on a folder: only the folder's own "
                        "SKILL.md, not the ones in subfolders")
    k.add_argument("--fail", action="store_true",
                   help="With --check: exit 1 if the exported skill scores "
                        "below the pass line (70 by default, --min-score "
                        "or --config to change it) — on a folder, if any "
                        "skill is below it")
    k.add_argument("--json", action="store_true",
                   help="With --check: print the score report as "
                        "machine-readable JSON")
    k.add_argument("--min-score", type=int, default=None, metavar="N",
                   help="With --check or --gate: the score every skill "
                        "must reach (0-100, default 70)")
    k.add_argument("--config", metavar="FILE",
                   help="With --check or --gate: read the pass line and "
                        "the folders to check from a gate config JSON file")
    k.add_argument("--gate", action="store_true",
                   help="Print the GitHub Actions workflow and pre-commit "
                        "hook that gate your skills at the pass line — "
                        "or add --check to run that gate locally now, "
                        "exit 1 on a weak skill or stale copy — "
                        "including a drift step for the installed "
                        "skills/promptsmith/SKILL.md copy unless the "
                        "config pins its own drift list")
    k.add_argument("--drift", action="append", default=[],
                   metavar="PATH",
                   help="With --gate: also guard this installed copy "
                        "in the printed workflow and hook (repeat "
                        "for more copies; joins the default copy or "
                        "the config's drift list, no config needed). "
                        "With --check: diff this installed copy "
                        "against the fresh export right now — a "
                        "stale copy fails --fail the same way a "
                        "weak skill does")
    k.add_argument("--no-drift", action="store_true",
                   help="With --gate: print the workflow and hook "
                        "without the skill drift step")
    k.add_argument("--fix", action="store_true",
                   help="With --gate --check: re-export every stale "
                        "or missing guarded copy in place, then "
                        "re-run the gate — the verdict describes "
                        "the state after the fix")
    k.add_argument("--dry-run", action="store_true",
                   help="With --gate --check --fix: preview the "
                        "repair — name every copy --fix would "
                        "re-export, write nothing, and report the "
                        "gate verdict as it stands. With --restore: "
                        "preview the restore the same way")
    k.add_argument("--restore", action="store_true",
                   help="With --gate --check: undo a --fix "
                        "--backup — put each guarded copy back "
                        "byte-for-byte from its <path>.bak (kept, "
                        "not deleted), then re-run the gate; "
                        "--dry-run previews it. Does not combine "
                        "with --fix or --backup")
    k.add_argument("--backup", action="store_true",
                   help="With --gate --check --fix: keep each "
                        "existing copy --fix overwrites beside it "
                        "as <path>.bak first, so a hand-edited "
                        "vendored copy is never lost to the repair "
                        "(with --dry-run: preview the backups, "
                        "write nothing)")
    k.add_argument("--annotations", action="store_true",
                   help="With --check on a file or folder: also print "
                        "GitHub Actions annotation lines (::warning / "
                        "::error) so each finding shows inline on the "
                        "pull request, on the skill file it belongs to "
                        "(with --json they go in the 'annotations' key "
                        "instead, so stdout stays pure JSON)")
    k.add_argument("--summary", action="store_true",
                   help="With --check on a file or folder: also print "
                        "the check as Markdown — a score table, the "
                        "weakest skills and their top findings — ready "
                        "to paste into a PR body (with --json it goes "
                        "in the 'summary' key instead, so stdout stays "
                        "pure JSON)")
    k.add_argument("--sarif", action="store_true",
                   help="With --check on a file or folder: print the "
                        "check as a SARIF 2.1.0 report instead of the "
                        "table — one rule per rubric part, one result "
                        "per finding — so GitHub code scanning shows "
                        "each finding on the skill file it belongs to "
                        "(redirect stdout to a .sarif file for upload; "
                        "with --json it goes in the 'sarif' key instead)")
    k.add_argument("--junit", action="store_true",
                   help="With --check on a file or folder: print the "
                        "check as a JUnit XML report instead of the "
                        "table — one test suite per skill file, one "
                        "test case per rubric part, each finding a "
                        "failure — so CI test viewers show each finding "
                        "as a failed test case (redirect stdout to a "
                        ".xml file for the report action; with --json "
                        "it goes in the 'junit' key instead)")
    k.add_argument("--diff", action="store_true",
                   help="Compare an installed SKILL.md against the fresh "
                        "export — added, removed and changed sections "
                        "plus the version stamp — and report drift "
                        "(pass the installed file's path; --fail exits "
                        "1 when it drifted, --json prints the payload)")
    k.set_defaults(func=cmd_skill)

    ke = sub.add_parser("skill-enhance", help="Score and rewrite an agent "
                        "skill file (SKILL.md), part by part — or a whole "
                        "folder of skills at once")
    ke.add_argument("file", nargs="?", default=None,
                    help="Skill file to enhance (default: SKILL.md in "
                         "this folder), or a folder of <name>/SKILL.md "
                         "skills to enhance in one batch")
    ke.add_argument("--dry-run", action="store_true",
                    help="Show the score and planned changes, write nothing")
    ke.add_argument("--output", metavar="FILE",
                    help="Write the enhanced skill to FILE instead of "
                         "<file>.enhanced.md (single file only)")
    ke.add_argument("--in-place", action="store_true",
                    help="Overwrite the original (a .bak backup is "
                         "written first)")
    ke.add_argument("--write", action="store_true",
                    help="Folder mode: write each enhanced skill as "
                         "SKILL.enhanced.md next to its original")
    ke.add_argument("--shallow", action="store_true",
                    help="Folder mode: only the folder's own SKILL.md, "
                         "not the ones in subfolders")
    ke.add_argument("--fail", action="store_true",
                    help="Exit 1 if the BEFORE score is below 70 "
                         "(useful in CI) — in folder mode, if any skill's "
                         "AFTER score is below 70")
    ke.add_argument("--json", action="store_true",
                    help="Print the result as machine-readable JSON")
    ke.set_defaults(func=cmd_skill_enhance)

    c = sub.add_parser("compare", help="Compare two prompt files head-to-head")
    c.add_argument("file_a", help="File holding prompt A (whole file = one prompt)")
    c.add_argument("file_b", help="File holding prompt B (whole file = one prompt)")
    c.add_argument("--json", action="store_true",
                   help="Print the comparison as machine-readable JSON")
    c.add_argument("--log", action="store_true",
                   help="Append both runs to .promptsmith/history.jsonl")
    c.add_argument("--diff", action="store_true",
                   help="Also show the word-level changes between A and B")
    c.set_defaults(func=cmd_compare)

    d = sub.add_parser("diff", help="Show word-level changes between two prompts")
    d.add_argument("file_a", help="File holding prompt A (whole file = one prompt)")
    d.add_argument("file_b", help="File holding prompt B (whole file = one prompt)")
    d.add_argument("--json", action="store_true",
                   help="Print the diff as machine-readable JSON")
    d.set_defaults(func=cmd_diff)

    r = sub.add_parser("report", help="Show score history trends per prompt")
    r.add_argument("--json", action="store_true",
                   help="Print the trend table as machine-readable JSON")
    r.set_defaults(func=cmd_report)

    st = sub.add_parser("stats", help="Show project totals across history and library")
    st.add_argument("--tags", metavar="TAGS",
                    help="Scope the totals to saved prompts carrying a tag "
                         "(history runs count when their prompt text matches "
                         "a tagged saved version)")
    st.add_argument("--json", action="store_true",
                    help="Print the totals as machine-readable JSON")
    st.set_defaults(func=cmd_stats)

    m = sub.add_parser("improve", help="Score, enhance and re-score one prompt")
    m.add_argument("prompt", help="The prompt text in quotes")
    m.add_argument("--json", action="store_true",
                   help="Print the result as machine-readable JSON")
    m.add_argument("--log", action="store_true",
                   help="Append the before and after runs to .promptsmith/history.jsonl")
    m.add_argument("--save", metavar="FILE",
                   help="Also save the improved prompt to a file")
    m.add_argument("--diff", action="store_true",
                   help="Also show the word-level changes the improvement made")
    m.set_defaults(func=cmd_improve)

    sv = sub.add_parser("save", help="Save a prompt to the library with a version")
    sv.add_argument("name", help="Name to save it under (re-saving adds a version)")
    sv.add_argument("prompt", help="The prompt text in quotes")
    sv.add_argument("--improve", action="store_true",
                    help="Also save the enhanced version alongside")
    sv.add_argument("--tags", metavar="TAGS",
                    help="Comma-separated tags, e.g. --tags coding,debug")
    sv.add_argument("--force", action="store_true",
                    help="Save even if this exact prompt is already saved "
                    "under this name")
    sv.add_argument("--json", action="store_true",
                    help="Print the saved record as machine-readable JSON")
    sv.set_defaults(func=cmd_save)

    lb = sub.add_parser("library", help="List saved prompts or show one name's history")
    lb.add_argument("name", nargs="?", default=None,
                    help="Show the version history of this name (omit to list all)")
    lb.add_argument("--tags", metavar="TAGS",
                    help="Only names carrying one of these tags, e.g. --tags coding,debug")
    lb.add_argument("--json", action="store_true",
                    help="Print as machine-readable JSON")
    lb.set_defaults(func=cmd_library)

    tg = sub.add_parser("tags", help="List every tag in the library with counts")
    tg.add_argument("--json", action="store_true",
                    help="Print as machine-readable JSON")
    tg.set_defaults(func=cmd_tags)

    rb = sub.add_parser("rollback", help="Restore a saved version as a new version")
    rb.add_argument("name", help="Saved prompt name to roll back")
    rb.add_argument("--to", type=int, default=None, metavar="VERSION",
                    help="Version to restore (default: the previous version)")
    rb.add_argument("--json", action="store_true",
                    help="Print as machine-readable JSON")
    rb.set_defaults(func=cmd_rollback)

    se = sub.add_parser("search", help="Find saved prompts by word or tag")
    se.add_argument("query", help="Word to search in names, prompt text, and tags")
    se.add_argument("--tags", metavar="TAGS",
                    help="Only names carrying one of these tags, e.g. --tags coding,debug")
    se.add_argument("--json", action="store_true",
                    help="Print as machine-readable JSON")
    se.set_defaults(func=cmd_search)

    ck = sub.add_parser("check", help="Re-score the saved library; flag regressions")
    ck.add_argument("name", nargs="?", default=None,
                    help="Check only this saved name (omit for the whole library)")
    ck.add_argument("--tags", metavar="TAGS",
                    help="Only check names carrying one of these tags "
                    "(comma-separated, any match, case-insensitive)")
    ck.add_argument("--fail-on-regression", action="store_true",
                    help="Exit 1 if any prompt scores below its recorded best "
                         "(useful in CI)")
    ck.add_argument("--json", action="store_true",
                    help="Print as machine-readable JSON")
    ck.set_defaults(func=cmd_check)

    au = sub.add_parser("audit", help="Find duplicates, weak keepers, "
                        "untagged and never-improved prompts in the library")
    au.add_argument("--weak", type=int, default=DEFAULT_WEAK, metavar="N",
                    help="Best-version score below this is a weak keeper "
                    f"(default: {DEFAULT_WEAK}, the rubric's weak/okay line)")
    au.add_argument("--fail", action="store_true",
                    help="Exit 1 if anything is found (useful in CI)")
    au.add_argument("--json", action="store_true",
                    help="Print as machine-readable JSON")
    au.set_defaults(func=cmd_audit)

    dr = sub.add_parser("doctor", help="Check the .promptsmith data folder "
                        "for damaged lines; --fix repairs it")
    dr.add_argument("--fix", action="store_true",
                    help="Drop corrupt and incomplete lines (a .bak backup "
                         "is written first)")
    dr.add_argument("--fail", action="store_true",
                    help="Exit 1 if anything is still wrong after any "
                         "repair (useful in CI)")
    dr.add_argument("--json", action="store_true",
                    help="Print as machine-readable JSON")
    dr.set_defaults(func=cmd_doctor)

    rf = sub.add_parser("refresh", help="Re-improve every saved prompt; "
                        "save better rebuilds as new versions")
    rf.add_argument("name", nargs="?", default=None,
                    help="Refresh only this saved name (omit for the whole "
                    "library)")
    rf.add_argument("--tags", metavar="TAGS",
                    help="Only refresh names carrying one of these tags "
                    "(comma-separated, any match, case-insensitive)")
    rf.add_argument("--dry-run", action="store_true",
                    help="Show what would improve, save nothing")
    rf.add_argument("--json", action="store_true",
                    help="Print as machine-readable JSON")
    rf.set_defaults(func=cmd_refresh)

    tk = sub.add_parser("tokens", help="Estimate token count and context usage")
    tk.add_argument("prompt", help="The prompt to measure")
    tk.add_argument("--model", default="gpt-4o",
                    help="Model for context-window share (default: gpt-4o)")
    tk.add_argument("--json", action="store_true",
                    help="Print as machine-readable JSON")
    tk.set_defaults(func=cmd_tokens)

    ct = sub.add_parser("cost", help="Estimate API cost per call and for N calls")
    ct.add_argument("prompt", help="The prompt to price")
    ct.add_argument("--model", default="gpt-4o",
                    help="Model price table (default: gpt-4o; see --prices)")
    ct.add_argument("--calls", type=int, default=1,
                    help="Number of calls for the budget estimate (default: 1)")
    ct.add_argument("--out-ratio", type=float, default=1.0,
                    help="Assumed output length as a multiple of input (default: 1.0)")
    ct.add_argument("--in-price", type=float, default=None,
                    help="Custom input price per 1M tokens (overrides snapshot)")
    ct.add_argument("--out-price", type=float, default=None,
                    help="Custom output price per 1M tokens (overrides snapshot)")
    ct.add_argument("--json", action="store_true",
                    help="Print as machine-readable JSON")
    ct.add_argument("--prices", action="store_true",
                    help="Print the snapshot price table and exit")
    ct.set_defaults(func=cmd_cost)

    ex = sub.add_parser("export", help="Export the prompt library to Markdown or JSON")
    ex.add_argument("name", nargs="?", default=None,
                    help="Export only this saved name (omit for the whole library)")
    ex.add_argument("--format", choices=["md", "json"], default="md",
                    help="Output format (default: md)")
    ex.add_argument("-o", "--output", default=None,
                    help="Write to FILE instead of stdout")
    ex.add_argument("--tags", metavar="TAGS",
                    help="Export only versions carrying one of these tags "
                    "(comma-separated, any match)")
    ex.set_defaults(func=cmd_export)

    im = sub.add_parser("import", help="Import a promptsmith JSON export into the library")
    im.add_argument("file", help="JSON file from `promptsmith export --format json`")
    im.add_argument("--json", action="store_true",
                    help="Print the import report as machine-readable JSON")
    im.set_defaults(func=cmd_import)

    dl = sub.add_parser("delete", help="Remove a saved prompt or one version from the library")
    dl.add_argument("name", help="Saved prompt name to delete")
    dl.add_argument("--version", type=int, default=None, metavar="VERSION",
                    help="Delete only this version (default: all versions)")
    dl.add_argument("--json", action="store_true",
                    help="Print the delete report as machine-readable JSON")
    dl.set_defaults(func=cmd_delete)

    rn = sub.add_parser("rename", help="Rename a saved prompt — every version moves")
    rn.add_argument("old", help="Current saved prompt name")
    rn.add_argument("new", help="New name (must not already exist)")
    rn.add_argument("--json", action="store_true",
                    help="Print the rename report as machine-readable JSON")
    rn.set_defaults(func=cmd_rename)

    pr = sub.add_parser("prune", help="Keep the best versions per name; "
                        "drop old score history")
    pr.add_argument("--keep", type=int, default=DEFAULT_KEEP, metavar="N",
                    help="Keep this many best versions per name "
                         "(default: 2)")
    pr.add_argument("--history-days", type=int, default=DEFAULT_HISTORY_DAYS,
                    metavar="DAYS",
                    help="Drop history records older than this many days "
                         "(default: 30)")
    pr.add_argument("--library-only", action="store_true",
                    help="Prune the library only — leave the history alone")
    pr.add_argument("--history-only", action="store_true",
                    help="Prune the history only — leave the library alone")
    pr.add_argument("--dry-run", action="store_true",
                    help="Show what would be dropped, delete nothing")
    pr.add_argument("--json", action="store_true",
                    help="Print the prune report as machine-readable JSON")
    pr.set_defaults(func=cmd_prune)

    ni = sub.add_parser("init", help="Start a PromptSmith project folder with demo prompts")
    ni.add_argument("dir", nargs="?", default=".",
                    help="Project folder (default: current dir; created if missing)")
    ni.add_argument("--bare", action="store_true",
                    help="Only create .promptsmith/ — skip demo seeds and PROMPTS.md")
    ni.add_argument("--force", action="store_true",
                    help="Top up an existing project instead of refusing")
    ni.add_argument("--json", action="store_true",
                    help="Print the result as machine-readable JSON")
    ni.set_defaults(func=cmd_init)

    li = sub.add_parser("lint", help="Score prompt files in a repo; fail below --min (CI gate)")
    li.add_argument("paths", nargs="+", metavar="PATH",
                    help="Prompt files or folders (folders: .md/.txt/.prompt, recursive)")
    li.add_argument("--min", type=int, default=LINT_DEFAULT_MIN,
                    help="Minimum score to pass (default: 70)")
    li.add_argument("--json", action="store_true",
                    help="Print the lint report as machine-readable JSON")
    li.set_defaults(func=cmd_lint)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
