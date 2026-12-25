"""Run: python -m unittest discover -s tests -v"""

import contextlib
import io
import json
import os
import tempfile
import unittest

from promptsmith.classifier import load_default
from promptsmith.compare import compare_prompts
from promptsmith.enhancer import enhance, ROLES
from promptsmith.init import init_project
from promptsmith.library import load_library
from promptsmith.scorer import grade, score_prompt
from promptsmith.skills import render_skill, write_skill
from promptsmith.templates import names, placeholders, render


class TestClassifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = load_default()

    def test_code_intent(self):
        intent, conf = self.clf.predict("write a python function to sort numbers")
        self.assertEqual(intent, "code")
        self.assertGreaterEqual(conf, 0.5)

    def test_learn_intent(self):
        intent, _ = self.clf.predict("teach me the key terms of photography")
        self.assertEqual(intent, "learn")

    def test_explain_intent(self):
        intent, _ = self.clf.predict("explain how neural networks work simply")
        self.assertEqual(intent, "explain")

    def test_debug_intent(self):
        intent, _ = self.clf.predict("my program crashes, help me find the bug")
        self.assertEqual(intent, "debug")

    def test_confidence_range(self):
        _, conf = self.clf.predict("anything at all here")
        self.assertGreaterEqual(conf, 0)
        self.assertLessEqual(conf, 1)

    def test_chat_intent(self):
        intent, conf = self.clf.predict("translate good morning to urdu")
        self.assertEqual(intent, "chat")
        self.assertGreaterEqual(conf, 0.5)

    def test_learn_disambiguation(self):
        # "how do i learn X" used to misfire as debug; it must read as learn
        intent, _ = self.clf.predict("how do i learn french verbs fast")
        self.assertEqual(intent, "learn")

    def test_low_confidence_falls_back_to_chat(self):
        from promptsmith.classifier import predict_intent
        intent, conf = predict_intent("zxqw asdf jklm qwerty")
        self.assertLess(conf, 0.35)
        self.assertEqual(intent, "chat")

    def test_holdout_accuracy(self):
        # last example per intent held out, retrain, most must still classify
        from promptsmith.classifier import NaiveBayesIntent
        import json as _json, os as _os
        path = _os.path.join(_os.path.dirname(load_default.__code__.co_filename),
                             "data", "training_prompts.json")
        with open(path, encoding="utf-8") as _f:
            data = _json.load(_f)["intents"]
        clf = NaiveBayesIntent()
        clf.train({k: v[:-1] for k, v in data.items()})
        ok = sum(1 for k, v in data.items() if clf.predict(v[-1])[0] == k)
        self.assertGreaterEqual(ok / len(data), 0.7)


class TestScorer(unittest.TestCase):
    def test_weak_prompt_scores_low(self):
        total, _, _ = score_prompt("help me")
        self.assertLess(total, 50)

    def test_strong_prompt_scores_high(self):
        total, _, _ = score_prompt(
            "Write a cover letter for a data science internship. "
            "Keep it under 250 words in 3 short paragraphs. "
            "Tone: confident but humble. Do not use buzzwords."
        )
        self.assertGreaterEqual(total, 60)

    def test_breakdown_sums(self):
        total, breakdown, _ = score_prompt("explain recursion with an example")
        self.assertEqual(total, sum(breakdown.values()))
        self.assertEqual(set(breakdown), {"clarity", "context", "specificity", "format", "guardrails"})

    def test_grades(self):
        self.assertEqual(grade(90), "excellent")
        self.assertEqual(grade(75), "good")
        self.assertEqual(grade(55), "okay")
        self.assertEqual(grade(20), "weak")


class TestEnhancer(unittest.TestCase):
    def test_enhance_improves_score(self):
        r = enhance("help me with python")
        self.assertGreater(r["after"], r["before"])
        self.assertIn("Guardrails", r["prompt"])
        self.assertIn("Output format", r["prompt"])

    def test_enhance_detects_intent(self):
        r = enhance("teach me photography terms")
        self.assertEqual(r["intent"], "learn")

    def test_enhance_falls_back_on_shaky_intent(self):
        r = enhance("zxqw asdf jklm qwerty")
        self.assertEqual(r["intent"], "chat")
        self.assertLess(r["confidence"], 0.35)


class TestTemplates(unittest.TestCase):
    def test_all_render(self):
        for n in names():
            out = render(n)
            self.assertIn("{", out)  # unfilled placeholders stay visible

    def test_fill_values(self):
        out = render("explain-concept", concept="recursion", level="beginner")
        self.assertIn("recursion", out)
        self.assertNotIn("{concept}", out)

    def test_unknown_raises(self):
        with self.assertRaises(KeyError):
            render("nope-not-real")

    def test_placeholders_found(self):
        self.assertIn("concept", placeholders("explain-concept"))


class TestCLI(unittest.TestCase):
    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def test_score_json_parses(self):
        out = self._run(["score", "help me with python", "--json"])
        data = json.loads(out)
        self.assertEqual(set(data),
                         {"prompt", "score", "grade", "breakdown", "feedback"})
        self.assertLess(data["score"], 50)
        self.assertEqual(data["breakdown"]["clarity"] +
                         data["breakdown"]["context"] +
                         data["breakdown"]["specificity"] +
                         data["breakdown"]["format"] +
                         data["breakdown"]["guardrails"], data["score"])

    def test_enhance_json_parses(self):
        out = self._run(["enhance", "help me with python", "--json"])
        data = json.loads(out)
        self.assertEqual(set(data), {"prompt", "intent", "confidence",
                                     "before", "after", "gain", "enhanced"})
        self.assertGreater(data["after"], data["before"])
        self.assertEqual(data["gain"], data["after"] - data["before"])

    def test_batch_scores_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                         delete=False) as f:
            f.write("help me with python\n\n"
                    "Write a cover letter for a data science internship. "
                    "Keep it under 250 words. Tone: confident.\n")
            path = f.name
        try:
            out = self._run(["batch", path, "--json"])
            data = json.loads(out)
            self.assertEqual(len(data["prompts"]), 2)  # blank line skipped
            self.assertEqual(data["summary"]["count"], 2)
            self.assertLess(data["prompts"][0]["score"],
                            data["prompts"][1]["score"])
        finally:
            os.unlink(path)

    def test_batch_enhance_writes_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                         delete=False) as f:
            f.write("help me with python\nteach me photography terms\n")
            path = f.name
        try:
            self._run(["batch", path, "--enhance"])
            out_path = path + ".enhanced.md"
            self.assertTrue(os.path.exists(out_path))
            with open(out_path) as f:
                content = f.read()
            self.assertIn("## 1.", content)
            self.assertIn("## 2.", content)
            self.assertIn("Guardrails", content)
        finally:
            os.unlink(path)
            if os.path.exists(path + ".enhanced.md"):
                os.unlink(path + ".enhanced.md")


class TestPackaging(unittest.TestCase):
    """Regression test: the intent training data must ship inside the
    installed package, or `promptsmith enhance` crashes with
    FileNotFoundError for anyone installing via pip (found 2026-10-11)."""

    def test_pyproject_declares_package_data(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pyproject = os.path.join(root, "pyproject.toml")
        with open(pyproject, encoding="utf-8") as f:
            content = f.read()
        self.assertIn("[tool.setuptools.package-data]", content)
        self.assertIn("data/*.json", content)

    def test_training_data_sits_inside_package(self):
        import promptsmith
        data_path = os.path.join(os.path.dirname(promptsmith.__file__),
                                 "data", "training_prompts.json")
        self.assertTrue(os.path.isfile(data_path),
                        f"missing from package: {data_path}")
        with open(data_path, encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("intents", data)
        self.assertGreater(len(data["intents"]), 0)

    def test_end_to_end_enhance(self):
        # the exact path that crashed on pip installs before the fix
        result = enhance("write a story about a dog")
        self.assertGreater(result["after"], result["before"])


class TestSkill(unittest.TestCase):
    def test_frontmatter(self):
        md = render_skill()
        self.assertTrue(md.startswith("---\n"))
        self.assertIn("name: promptsmith", md)
        self.assertIn("description:", md)
        self.assertIn("version: 1.53.0", md)

    def test_covers_all_five_checks(self):
        md = render_skill()
        for check in ["clarity", "context", "specificity", "format", "guardrails"]:
            self.assertIn(check, md, f"skill missing check: {check}")
        self.assertIn("20 points each", md)

    def test_covers_all_intent_roles(self):
        md = render_skill()
        self.assertEqual(len(ROLES), 8)
        for intent in ROLES:
            self.assertIn(f"### {intent}", md, f"skill missing role: {intent}")

    def test_example_is_real_enhance_output(self):
        # the worked example must come from the real pipeline, gain included
        from promptsmith.skills import EXAMPLE_ROUGH
        md = render_skill()
        result = enhance(EXAMPLE_ROUGH)
        self.assertGreater(result["after"], result["before"])
        self.assertIn(str(result["before"]), md)
        self.assertIn(str(result["after"]), md)
        self.assertIn(result["prompt"].split("\n")[0], md)

    def test_write_skill_creates_layout(self):
        with tempfile.TemporaryDirectory() as d:
            path = write_skill(d)
            self.assertEqual(path, os.path.join(d, "promptsmith", "SKILL.md"))
            self.assertTrue(os.path.isfile(path))
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), render_skill())

    def test_skill_cli_prints_and_writes(self):
        from promptsmith.cli import main
        with tempfile.TemporaryDirectory() as d:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                main(["skill", "--out", d])
            self.assertIn("Skill written to:", out.getvalue())
            self.assertTrue(os.path.isfile(os.path.join(d, "promptsmith", "SKILL.md")))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            main(["skill"])
        self.assertTrue(out.getvalue().startswith("---\nname: promptsmith"))

    def test_skill_teaches_the_loop(self):
        # v1.8.0: the skill must teach the full score→prove→keep loop,
        # not just the 5-check rubric
        md = render_skill()
        self.assertIn("## The improvement loop", md)
        self.assertIn("Prove it got better", md)
        self.assertIn("margin", md)
        self.assertIn("version history", md)
        self.assertIn("score` → `improve` → `compare`", md)

    def test_example_is_real_improve_output(self):
        # the worked example must come from the real improve() pipeline,
        # margin and per-check gains included
        from promptsmith.improve import improve_prompt, what_improved
        from promptsmith.skills import EXAMPLE_ROUGH
        md = render_skill()
        result = improve_prompt(EXAMPLE_ROUGH)
        self.assertGreater(result["after"]["score"], result["before"]["score"])
        self.assertIn(str(result["before"]["score"]), md)
        self.assertIn(str(result["after"]["score"]), md)
        self.assertIn(f"+{result['margin']}", md)
        self.assertIn(result["enhanced"].split("\n")[0], md)
        for check, delta in what_improved(result["deltas"], top=3):
            self.assertIn(f"{check} +{delta}", md)

    def test_frontmatter_describes_loop(self):
        md = render_skill()
        self.assertIn("improvement loop", md.split("---")[1])

    def test_version_is_1_43_0(self):
        import promptsmith
        self.assertEqual(promptsmith.__version__, "1.53.0")


class TestCompare(unittest.TestCase):
    WEAK = "help me with python"
    STRONG = ("Write a cover letter for a data science internship. "
              "Keep it under 250 words in 3 short paragraphs. "
              "Tone: confident but humble. Do not use buzzwords.")

    def test_totals_match_scorer(self):
        r = compare_prompts(self.WEAK, self.STRONG)
        ta, _, _ = score_prompt(self.WEAK)
        tb, _, _ = score_prompt(self.STRONG)
        self.assertEqual(r["a"]["score"], ta)
        self.assertEqual(r["b"]["score"], tb)

    def test_deltas_are_b_minus_a(self):
        r = compare_prompts(self.WEAK, self.STRONG)
        for check, delta in r["deltas"].items():
            self.assertEqual(delta, r["b"]["breakdown"][check] -
                             r["a"]["breakdown"][check])

    def test_winner_and_margin(self):
        r = compare_prompts(self.WEAK, self.STRONG)
        self.assertEqual(r["winner"], "b")
        self.assertEqual(r["margin"], r["b"]["score"] - r["a"]["score"])

        r2 = compare_prompts(self.STRONG, self.WEAK)
        self.assertEqual(r2["winner"], "a")
        self.assertEqual(r2["margin"], r2["a"]["score"] - r2["b"]["score"])

    def test_tie(self):
        r = compare_prompts(self.WEAK, self.WEAK)
        self.assertEqual(r["winner"], "tie")
        self.assertEqual(r["margin"], 0)
        self.assertTrue(all(d == 0 for d in r["deltas"].values()))

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def test_cli_json_schema(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(self.WEAK)
            fa = f.name
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(self.STRONG)
            fb = f.name
        try:
            out = self._run(["compare", fa, fb, "--json"])
            data = json.loads(out)
            self.assertEqual(set(data),
                             {"a", "b", "deltas", "winner", "margin"})
            self.assertEqual(data["winner"], "b")
            self.assertEqual(data["margin"],
                             data["b"]["score"] - data["a"]["score"])
        finally:
            os.unlink(fa)
            os.unlink(fb)

    def test_cli_text_output(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(self.WEAK)
            fa = f.name
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(self.STRONG)
            fb = f.name
        try:
            out = self._run(["compare", fa, fb])
            self.assertIn("B wins", out)
            self.assertIn("check", out)
            self.assertIn("Fix A first:", out)
        finally:
            os.unlink(fa)
            os.unlink(fb)

    def test_cli_missing_file(self):
        from promptsmith.cli import main
        with self.assertRaises(SystemExit) as ctx:
            main(["compare", "/nope/missing_a.txt", "/nope/missing_b.txt"])
        self.assertEqual(ctx.exception.code, 1)


class TestHistory(unittest.TestCase):
    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _history_file(self):
        return os.path.join(".promptsmith", "history.jsonl")

    def test_log_writes_jsonl(self):
        from promptsmith.history import log_score
        self._tmp_cwd()
        rec = log_score("help me with python", 37, "weak", {"clarity": 4})
        self.assertTrue(os.path.isfile(self._history_file()))
        self.assertEqual(rec["score"], 37)
        self.assertEqual(rec["prompt"], "help me with python")
        self.assertEqual(rec["grade"], "weak")
        self.assertIn("ts", rec)

    def test_load_roundtrip_keeps_order(self):
        from promptsmith.history import log_score, load_history
        self._tmp_cwd()
        log_score("p1", 30)
        log_score("p1", 50)
        log_score("p2", 80)
        recs = load_history()
        self.assertEqual([r["score"] for r in recs], [30, 50, 80])

    def test_load_missing_file_returns_empty(self):
        from promptsmith.history import load_history
        self._tmp_cwd()
        self.assertEqual(load_history(), [])

    def test_corrupt_lines_are_skipped(self):
        from promptsmith.history import log_score, load_history
        self._tmp_cwd()
        log_score("ok", 40)
        with open(self._history_file(), "a", encoding="utf-8") as f:
            f.write("this is not json\n")
        self.assertEqual(len(load_history()), 1)

    def test_trend_math(self):
        from promptsmith.history import log_score, load_history, trend
        self._tmp_cwd()
        log_score("p1", 30)
        log_score("p1", 50)
        log_score("p2", 90)
        rows = {r["prompt"]: r for r in trend(load_history())}
        self.assertEqual(rows["p1"]["runs"], 2)
        self.assertEqual(rows["p1"]["average"], 40.0)
        self.assertEqual(rows["p1"]["best"], 50)
        self.assertEqual(rows["p1"]["last"], 50)
        self.assertEqual(rows["p1"]["delta"], 20)
        self.assertEqual(rows["p2"]["runs"], 1)
        self.assertEqual(rows["p2"]["delta"], 0)

    def test_sparkline_shapes(self):
        from promptsmith.history import sparkline
        up = sparkline([10, 30, 60, 90])
        self.assertEqual(len(up), 4)
        self.assertLess(up[0], up[-1])  # block codepoints rise with score
        flat = sparkline([50, 50, 50])
        self.assertEqual(len(set(flat)), 1)
        self.assertEqual(sparkline([]), "")

    def test_score_log_flag_writes_file(self):
        from promptsmith.cli import main
        from promptsmith.history import load_history
        self._tmp_cwd()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["score", "help me with python", "--log"])
        recs = load_history()
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["prompt"], "help me with python")

    def test_score_log_flag_works_with_json(self):
        from promptsmith.cli import main
        from promptsmith.history import load_history
        self._tmp_cwd()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["score", "help me with python", "--json", "--log"])
        data = json.loads(buf.getvalue())  # output still pure JSON
        self.assertEqual(len(load_history()), 1)
        self.assertEqual(load_history()[0]["score"], data["score"])

    def test_compare_log_writes_both_runs(self):
        from promptsmith.cli import main
        from promptsmith.history import load_history
        self._tmp_cwd()
        with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                         delete=False) as f:
            f.write("help me with python")
            fa = f.name
        with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                         delete=False) as f:
            f.write("Write a cover letter for a data science internship. "
                    "Keep it under 250 words. Tone: confident.")
            fb = f.name
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                main(["compare", fa, fb, "--log"])
            recs = load_history()
            self.assertEqual(len(recs), 2)
            self.assertLess(recs[0]["score"], recs[1]["score"])
        finally:
            os.unlink(fa)
            os.unlink(fb)

    def test_report_empty_history_message(self):
        from promptsmith.cli import main
        self._tmp_cwd()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["report"])
        self.assertIn("No score history yet", buf.getvalue())

    def test_report_shows_trends_and_verdicts(self):
        from promptsmith.cli import main
        from promptsmith.history import log_score
        self._tmp_cwd()
        log_score("up", 30)
        log_score("up", 70)
        log_score("down", 80)
        log_score("down", 40)
        log_score("flat", 50)
        log_score("flat", 50)
        log_score("new", 60)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["report"])
        out = buf.getvalue()
        for word in ("improving", "slipping", "steady", "baseline"):
            self.assertIn(word, out)
        self.assertIn("▁", out)  # sparkline glyphs render

    def test_report_json_schema(self):
        from promptsmith.cli import main
        from promptsmith.history import log_score
        self._tmp_cwd()
        log_score("iter prompt", 30)
        log_score("iter prompt", 70)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["report", "--json"])
        data = json.loads(buf.getvalue())
        self.assertEqual(len(data), 1)
        row = data[0]
        self.assertEqual(set(row), {"prompt", "runs", "average", "best",
                                   "last", "delta", "spark"})
        self.assertEqual(row["runs"], 2)
        self.assertEqual(row["delta"], 40)
        self.assertEqual(row["average"], 50.0)



class TestImprove(unittest.TestCase):
    WEAK = "help me with python"

    def test_before_after_and_margin(self):
        from promptsmith.improve import improve_prompt
        r = improve_prompt(self.WEAK)
        self.assertIn("intent", r)
        self.assertTrue(r["enhanced"])
        self.assertEqual(r["margin"],
                         r["after"]["score"] - r["before"]["score"])
        self.assertGreaterEqual(r["after"]["score"], r["before"]["score"])

    def test_deltas_match_compare(self):
        from promptsmith.improve import improve_prompt
        r = improve_prompt(self.WEAK)
        cmp = compare_prompts(self.WEAK, r["enhanced"])
        self.assertEqual(r["deltas"], cmp["deltas"])
        self.assertEqual(r["before"]["score"], cmp["a"]["score"])
        self.assertEqual(r["after"]["score"], cmp["b"]["score"])

    def test_confidence_rounded(self):
        from promptsmith.improve import improve_prompt
        r = improve_prompt(self.WEAK)
        self.assertLessEqual(r["confidence"], 1.0)
        self.assertEqual(r["confidence"], round(r["confidence"], 3))

    def test_what_improved_sorts_best_first(self):
        from promptsmith.improve import what_improved
        deltas = {"clarity": 8, "context": 0, "specificity": -2,
                  "format": 16, "guardrails": 5}
        self.assertEqual(what_improved(deltas, top=2),
                         [("format", 16), ("clarity", 8)])

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def test_cli_text_shows_gain_table(self):
        out = self._run(["improve", self.WEAK])
        self.assertIn("Detected intent:", out)
        self.assertIn("Score:", out)
        self.assertIn("What improved:", out)
        self.assertIn("Improved prompt", out)

    def test_cli_json_schema(self):
        out = self._run(["improve", self.WEAK, "--json"])
        data = json.loads(out)
        self.assertEqual(set(data),
                         {"prompt", "intent", "confidence", "before",
                          "after", "deltas", "margin", "enhanced"})
        self.assertEqual(data["margin"],
                         data["after"]["score"] - data["before"]["score"])

    def test_cli_save_writes_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.md")
            out = self._run(["improve", self.WEAK, "--save", path])
            self.assertTrue(os.path.isfile(path))
            with open(path, encoding="utf-8") as f:
                self.assertIn("Task:", f.read())
            self.assertIn("Saved to", out)

    def test_cli_log_writes_both_runs(self):
        from promptsmith.history import load_history
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            from promptsmith.cli import main
            main(["improve", self.WEAK, "--log"])
        recs = load_history()
        self.assertEqual(len(recs), 2)
        self.assertEqual(recs[0]["prompt"], self.WEAK)
        self.assertNotEqual(recs[0]["prompt"], recs[1]["prompt"])

    def test_cli_diff_shows_change_block(self):
        out = self._run(["improve", self.WEAK, "--diff"])
        self.assertIn("What changed:", out)
        self.assertIn("words", out)
        # changed words are marked with -dashes- and +pluses+
        self.assertIn("+", out)

    def test_cli_no_diff_block_by_default(self):
        out = self._run(["improve", self.WEAK])
        self.assertNotIn("What changed:", out)

    def test_cli_json_diff_payload(self):
        out = self._run(["improve", self.WEAK, "--json", "--diff"])
        data = json.loads(out)
        self.assertIn("diff", data)
        self.assertIn("stats", data["diff"])
        self.assertIn("segments", data["diff"])
        self.assertTrue(data["diff"]["segments"])
        self.assertGreaterEqual(data["diff"]["stats"]["added"], 0)

    def test_cli_json_has_no_diff_key_without_flag(self):
        out = self._run(["improve", self.WEAK, "--json"])
        data = json.loads(out)
        self.assertNotIn("diff", data)


class TestLibrary(unittest.TestCase):
    WEAK = "help me with python"

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def test_save_writes_jsonl_with_version_one(self):
        from promptsmith.library import save_entry
        self._tmp_cwd()
        rec = save_entry("py-help", self.WEAK)
        self.assertTrue(os.path.isfile(".promptsmith/library.jsonl"))
        self.assertEqual(rec["version"], 1)
        self.assertEqual(rec["name"], "py-help")
        self.assertEqual(rec["score"], rec["score"])
        self.assertIsNone(rec["enhanced"])
        self.assertIn("ts", rec)

    def test_re_save_increments_version(self):
        from promptsmith.library import save_entry, entries_for
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        rec2 = save_entry("py-help", "help me with python 3")
        self.assertEqual(rec2["version"], 2)
        self.assertEqual(len(entries_for("py-help")), 2)

    def test_save_improve_records_enhanced_and_before(self):
        from promptsmith.library import save_entry
        self._tmp_cwd()
        rec = save_entry("py-help", self.WEAK, enhance_it=True)
        self.assertTrue(rec["enhanced"])
        self.assertIsNotNone(rec["before_score"])
        self.assertGreaterEqual(rec["score"], rec["before_score"])

    def test_tags_roundtrip(self):
        from promptsmith.library import save_entry, load_library
        self._tmp_cwd()
        save_entry("py-help", self.WEAK, tags=["coding", "debug", "  "])
        recs = load_library()
        self.assertEqual(recs[0]["tags"], ["coding", "debug"])

    def test_corrupt_lines_skipped(self):
        from promptsmith.library import load_library
        self._tmp_cwd()
        os.makedirs(".promptsmith", exist_ok=True)
        with open(".promptsmith/library.jsonl", "w", encoding="utf-8") as f:
            f.write('{"name": "good", "version": 1, "score": 80}\n')
            f.write("not json at all\n")
            f.write('{"name": "good", "version": 2, "score": 90}\n')
        recs = load_library()
        self.assertEqual(len(recs), 2)
        self.assertEqual([r["score"] for r in recs], [80, 90])

    def test_summarize_math(self):
        from promptsmith.library import save_entry, summarize
        self._tmp_cwd()
        save_entry("a", self.WEAK)
        save_entry("a", "write a python function that sorts a list")
        rows = summarize()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["versions"], 2)
        self.assertEqual(rows[0]["best"], max(rows[0]["last"], rows[0]["best"]))
        self.assertIn("delta", rows[0])
        self.assertIn("tags", rows[0])

    def test_cli_save_prints_version(self):
        self._tmp_cwd()
        out = self._run(["save", "py-help", self.WEAK, "--tags", "coding"])
        self.assertIn("Saved:", out)
        self.assertIn("py-help", out)
        self.assertIn("v1", out)
        self.assertTrue(os.path.isfile(".promptsmith/library.jsonl"))

    def test_cli_library_list_and_history(self):
        self._tmp_cwd()
        self._run(["save", "py-help", self.WEAK])
        self._run(["save", "py-help", "write a python function that sorts a list"])
        out = self._run(["library"])
        self.assertIn("Prompt library", out)
        self.assertIn("py-help", out)
        out2 = self._run(["library", "py-help"])
        self.assertIn("version(s)", out2)
        self.assertIn("v1", out2)
        self.assertIn("v2", out2)

    def test_cli_library_json_schema(self):
        self._tmp_cwd()
        self._run(["save", "py-help", self.WEAK, "--tags", "coding"])
        data = json.loads(self._run(["library", "--json"]))
        self.assertEqual(len(data), 1)
        self.assertEqual(set(data[0]),
                         {"name", "versions", "last", "best",
                          "delta", "tags", "saved"})
        data2 = json.loads(self._run(["library", "py-help", "--json"]))
        self.assertEqual(data2[0]["name"], "py-help")
        self.assertEqual(data2[0]["version"], 1)

    def test_cli_library_empty_and_unknown_name(self):
        self._tmp_cwd()
        out = self._run(["library"])
        self.assertIn("Library is empty", out)
        self._run(["save", "py-help", self.WEAK])
        out2 = self._run(["library", "nope"])
        self.assertIn('No saved prompt named "nope"', out2)


class TestTokens(unittest.TestCase):
    def test_estimate_empty(self):
        from promptsmith.tokens import estimate_tokens
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("   "), 0)

    def test_estimate_basic(self):
        from promptsmith.tokens import estimate_tokens
        # ~4 chars per token heuristic
        t = estimate_tokens("Write a short poem about the sea.")
        self.assertGreater(t, 5)
        self.assertLess(t, 15)

    def test_estimate_long_words(self):
        from promptsmith.tokens import estimate_tokens
        short = estimate_tokens("cat dog bird")
        longw = estimate_tokens("antidisestablishmentarianism " * 5)
        self.assertGreater(longw, short)

    def test_token_report(self):
        from promptsmith.tokens import token_report
        r = token_report("Hello world, this is a test prompt.")
        self.assertIn("tokens", r)
        self.assertIn("context_share", r)
        self.assertEqual(r["model"], "gpt-4o")
        self.assertGreater(r["tokens"], 0)

    def test_token_report_json_schema(self):
        from promptsmith.tokens import token_report
        r = token_report("Test", model="claude-3-5-sonnet")
        self.assertEqual(set(r),
                         {"prompt", "tokens", "characters", "words",
                          "model", "context_window", "context_share", "note"})

    def test_context_share(self):
        from promptsmith.tokens import context_share
        self.assertAlmostEqual(context_share(64000, "gpt-4o"), 0.5)
        self.assertAlmostEqual(context_share(0, "gpt-4o"), 0.0)


class TestCost(unittest.TestCase):
    def test_cost_math_custom_prices(self):
        from promptsmith.cost import cost_estimate
        r = cost_estimate(1_000_000, 500_000, in_price=2.0, out_price=8.0)
        self.assertAlmostEqual(r["in_cost_usd"], 2.0)
        self.assertAlmostEqual(r["out_cost_usd"], 4.0)
        self.assertAlmostEqual(r["total_usd"], 6.0)
        self.assertTrue(r["prices_custom"])
        self.assertIsNone(r["prices_checked"])

    def test_cost_model_table(self):
        from promptsmith.cost import cost_estimate
        r = cost_estimate(1_000_000, 0, model="gpt-4o")
        self.assertEqual(r["in_cost_usd"], 2.50)
        self.assertEqual(r["model"], "gpt-4o")
        self.assertFalse(r["prices_custom"])
        self.assertEqual(r["prices_checked"], "2026-10-19")

    def test_cost_unknown_model(self):
        from promptsmith.cost import cost_estimate
        with self.assertRaises(ValueError) as ctx:
            cost_estimate(100, 100, model="does-not-exist")
        self.assertIn("gpt-4o", str(ctx.exception))

    def test_cost_zero_tokens(self):
        from promptsmith.cost import cost_estimate
        r = cost_estimate(0, 0, model="gpt-4o")
        self.assertEqual(r["total_usd"], 0)

    def test_cost_report_schema(self):
        from promptsmith.cost import cost_report
        r = cost_report("help me with python", model="claude-sonnet-5.5", calls=1000)
        expected = {"prompt", "tokens", "out_tokens_estimate", "out_ratio",
                    "calls", "cost_per_call_usd", "budget_usd", "model",
                    "in_price_per_1m", "out_price_per_1m", "prices_custom",
                    "prices_checked", "note"}
        self.assertEqual(set(r), expected)
        self.assertAlmostEqual(r["budget_usd"], r["cost_per_call_usd"] * 1000, places=3)
        self.assertEqual(r["model"], "claude-sonnet-5.5")

    def test_cost_report_out_ratio(self):
        from promptsmith.cost import cost_report
        r = cost_report("help me with python", out_ratio=0.5)
        self.assertEqual(r["out_tokens_estimate"], round(r["tokens"] * 0.5))
        with self.assertRaises(ValueError):
            cost_report("x", calls=0)

    def test_cli_cost_text(self):
        from promptsmith.cli import build_parser
        args = build_parser().parse_args(["cost", "help me with python",
                                          "--model", "gpt-4o", "--calls", "1000"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            args.func(args)
        out = buf.getvalue()
        self.assertIn("Cost:", out)
        self.assertIn("Budget:", out)
        self.assertIn("1,000 calls", out)

    def test_cli_cost_json_and_prices(self):
        from promptsmith.cli import build_parser
        args = build_parser().parse_args(["cost", "hello", "--json"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            args.func(args)
        data = json.loads(buf.getvalue())
        self.assertIn("cost_per_call_usd", data)
        self.assertEqual(data["model"], "gpt-4o")
        args = build_parser().parse_args(["cost", "--prices", "ignored"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            args.func(args)
        self.assertIn("gpt-4o", buf.getvalue())


class TestDiff(unittest.TestCase):
    def test_identical_texts_have_no_changes(self):
        from promptsmith.diff import word_diff, diff_stats
        segs = word_diff("help me with python", "help me with python")
        self.assertTrue(all(op == "keep" for op, _ in segs))
        stats = diff_stats("help me with python", "help me with python")
        self.assertEqual(stats["added"], 0)
        self.assertEqual(stats["removed"], 0)

    def test_addition_and_removal_counts(self):
        from promptsmith.diff import diff_stats
        stats = diff_stats("help me with python", "help me learn python today")
        self.assertEqual(stats["added"], 2)   # learn, today
        self.assertEqual(stats["removed"], 1)  # with
        self.assertEqual(stats["words_before"],
                         stats["unchanged"] + stats["removed"])
        self.assertEqual(stats["words_after"],
                         stats["unchanged"] + stats["added"])

    def test_render_diff_markers(self):
        from promptsmith.diff import render_diff
        out = render_diff("help me with python",
                          "help me learn python", color=False)
        self.assertIn("-with-", out)
        self.assertIn("+learn+", out)
        self.assertIn("help", out)  # unchanged words stay plain

    def test_diff_payload_schema(self):
        from promptsmith.diff import diff_payload
        p = diff_payload("one two", "one three four")
        self.assertEqual(set(p), {"stats", "segments"})
        self.assertEqual(set(p["stats"]),
                         {"words_before", "words_after", "added",
                          "removed", "unchanged"})
        for seg in p["segments"]:
            self.assertIn(seg["op"], {"keep", "del", "ins"})
            self.assertIsInstance(seg["text"], str)

    def test_cli_diff_text_and_json(self):
        from promptsmith.cli import build_parser
        paths = []
        for content in ("help me with python", "help me learn python today"):
            with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                             delete=False) as f:
                f.write(content)
                paths.append(f.name)
        try:
            args = build_parser().parse_args(["diff", paths[0], paths[1]])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                args.func(args)
            out = buf.getvalue()
            self.assertIn("What changed:", out)
            self.assertIn("-with-", out)
            self.assertIn("+learn+", out)
            args = build_parser().parse_args(
                ["diff", paths[0], paths[1], "--json"])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                args.func(args)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["stats"]["removed"], 1)
            self.assertEqual(data["stats"]["added"], 2)
        finally:
            for p in paths:
                os.unlink(p)

    def test_cli_diff_missing_file_exits_1(self):
        from promptsmith.cli import build_parser
        args = build_parser().parse_args(["diff", "/no/such/file", "/nope"])
        with self.assertRaises(SystemExit) as ctx:
            with contextlib.redirect_stdout(io.StringIO()):
                args.func(args)
        self.assertEqual(ctx.exception.code, 1)

    def test_cli_enhance_diff_shows_changes(self):
        from promptsmith.cli import build_parser
        args = build_parser().parse_args(["enhance", "help me with python",
                                          "--diff"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            args.func(args)
        out = buf.getvalue()
        self.assertIn("What changed:", out)
        self.assertTrue("-" in out and "+" in out)

    def test_cli_compare_diff_shows_changes(self):
        from promptsmith.cli import build_parser
        paths = []
        for content in ("help me with python",
                        "Write a cover letter for a data science internship. "
                        "Keep it under 250 words."):
            with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                             delete=False) as f:
                f.write(content)
                paths.append(f.name)
        try:
            args = build_parser().parse_args(
                ["compare", paths[0], paths[1], "--diff"])
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                args.func(args)
            self.assertIn("What changed:", buf.getvalue())
        finally:
            for p in paths:
                os.unlink(p)


class TestCheck(unittest.TestCase):
    WEAK = "help me with python"  # scores 37 on the current rubric

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write_records(self, records):
        os.makedirs(".promptsmith", exist_ok=True)
        with open(".promptsmith/library.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                r.setdefault("tags", [])
                f.write(json.dumps(r) + "\n")

    def _record(self, name, score, prompt=None, enhanced=None):
        return {"name": name, "version": 1, "score": score,
                "prompt": prompt or self.WEAK, "enhanced": enhanced}

    def test_empty_library_returns_empty(self):
        from promptsmith.check import check_library
        self._tmp_cwd()
        self.assertEqual(check_library(), [])

    def test_saved_prompt_is_steady(self):
        from promptsmith.check import check_name
        from promptsmith.library import save_entry
        self._tmp_cwd()
        rec = save_entry("py-help", self.WEAK)
        r = check_name("py-help")
        self.assertEqual(r["verdict"], "steady")
        self.assertEqual(r["delta"], 0)
        self.assertEqual(r["current"], rec["score"])
        self.assertEqual(r["best"], rec["score"])
        self.assertEqual(r["versions"], 1)

    def test_regression_detected(self):
        # a record whose stored score (95) is higher than what the current
        # rubric gives the same text (37) must read as regressed
        from promptsmith.check import check_name
        self._tmp_cwd()
        self._write_records([self._record("py-help", 95)])
        r = check_name("py-help")
        self.assertEqual(r["verdict"], "regressed")
        self.assertLess(r["delta"], 0)
        self.assertEqual(r["delta"], r["current"] - 95)

    def test_improvement_detected(self):
        from promptsmith.check import check_name
        self._tmp_cwd()
        self._write_records([self._record("py-help", 10)])
        r = check_name("py-help")
        self.assertEqual(r["verdict"], "improved")
        self.assertGreater(r["delta"], 0)

    def test_keeper_prefers_enhanced_text(self):
        # --improve saves record the original prompt plus the enhanced text;
        # the check must re-score the enhanced text (the keeper), not the draft
        from promptsmith.check import check_name, keeper_text
        from promptsmith.library import save_entry
        from promptsmith.scorer import score_prompt
        self._tmp_cwd()
        rec = save_entry("py-help", self.WEAK, enhance_it=True)
        self.assertEqual(keeper_text(rec), rec["enhanced"])
        r = check_name("py-help")
        total, _b, _f = score_prompt(rec["enhanced"])
        self.assertEqual(r["current"], total)
        self.assertEqual(r["verdict"], "steady")

    def test_unknown_name_returns_none(self):
        from promptsmith.check import check_name
        self._tmp_cwd()
        self._write_records([self._record("py-help", 95)])
        self.assertIsNone(check_name("no-such-name"))

    def test_check_sorts_regressed_first(self):
        from promptsmith.check import check_library
        self._tmp_cwd()
        self._write_records([self._record("steady-one", 37),
                             self._record("bad-one", 95)])
        results = check_library()
        self.assertEqual([r["name"] for r in results],
                         ["bad-one", "steady-one"])

    def test_cli_check_text_output(self):
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        out = self._run(["check"])
        self.assertIn("py-help", out)
        self.assertIn("steady", out)

    def test_cli_check_unknown_name_message(self):
        self._tmp_cwd()
        self._write_records([self._record("py-help", 37)])
        out = self._run(["check", "no-such-name"])
        self.assertIn('No saved prompt named "no-such-name".', out)

    def test_cli_check_fail_on_regression_exits_1(self):
        from promptsmith.cli import main
        self._tmp_cwd()
        self._write_records([self._record("py-help", 95)])
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stdout(io.StringIO()):
                main(["check", "--fail-on-regression"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_check_no_regression_exits_0(self):
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        with contextlib.redirect_stdout(io.StringIO()):
            from promptsmith.cli import main
            main(["check", "--fail-on-regression"])  # no exception = exit 0

    def test_cli_check_json_schema(self):
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        out = self._run(["check", "--json"])
        data = json.loads(out)
        self.assertEqual(data["checked"], 1)
        self.assertEqual(data["steady"], 1)
        self.assertEqual(data["regressed"], 0)
        self.assertEqual(data["improved"], 0)
        self.assertEqual(len(data["results"]), 1)
        r = data["results"][0]
        for key in ("name", "versions", "current", "best",
                    "delta", "verdict", "tags"):
            self.assertIn(key, r)


class TestRefresh(unittest.TestCase):
    WEAK = "help me with python"  # scores 37; the enhancer rebuilds it to 92

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def test_weak_prompt_improves_and_saves_new_version(self):
        from promptsmith.library import load_library, save_entry
        from promptsmith.refresh import refresh_name
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        r = refresh_name("py-help")
        self.assertEqual(r["verdict"], "improved")
        self.assertEqual(r["before"], 37)
        self.assertEqual(r["after"], 92)
        self.assertEqual(r["delta"], 55)
        self.assertEqual(r["saved_version"], 2)
        self.assertEqual(len(load_library()), 2)
        self.assertEqual(load_library()[-1]["score"], 92)

    def test_second_refresh_is_unchanged(self):
        # the enhancer is idempotent on its own output, so refresh converges
        from promptsmith.library import load_library, save_entry
        from promptsmith.refresh import refresh_name
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        refresh_name("py-help")
        r = refresh_name("py-help")
        self.assertEqual(r["verdict"], "unchanged")
        self.assertEqual(r["delta"], 0)
        self.assertIsNone(r["saved_version"])
        self.assertEqual(len(load_library()), 2)

    def test_dry_run_reports_gain_but_saves_nothing(self):
        from promptsmith.library import load_library, save_entry
        from promptsmith.refresh import refresh_name
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        r = refresh_name("py-help", dry_run=True)
        self.assertEqual(r["verdict"], "improved")
        self.assertEqual(r["delta"], 55)
        self.assertIsNone(r["saved_version"])
        self.assertEqual(len(load_library()), 1)

    def test_unknown_name_returns_none(self):
        from promptsmith.refresh import refresh_name
        self._tmp_cwd()
        self.assertIsNone(refresh_name("no-such-prompt"))

    def test_empty_library_returns_empty(self):
        from promptsmith.refresh import refresh_library
        self._tmp_cwd()
        self.assertEqual(refresh_library(), [])

    def test_tags_filter_scopes_refresh(self):
        from promptsmith.library import save_entry
        from promptsmith.refresh import refresh_library
        self._tmp_cwd()
        save_entry("py-help", self.WEAK, tags=["coding"])
        save_entry("essay-help", "help me write an essay about climate "
                   "change", tags=["writing"])
        rows = refresh_library(tags=["coding"])
        self.assertEqual([r["name"] for r in rows], ["py-help"])
        self.assertEqual(rows[0]["verdict"], "improved")

    def test_cli_text_shows_improved_row_and_saved_version(self):
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        out = self._run(["refresh"])
        self.assertIn("Library refresh", out)
        self.assertIn("py-help", out)
        self.assertIn("improved", out)
        self.assertIn("saved as v2", out)
        self.assertIn("1 improved", out)

    def test_cli_json_schema_and_dry_run(self):
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        data = json.loads(self._run(["refresh", "--json", "--dry-run"]))
        self.assertEqual(data["refreshed"], 1)
        self.assertEqual(data["improved"], 1)
        self.assertEqual(data["unchanged"], 0)
        r = data["results"][0]
        for key in ("name", "versions", "before", "after",
                    "delta", "verdict", "saved_version", "tags"):
            self.assertIn(key, r)
        self.assertIsNone(r["saved_version"])

    def test_skill_mentions_refresh(self):
        from promptsmith.skills import render_skill
        self.assertIn("refresh", render_skill())


class TestCheckTags(unittest.TestCase):
    WEAK = "help me with python"
    ESSAY = "help me write an essay about climate change"

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _seed(self):
        from promptsmith.library import save_entry
        save_entry("py-help", self.WEAK, tags=["coding", "debug"])
        save_entry("essay-help", self.ESSAY, tags=["writing"])

    def test_check_library_filters_any_match(self):
        from promptsmith.check import check_library
        self._tmp_cwd()
        self._seed()
        results = check_library(tags=["debug"])
        self.assertEqual([r["name"] for r in results], ["py-help"])

    def test_check_library_filter_is_case_insensitive(self):
        from promptsmith.check import check_library
        self._tmp_cwd()
        self._seed()
        results = check_library(tags=["CODING"])
        self.assertEqual([r["name"] for r in results], ["py-help"])

    def test_check_library_blank_tags_passes_everything(self):
        from promptsmith.check import check_library
        self._tmp_cwd()
        self._seed()
        self.assertEqual(len(check_library(tags=["", "  "])), 2)

    def test_check_library_filter_keeps_recorded_best(self):
        # the filter applies after scoring: a tagged name's best must count
        # every version, not just the tagged ones
        from promptsmith.check import check_library
        self._tmp_cwd()
        self._seed()
        results = check_library(tags=["coding"])
        self.assertEqual(results[0]["best"], 37)

    def test_cli_check_filters_text(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["check", "--tags", "coding"])
        self.assertIn("py-help", out)
        self.assertNotIn("essay-help", out)

    def test_cli_check_no_match_is_honest(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["check", "--tags", "music"])
        self.assertIn("No saved prompts carry tag(s): music.", out)
        self.assertIn("Saved tags: coding, debug, writing.", out)

    def test_cli_check_json_filtered(self):
        self._tmp_cwd()
        self._seed()
        data = json.loads(self._run(["check", "--tags", "writing",
                                     "--json"]))
        self.assertEqual([r["name"] for r in data["results"]],
                         ["essay-help"])
        self.assertEqual(data["checked"], 1)

    def test_cli_check_name_with_matching_tag_shows(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["check", "py-help", "--tags", "debug"])
        self.assertIn("py-help", out)
        self.assertIn("steady", out)

    def test_cli_check_name_with_other_tag_is_honest(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["check", "py-help", "--tags", "writing"])
        self.assertIn('No versions of "py-help" carry tag(s): writing.', out)

    def test_cli_check_fail_on_regression_respects_filter(self):
        # a regressed prompt outside the filter must not fail CI
        from promptsmith.cli import main
        self._tmp_cwd()
        os.makedirs(".promptsmith", exist_ok=True)
        with open(".promptsmith/library.jsonl", "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"name": "bad-one", "version": 1,
                                "score": 95, "prompt": self.WEAK,
                                "tags": ["writing"]}) + "\n")
        with contextlib.redirect_stdout(io.StringIO()):
            main(["check", "--tags", "coding",
                  "--fail-on-regression"])  # no exception = exit 0

    def test_skill_mentions_check_tags(self):
        from promptsmith.skills import render_skill
        skill = render_skill()
        self.assertIn("`check` (the regression guard; `--tags` scopes it",
                      skill)


class TestExport(unittest.TestCase):
    WEAK = "help me with python"

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def test_empty_library_markdown_is_honest(self):
        from promptsmith.export import export_markdown
        self._tmp_cwd()
        out = export_markdown()
        self.assertIn("No saved prompts yet", out)
        self.assertIn("# Prompt Library", out)

    def test_empty_library_json_schema(self):
        from promptsmith.export import export_json
        self._tmp_cwd()
        data = json.loads(export_json())
        self.assertEqual(data["count"], 0)
        self.assertEqual(data["prompts"], [])
        self.assertEqual(data["tool"], "promptsmith")

    def test_single_entry_markdown(self):
        from promptsmith.export import export_markdown
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        out = export_markdown()
        self.assertIn("## py-help", out)
        self.assertIn("### v1", out)
        self.assertIn(self.WEAK, out)

    def test_enhanced_text_included(self):
        from promptsmith.export import export_markdown
        from promptsmith.library import save_entry
        self._tmp_cwd()
        rec = save_entry("py-help", self.WEAK, enhance_it=True)
        out = export_markdown()
        self.assertIn("**Improved version:**", out)
        self.assertIn(rec["enhanced"][:30], out)

    def test_name_filter(self):
        from promptsmith.export import export_markdown
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        save_entry("other", "write a poem")
        out = export_markdown(name="py-help")
        self.assertIn("## py-help", out)
        self.assertNotIn("## other", out)

    def test_unknown_name_returns_none(self):
        from promptsmith.export import export_markdown, export_json
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        self.assertIsNone(export_markdown(name="nope"))
        self.assertIsNone(export_json(name="nope"))

    def test_versions_oldest_first(self):
        from promptsmith.export import export_payload
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        save_entry("py-help", "help me with python 3")
        payload = export_payload()
        entries = payload["prompts"][0]["entries"]
        self.assertEqual([e["version"] for e in entries], [1, 2])

    def test_cli_export_json(self):
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        out = self._run(["export", "--format", "json"])
        data = json.loads(out)
        self.assertEqual(data["count"], 1)
        self.assertEqual(data["prompts"][0]["name"], "py-help")

    def test_cli_export_unknown_name(self):
        self._tmp_cwd()
        out = self._run(["export", "nope"])
        self.assertIn('No saved prompt named "nope"', out)

    def test_cli_export_to_file(self):
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        out = self._run(["export", "-o", "lib.md"])
        self.assertIn("Exported to lib.md", out)
        self.assertTrue(os.path.isfile("lib.md"))
        with open("lib.md", encoding="utf-8") as f:
            self.assertIn("## py-help", f.read())


class TestExportTags(unittest.TestCase):
    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _seed(self):
        from promptsmith.library import save_entry
        save_entry("py-help", "help me with python", tags=["coding"])
        save_entry("py-help", "help me with python 3",
                   tags=["coding"])
        save_entry("poem", "write a poem about rain", tags=["poetry"])
        save_entry("plain", "help me write an essay")

    def test_payload_filters_any_match(self):
        from promptsmith.export import export_payload
        self._tmp_cwd()
        self._seed()
        payload = export_payload(tags=["coding"])
        self.assertEqual([p["name"] for p in payload["prompts"]],
                         ["py-help"])

    def test_payload_filter_case_insensitive(self):
        from promptsmith.export import export_payload
        self._tmp_cwd()
        self._seed()
        payload = export_payload(tags=["CODING"])
        self.assertEqual(payload["count"], 1)

    def test_payload_blank_tags_pass_everything(self):
        from promptsmith.export import export_payload
        self._tmp_cwd()
        self._seed()
        self.assertEqual(export_payload(tags=["", "  "])["count"], 3)

    def test_payload_version_level_not_name_level(self):
        from promptsmith.export import export_payload
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("mixed", "help me with python")
        save_entry("mixed", "help me with python 3", tags=["coding"])
        payload = export_payload(tags=["coding"])
        entries = payload["prompts"][0]["entries"]
        self.assertEqual([e["version"] for e in entries], [2])

    def test_cli_text_filter(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["export", "--tags", "coding"])
        self.assertIn("## py-help", out)
        self.assertNotIn("## poem", out)
        self.assertNotIn("## plain", out)

    def test_cli_no_match_message_and_saved_tags(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["export", "--tags", "music"])
        self.assertIn("No saved prompts carry tag(s): music.", out)
        self.assertIn("Saved tags: coding, poetry.", out)

    def test_cli_json_filtered(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["export", "--tags", "poetry",
                         "--format", "json"])
        data = json.loads(out)
        self.assertEqual([p["name"] for p in data["prompts"]],
                         ["poem"])

    def test_cli_name_plus_matching_tag(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["export", "py-help", "--tags", "coding"])
        self.assertIn("## py-help", out)

    def test_cli_name_plus_other_tag_refusal(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["export", "py-help", "--tags", "poetry"])
        self.assertIn('No versions of "py-help" carry tag(s): poetry.',
                      out)

    def test_skill_mentions_export_tags(self):
        from promptsmith.skills import render_skill
        self.assertIn("export", render_skill())
        self.assertIn("`--tags` shares only the tagged versions",
                      render_skill())


class TestInit(unittest.TestCase):
    def _tmp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def test_init_creates_project_structure(self):
        target = os.path.join(self._tmp(), "proj")
        r = init_project(target)
        self.assertEqual(r["status"], "created")
        self.assertTrue(os.path.isdir(os.path.join(target, ".promptsmith")))
        self.assertTrue(os.path.isfile(os.path.join(target, "PROMPTS.md")))
        self.assertTrue(os.path.isfile(os.path.join(target, ".promptsmith", "library.jsonl")))
        self.assertTrue(os.path.isfile(os.path.join(target, ".promptsmith", "history.jsonl")))

    def test_seed_scores_are_real(self):
        target = os.path.join(self._tmp(), "proj")
        r = init_project(target)
        self.assertEqual(len(r["seeds"]), 2)
        for seed in r["seeds"]:
            # stored score must be the real scorer output — for the enhanced
            # seed that means the improved text's score, not the raw prompt's
            scored_text = seed["enhanced"] if seed["enhanced"] else seed["prompt"]
            total, _bd, _fb = score_prompt(scored_text)
            self.assertEqual(seed["score"], total)
        by_name = {s["name"]: s for s in r["seeds"]}
        self.assertEqual(by_name["demo-rough"]["grade"], "weak")
        self.assertIsNotNone(by_name["demo-engineered"]["enhanced"])
        self.assertEqual(by_name["demo-engineered"]["before_score"],
                         by_name["demo-rough"]["score"])

    def test_init_again_without_force_refuses(self):
        target = os.path.join(self._tmp(), "proj")
        init_project(target)
        r = init_project(target)
        self.assertEqual(r["status"], "already")
        self.assertEqual(r["files"], [])
        # library still has exactly the two seeds — nothing duplicated
        self.assertEqual(len(load_library(cwd=target)), 2)

    def test_force_tops_up_missing_pieces(self):
        target = os.path.join(self._tmp(), "proj")
        init_project(target)
        os.remove(os.path.join(target, "PROMPTS.md"))
        r = init_project(target, force=True)
        self.assertEqual(r["status"], "topped-up")
        self.assertTrue(os.path.isfile(os.path.join(target, "PROMPTS.md")))
        # seeds are idempotent — no duplicates on top-up
        self.assertEqual(len(load_library(cwd=target)), 2)

    def test_bare_creates_only_psdir(self):
        target = os.path.join(self._tmp(), "proj")
        r = init_project(target, bare=True)
        self.assertTrue(os.path.isdir(os.path.join(target, ".promptsmith")))
        self.assertFalse(os.path.isfile(os.path.join(target, "PROMPTS.md")))
        self.assertEqual(r["seeds"], [])
        self.assertEqual(load_library(cwd=target), [])

    def test_cli_init_text_output(self):
        target = os.path.join(self._tmp(), "proj")
        out = self._run(["init", target])
        self.assertIn("PromptSmith project ready", out)
        self.assertIn("demo-rough", out)
        self.assertIn("demo-engineered", out)
        self.assertIn("promptsmith save", out)

    def test_cli_init_json_schema(self):
        target = os.path.join(self._tmp(), "proj")
        out = self._run(["init", target, "--json"])
        payload = json.loads(out)
        self.assertEqual(payload["status"], "created")
        self.assertIn(".promptsmith/library.jsonl", payload["files"])
        self.assertEqual(len(payload["seeds"]), 2)
        self.assertNotIn("enhanced", payload["seeds"][0])  # slimmed schema
        self.assertEqual(payload["seeds"][1]["score"], 92)

    def test_cli_init_already_message(self):
        target = os.path.join(self._tmp(), "proj")
        self._run(["init", target])
        out = self._run(["init", target])
        self.assertIn("already a PromptSmith project", out)


class TestImport(unittest.TestCase):
    WEAK = "help me with python"

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _export_file(self):
        from promptsmith.export import export_json
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        save_entry("py-help", "help me with python 3", enhance_it=True)
        path = os.path.join(os.getcwd(), "shared.json")
        with open(path, "w", encoding="utf-8") as f:
            f.write(export_json())
        return path

    def test_roundtrip_preserves_scores_and_versions(self):
        from promptsmith.importing import import_file
        from promptsmith.library import load_library
        path = self._export_file()
        self._tmp_cwd()
        report = import_file(path)
        self.assertEqual(report["imported"], 2)
        self.assertEqual(report["skipped"], 0)
        records = load_library()
        self.assertEqual([r["version"] for r in records], [1, 2])
        self.assertEqual(records[0]["score"], 37)
        self.assertGreater(records[1]["score"], records[0]["score"])
        self.assertIsNotNone(records[1]["enhanced"])

    def test_second_import_skips_duplicates(self):
        from promptsmith.importing import import_file
        path = self._export_file()
        self._tmp_cwd()
        import_file(path)
        report = import_file(path)
        self.assertEqual(report["imported"], 0)
        self.assertEqual(report["skipped"], 2)

    def test_version_continues_after_existing(self):
        from promptsmith.importing import import_file
        from promptsmith.library import load_library, save_entry
        path = self._export_file()
        self._tmp_cwd()
        save_entry("py-help", "an unrelated saved prompt")
        report = import_file(path)
        self.assertEqual(report["imported"], 2)
        versions = [r["version"] for r in load_library()]
        self.assertEqual(versions, [1, 2, 3])

    def test_non_promptsmith_export_refused(self):
        from promptsmith.importing import import_payload
        self._tmp_cwd()
        with self.assertRaises(ValueError):
            import_payload({"tool": "other-tool", "prompts": []})
        with self.assertRaises(ValueError):
            import_payload({"tool": "promptsmith"})

    def test_malformed_json_file_refused(self):
        from promptsmith.importing import import_file
        self._tmp_cwd()
        with open("bad.json", "w", encoding="utf-8") as f:
            f.write("{not json")
        with self.assertRaises(ValueError):
            import_file("bad.json")

    def test_cli_import_text_and_json(self):
        from promptsmith.library import load_library
        path = self._export_file()
        self._tmp_cwd()
        out = self._run(["import", path])
        self.assertIn("Imported 2 prompt version(s)", out)
        self.assertIn("py-help", out)
        self.assertEqual(len(load_library()), 2)
        out = self._run(["import", path, "--json"])
        data = json.loads(out)
        self.assertEqual(data["imported"], 0)
        self.assertEqual(data["skipped"], 2)

    def test_cli_import_missing_file_exits_1(self):
        from promptsmith.cli import main
        self._tmp_cwd()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                main(["import", "nope.json"])
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("No such file", buf.getvalue())

    def test_skill_mentions_import(self):
        md = render_skill()
        self.assertIn("`import`", md)


class TestStats(unittest.TestCase):
    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def test_empty_payload(self):
        from promptsmith.stats import stats_payload
        self._tmp_cwd()
        p = stats_payload()
        self.assertFalse(p["has_data"])
        self.assertEqual(p["history"]["runs"], 0)
        self.assertEqual(p["history"]["average"], None)
        self.assertEqual(p["library"]["names"], 0)
        self.assertEqual(p["library"]["best"], None)

    def test_history_aggregates(self):
        from promptsmith.history import log_score
        from promptsmith.stats import stats_payload
        self._tmp_cwd()
        log_score("p1", 30, intent="learn")
        log_score("p1", 50, intent="learn")
        log_score("p2", 80, intent="code")
        h = stats_payload()["history"]
        self.assertEqual(h["runs"], 3)
        self.assertEqual(h["prompts"], 2)
        self.assertEqual(h["average"], 53.3)
        self.assertEqual(h["best"], 80)
        self.assertEqual(h["best_prompt"], "p2")
        self.assertEqual(h["worst"], 30)
        self.assertEqual(h["worst_prompt"], "p1")
        self.assertEqual(h["by_intent"]["learn"], {"runs": 2, "average": 40.0})
        self.assertEqual(h["by_intent"]["code"], {"runs": 1, "average": 80.0})

    def test_library_aggregates(self):
        from promptsmith.stats import stats_payload
        self._tmp_cwd()
        os.makedirs(".promptsmith", exist_ok=True)
        with open(".promptsmith/library.jsonl", "w", encoding="utf-8") as f:
            f.write('{"name": "good", "version": 1, "score": 80}\n')
            f.write('{"name": "good", "version": 2, "score": 90}\n')
            f.write('{"name": "other", "version": 1, "score": 70}\n')
        lib = stats_payload()["library"]
        self.assertEqual(lib["names"], 2)
        self.assertEqual(lib["versions"], 3)
        self.assertEqual(lib["best"], 90)
        self.assertEqual(lib["best_name"], "good")

    def test_cli_text(self):
        from promptsmith.cli import main
        from promptsmith.history import log_score
        self._tmp_cwd()
        log_score("p1", 30, intent="learn")
        log_score("p2", 80, intent="code")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["stats"])
        out = buf.getvalue()
        self.assertIn("Project stats", out)
        self.assertIn("2 runs", out)
        self.assertIn("best 80", out)
        self.assertIn("worst 30", out)

    def test_cli_json_schema(self):
        from promptsmith.cli import main
        from promptsmith.history import log_score
        self._tmp_cwd()
        log_score("p1", 30)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["stats", "--json"])
        data = json.loads(buf.getvalue())
        self.assertEqual(set(data.keys()), {"history", "library", "has_data"})
        self.assertTrue(data["has_data"])
        self.assertEqual(data["history"]["runs"], 1)

    def test_cli_empty_message(self):
        from promptsmith.cli import main
        self._tmp_cwd()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["stats"])
        self.assertIn("No data yet", buf.getvalue())

    def test_skill_mentions_stats(self):
        md = render_skill()
        self.assertIn("`stats`", md)

    def test_score_log_records_intent(self):
        from promptsmith.cli import main
        from promptsmith.history import load_history
        self._tmp_cwd()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["score", "help me with python", "--log"])
        recs = load_history()
        self.assertEqual(len(recs), 1)
        self.assertIsInstance(recs[0]["intent"], str)
        self.assertTrue(recs[0]["intent"])


class TestStatsTags(unittest.TestCase):
    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _write_library(self, rows):
        os.makedirs(".promptsmith", exist_ok=True)
        with open(".promptsmith/library.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    def test_library_filter_is_version_level(self):
        from promptsmith.stats import stats_payload
        self._tmp_cwd()
        self._write_library([
            {"name": "a", "version": 1, "score": 40,
             "prompt": "p-a1", "tags": []},
            {"name": "a", "version": 2, "score": 90,
             "prompt": "p-a2", "tags": ["coding"]},
            {"name": "b", "version": 1, "score": 70,
             "prompt": "p-b1", "tags": ["poetry"]},
        ])
        lib = stats_payload(tags=["coding"])["library"]
        self.assertEqual(lib["names"], 1)
        self.assertEqual(lib["versions"], 1)
        self.assertEqual(lib["best"], 90)
        self.assertEqual(lib["best_name"], "a")

    def test_history_scoped_by_prompt_text(self):
        from promptsmith.history import log_score
        from promptsmith.stats import stats_payload
        self._tmp_cwd()
        self._write_library([
            {"name": "a", "version": 1, "score": 90,
             "prompt": "tagged prompt", "tags": ["coding"]},
            {"name": "b", "version": 1, "score": 70,
             "prompt": "other prompt", "tags": ["poetry"]},
        ])
        log_score("tagged prompt", 90, intent="code")
        log_score("other prompt", 70, intent="code")
        h = stats_payload(tags=["coding"])["history"]
        self.assertEqual(h["runs"], 1)
        self.assertEqual(h["prompts"], 1)
        self.assertEqual(h["average"], 90.0)
        self.assertEqual(h["best_prompt"], "tagged prompt")
        self.assertEqual(h["by_intent"]["code"], {"runs": 1, "average": 90.0})

    def test_tags_case_insensitive_any_match(self):
        from promptsmith.stats import stats_payload
        self._tmp_cwd()
        self._write_library([
            {"name": "a", "version": 1, "score": 80,
             "prompt": "p-a", "tags": ["Coding"]},
            {"name": "b", "version": 1, "score": 70,
             "prompt": "p-b", "tags": ["poetry"]},
        ])
        lib = stats_payload(tags=["CODING", "music"])["library"]
        self.assertEqual(lib["names"], 1)
        self.assertEqual(lib["best_name"], "a")

    def test_blank_tags_pass_everything(self):
        from promptsmith.stats import stats_payload
        self._tmp_cwd()
        self._write_library([
            {"name": "a", "version": 1, "score": 80,
             "prompt": "p-a", "tags": ["coding"]},
        ])
        p = stats_payload(tags=[" ", ""])
        self.assertEqual(p["library"]["names"], 1)
        self.assertNotIn("tags", p)

    def test_cli_text_filtered(self):
        from promptsmith.cli import main
        from promptsmith.history import log_score
        self._tmp_cwd()
        self._write_library([
            {"name": "a", "version": 1, "score": 90,
             "prompt": "tagged prompt", "tags": ["coding"]},
        ])
        log_score("tagged prompt", 90)
        log_score("untracked prompt", 30)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["stats", "--tags", "coding"])
        out = buf.getvalue()
        self.assertIn("tag(s): coding", out)
        self.assertIn("1 runs", out)
        self.assertIn("best 90", out)

    def test_cli_library_only_still_has_data(self):
        from promptsmith.cli import main
        self._tmp_cwd()
        self._write_library([
            {"name": "a", "version": 1, "score": 90,
             "prompt": "p-a", "tags": ["coding"]},
        ])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["stats", "--tags", "coding"])
        out = buf.getvalue()
        self.assertIn("Library — 1 name(s), 1 version(s)", out)
        self.assertIn("0 runs", out)

    def test_cli_miss_message_lists_saved_tags(self):
        from promptsmith.cli import main
        self._tmp_cwd()
        self._write_library([
            {"name": "a", "version": 1, "score": 80,
             "prompt": "p-a", "tags": ["coding"]},
        ])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["stats", "--tags", "music"])
        out = buf.getvalue()
        self.assertIn("No saved prompts carry tag(s): music.", out)
        self.assertIn("Saved tags: coding.", out)

    def test_cli_empty_data_message(self):
        from promptsmith.cli import main
        self._tmp_cwd()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["stats", "--tags", "coding"])
        self.assertIn("No data yet", buf.getvalue())

    def test_cli_json_filtered_with_tags_field(self):
        from promptsmith.cli import main
        from promptsmith.history import log_score
        self._tmp_cwd()
        self._write_library([
            {"name": "a", "version": 1, "score": 90,
             "prompt": "tagged prompt", "tags": ["coding"]},
        ])
        log_score("tagged prompt", 90)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["stats", "--tags", "coding", "--json"])
        data = json.loads(buf.getvalue())
        self.assertEqual(data["tags"], ["coding"])
        self.assertEqual(data["history"]["runs"], 1)
        self.assertEqual(data["library"]["names"], 1)

    def test_skill_mentions_stats_tags(self):
        md = render_skill()
        self.assertIn("`stats`", md)
        self.assertIn("`--tags` scopes it to one tag", md)


class TestRollback(unittest.TestCase):
    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def test_default_rolls_back_to_previous_version(self):
        from promptsmith.library import save_entry, entries_for
        from promptsmith.rollback import rollback_entry
        self._tmp_cwd()
        v1 = save_entry("py-help", "help me with python")
        save_entry("py-help", "help me with python 3 and pip")
        result = rollback_entry("py-help")
        self.assertEqual(result["from_version"], 1)
        self.assertEqual(result["to_version"], 3)
        self.assertEqual(result["restored"], "help me with python")
        self.assertEqual(result["score"], v1["score"])
        self.assertEqual(entries_for("py-help")[-1]["prompt"],
                         "help me with python")

    def test_to_specific_version(self):
        from promptsmith.library import save_entry, entries_for
        from promptsmith.rollback import rollback_entry
        self._tmp_cwd()
        save_entry("py-help", "help me with python")
        save_entry("py-help", "help me with python 3")
        save_entry("py-help", "help me with python 3 and pip")
        result = rollback_entry("py-help", version=2)
        self.assertEqual(result["from_version"], 2)
        self.assertEqual(result["to_version"], 4)
        self.assertEqual(entries_for("py-help")[-1]["prompt"],
                         "help me with python 3")

    def test_restores_enhanced_keeper_not_original(self):
        from promptsmith.library import save_entry, entries_for
        from promptsmith.rollback import rollback_entry
        self._tmp_cwd()
        rec = save_entry("py-help", "help me with python", enhance_it=True)
        self.assertTrue(rec["enhanced"])
        save_entry("py-help", "help me with python 3 and pip")
        result = rollback_entry("py-help")
        self.assertEqual(result["restored"], rec["enhanced"])

    def test_tags_carry_over(self):
        from promptsmith.library import save_entry, entries_for
        from promptsmith.rollback import rollback_entry
        self._tmp_cwd()
        save_entry("py-help", "help me with python", tags=["coding"])
        save_entry("py-help", "help me with python 3")
        result = rollback_entry("py-help")
        self.assertIn("coding", entries_for("py-help")[-1]["tags"])

    def test_unknown_name_raises(self):
        from promptsmith.rollback import rollback_entry
        self._tmp_cwd()
        with self.assertRaises(ValueError):
            rollback_entry("nope")

    def test_single_version_raises(self):
        from promptsmith.library import save_entry
        from promptsmith.rollback import rollback_entry
        self._tmp_cwd()
        save_entry("py-help", "help me with python")
        with self.assertRaises(ValueError):
            rollback_entry("py-help")

    def test_to_latest_and_out_of_range_raise(self):
        from promptsmith.library import save_entry
        from promptsmith.rollback import rollback_entry
        self._tmp_cwd()
        save_entry("py-help", "help me with python")
        save_entry("py-help", "help me with python 3")
        with self.assertRaises(ValueError):
            rollback_entry("py-help", version=2)
        with self.assertRaises(ValueError):
            rollback_entry("py-help", version=9)

    def test_cli_text_and_json(self):
        from promptsmith.cli import main
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", "help me with python")
        save_entry("py-help", "help me with python 3 and pip")
        out = self._run(["rollback", "py-help"])
        self.assertIn("Rolled back", out)
        self.assertIn("v1 → v3", out)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["rollback", "py-help", "--json"])
        data = json.loads(buf.getvalue())
        self.assertEqual(data["from_version"], 2)
        self.assertEqual(data["to_version"], 4)

    def test_cli_unknown_name_exits_1(self):
        from promptsmith.cli import main
        self._tmp_cwd()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                main(["rollback", "nope"])
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("Rollback refused", buf.getvalue())

    def test_skill_mentions_rollback(self):
        md = render_skill()
        self.assertIn("`rollback`", md)


class TestSearch(unittest.TestCase):
    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _seed(self):
        from promptsmith.library import save_entry
        save_entry("py-help", "help me with python", tags=["coding"])
        save_entry("py-help", "help me with python 3 and pip", tags=["coding"])
        save_entry("email-writer", "write a polite email to my teacher",
                   tags=["writing"])
        save_entry("email-writer", "write a polite email to my teacher "
                   "about homework", tags=["writing"])

    def test_matches_name(self):
        from promptsmith.search import search_library
        self._tmp_cwd()
        self._seed()
        rows = search_library("py-help")
        self.assertEqual([r["name"] for r in rows], ["py-help"])
        self.assertIn("name", rows[0]["matched"])

    def test_matches_prompt_text_case_insensitive(self):
        from promptsmith.search import search_library
        self._tmp_cwd()
        self._seed()
        rows = search_library("TEACHER")
        self.assertEqual([r["name"] for r in rows], ["email-writer"])
        self.assertIn("prompt", rows[0]["matched"])

    def test_matches_improved_text(self):
        from promptsmith.library import save_entry
        from promptsmith.search import search_library
        self._tmp_cwd()
        save_entry("code-fix", "write a python function that sorts a list",
                   enhance_it=True)
        rows = search_library("senior")
        self.assertEqual([r["name"] for r in rows], ["code-fix"])
        self.assertIn("improved", rows[0]["matched"])

    def test_matches_tag(self):
        from promptsmith.search import search_library
        self._tmp_cwd()
        self._seed()
        rows = search_library("writ")
        self.assertEqual([r["name"] for r in rows], ["email-writer"])
        self.assertIn("tag", rows[0]["matched"])

    def test_tag_filter_narrows(self):
        from promptsmith.search import search_library
        self._tmp_cwd()
        self._seed()
        rows = search_library("help", tags=["writing"])
        self.assertEqual(rows, [])
        rows = search_library("help", tags=["coding"])
        self.assertEqual([r["name"] for r in rows], ["py-help"])

    def test_no_match_and_empty_library(self):
        from promptsmith.search import search_library
        self._tmp_cwd()
        self.assertEqual(search_library("zzz"), [])
        self._seed()
        self.assertEqual(search_library("zzz"), [])

    def test_one_row_per_name_best_first(self):
        from promptsmith.search import search_library
        self._tmp_cwd()
        self._seed()
        rows = search_library("e")
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0]["best"] >= rows[1]["best"])
        py = [r for r in rows if r["name"] == "py-help"][0]
        self.assertEqual(py["versions"], 2)

    def test_cli_text_and_json(self):
        from promptsmith.cli import main
        self._tmp_cwd()
        self._seed()
        out = self._run(["search", "teacher"])
        self.assertIn("email-writer", out)
        self.assertIn("prompt", out)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(["search", "teacher", "--json"])
        data = json.loads(buf.getvalue())
        self.assertEqual(data["query"], "teacher")
        self.assertEqual(len(data["results"]), 1)

    def test_cli_no_match_message(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["search", "zzz"])
        self.assertIn("No saved prompts match", out)

    def test_skill_mentions_search(self):
        md = render_skill()
        self.assertIn("`search`", md)


class TestDelete(unittest.TestCase):
    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _seed(self):
        from promptsmith.library import save_entry
        save_entry("py-help", "help me with python", tags=["coding"])
        save_entry("py-help", "help me with python 3 and pip", tags=["coding"])
        save_entry("email-writer", "write a polite email to my teacher",
                   tags=["writing"])

    def test_delete_whole_name(self):
        from promptsmith.delete import delete_entry
        from promptsmith.library import load_library
        self._tmp_cwd()
        self._seed()
        result = delete_entry("py-help")
        self.assertEqual(result["deleted"], 2)
        self.assertEqual(result["deleted_versions"], [1, 2])
        self.assertEqual(result["remaining_versions"], [])
        self.assertEqual(len(load_library()), 1)

    def test_delete_one_version_keeps_numbers(self):
        from promptsmith.delete import delete_entry
        from promptsmith.library import entries_for
        self._tmp_cwd()
        self._seed()
        result = delete_entry("py-help", version=1)
        self.assertEqual(result["deleted_versions"], [1])
        self.assertEqual(result["remaining_versions"], [2])
        kept = entries_for("py-help")
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["version"], 2)

    def test_delete_unknown_name_raises(self):
        from promptsmith.delete import delete_entry
        self._tmp_cwd()
        self._seed()
        with self.assertRaises(ValueError):
            delete_entry("nope")

    def test_delete_unknown_version_raises(self):
        from promptsmith.delete import delete_entry
        self._tmp_cwd()
        self._seed()
        with self.assertRaises(ValueError):
            delete_entry("py-help", version=9)

    def test_delete_empty_library_raises(self):
        from promptsmith.delete import delete_entry
        self._tmp_cwd()
        with self.assertRaises(ValueError):
            delete_entry("py-help")

    def test_delete_then_library_shows_rest(self):
        from promptsmith.library import load_library
        self._tmp_cwd()
        self._seed()
        self._run(["delete", "email-writer"])
        names = {r["name"] for r in load_library()}
        self.assertEqual(names, {"py-help"})

    def test_cli_text_and_json(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["delete", "py-help", "--version", "1"])
        self.assertIn("Deleted:", out)
        self.assertIn("v1", out)
        self.assertIn("v2", out)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            from promptsmith.cli import main
            main(["delete", "py-help", "--json"])
        data = json.loads(buf.getvalue())
        self.assertEqual(data["name"], "py-help")
        self.assertEqual(data["deleted_versions"], [2])
        self.assertEqual(data["remaining_total"], 1)

    def test_cli_unknown_name_exits_1(self):
        self._tmp_cwd()
        self._seed()
        with self.assertRaises(SystemExit) as cm:
            self._run(["delete", "nope"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_unknown_version_exits_1(self):
        self._tmp_cwd()
        self._seed()
        with self.assertRaises(SystemExit) as cm:
            self._run(["delete", "py-help", "--version", "9"])
        self.assertEqual(cm.exception.code, 1)

    def test_skill_mentions_delete(self):
        md = render_skill()
        self.assertIn("`delete`", md)


class TestRename(unittest.TestCase):
    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _seed(self):
        from promptsmith.library import save_entry
        save_entry("py-help", "help me with python", tags=["coding"])
        save_entry("py-help", "help me with python 3 and pip", tags=["coding"])
        save_entry("email-writer", "write a polite email to my teacher",
                   tags=["writing"])

    def test_rename_moves_all_versions_numbers_kept(self):
        from promptsmith.library import entries_for
        from promptsmith.rename import rename_entry
        self._tmp_cwd()
        self._seed()
        result = rename_entry("py-help", "python-help")
        self.assertEqual(result["renamed"], 2)
        self.assertEqual(result["versions"], [1, 2])
        self.assertEqual(entries_for("py-help"), [])
        moved = entries_for("python-help")
        self.assertEqual([r["version"] for r in moved], [1, 2])

    def test_rename_preserves_scores_and_tags(self):
        from promptsmith.library import entries_for
        from promptsmith.rename import rename_entry
        self._tmp_cwd()
        self._seed()
        before = entries_for("py-help")
        rename_entry("py-help", "python-help")
        after = entries_for("python-help")
        self.assertEqual([r["score"] for r in after],
                         [r["score"] for r in before])
        self.assertEqual([r["tags"] for r in after],
                         [r["tags"] for r in before])

    def test_rename_unknown_name_raises(self):
        from promptsmith.rename import rename_entry
        self._tmp_cwd()
        self._seed()
        with self.assertRaises(ValueError):
            rename_entry("nope", "fresh")

    def test_rename_onto_existing_name_raises_and_changes_nothing(self):
        from promptsmith.library import load_library
        from promptsmith.rename import rename_entry
        self._tmp_cwd()
        self._seed()
        before = load_library()
        with self.assertRaises(ValueError):
            rename_entry("py-help", "email-writer")
        after = load_library()
        self.assertEqual([r["name"] for r in after],
                         [r["name"] for r in before])

    def test_rename_same_name_raises(self):
        from promptsmith.rename import rename_entry
        self._tmp_cwd()
        self._seed()
        with self.assertRaises(ValueError):
            rename_entry("py-help", "py-help")

    def test_rename_empty_library_raises(self):
        from promptsmith.rename import rename_entry
        self._tmp_cwd()
        with self.assertRaises(ValueError):
            rename_entry("py-help", "python-help")

    def test_rename_then_library_shows_new_name_only(self):
        from promptsmith.library import load_library
        self._tmp_cwd()
        self._seed()
        self._run(["rename", "py-help", "python-help"])
        names = {r["name"] for r in load_library()}
        self.assertEqual(names, {"python-help", "email-writer"})

    def test_cli_text_and_json(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["rename", "py-help", "python-help"])
        self.assertIn("Renamed:", out)
        self.assertIn("python-help", out)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            from promptsmith.cli import main
            main(["rename", "email-writer", "teacher-email", "--json"])
        data = json.loads(buf.getvalue())
        self.assertEqual(data["old"], "email-writer")
        self.assertEqual(data["new"], "teacher-email")
        self.assertEqual(data["renamed"], 1)
        self.assertEqual(data["versions"], [1])

    def test_cli_unknown_name_exits_1(self):
        self._tmp_cwd()
        self._seed()
        with self.assertRaises(SystemExit) as cm:
            self._run(["rename", "nope", "fresh"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_existing_target_exits_1(self):
        self._tmp_cwd()
        self._seed()
        with self.assertRaises(SystemExit) as cm:
            self._run(["rename", "py-help", "email-writer"])
        self.assertEqual(cm.exception.code, 1)

    def test_skill_mentions_rename(self):
        md = render_skill()
        self.assertIn("`rename`", md)


class TestPrune(unittest.TestCase):
    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _record(self, name, version, score, prompt="p",
                ts="2026-11-15T12:00:00+00:00"):
        return {"name": name, "version": version, "score": score,
                "prompt": prompt, "enhanced": None, "before_score": None,
                "intent": None, "confidence": None, "breakdown": {},
                "grade": "weak", "tags": [], "ts": ts}

    def _write_library(self, records):
        os.makedirs(".promptsmith", exist_ok=True)
        with open(".promptsmith/library.jsonl", "w",
                  encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    def _write_history(self, records):
        os.makedirs(".promptsmith", exist_ok=True)
        with open(".promptsmith/history.jsonl", "w",
                  encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    def _seed_library(self):
        self._write_library([
            self._record("py-help", 1, 37, "help me with python"),
            self._record("py-help", 2, 45,
                         "help me with python 3 and pip"),
            self._record("py-help", 3, 92, "engineered essay prompt"),
            self._record("email-writer", 1, 37, "write a polite email"),
            self._record("email-writer", 2, 45,
                         "write a polite email, 3 paragraphs, formal"),
        ])

    def test_keeps_best_two_by_score(self):
        from promptsmith.library import load_library
        from promptsmith.prune import prune_library
        self._tmp_cwd()
        self._seed_library()
        rows = prune_library()
        by_name = {r["name"]: r for r in rows}
        self.assertEqual(by_name["py-help"]["kept_versions"], [2, 3])
        self.assertEqual(by_name["py-help"]["dropped_versions"], [1])
        self.assertEqual(by_name["email-writer"]["dropped_versions"], [])
        self.assertEqual(len(load_library()), 4)

    def test_tie_prefers_latest_version(self):
        from promptsmith.library import entries_for
        from promptsmith.prune import prune_library
        self._tmp_cwd()
        self._write_library([
            self._record("py-help", 1, 45, "first 45"),
            self._record("py-help", 2, 45, "second 45"),
        ])
        rows = prune_library(keep=1)
        self.assertEqual(rows[0]["kept_versions"], [2])
        self.assertEqual(rows[0]["dropped_versions"], [1])
        self.assertEqual(entries_for("py-help")[0]["prompt"], "second 45")

    def test_version_numbers_kept(self):
        from promptsmith.library import entries_for
        from promptsmith.prune import prune_library
        self._tmp_cwd()
        self._seed_library()
        prune_library()
        versions = [r["version"] for r in entries_for("py-help")]
        self.assertEqual(versions, [2, 3])

    def test_dry_run_changes_nothing(self):
        from promptsmith.prune import prune_library
        self._tmp_cwd()
        self._seed_library()
        before = open(".promptsmith/library.jsonl", "rb").read()
        rows = prune_library(dry_run=True)
        after = open(".promptsmith/library.jsonl", "rb").read()
        self.assertEqual(before, after)
        py_help = [r for r in rows if r["name"] == "py-help"][0]
        self.assertEqual(py_help["dropped"], 1)

    def test_history_cutoff(self):
        from datetime import datetime, timedelta, timezone
        from promptsmith.history import load_history
        from promptsmith.prune import prune_history
        self._tmp_cwd()
        now = datetime.now(timezone.utc)
        old = (now - timedelta(days=40)).isoformat(timespec="seconds")
        recent = (now - timedelta(days=2)).isoformat(timespec="seconds")
        self._write_history([
            {"ts": old, "prompt": "old", "score": 40, "grade": "weak",
             "breakdown": {}, "intent": None},
            {"ts": recent, "prompt": "recent", "score": 50,
             "grade": "weak", "breakdown": {}, "intent": None},
            {"ts": "not-a-date", "prompt": "undatable", "score": 30,
             "grade": "weak", "breakdown": {}, "intent": None},
        ])
        result = prune_history(days=30)
        self.assertEqual(result, {"dropped": 1, "kept": 2})
        kept = [r["prompt"] for r in load_history()]
        self.assertEqual(kept, ["recent", "undatable"])

    def test_keep_more_than_versions_drops_nothing(self):
        from promptsmith.prune import prune_library
        self._tmp_cwd()
        self._seed_library()
        rows = prune_library(keep=5)
        self.assertTrue(all(r["dropped"] == 0 for r in rows))

    def test_invalid_keep_and_days_raise(self):
        from promptsmith.prune import prune_history, prune_library
        self._tmp_cwd()
        self._seed_library()
        with self.assertRaises(ValueError):
            prune_library(keep=0)
        with self.assertRaises(ValueError):
            prune_history(days=-1)

    def test_cli_text_and_json(self):
        from promptsmith.library import save_entry
        self._tmp_cwd()
        save_entry("py-help", "help me with python", tags=["coding"])
        save_entry("py-help", "help me with python 3 and pip",
                   tags=["coding"])
        save_entry("py-help", "help me write an essay about climate "
                   "change", enhance_it=True, tags=["writing"])
        out = self._run(["prune", "--keep", "1", "--library-only"])
        self.assertIn("Library prune", out)
        self.assertIn("py-help", out)
        self.assertIn("v3", out)
        self.assertIn("v1, v2", out)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            from promptsmith.cli import main
            main(["prune", "--library-only", "--json"])
        data = json.loads(buf.getvalue())
        self.assertEqual(data["library"][0]["name"], "py-help")
        self.assertEqual(data["library"][0]["kept_versions"], [3])
        self.assertEqual(data["dropped_total"], 0)

    def test_cli_dry_run_and_empty(self):
        from promptsmith.library import load_library, save_entry
        self._tmp_cwd()
        out = self._run(["prune"])
        self.assertIn("Nothing to prune", out)
        save_entry("py-help", "help me with python")
        save_entry("py-help", "help me with python 3 and pip")
        out = self._run(["prune", "--dry-run", "--library-only"])
        self.assertIn("dry run", out)
        self.assertEqual(len(load_library()), 2)

    def test_cli_invalid_keep_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["prune", "--keep", "0"])
        self.assertEqual(cm.exception.code, 1)

    def test_skill_mentions_prune(self):
        md = render_skill()
        self.assertIn("`prune`", md)


class TestDuplicateGuard(unittest.TestCase):
    WEAK = "help me with python"

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def test_exact_duplicate_raises_and_saves_nothing(self):
        from promptsmith.library import save_entry, entries_for
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        with self.assertRaises(ValueError) as cm:
            save_entry("py-help", self.WEAK)
        self.assertIn("v1", str(cm.exception))
        self.assertEqual(len(entries_for("py-help")), 1)

    def test_duplicate_of_any_version_raises(self):
        from promptsmith.library import save_entry, entries_for
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        save_entry("py-help", "help me with python 3")
        with self.assertRaises(ValueError):
            save_entry("py-help", self.WEAK)
        self.assertEqual(len(entries_for("py-help")), 2)

    def test_same_prompt_under_other_name_saves(self):
        from promptsmith.library import save_entry, entries_for
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        rec = save_entry("other", self.WEAK)
        self.assertEqual(rec["version"], 1)
        self.assertEqual(len(entries_for("other")), 1)

    def test_force_saves_duplicate_as_new_version(self):
        from promptsmith.library import save_entry, entries_for
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        rec = save_entry("py-help", self.WEAK, force=True)
        self.assertEqual(rec["version"], 2)
        self.assertEqual(len(entries_for("py-help")), 2)

    def test_force_with_improve_saves(self):
        from promptsmith.library import save_entry, entries_for
        self._tmp_cwd()
        save_entry("py-help", self.WEAK, enhance_it=True)
        rec = save_entry("py-help", self.WEAK, enhance_it=True, force=True)
        self.assertEqual(rec["version"], 2)
        self.assertEqual(len(entries_for("py-help")), 2)

    def test_cli_duplicate_exits_1(self):
        self._tmp_cwd()
        self._run(["save", "py-help", self.WEAK])
        with self.assertRaises(SystemExit) as cm:
            self._run(["save", "py-help", self.WEAK])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_duplicate_message_names_version(self):
        self._tmp_cwd()
        self._run(["save", "py-help", self.WEAK])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            from promptsmith.cli import main
            with self.assertRaises(SystemExit):
                main(["save", "py-help", self.WEAK])
        self.assertIn("Save refused:", buf.getvalue())
        self.assertIn("v1", buf.getvalue())

    def test_cli_force_saves(self):
        self._tmp_cwd()
        self._run(["save", "py-help", self.WEAK])
        out = self._run(["save", "py-help", self.WEAK, "--force"])
        self.assertIn("v2", out)

    def test_cli_duplicate_json_still_refuses(self):
        self._tmp_cwd()
        self._run(["save", "py-help", self.WEAK])
        with self.assertRaises(SystemExit) as cm:
            self._run(["save", "py-help", self.WEAK, "--json"])
        self.assertEqual(cm.exception.code, 1)

    def test_skill_mentions_duplicate_guard(self):
        md = render_skill()
        self.assertIn("--force", md)

    def test_rollback_still_restores_despite_guard(self):
        from promptsmith.library import save_entry, entries_for
        from promptsmith.rollback import rollback_entry
        self._tmp_cwd()
        save_entry("py-help", self.WEAK)
        save_entry("py-help", "help me with python 3")
        result = rollback_entry("py-help", version=1)
        self.assertEqual(result["to_version"], 3)
        self.assertEqual(len(entries_for("py-help")), 3)


class TestLibraryTags(unittest.TestCase):
    WEAK = "help me with python"
    ESSAY = "help me write an essay about climate change"

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _seed(self):
        from promptsmith.library import save_entry
        save_entry("py-help", self.WEAK, tags=["coding", "debug"])
        save_entry("essay-help", self.ESSAY, tags=["writing"])

    def test_filter_keeps_any_match(self):
        from promptsmith.library import summarize, filter_by_tags
        self._tmp_cwd()
        self._seed()
        rows = filter_by_tags(summarize(), ["debug"])
        self.assertEqual([r["name"] for r in rows], ["py-help"])

    def test_filter_is_case_insensitive(self):
        from promptsmith.library import summarize, filter_by_tags
        self._tmp_cwd()
        self._seed()
        rows = filter_by_tags(summarize(), ["CODING"])
        self.assertEqual([r["name"] for r in rows], ["py-help"])

    def test_filter_blank_tags_passes_everything(self):
        from promptsmith.library import summarize, filter_by_tags
        self._tmp_cwd()
        self._seed()
        self.assertEqual(len(filter_by_tags(summarize(), ["", "  "])), 2)

    def test_cli_list_filters_text(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["library", "--tags", "coding"])
        self.assertIn("py-help", out)
        self.assertNotIn("essay-help", out)

    def test_cli_list_no_match_is_honest(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["library", "--tags", "music"])
        self.assertIn("No saved prompts carry tag(s): music.", out)
        self.assertIn("Saved tags: coding, debug, writing.", out)

    def test_cli_list_json_filtered(self):
        self._tmp_cwd()
        self._seed()
        rows = json.loads(self._run(["library", "--tags", "writing",
                                     "--json"]))
        self.assertEqual([r["name"] for r in rows], ["essay-help"])

    def test_cli_name_with_matching_tag_shows_history(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["library", "py-help", "--tags", "debug"])
        self.assertIn("py-help — 1 version(s)", out)

    def test_cli_name_with_other_tag_is_honest(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["library", "py-help", "--tags", "writing"])
        self.assertIn('No versions of "py-help" carry tag(s): writing.',
                      out)

    def test_skill_mentions_library_tags(self):
        md = render_skill()
        self.assertIn("--tags", md)


class TestTags(unittest.TestCase):
    WEAK = "help me with python"
    ESSAY = "help me write an essay about climate change"

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _seed(self):
        from promptsmith.library import save_entry
        save_entry("py-help", self.WEAK, tags=["coding", "debug"])
        save_entry("py-help", self.WEAK + " please", tags=["coding"])
        save_entry("essay-help", self.ESSAY, tags=["writing"])
        save_entry("plain-help", self.WEAK)

    def test_counts_names_versions_best(self):
        from promptsmith.library import tag_summary
        self._tmp_cwd()
        self._seed()
        rows = {r["tag"]: r for r in tag_summary()}
        self.assertEqual(rows["coding"]["names"], 1)
        self.assertEqual(rows["coding"]["versions"], 2)
        self.assertEqual(rows["debug"]["names"], 1)
        self.assertEqual(rows["debug"]["versions"], 1)
        self.assertEqual(rows["writing"]["versions"], 1)
        self.assertNotIn("plain-help", [r["tag"] for r in tag_summary()])

    def test_versions_count_only_tagged(self):
        from promptsmith.library import tag_summary
        self._tmp_cwd()
        self._seed()
        rows = {r["tag"]: r for r in tag_summary()}
        # py-help has 2 versions but only the tagged ones count per tag.
        self.assertEqual(rows["debug"]["versions"], 1)
        self.assertEqual(rows["coding"]["versions"], 2)

    def test_case_insensitive_grouping(self):
        from promptsmith.library import tag_summary, save_entry
        self._tmp_cwd()
        save_entry("a-help", self.WEAK, tags=["Coding"])
        save_entry("b-help", self.ESSAY, tags=["CODING"])
        rows = tag_summary()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["tag"], "Coding")
        self.assertEqual(rows[0]["names"], 2)
        self.assertEqual(rows[0]["versions"], 2)

    def test_sorted_most_used_first(self):
        from promptsmith.library import tag_summary
        self._tmp_cwd()
        self._seed()
        tags = [r["tag"] for r in tag_summary()]
        self.assertEqual(tags[0], "coding")
        self.assertEqual(tags[1:], ["debug", "writing"])

    def test_empty_library(self):
        from promptsmith.library import tag_summary
        self._tmp_cwd()
        self.assertEqual(tag_summary(), [])

    def test_cli_text_lists_tags(self):
        self._tmp_cwd()
        self._seed()
        out = self._run(["tags"])
        self.assertIn("coding", out)
        self.assertIn("debug", out)
        self.assertIn("writing", out)

    def test_cli_json_schema(self):
        self._tmp_cwd()
        self._seed()
        rows = json.loads(self._run(["tags", "--json"]))
        coding = [r for r in rows if r["tag"] == "coding"][0]
        self.assertEqual((coding["names"], coding["versions"]), (1, 2))
        self.assertIn("best", coding)

    def test_cli_empty_is_honest(self):
        self._tmp_cwd()
        out = self._run(["tags"])
        self.assertIn("No tags yet", out)

    def test_skill_mentions_tags_command(self):
        md = render_skill()
        self.assertIn("`tags` lists every tag", md)

    def test_tags_exported(self):
        import promptsmith
        self.assertIn("tag_summary", promptsmith.__all__)


if __name__ == "__main__":
    unittest.main()


class TestBatchLog(unittest.TestCase):
    """v1.28.0: batch --log feeds score history like score/compare do."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _write_prompts(self, text):
        with tempfile.NamedTemporaryFile("w", suffix=".txt",
                                         delete=False, dir=".") as f:
            f.write(text)
            return f.name

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def test_batch_log_writes_one_record_per_prompt(self):
        from promptsmith.history import load_history
        from promptsmith.scorer import score_prompt
        self._tmp_cwd()
        path = self._write_prompts(
            "help me with python\n\n"
            "Write a cover letter for a data science internship. "
            "Keep it under 250 words. Tone: confident.\n")
        try:
            self._run(["batch", path, "--log"])
            recs = load_history()
            self.assertEqual(len(recs), 2)  # blank line skipped, not logged
            self.assertEqual([r["prompt"] for r in recs],
                             ["help me with python",
                              "Write a cover letter for a data science "
                              "internship. Keep it under 250 words. Tone: "
                              "confident."])
            self.assertEqual(recs[0]["score"],
                             score_prompt("help me with python")[0])
        finally:
            os.unlink(path)

    def test_batch_log_with_enhance_writes_both_runs(self):
        from promptsmith.history import load_history
        self._tmp_cwd()
        path = self._write_prompts("help me with python\n")
        try:
            out = self._run(["batch", path, "--enhance", "--log"])
            recs = load_history()
            self.assertEqual(len(recs), 2)  # draft + enhanced rewrite
            self.assertEqual(recs[0]["prompt"], "help me with python")
            self.assertGreater(recs[1]["score"], recs[0]["score"])
            self.assertIn("Logged: 2 run(s)", out)
        finally:
            os.unlink(path)
            if os.path.exists(path + ".enhanced.md"):
                os.unlink(path + ".enhanced.md")

    def test_batch_log_json_stays_pure(self):
        from promptsmith.history import load_history
        self._tmp_cwd()
        path = self._write_prompts("help me with python\n"
                                  "explain recursion with an example\n")
        try:
            out = self._run(["batch", path, "--log", "--json"])
            data = json.loads(out)  # logging must not pollute stdout
            self.assertEqual(data["summary"]["count"], 2)
            self.assertEqual(len(load_history()), 2)
        finally:
            os.unlink(path)

    def test_batch_log_empty_file_writes_nothing(self):
        from promptsmith.history import load_history
        self._tmp_cwd()
        path = self._write_prompts("\n\n")
        try:
            out = self._run(["batch", path, "--log"])
            self.assertIn("No prompts found", out)
            self.assertEqual(load_history(), [])
        finally:
            os.unlink(path)

    def test_batch_log_missing_file_exits_without_history(self):
        from promptsmith.history import load_history
        self._tmp_cwd()
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stdout(io.StringIO()):
                from promptsmith.cli import main
                main(["batch", "does-not-exist.txt", "--log"])
        self.assertEqual(load_history(), [])

    def test_skill_mentions_batch_log(self):
        md = render_skill()
        self.assertIn("batch --log", md)


class TestAudit(unittest.TestCase):
    WEAK = "help me with python"  # scores 37 on the current rubric
    ESSAY = "help me write an essay about climate change"

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write_records(self, records):
        os.makedirs(".promptsmith", exist_ok=True)
        with open(".promptsmith/library.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                r.setdefault("tags", [])
                f.write(json.dumps(r) + "\n")

    def _record(self, name, score, prompt=None, enhanced=None, tags=None):
        return {"name": name, "version": 1, "score": score,
                "prompt": prompt or self.WEAK, "enhanced": enhanced,
                "tags": tags or []}

    def test_duplicates_across_names(self):
        from promptsmith.audit import find_duplicates
        records = [self._record("py-help", 37),
                   self._record("py-help-2", 37)]
        rows = find_duplicates(records)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["names"], ["py-help", "py-help-2"])
        self.assertEqual(rows[0]["versions"], 2)

    def test_duplicate_whitespace_and_case_variants(self):
        from promptsmith.audit import find_duplicates
        records = [self._record("a", 37, prompt="Help me  with python"),
                   self._record("b", 37, prompt="help me with python")]
        self.assertEqual(len(find_duplicates(records)), 1)

    def test_same_name_same_text_is_not_a_duplicate(self):
        from promptsmith.audit import find_duplicates
        records = [self._record("py-help", 37),
                   {**self._record("py-help", 37), "version": 2}]
        self.assertEqual(find_duplicates(records), [])

    def test_duplicate_uses_keeper_text(self):
        from promptsmith.audit import find_duplicates
        improved = ("You are a professional writer with a clear, "
                    "natural voice.\n\nTask: help me with python")
        records = [self._record("a", 92, enhanced=improved),
                   self._record("b", 45, prompt=improved)]
        rows = find_duplicates(records)
        self.assertEqual(len(rows), 1)
        self.assertEqual(sorted(rows[0]["names"]), ["a", "b"])

    def test_weak_default_threshold_is_50(self):
        from promptsmith.audit import weak_names
        records = [self._record("weak-one", 45),
                   self._record("okay-one", 55),
                   self._record("good-one", 80)]
        self.assertEqual([r["name"] for r in weak_names(records)],
                         ["weak-one"])
        self.assertEqual([r["name"] for r in weak_names(records,
                                                        threshold=70)],
                         ["weak-one", "okay-one"])

    def test_untagged_names(self):
        from promptsmith.audit import untagged_names
        records = [self._record("tagged", 92, tags=["coding"]),
                   self._record("bare", 45)]
        self.assertEqual([r["name"] for r in untagged_names(records)],
                         ["bare"])

    def test_never_improved_names(self):
        from promptsmith.audit import never_improved_names
        records = [self._record("improved-one", 92, enhanced="improved"),
                   self._record("raw-one", 45)]
        self.assertEqual(
            [r["name"] for r in never_improved_names(records)],
            ["raw-one"])

    def test_clean_library_verdict(self):
        from promptsmith.audit import audit_library
        improved = ("You are a professional writer with a clear, "
                    "natural voice.\n\nTask: help me with python")
        records = [self._record("py-help", 92, enhanced=improved,
                                tags=["coding"])]
        result = audit_library(records)
        self.assertEqual(result["verdict"], "clean")
        self.assertEqual(result["issues"], 0)
        self.assertEqual(result["names"], 1)
        self.assertEqual(result["versions"], 1)

    def test_empty_library_audit(self):
        from promptsmith.audit import audit_library
        result = audit_library([])
        self.assertEqual(result["names"], 0)
        self.assertEqual(result["issues"], 0)
        self.assertEqual(result["verdict"], "clean")

    def test_cli_text_shows_findings(self):
        self._tmp_cwd()
        from promptsmith.library import save_entry
        save_entry("py-help", self.WEAK)
        save_entry("py-help-copy", self.WEAK)
        out = self._run(["audit"])
        self.assertIn("Duplicates", out)
        self.assertIn("py-help", out)
        self.assertIn("Weak keepers", out)
        self.assertIn("Untagged", out)
        self.assertIn("Never improved", out)

    def test_cli_json_schema(self):
        self._tmp_cwd()
        from promptsmith.library import save_entry
        save_entry("py-help", self.WEAK)
        out = self._run(["audit", "--json"])
        data = json.loads(out)
        self.assertEqual(data["names"], 1)
        self.assertEqual(data["versions"], 1)
        self.assertEqual(data["verdict"], "needs attention")
        self.assertEqual(data["counts"]["weak"], 1)
        self.assertEqual(data["counts"]["duplicates"], 0)
        self.assertEqual(data["counts"]["untagged"], 1)
        self.assertEqual(data["counts"]["never_improved"], 1)

    def test_cli_fail_exits_1_with_issues_0_when_clean(self):
        self._tmp_cwd()
        from promptsmith.library import save_entry
        save_entry("py-help", self.WEAK)
        with self.assertRaises(SystemExit) as cm:
            self._run(["audit", "--fail"])
        self.assertEqual(cm.exception.code, 1)
        # A clean library needs every name's best above the bar, tagged
        # and improved — seed one from scratch in a fresh folder.
        self._tmp_cwd()
        save_entry("essay-help", self.ESSAY, enhance_it=True,
                   tags=["writing"])
        out = self._run(["audit", "--fail"])
        self.assertIn("healthy", out)

    def test_cli_empty_is_honest(self):
        self._tmp_cwd()
        out = self._run(["audit"])
        self.assertIn("Library is empty", out)

    def test_skill_mentions_audit(self):
        from promptsmith.skills import render_skill
        self.assertIn("audit", render_skill())

    def test_audit_exported(self):
        import promptsmith
        for name in ("audit_library", "audit_payload", "find_duplicates",
                     "weak_names", "untagged_names",
                     "never_improved_names", "normalize_text"):
            self.assertIn(name, promptsmith.__all__)
            self.assertTrue(callable(getattr(promptsmith, name)))


class TestDoctor(unittest.TestCase):
    WEAK = "help me with python"  # scores 37 on the current rubric

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, filename, text):
        os.makedirs(".promptsmith", exist_ok=True)
        with open(f".promptsmith/{filename}", "w", encoding="utf-8") as f:
            f.write(text)

    def _good_history(self):
        return json.dumps({"ts": "2026-11-21T00:00:00+00:00",
                           "prompt": self.WEAK, "score": 37,
                           "grade": "weak", "breakdown": {},
                           "intent": "learn"}) + "\n"

    def _good_library(self):
        return json.dumps({"name": "py-help", "version": 1, "score": 37,
                           "prompt": self.WEAK, "enhanced": None,
                           "tags": []}) + "\n"

    def test_corrupt_lines_counted(self):
        self._tmp_cwd()
        self._write("history.jsonl",
                    self._good_history() + '{"prompt": "half-writ\n')
        from promptsmith.doctor import scan_file
        row = scan_file("history.jsonl")
        self.assertEqual(row["lines"], 2)
        self.assertEqual(row["valid"], 1)
        self.assertEqual(row["corrupt"], 1)
        self.assertEqual(row["corrupt_lines"], [2])

    def test_blank_lines_are_not_corrupt(self):
        self._tmp_cwd()
        self._write("history.jsonl",
                    self._good_history() + "\n   \n" + self._good_history())
        from promptsmith.doctor import scan_file
        row = scan_file("history.jsonl")
        self.assertEqual(row["blank"], 2)
        self.assertEqual(row["valid"], 2)
        self.assertEqual(row["corrupt"], 0)
        self.assertEqual(row["incomplete"], 0)

    def test_incomplete_records_counted(self):
        self._tmp_cwd()
        missing_score = json.dumps({"prompt": self.WEAK}) + "\n"
        not_a_record = json.dumps(["just", "a", "list"]) + "\n"
        self._write("library.jsonl",
                    self._good_library() + missing_score + not_a_record)
        from promptsmith.doctor import scan_file
        row = scan_file("library.jsonl")
        self.assertEqual(row["valid"], 1)
        self.assertEqual(row["incomplete"], 2)
        self.assertEqual(row["incomplete_lines"], [2, 3])

    def test_missing_file_row(self):
        self._tmp_cwd()
        os.makedirs(".promptsmith", exist_ok=True)
        from promptsmith.doctor import scan_file
        row = scan_file("library.jsonl")
        self.assertFalse(row["exists"])
        self.assertEqual(row["lines"], 0)

    def test_missing_folder_verdict_empty(self):
        self._tmp_cwd()
        from promptsmith.doctor import doctor_report
        result = doctor_report()
        self.assertFalse(result["folder_exists"])
        self.assertEqual(result["verdict"], "empty")
        self.assertEqual(result["issues"], 0)

    def test_healthy_folder_verdict(self):
        self._tmp_cwd()
        self._write("history.jsonl", self._good_history())
        self._write("library.jsonl", self._good_library())
        from promptsmith.doctor import doctor_report
        result = doctor_report()
        self.assertEqual(result["verdict"], "healthy")
        self.assertEqual(result["issues"], 0)

    def test_stray_files_reported(self):
        self._tmp_cwd()
        self._write("history.jsonl", self._good_history())
        self._write("notes.txt", "a random file\n")
        from promptsmith.doctor import doctor_report
        result = doctor_report()
        self.assertEqual(result["stray"], ["notes.txt"])
        self.assertEqual(result["verdict"], "needs attention")
        self.assertEqual(result["issues"], 1)

    def test_fix_drops_bad_lines_keeps_valid(self):
        self._tmp_cwd()
        self._write("library.jsonl",
                    self._good_library()
                    + '{"name": "broken", "prompt": "x"\n'
                    + json.dumps({"prompt": self.WEAK}) + "\n"
                    + self._good_library())
        from promptsmith.doctor import doctor_fix, doctor_report
        from promptsmith.library import load_library
        fixed = doctor_fix()
        self.assertEqual(fixed["issues_fixed"], 2)
        self.assertEqual(fixed["verdict"], "healthy")
        self.assertEqual(len(load_library()), 2)
        self.assertEqual(doctor_report()["verdict"], "healthy")

    def test_fix_writes_bak_with_original(self):
        self._tmp_cwd()
        damaged = self._good_history() + '{"prompt": "half-writ\n'
        self._write("history.jsonl", damaged)
        from promptsmith.doctor import doctor_fix
        doctor_fix()
        with open(".promptsmith/history.jsonl.bak", encoding="utf-8") as f:
            self.assertEqual(f.read(), damaged)
        with open(".promptsmith/history.jsonl", encoding="utf-8") as f:
            self.assertEqual(f.read(), self._good_history())

    def test_fix_leaves_healthy_file_alone(self):
        self._tmp_cwd()
        self._write("history.jsonl", self._good_history())
        self._write("library.jsonl", self._good_library())
        from promptsmith.doctor import doctor_fix
        fixed = doctor_fix()
        self.assertEqual(fixed["fixed"], [])
        self.assertFalse(os.path.exists(".promptsmith/history.jsonl.bak"))
        self.assertFalse(os.path.exists(".promptsmith/library.jsonl.bak"))

    def test_fix_missing_folder_is_noop(self):
        self._tmp_cwd()
        from promptsmith.doctor import doctor_fix
        fixed = doctor_fix()
        self.assertEqual(fixed["fixed"], [])
        self.assertEqual(fixed["verdict"], "empty")

    def test_cli_text_shows_findings(self):
        self._tmp_cwd()
        self._write("history.jsonl",
                    self._good_history() + '{"prompt": "half-writ\n')
        out = self._run(["doctor"])
        self.assertIn("history.jsonl", out)
        self.assertIn("line 2: not valid JSON", out)
        self.assertIn("1 issue(s)", out)

    def test_cli_fix_repairs(self):
        self._tmp_cwd()
        self._write("history.jsonl",
                    self._good_history() + '{"prompt": "half-writ\n')
        out = self._run(["doctor", "--fix"])
        self.assertIn("Fixed history.jsonl", out)
        self.assertIn("backup", out)
        self.assertIn("Folder looks healthy", out)

    def test_cli_json_schema(self):
        self._tmp_cwd()
        self._write("history.jsonl",
                    self._good_history() + '{"prompt": "half-writ\n')
        self._write("notes.txt", "stray\n")
        out = self._run(["doctor", "--json"])
        data = json.loads(out)
        self.assertEqual(data["verdict"], "needs attention")
        self.assertEqual(data["counts"]["corrupt"], 1)
        self.assertEqual(data["counts"]["incomplete"], 0)
        self.assertEqual(data["counts"]["stray"], 1)
        self.assertEqual(data["stray"], ["notes.txt"])

    def test_cli_fail_exits_1_with_issues_0_when_healthy(self):
        self._tmp_cwd()
        self._write("history.jsonl",
                    self._good_history() + '{"prompt": "half-writ\n')
        with self.assertRaises(SystemExit) as cm:
            self._run(["doctor", "--fail"])
        self.assertEqual(cm.exception.code, 1)
        # After --fix the same folder is clean, so --fail exits 0.
        self._run(["doctor", "--fix"])
        out = self._run(["doctor", "--fail"])
        self.assertIn("healthy", out)

    def test_cli_empty_folder_is_honest(self):
        self._tmp_cwd()
        out = self._run(["doctor"])
        self.assertIn("No .promptsmith folder yet", out)

    def test_skill_mentions_doctor(self):
        from promptsmith.skills import render_skill
        self.assertIn("doctor", render_skill())

    def test_doctor_exported(self):
        import promptsmith
        for name in ("doctor_report", "doctor_fix", "doctor_payload"):
            self.assertIn(name, promptsmith.__all__)
            self.assertTrue(callable(getattr(promptsmith, name)))


class TestSkillEnhance(unittest.TestCase):
    WEAK_SKILL = (
        "# My Helper\n\n"
        "Be helpful and do your best.\n\n"
        "Use your judgment as needed.\n\n"
        "See `missing-guide.md` for details.\n"
    )

    GOOD_SKILL = (
        "---\n"
        "name: py-helper\n"
        "description: Score Python prompts 0-100 and rebuild the weak "
        "ones with concrete roles, formats and guardrails.\n"
        "---\n\n"
        "# Py Helper\n\n"
        "## Instructions\n\n"
        "1. Read the prompt and score it with the 5 checks.\n"
        "2. Write down every check below full marks.\n"
        "3. Rebuild the prompt: role, task, context, format, guardrail.\n"
        "4. Re-score the rebuild and report the margin.\n\n"
        "## Example\n\n"
        "Input: \"help me with python\"\n\n"
        "Output: score 37/100 (weak) — too short, no format, no "
        "guardrail. Rebuilt to 92/100 with the code role.\n\n"
        "## Workflow\n\n"
        "1. Score the draft.\n"
        "2. If the score is below 70, rebuild it; otherwise ship it.\n"
        "3. If you get stuck, say what is missing and ask.\n\n"
        "## Constraints\n\n"
        "- Never invent facts the prompt does not give you.\n"
        "- Do not rewrite what already scores full marks.\n"
        "- Don't guess when unsure — say so.\n"
    )

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write_skill(self, name, text):
        with open(name, "w", encoding="utf-8") as f:
            f.write(text)

    def test_parse_frontmatter_present(self):
        from promptsmith.skill_enhance import parse_skill
        parsed = parse_skill(self.GOOD_SKILL)
        self.assertTrue(parsed["frontmatter"]["present"])
        self.assertEqual(parsed["frontmatter"]["name"], "py-helper")
        self.assertIn("Score Python prompts", parsed["frontmatter"]["description"])

    def test_parse_no_frontmatter(self):
        from promptsmith.skill_enhance import parse_skill
        parsed = parse_skill(self.WEAK_SKILL)
        self.assertFalse(parsed["frontmatter"]["present"])
        self.assertIsNone(parsed["frontmatter"]["name"])

    def test_frontmatter_missing_scores_zero(self):
        from promptsmith.skill_enhance import score_skill
        _, parts, findings = score_skill(self.WEAK_SKILL)
        self.assertEqual(parts["frontmatter"], 0)
        self.assertTrue(any("No frontmatter" in f for f in findings))

    def test_frontmatter_good_scores_full(self):
        from promptsmith.skill_enhance import score_skill
        _, parts, _ = score_skill(self.GOOD_SKILL)
        self.assertEqual(parts["frontmatter"], 100)

    def test_instructions_vague_penalty(self):
        from promptsmith.skill_enhance import score_skill
        _, parts, _ = score_skill(self.WEAK_SKILL)
        self.assertLess(parts["instructions"], 50)

    def test_instructions_numbered_steps_score_high(self):
        from promptsmith.skill_enhance import score_skill
        _, parts, _ = score_skill(self.GOOD_SKILL)
        self.assertEqual(parts["instructions"], 100)

    def test_examples_missing_scores_zero(self):
        from promptsmith.skill_enhance import score_skill
        _, parts, findings = score_skill(self.WEAK_SKILL)
        self.assertEqual(parts["examples"], 0)
        self.assertTrue(any("No example" in f for f in findings))

    def test_examples_with_io_pair_scores_full(self):
        from promptsmith.skill_enhance import score_skill
        _, parts, _ = score_skill(self.GOOD_SKILL)
        self.assertEqual(parts["examples"], 100)

    def test_workflow_all_three_present(self):
        from promptsmith.skill_enhance import score_skill
        _, parts, _ = score_skill(self.GOOD_SKILL)
        self.assertEqual(parts["workflow"], 100)

    def test_workflow_missing_scores_zero(self):
        from promptsmith.skill_enhance import score_skill
        _, parts, _ = score_skill(self.WEAK_SKILL)
        self.assertEqual(parts["workflow"], 0)

    def test_references_existing_file_scores_100(self):
        self._tmp_cwd()
        self._write_skill("guide.md", "# Guide\n")
        from promptsmith.skill_enhance import score_skill
        skill = self.GOOD_SKILL + "\nSee `guide.md` for the full rubric.\n"
        _, parts, _ = score_skill(skill)
        self.assertEqual(parts["references"], 100)

    def test_references_missing_file_flagged(self):
        from promptsmith.skill_enhance import score_skill
        _, parts, findings = score_skill(self.WEAK_SKILL)
        self.assertLess(parts["references"], 100)
        self.assertTrue(any("missing-guide.md" in f for f in findings))

    def test_references_none_scores_100(self):
        from promptsmith.skill_enhance import score_skill
        _, parts, _ = score_skill(self.GOOD_SKILL)
        self.assertEqual(parts["references"], 100)

    def test_constraints_none_scores_low(self):
        from promptsmith.skill_enhance import score_skill
        _, parts, _ = score_skill(self.WEAK_SKILL)
        self.assertEqual(parts["constraints"], 10)

    def test_constraints_three_markers_scores_100(self):
        from promptsmith.skill_enhance import score_skill
        _, parts, _ = score_skill(self.GOOD_SKILL)
        self.assertEqual(parts["constraints"], 100)

    def test_weak_skill_overall_is_weak(self):
        from promptsmith.skill_enhance import score_skill
        overall, _, _ = score_skill(self.WEAK_SKILL)
        self.assertLess(overall, 50)

    def test_good_skill_overall_is_excellent(self):
        from promptsmith.skill_enhance import score_skill
        overall, _, _ = score_skill(self.GOOD_SKILL)
        self.assertGreaterEqual(overall, 85)

    def test_enhance_improves_weak_skill(self):
        from promptsmith.skill_enhance import enhance_skill
        result = enhance_skill(self.WEAK_SKILL)
        self.assertGreaterEqual(result["after"], 70)
        self.assertGreater(result["gain"], 30)
        self.assertTrue(result["changes"])
        # the rewrite never invents content: placeholders are marked
        self.assertIn("TODO", result["enhanced"])

    def test_enhance_keeps_safe_vague_lines_listed(self):
        from promptsmith.skill_enhance import enhance_skill
        result = enhance_skill(self.WEAK_SKILL)
        texts = [t for _, t in result["still_vague"]]
        self.assertTrue(any("judgment" in t for t in texts))

    def test_enhance_writes_enhanced_file_leaves_original(self):
        self._tmp_cwd()
        self._write_skill("SKILL.md", self.WEAK_SKILL)
        from promptsmith.skill_enhance import enhance_skill_file
        result = enhance_skill_file("SKILL.md")
        self.assertEqual(result["written"], "SKILL.enhanced.md")
        self.assertIsNone(result["backup"])
        with open("SKILL.md", encoding="utf-8") as f:
            self.assertEqual(f.read(), self.WEAK_SKILL)
        with open("SKILL.enhanced.md", encoding="utf-8") as f:
            self.assertEqual(f.read(), result["enhanced"])

    def test_enhance_in_place_writes_bak(self):
        self._tmp_cwd()
        self._write_skill("SKILL.md", self.WEAK_SKILL)
        from promptsmith.skill_enhance import enhance_skill_file
        result = enhance_skill_file("SKILL.md", in_place=True)
        self.assertEqual(result["written"], "SKILL.md")
        self.assertEqual(result["backup"], "SKILL.md.bak")
        with open("SKILL.md.bak", encoding="utf-8") as f:
            self.assertEqual(f.read(), self.WEAK_SKILL)

    def test_enhance_dry_run_writes_nothing(self):
        self._tmp_cwd()
        self._write_skill("SKILL.md", self.WEAK_SKILL)
        from promptsmith.skill_enhance import enhance_skill_file
        result = enhance_skill_file("SKILL.md", dry_run=True)
        self.assertIsNone(result["written"])
        self.assertFalse(os.path.exists("SKILL.enhanced.md"))

    def test_cli_text_shows_scores_and_changes(self):
        self._tmp_cwd()
        self._write_skill("SKILL.md", self.WEAK_SKILL)
        out = self._run(["skill-enhance", "SKILL.md"])
        self.assertIn("Skill score:", out)
        self.assertIn("frontmatter", out)
        self.assertIn("What changed:", out)
        self.assertIn("SKILL.enhanced.md", out)

    def test_cli_dry_run_writes_nothing(self):
        self._tmp_cwd()
        self._write_skill("SKILL.md", self.WEAK_SKILL)
        out = self._run(["skill-enhance", "SKILL.md", "--dry-run"])
        self.assertIn("Dry run", out)
        self.assertFalse(os.path.exists("SKILL.enhanced.md"))

    def test_cli_json_schema(self):
        self._tmp_cwd()
        self._write_skill("SKILL.md", self.WEAK_SKILL)
        out = self._run(["skill-enhance", "SKILL.md", "--json"])
        data = json.loads(out)
        self.assertLess(data["before"], 50)
        self.assertGreater(data["after"], data["before"])
        self.assertEqual(data["written"], "SKILL.enhanced.md")
        self.assertIn("frontmatter", data["parts_before"])
        self.assertIn("enhanced", data)

    def test_cli_fail_exits_1_when_weak_0_when_good(self):
        self._tmp_cwd()
        self._write_skill("weak.md", self.WEAK_SKILL)
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill-enhance", "weak.md", "--fail"])
        self.assertEqual(cm.exception.code, 1)
        self._write_skill("good.md", self.GOOD_SKILL)
        out = self._run(["skill-enhance", "good.md", "--fail"])
        self.assertIn("Skill score:", out)

    def test_cli_missing_file_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill-enhance", "nope.md"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_default_skill_md(self):
        self._tmp_cwd()
        self._write_skill("SKILL.md", self.WEAK_SKILL)
        out = self._run(["skill-enhance"])
        self.assertIn("Skill score:", out)
        self.assertTrue(os.path.exists("SKILL.enhanced.md"))

    def test_cli_no_skill_md_is_honest(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill-enhance"])
        self.assertEqual(cm.exception.code, 1)

    def test_enhance_keeps_single_workflow_heading(self):
        from promptsmith.skill_enhance import enhance_skill
        # a skill whose Workflow section has steps but no decision point
        # and no stuck rule (whole-body scoring: 40/100, so it triggers)
        skill = (
            "---\n"
            "name: demo-skill\n"
            "description: Score Python prompts 0-100 and rebuild the "
            "weak ones with concrete roles, formats and guardrails.\n"
            "---\n\n"
            "# Demo\n\n"
            "## Instructions\n\n"
            "1. Read the prompt and score it.\n"
            "2. Rebuild the weak parts.\n\n"
            "## Example\n\n"
            "Input: \"help me with python\"\n\n"
            "Output: score 37/100 (weak).\n\n"
            "## Workflow\n\n"
            "1. Score the draft.\n"
            "2. Ship it.\n\n"
            "## Constraints\n\n"
            "- Never invent facts.\n"
        )
        result = enhance_skill(skill)
        self.assertEqual(result["enhanced"].count("## Workflow"), 1)
        self.assertEqual(result["enhanced"].count("## Constraints"), 1)
        self.assertGreater(result["after"], result["before"])

    def test_enhance_keeps_single_constraints_heading(self):
        from promptsmith.skill_enhance import enhance_skill
        skill = self.GOOD_SKILL.replace(
            "- Do not rewrite what already scores full marks.\n"
            "- Don't guess when unsure — say so.\n", "")
        result = enhance_skill(skill)
        self.assertEqual(result["enhanced"].count("## Constraints"), 1)
        self.assertGreater(result["after"], result["before"])

    def test_skill_mentions_skill_enhance(self):
        from promptsmith.skills import render_skill
        self.assertIn("skill-enhance", render_skill())

    def test_skill_enhance_exported(self):
        import promptsmith
        for name in ("score_skill", "enhance_skill", "skill_enhance_payload"):
            self.assertIn(name, promptsmith.__all__)
            self.assertTrue(callable(getattr(promptsmith, name)))


class TestSkillBatch(unittest.TestCase):
    # A skill the enhancer cannot lift to 70: 20 vague lines it cannot
    # safely rewrite + 4 referenced files that do not exist.
    STUBBORN_SKILL = (
        "# Stub\n\n"
        + "\n".join("Use your judgment as needed." for _ in range(20))
        + "\n\nSee `a.md`, `b.md`, `c.md`, `d.md` for details.\n"
    )

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _make_folder(self):
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("skills/weak-one/SKILL.md",
                    TestSkillEnhance.WEAK_SKILL)
        self._write("skills/top.md", "# not a skill\n")
        return "skills"

    def test_find_skill_files_recursive_sorted(self):
        self._tmp_cwd()
        folder = self._make_folder()
        from promptsmith.batch_skill import find_skill_files
        found = find_skill_files(folder)
        self.assertEqual([os.path.relpath(p, folder) for p in found],
                         ["py-helper/SKILL.md", "weak-one/SKILL.md"])

    def test_find_skill_files_skips_hidden_dirs(self):
        self._tmp_cwd()
        self._write("skills/.git/hidden/SKILL.md",
                    TestSkillEnhance.WEAK_SKILL)
        self._write("skills/real/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        from promptsmith.batch_skill import find_skill_files
        found = find_skill_files("skills")
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].endswith("real/SKILL.md"))

    def test_find_skill_files_shallow(self):
        self._tmp_cwd()
        self._write("skills/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        self._write("skills/nested/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        from promptsmith.batch_skill import find_skill_files
        self.assertEqual(len(find_skill_files("skills", recursive=False)), 1)
        self.assertEqual(len(find_skill_files("skills")), 2)

    def test_find_skill_files_empty(self):
        self._tmp_cwd()
        os.makedirs("empty", exist_ok=True)
        from promptsmith.batch_skill import find_skill_files
        self.assertEqual(find_skill_files("empty"), [])

    def test_enhance_folder_dry_run_writes_nothing(self):
        self._tmp_cwd()
        folder = self._make_folder()
        from promptsmith.batch_skill import enhance_folder
        summary = enhance_folder(folder)
        self.assertEqual(summary["count"], 2)
        self.assertFalse(summary["written"])
        self.assertFalse(os.path.exists(
            "skills/weak-one/SKILL.enhanced.md"))
        # the weak skill gains, the good one stays excellent
        by_file = {r["relative"]: r for r in summary["files"]}
        self.assertGreater(by_file["weak-one/SKILL.md"]["gain"], 30)
        self.assertEqual(by_file["weak-one/SKILL.md"]["after"],
                         by_file["weak-one/SKILL.md"]["before"]
                         + by_file["weak-one/SKILL.md"]["gain"])
        self.assertGreaterEqual(by_file["py-helper/SKILL.md"]["after"], 85)
        self.assertEqual(summary["avg_after"],
                         round((by_file["weak-one/SKILL.md"]["after"]
                                + by_file["py-helper/SKILL.md"]["after"]) / 2))
        self.assertEqual(summary["weakest"]["file"], "weak-one/SKILL.md")
        self.assertEqual(summary["best"]["file"], "py-helper/SKILL.md")
        self.assertEqual(summary["below_70"], [])

    def test_enhance_folder_write_keeps_originals(self):
        self._tmp_cwd()
        folder = self._make_folder()
        from promptsmith.batch_skill import enhance_folder
        summary = enhance_folder(folder, write=True)
        self.assertEqual(len(summary["written"]), 2)
        with open("skills/weak-one/SKILL.md", encoding="utf-8") as f:
            self.assertEqual(f.read(), TestSkillEnhance.WEAK_SKILL)
        with open("skills/weak-one/SKILL.enhanced.md",
                  encoding="utf-8") as f:
            self.assertIn("TODO", f.read())

    def test_enhance_folder_in_place_writes_bak(self):
        self._tmp_cwd()
        folder = self._make_folder()
        from promptsmith.batch_skill import enhance_folder
        summary = enhance_folder(folder, in_place=True)
        self.assertEqual(len(summary["written"]), 2)
        with open("skills/weak-one/SKILL.md.bak", encoding="utf-8") as f:
            self.assertEqual(f.read(), TestSkillEnhance.WEAK_SKILL)

    def test_enhance_folder_skips_unreadable(self):
        self._tmp_cwd()
        self._write("skills/good/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        os.makedirs("skills/broken", exist_ok=True)
        with open("skills/broken/SKILL.md", "wb") as f:
            f.write(b"\xff\xfe\x00bad bytes")
        from promptsmith.batch_skill import enhance_folder
        summary = enhance_folder("skills")
        self.assertEqual(summary["count"], 1)
        self.assertEqual(len(summary["skipped"]), 1)
        self.assertIn("broken", summary["skipped"][0]["file"])

    def test_stubborn_skill_stays_below_70(self):
        from promptsmith.skill_enhance import enhance_skill
        result = enhance_skill(self.STUBBORN_SKILL)
        self.assertLess(result["after"], 70)
        self.assertGreater(result["after"], result["before"])

    def test_batch_payload_schema(self):
        self._tmp_cwd()
        folder = self._make_folder()
        from promptsmith.batch_skill import (batch_skill_payload,
                                             enhance_folder)
        payload = batch_skill_payload(enhance_folder(folder))
        self.assertEqual(payload["count"], 2)
        self.assertGreater(payload["avg_after"], payload["avg_before"])
        self.assertEqual(len(payload["files"]), 2)
        for entry in payload["files"]:
            self.assertIn("file", entry)
            self.assertIn("before", entry)
            self.assertIn("after", entry)
            self.assertIn("gain", entry)
            self.assertNotIn("enhanced", entry)

    def test_cli_batch_text_report(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill-enhance", folder])
        self.assertIn("Skill enhance — batch", out)
        self.assertIn("weak-one/SKILL.md", out)
        self.assertIn("Folder average:", out)
        self.assertIn("Dry run", out)
        self.assertFalse(os.path.exists(
            "skills/weak-one/SKILL.enhanced.md"))

    def test_cli_batch_write(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill-enhance", folder, "--write"])
        self.assertIn("Written: 2 enhanced skills", out)
        self.assertTrue(os.path.exists(
            "skills/weak-one/SKILL.enhanced.md"))

    def test_cli_batch_json_schema(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill-enhance", folder, "--json"])
        data = json.loads(out)
        self.assertEqual(data["count"], 2)
        self.assertGreater(data["avg_after"], data["avg_before"])
        self.assertEqual(len(data["files"]), 2)
        self.assertTrue(data["dry_run"])

    def test_cli_batch_missing_folder_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill-enhance", "no-such-folder"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_batch_empty_folder_is_honest(self):
        self._tmp_cwd()
        os.makedirs("empty", exist_ok=True)
        out = self._run(["skill-enhance", "empty"])
        self.assertIn("No skill files found", out)
        self.assertFalse(os.path.exists("empty/SKILL.enhanced.md"))

    def test_cli_batch_shallow(self):
        self._tmp_cwd()
        self._write("skills/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        self._write("skills/nested/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        out = self._run(["skill-enhance", "skills", "--shallow"])
        self.assertIn("(1 skills)", out)

    def test_cli_batch_fail_exits_1_when_stubborn(self):
        self._tmp_cwd()
        self._write("skills/stubborn/SKILL.md", self.STUBBORN_SKILL)
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill-enhance", "skills", "--fail"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_batch_fail_passes_when_all_good(self):
        self._tmp_cwd()
        self._write("skills/good/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        out = self._run(["skill-enhance", "skills", "--fail"])
        self.assertIn("Folder average:", out)

    def test_cli_no_arg_batches_folder(self):
        self._tmp_cwd()
        self._write("py-helper/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        out = self._run(["skill-enhance"])
        self.assertIn("Skill enhance — batch", out)
        self.assertIn("(1 skills)", out)

    def test_cli_output_flag_rejected_on_folder(self):
        self._tmp_cwd()
        folder = self._make_folder()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill-enhance", folder, "--output", "out.md"])
        self.assertEqual(cm.exception.code, 1)

    def test_batch_exports(self):
        import promptsmith
        for name in ("find_skill_files", "enhance_folder",
                     "batch_skill_payload"):
            self.assertIn(name, promptsmith.__all__)
            self.assertTrue(callable(getattr(promptsmith, name)))


class TestSkillSelfCheck(unittest.TestCase):
    """v1.35.0: the tool grades the skill it exports, on the same rubric
    skill-enhance applies to any SKILL.md — and fixes what it finds."""

    def test_exported_skill_scores_100(self):
        # the dogfood claim: every part full marks, no real findings.
        # The references part notes "nothing to check" when a skill names
        # no file paths — that is the only finding, and it is not a flaw.
        from promptsmith.skills import check_skill
        result = check_skill()
        self.assertEqual(result["score"], 100)
        self.assertEqual(result["grade"], "excellent")
        self.assertEqual(result["parts"], {
            "frontmatter": 100, "instructions": 100, "examples": 100,
            "workflow": 100, "references": 100, "constraints": 100})
        self.assertEqual(result["findings"],
                         ["No file references mentioned — nothing to check."])
        self.assertEqual(result["text"], render_skill())

    def test_example_section_labels_input_output(self):
        # the v1.34.0 self-check found the worked example had no explicit
        # input -> output pair (examples 65/100); the labels are the fix
        md = render_skill()
        section = md.split("## Worked example")[1]
        self.assertIn('Input: "help me write an essay about climate change"',
                      section)
        self.assertIn("Output: scored", section)

    def test_enhance_own_skill_leaves_perfect_skill_untouched(self):
        # a skill at 100/100 comes back byte-identical: gain 0, no changes
        from promptsmith.skills import check_skill, enhance_own_skill
        result = enhance_own_skill()
        self.assertEqual(result["before"], check_skill()["score"])
        self.assertEqual(result["after"], result["before"])
        self.assertEqual(result["gain"], 0)
        self.assertEqual(result["changes"], [])
        self.assertEqual(result["still_vague"], [])
        self.assertEqual(result["enhanced"], render_skill())

    def test_check_cli_text_report(self):
        from promptsmith.cli import main
        with contextlib.redirect_stdout(io.StringIO()) as out:
            main(["skill", "--check"])
        text = out.getvalue()
        self.assertIn("Skill self-check", text)
        for part in ("frontmatter", "instructions", "examples",
                     "workflow", "references", "constraints"):
            self.assertIn(part, text)
        self.assertIn("Skill score:", text)
        self.assertIn("100", text)
        self.assertIn("excellent", text)
        self.assertIn("No findings", text)

    def test_check_cli_json(self):
        from promptsmith.cli import main
        from promptsmith.skills import check_skill
        with contextlib.redirect_stdout(io.StringIO()) as out:
            main(["skill", "--check", "--json"])
        data = json.loads(out.getvalue())
        self.assertEqual(data["score"], check_skill()["score"])
        self.assertEqual(data["grade"], "excellent")
        self.assertEqual(set(data["parts"]), {
            "frontmatter", "instructions", "examples",
            "workflow", "references", "constraints"})
        self.assertIn("findings", data)

    def test_check_cli_fail_exits_zero_on_passing_skill(self):
        # --fail only exits 1 below 70; the exported skill is at 100
        from promptsmith.cli import main
        with contextlib.redirect_stdout(io.StringIO()):
            main(["skill", "--check", "--fail"])

    def test_enhance_cli_prints_skill(self):
        from promptsmith.cli import main
        with contextlib.redirect_stdout(io.StringIO()) as out:
            main(["skill", "--enhance"])
        self.assertTrue(out.getvalue().startswith("---\nname: promptsmith"))
        self.assertIn("## Worked example", out.getvalue())

    def test_enhance_cli_out_writes_enhanced(self):
        from promptsmith.cli import main
        from promptsmith.skills import enhance_own_skill
        with tempfile.TemporaryDirectory() as d:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                main(["skill", "--out", d, "--enhance"])
            self.assertIn("Skill written to:", out.getvalue())
            path = os.path.join(d, "promptsmith", "SKILL.md")
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(),
                                 enhance_own_skill()["enhanced"])

    def test_check_and_enhance_together(self):
        from promptsmith.cli import main
        with contextlib.redirect_stdout(io.StringIO()) as out:
            main(["skill", "--check", "--enhance"])
        text = out.getvalue()
        self.assertIn("Skill self-check", text)
        self.assertIn("Enhanced skill", text)
        self.assertIn("name: promptsmith", text)


class TestSkillCheck(unittest.TestCase):
    """v1.37.0: `skill --check` grades a skill file or a whole folder of
    skills on the same 6-part rubric — read-only, nothing is rewritten."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _make_folder(self):
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("skills/weak-one/SKILL.md",
                    TestSkillEnhance.WEAK_SKILL)
        self._write("skills/stubborn/SKILL.md",
                    TestSkillBatch.STUBBORN_SKILL)
        self._write("skills/top.md", "# not a skill\n")
        return "skills"

    def test_check_skill_file_good_scores_100(self):
        self._tmp_cwd()
        self._write("one/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        from promptsmith.skill_check import check_skill_file
        result = check_skill_file("one/SKILL.md")
        self.assertEqual(result["score"], 100)
        self.assertEqual(result["grade"], "excellent")
        self.assertEqual(set(result["parts"]), {
            "frontmatter", "instructions", "examples",
            "workflow", "references", "constraints"})
        self.assertIn(result["weakest"], result["parts"])

    def test_check_skill_file_weak_scores_low(self):
        self._tmp_cwd()
        self._write("one/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        from promptsmith.skill_check import check_skill_file
        result = check_skill_file("one/SKILL.md")
        self.assertLess(result["score"], 50)
        self.assertEqual(result["grade"], "weak")
        self.assertTrue(result["findings"])

    def test_check_skill_file_relative_to_folder(self):
        self._tmp_cwd()
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        from promptsmith.skill_check import check_skill_file
        result = check_skill_file("skills/py-helper/SKILL.md",
                                  folder="skills")
        self.assertEqual(result["file"], "py-helper/SKILL.md")

    def test_check_folder_counts_and_average(self):
        self._tmp_cwd()
        folder = self._make_folder()
        from promptsmith.skill_check import check_folder
        summary = check_folder(folder)
        self.assertEqual(summary["count"], 3)
        scores = [r["score"] for r in summary["files"]]
        self.assertEqual(summary["average"], round(sum(scores) / 3))
        self.assertEqual(summary["below_70"],
                         ["stubborn/SKILL.md", "weak-one/SKILL.md"])

    def test_check_folder_weakest_and_best(self):
        self._tmp_cwd()
        folder = self._make_folder()
        from promptsmith.skill_check import check_folder
        summary = check_folder(folder)
        self.assertEqual(summary["weakest"]["file"], "stubborn/SKILL.md")
        self.assertEqual(summary["best"]["file"], "py-helper/SKILL.md")
        self.assertEqual(summary["best"]["score"], 100)

    def test_check_folder_empty(self):
        self._tmp_cwd()
        os.makedirs("empty", exist_ok=True)
        from promptsmith.skill_check import check_folder
        summary = check_folder("empty")
        self.assertEqual(summary["count"], 0)
        self.assertEqual(summary["average"], 0)
        self.assertIsNone(summary["weakest"])
        self.assertIsNone(summary["best"])
        self.assertEqual(summary["below_70"], [])

    def test_check_folder_skips_unreadable(self):
        self._tmp_cwd()
        self._write("skills/good/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        os.makedirs("skills/broken", exist_ok=True)
        with open("skills/broken/SKILL.md", "wb") as f:
            f.write(b"\xff\xfe\x00bad bytes")
        from promptsmith.skill_check import check_folder
        summary = check_folder("skills")
        self.assertEqual(summary["count"], 1)
        self.assertEqual(len(summary["skipped"]), 1)
        self.assertIn("broken", summary["skipped"][0]["file"])

    def test_check_folder_shallow(self):
        self._tmp_cwd()
        self._write("skills/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        self._write("skills/nested/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        from promptsmith.skill_check import check_folder
        self.assertEqual(check_folder("skills", recursive=False)["count"], 1)
        self.assertEqual(check_folder("skills")["count"], 2)

    def test_check_folder_payload_schema(self):
        self._tmp_cwd()
        folder = self._make_folder()
        from promptsmith.skill_check import (check_folder,
                                             check_folder_payload)
        payload = check_folder_payload(check_folder(folder))
        self.assertEqual(payload["count"], 3)
        self.assertEqual(len(payload["files"]), 3)
        for entry in payload["files"]:
            for key in ("file", "score", "grade", "parts", "weakest",
                        "findings"):
                self.assertIn(key, entry)
            self.assertNotIn("enhanced", entry)

    def test_cli_folder_text_report(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder])
        self.assertIn("Skill check", out)
        self.assertIn("py-helper/SKILL.md", out)
        self.assertIn("weak-one/SKILL.md", out)
        self.assertIn("Folder average:", out)
        self.assertIn("Weakest: stubborn/SKILL.md", out)
        self.assertIn("Best:    py-helper/SKILL.md", out)
        self.assertIn("Below 70:", out)

    def test_cli_folder_json_schema(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--json"])
        data = json.loads(out)
        self.assertEqual(data["count"], 3)
        self.assertEqual(len(data["files"]), 3)
        self.assertIn("average", data)
        self.assertIn("below_70", data)

    def test_cli_folder_fail_exits_1_when_stubborn(self):
        self._tmp_cwd()
        self._write("skills/stubborn/SKILL.md",
                    TestSkillBatch.STUBBORN_SKILL)
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "skills", "--fail"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_folder_fail_passes_when_all_good(self):
        self._tmp_cwd()
        self._write("skills/good/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        out = self._run(["skill", "--check", "skills", "--fail"])
        self.assertIn("Folder average:", out)

    def test_cli_single_file_text_report(self):
        self._tmp_cwd()
        self._write("weak-one/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        out = self._run(["skill", "--check", "weak-one/SKILL.md"])
        self.assertIn("Skill check", out)
        for part in ("frontmatter", "instructions", "examples",
                     "workflow", "references", "constraints"):
            self.assertIn(part, out)
        self.assertIn("Skill score:", out)
        self.assertIn("Findings", out)

    def test_cli_single_file_json_schema(self):
        self._tmp_cwd()
        self._write("good/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        out = self._run(["skill", "--check", "good/SKILL.md", "--json"])
        data = json.loads(out)
        self.assertEqual(data["score"], 100)
        self.assertEqual(data["grade"], "excellent")
        self.assertIn("parts", data)

    def test_cli_single_file_fail_exits_1(self):
        self._tmp_cwd()
        self._write("weak-one/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "weak-one/SKILL.md", "--fail"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_missing_path_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "no-such-path"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_empty_folder_is_honest(self):
        self._tmp_cwd()
        os.makedirs("empty", exist_ok=True)
        out = self._run(["skill", "--check", "empty"])
        self.assertIn("No skill files found", out)

    def test_cli_path_without_check_exits_1(self):
        self._tmp_cwd()
        folder = self._make_folder()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", folder])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_enhance_with_path_exits_1(self):
        self._tmp_cwd()
        folder = self._make_folder()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", folder, "--enhance"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_folder_shallow(self):
        self._tmp_cwd()
        self._write("skills/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        self._write("skills/nested/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        out = self._run(["skill", "--check", "skills", "--shallow"])
        self.assertIn("(1 skills)", out)

    def test_check_exports(self):
        import promptsmith
        for name in ("check_skill_file", "check_folder",
                     "check_folder_payload"):
            self.assertIn(name, promptsmith.__all__)
            self.assertTrue(callable(getattr(promptsmith, name)))


class TestSkillGate(unittest.TestCase):
    """v1.38.0: `skill --check` as a pinned CI gate — a pass line in a
    config file, and `skill --gate` prints the workflow + hook that
    enforce it."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _make_folder(self):
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("skills/weak-one/SKILL.md",
                    TestSkillEnhance.WEAK_SKILL)
        self._write("skills/stubborn/SKILL.md",
                    TestSkillBatch.STUBBORN_SKILL)
        return "skills"

    # --- config loading ---

    def test_config_defaults_empty_object(self):
        self._tmp_cwd()
        self._write("gate.json", "{}")
        from promptsmith.skill_gate import load_gate_config
        config = load_gate_config("gate.json")
        self.assertEqual(config, {"min_score": 70, "paths": [],
                                  "shallow": False, "drift": None})

    def test_config_partial_keeps_defaults(self):
        self._tmp_cwd()
        self._write("gate.json", '{"min_score": 80}')
        from promptsmith.skill_gate import load_gate_config
        config = load_gate_config("gate.json")
        self.assertEqual(config["min_score"], 80)
        self.assertEqual(config["paths"], [])
        self.assertFalse(config["shallow"])

    def test_config_full(self):
        self._tmp_cwd()
        self._write("gate.json",
                    '{"min_score": 90, "paths": ["skills/", "more/"], '
                    '"shallow": true, '
                    '"drift": ["skills/promptsmith/SKILL.md"]}')
        from promptsmith.skill_gate import load_gate_config
        config = load_gate_config("gate.json")
        self.assertEqual(config["min_score"], 90)
        self.assertEqual(config["paths"], ["skills/", "more/"])
        self.assertTrue(config["shallow"])
        self.assertEqual(config["drift"],
                         ["skills/promptsmith/SKILL.md"])

    def test_config_missing_file_raises(self):
        self._tmp_cwd()
        from promptsmith.skill_gate import load_gate_config
        with self.assertRaises(ValueError):
            load_gate_config("no-such.json")

    def test_config_bad_json_raises(self):
        self._tmp_cwd()
        self._write("gate.json", "{not json")
        from promptsmith.skill_gate import load_gate_config
        with self.assertRaises(ValueError):
            load_gate_config("gate.json")

    def test_config_not_an_object_raises(self):
        self._tmp_cwd()
        self._write("gate.json", '["skills/"]')
        from promptsmith.skill_gate import load_gate_config
        with self.assertRaises(ValueError):
            load_gate_config("gate.json")

    def test_config_unknown_key_raises(self):
        self._tmp_cwd()
        self._write("gate.json", '{"min_score": 80, "bogus": 1}')
        from promptsmith.skill_gate import load_gate_config
        with self.assertRaises(ValueError):
            load_gate_config("gate.json")

    def test_config_min_score_out_of_range_raises(self):
        self._tmp_cwd()
        from promptsmith.skill_gate import load_gate_config
        for bad in ("101", "-1"):
            self._write("gate.json", '{"min_score": %s}' % bad)
            with self.assertRaises(ValueError):
                load_gate_config("gate.json")

    def test_config_min_score_wrong_type_raises(self):
        self._tmp_cwd()
        self._write("gate.json", '{"min_score": "80"}')
        from promptsmith.skill_gate import load_gate_config
        with self.assertRaises(ValueError):
            load_gate_config("gate.json")

    def test_config_paths_wrong_type_raises(self):
        self._tmp_cwd()
        self._write("gate.json", '{"paths": "skills/"}')
        from promptsmith.skill_gate import load_gate_config
        with self.assertRaises(ValueError):
            load_gate_config("gate.json")

    def test_config_shallow_wrong_type_raises(self):
        self._tmp_cwd()
        self._write("gate.json", '{"shallow": "yes"}')
        from promptsmith.skill_gate import load_gate_config
        with self.assertRaises(ValueError):
            load_gate_config("gate.json")

    def test_config_drift_wrong_type_raises(self):
        self._tmp_cwd()
        from promptsmith.skill_gate import load_gate_config
        for bad in ('"skills/promptsmith/SKILL.md"',
                    '["skills/", 3]'):
            self._write("gate.json", '{"drift": %s}' % bad)
            with self.assertRaises(ValueError):
                load_gate_config("gate.json")

    # --- gate verdict ---

    def test_gate_summary_uses_custom_line(self):
        self._tmp_cwd()
        folder = self._make_folder()
        from promptsmith.skill_check import check_folder
        from promptsmith.skill_gate import gate_summary
        summary = check_folder(folder)
        gate = gate_summary(summary, 20)
        self.assertEqual(gate["min_score"], 20)
        self.assertEqual(sorted(gate["below"]),
                         ["stubborn/SKILL.md", "weak-one/SKILL.md"])
        self.assertFalse(gate["passed"])
        self.assertEqual(gate_summary(summary, 5)["below"], [])
        self.assertTrue(gate_summary(summary, 5)["passed"])

    def test_gate_summary_passes_when_all_above_line(self):
        self._tmp_cwd()
        self._write("skills/good/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        from promptsmith.skill_check import check_folder
        from promptsmith.skill_gate import gate_summary
        gate = gate_summary(check_folder("skills"), 70)
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["below"], [])

    def test_gate_summary_empty_folder_passes(self):
        self._tmp_cwd()
        os.makedirs("empty", exist_ok=True)
        from promptsmith.skill_check import check_folder
        from promptsmith.skill_gate import gate_summary
        gate = gate_summary(check_folder("empty"), 70)
        self.assertTrue(gate["passed"])
        self.assertEqual(gate["count"], 0)

    # --- rendered automation ---

    def test_workflow_names_paths_and_line(self):
        from promptsmith.skill_gate import render_workflow
        text = render_workflow(80, ["skills/", "more/"])
        self.assertIn("name: skill-gate", text)
        self.assertIn("promptsmith skill --check skills/ --fail "
                      "--min-score 80", text)
        self.assertIn("promptsmith skill --check more/ --fail "
                      "--min-score 80", text)
        self.assertIn("pip install .", text)

    def test_workflow_defaults_to_skills_folder(self):
        from promptsmith.skill_gate import render_workflow
        self.assertIn("promptsmith skill --check skills/ --fail "
                      "--min-score 70", render_workflow(70, []))

    def test_precommit_hook_runs_only_on_staged_skills(self):
        from promptsmith.skill_gate import render_precommit_hook
        text = render_precommit_hook(85, ["skills/"])
        self.assertTrue(text.startswith("#!/bin/sh"))
        self.assertIn("SKILL.md$", text)
        self.assertIn("promptsmith skill --check skills/ --fail "
                      "--min-score 85", text)
        self.assertIn("|| exit 1", text)

    # --- CLI ---

    def test_cli_min_score_moves_fail_line(self):
        self._tmp_cwd()
        folder = self._make_folder()
        # stubborn scores 9, weak-one 15: both clear a line of 5, neither
        # clears a line of 20 — the line, not the code, decides the gate
        out = self._run(["skill", "--check", folder, "--fail",
                         "--min-score", "5"])
        self.assertIn("good line: 5", out)
        out = self._run(["skill", "--check", folder, "--min-score", "20"])
        self.assertIn("Below 20: stubborn/SKILL.md, weak-one/SKILL.md",
                      out)
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", folder, "--fail",
                       "--min-score", "20"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_min_score_out_of_range_exits_1(self):
        self._tmp_cwd()
        folder = self._make_folder()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", folder, "--min-score", "101"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_min_score_without_check_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--min-score", "80"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_config_grades_listed_folders(self):
        self._tmp_cwd()
        folder = self._make_folder()
        self._write("gate.json",
                    json.dumps({"min_score": 90, "paths": [folder]}))
        out = self._run(["skill", "--check", "--config", "gate.json"])
        self.assertIn("good line: 90", out)
        self.assertIn("Below 90:", out)
        self.assertIn("Gate verdict: FAIL", out)

    def test_cli_config_json_schema(self):
        self._tmp_cwd()
        folder = self._make_folder()
        self._write("gate.json",
                    json.dumps({"min_score": 90, "paths": [folder]}))
        out = self._run(["skill", "--check", "--config", "gate.json",
                         "--json"])
        data = json.loads(out)
        self.assertEqual(data["min_score"], 90)
        self.assertFalse(data["passed"])
        self.assertEqual(sorted(data["below"]),
                         ["stubborn/SKILL.md", "weak-one/SKILL.md"])
        self.assertEqual(len(data["checks"]), 1)
        self.assertIn("gate", data["checks"][0])

    def test_cli_config_missing_path_is_skipped_not_crash(self):
        self._tmp_cwd()
        self._write("skills/good/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        self._write("gate.json",
                    json.dumps({"paths": ["gone/", "skills/"]}))
        out = self._run(["skill", "--check", "--config", "gate.json"])
        self.assertIn("Gate verdict: PASS", out)

    def test_cli_config_bad_json_exits_1(self):
        self._tmp_cwd()
        self._write("gate.json", "{not json")
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "--config", "gate.json"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_config_cli_min_score_wins(self):
        self._tmp_cwd()
        folder = self._make_folder()
        self._write("gate.json",
                    json.dumps({"min_score": 90, "paths": [folder]}))
        # stubborn scores 9, weak-one 15: both fail the config's 90,
        # both clear a CLI line of 5 — the CLI line wins
        out = self._run(["skill", "--check", "--config", "gate.json",
                         "--fail", "--min-score", "5"])
        self.assertIn("good line: 5", out)

    def test_cli_gate_prints_workflow_and_hook(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate"])
        self.assertIn("name: skill-gate", out)
        self.assertIn("promptsmith skill --check skills/ --fail "
                      "--min-score 70", out)
        self.assertIn("#!/bin/sh", out)
        self.assertIn("SKILL.md$", out)

    def test_cli_gate_with_check_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--gate", "--check"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_gate_uses_config_line_and_paths(self):
        self._tmp_cwd()
        self._write("gate.json",
                    json.dumps({"min_score": 85,
                                "paths": ["team-skills/"]}))
        out = self._run(["skill", "--gate", "--config", "gate.json"])
        self.assertIn("promptsmith skill --check team-skills/ --fail "
                      "--min-score 85", out)

    def test_gate_exports(self):
        import promptsmith
        for name in ("DEFAULT_MIN_SCORE", "gate_summary", "gate_payload",
                     "load_gate_config", "render_workflow",
                     "render_precommit_hook", "check_drift",
                     "drift_summary", "drift_payload"):
            self.assertIn(name, promptsmith.__all__)
            self.assertTrue(callable(getattr(promptsmith, name))
                            or isinstance(getattr(promptsmith, name), int))

    def test_exported_skill_documents_gate(self):
        from promptsmith.skills import render_skill
        self.assertIn("skill --gate", render_skill())
        self.assertIn("gate config", render_skill())


class TestSkillGateDrift(unittest.TestCase):
    """v1.44.0: the gate checks drift as well as score — a `drift` list
    in the gate config, `skill --check --config` diffing each listed
    install, and `skill --gate` printing the `skill --diff --fail`
    step in the workflow and the pre-commit hook."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _fresh_path(self):
        self._write("installed/SKILL.md", render_skill())
        return "installed/SKILL.md"

    def _stale_path(self):
        path = self._fresh_path()
        with open(path, encoding="utf-8") as f:
            stale = f.read().replace("version: 1.53.0",
                                     "version: 1.40.0")
        self._write(path, stale)
        return path

    def _gate_with(self, drift, paths=None):
        config = {"min_score": 70, "paths": paths or [],
                  "drift": drift}
        self._write("gate.json", json.dumps(config))
        return "gate.json"

    # --- check_drift / drift_summary / drift_payload ---

    def test_check_drift_in_sync(self):
        self._tmp_cwd()
        from promptsmith.skill_gate import check_drift, drift_summary
        path = self._fresh_path()
        results = check_drift([path])
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0]["drifted"])
        self.assertIsNone(results[0]["error"])
        summary = drift_summary(results)
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["drifted"], [])
        self.assertEqual(summary["errors"], [])

    def test_check_drift_stale_version(self):
        self._tmp_cwd()
        from promptsmith.skill_gate import check_drift, drift_summary
        path = self._stale_path()
        results = check_drift([path])
        self.assertTrue(results[0]["drifted"])
        self.assertEqual(results[0]["installed_version"], "1.40.0")
        summary = drift_summary(results)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["drifted"], [path])

    def test_check_drift_missing_file_is_error_not_crash(self):
        self._tmp_cwd()
        from promptsmith.skill_gate import check_drift, drift_summary
        results = check_drift(["nope/SKILL.md"])
        self.assertTrue(results[0]["drifted"])
        self.assertIn("no skill file", results[0]["error"])
        summary = drift_summary(results)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["errors"], ["nope/SKILL.md"])

    def test_check_drift_empty_passes(self):
        from promptsmith.skill_gate import check_drift, drift_summary
        self.assertTrue(drift_summary(check_drift([]))["passed"])

    def test_drift_payload_schema(self):
        self._tmp_cwd()
        from promptsmith.skill_gate import check_drift, drift_payload
        fresh = self._fresh_path()
        payload = drift_payload(check_drift([fresh, "nope/SKILL.md"]))
        self.assertTrue(payload["drift"]["passed"] is False)
        self.assertEqual(payload["drift"]["drifted"], ["nope/SKILL.md"])
        self.assertEqual(payload["drift"]["errors"], ["nope/SKILL.md"])
        self.assertEqual(len(payload["results"]), 2)
        self.assertEqual(payload["results"][0]["path"], fresh)
        self.assertFalse(payload["results"][0]["drifted"])
        self.assertIn("no skill file", payload["results"][1]["error"])

    # --- rendered automation ---

    def test_workflow_includes_drift_step(self):
        from promptsmith.skill_gate import render_workflow
        text = render_workflow(80, ["skills/"],
                               ["skills/promptsmith/SKILL.md"])
        self.assertIn("promptsmith skill --diff "
                      "skills/promptsmith/SKILL.md --fail", text)
        self.assertIn("promptsmith skill --check skills/ --fail "
                      "--min-score 80", text)

    def test_workflow_without_drift_has_no_diff_step(self):
        from promptsmith.skill_gate import render_workflow
        self.assertNotIn("--diff", render_workflow(70, [], []))
        self.assertNotIn("--diff",
                         render_workflow(70, ["skills/"], []))

    def test_precommit_hook_includes_drift_line(self):
        from promptsmith.skill_gate import render_precommit_hook
        text = render_precommit_hook(85, ["skills/"],
                                     ["skills/promptsmith/SKILL.md"])
        self.assertIn("promptsmith skill --diff "
                      "skills/promptsmith/SKILL.md --fail || exit 1",
                      text)
        self.assertIn("promptsmith skill --check skills/ --fail "
                      "--min-score 85", text)

    def test_precommit_hook_without_drift_has_no_diff_line(self):
        from promptsmith.skill_gate import render_precommit_hook
        self.assertNotIn("--diff",
                         render_precommit_hook(70, ["skills/"], []))

    # --- CLI ---

    def test_cli_gate_with_config_drift_prints_step(self):
        self._tmp_cwd()
        gate = self._gate_with(["skills/promptsmith/SKILL.md"],
                               paths=["skills/"])
        out = self._run(["skill", "--gate", "--config", gate])
        self.assertIn("promptsmith skill --diff "
                      "skills/promptsmith/SKILL.md --fail", out)
        self.assertIn("#!/bin/sh", out)

    def test_cli_gate_without_config_has_default_diff_step(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate"])
        self.assertIn("promptsmith skill --diff "
                      "skills/promptsmith/SKILL.md --fail", out)

    def test_cli_config_drift_in_sync_passes(self):
        self._tmp_cwd()
        self._write("skills/good/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        fresh = self._fresh_path()
        gate = self._gate_with([fresh], paths=["skills/"])
        out = self._run(["skill", "--check", "--config", gate])
        self.assertIn("In sync", out)
        self.assertIn("Gate verdict: PASS", out)

    def test_cli_config_drift_stale_fails(self):
        self._tmp_cwd()
        stale = self._stale_path()
        gate = self._gate_with([stale])
        out = self._run(["skill", "--check", "--config", gate])
        self.assertIn("Installed version: 1.40.0", out)
        self.assertIn(f"Drifted: {stale}", out)
        self.assertIn("Gate verdict: FAIL", out)

    def test_cli_config_drift_stale_fail_exits_1(self):
        self._tmp_cwd()
        stale = self._stale_path()
        gate = self._gate_with([stale])
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "--config", gate, "--fail"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_config_drift_missing_file_fails(self):
        self._tmp_cwd()
        gate = self._gate_with(["gone/SKILL.md"])
        out = self._run(["skill", "--check", "--config", gate])
        self.assertIn("no skill file at gone/SKILL.md", out)
        self.assertIn("Unreadable: gone/SKILL.md", out)
        self.assertIn("Gate verdict: FAIL", out)
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "--config", gate, "--fail"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_config_drift_json_schema(self):
        self._tmp_cwd()
        stale = self._stale_path()
        gate = self._gate_with([stale])
        out = self._run(["skill", "--check", "--config", gate, "--json"])
        data = json.loads(out)
        self.assertFalse(data["passed"])
        self.assertIn("drift", data)
        self.assertFalse(data["drift"]["drift"]["passed"])
        self.assertEqual(data["drift"]["drift"]["drifted"], [stale])
        self.assertEqual(len(data["drift"]["results"]), 1)
        self.assertEqual(data["drift"]["results"][0]["installed_version"],
                         "1.40.0")

    def test_cli_config_drift_json_in_sync_passes(self):
        self._tmp_cwd()
        fresh = self._fresh_path()
        gate = self._gate_with([fresh])
        out = self._run(["skill", "--check", "--config", gate, "--json"])
        data = json.loads(out)
        self.assertTrue(data["passed"])
        self.assertTrue(data["drift"]["drift"]["passed"])

    def test_exported_skill_documents_gate_drift(self):
        self.assertIn("`drift`", render_skill())
        self.assertIn("skill --diff <path> --fail", render_skill())



class TestSkillGateDefaultDrift(unittest.TestCase):
    """v1.45.0: `skill --gate` guards the default installed copy with
    no config needed — unpinned drift prints the diff step for
    skills/promptsmith/SKILL.md, a pinned [] or --no-drift opts out,
    and --check --config still diffs only what the config lists."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_default_drift_paths_value(self):
        from promptsmith.skill_gate import DEFAULT_DRIFT_PATHS
        self.assertEqual(DEFAULT_DRIFT_PATHS,
                         ["skills/promptsmith/SKILL.md"])

    def test_config_without_drift_is_unpinned(self):
        self._tmp_cwd()
        self._write("gate.json", '{"paths": ["skills/"]}')
        from promptsmith.skill_gate import load_gate_config
        self.assertIsNone(load_gate_config("gate.json")["drift"])

    def test_config_empty_drift_stays_empty(self):
        self._tmp_cwd()
        self._write("gate.json", '{"drift": []}')
        from promptsmith.skill_gate import load_gate_config
        self.assertEqual(load_gate_config("gate.json")["drift"], [])

    def test_workflow_unpinned_guards_default_copy(self):
        from promptsmith.skill_gate import render_workflow
        text = render_workflow(70, ["skills/"])
        self.assertIn("promptsmith skill --diff "
                      "skills/promptsmith/SKILL.md --fail", text)

    def test_hook_unpinned_guards_default_copy(self):
        from promptsmith.skill_gate import render_precommit_hook
        text = render_precommit_hook(70, ["skills/"])
        self.assertIn("promptsmith skill --diff "
                      "skills/promptsmith/SKILL.md --fail || exit 1",
                      text)

    def test_cli_gate_config_without_drift_uses_default(self):
        self._tmp_cwd()
        self._write("gate.json",
                    json.dumps({"paths": ["team-skills/"]}))
        out = self._run(["skill", "--gate", "--config", "gate.json"])
        self.assertIn("promptsmith skill --diff "
                      "skills/promptsmith/SKILL.md --fail", out)

    def test_cli_gate_config_empty_drift_opts_out(self):
        self._tmp_cwd()
        self._write("gate.json",
                    json.dumps({"paths": ["skills/"], "drift": []}))
        out = self._run(["skill", "--gate", "--config", "gate.json"])
        self.assertNotIn("--diff", out)

    def test_cli_gate_no_drift_flag_opts_out(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate", "--no-drift"])
        self.assertNotIn("skill --diff", out)
        self.assertIn("name: skill-gate", out)

    def test_cli_gate_no_drift_overrides_config_list(self):
        self._tmp_cwd()
        self._write("gate.json",
                    json.dumps({"drift": ["elsewhere/SKILL.md"]}))
        out = self._run(["skill", "--gate", "--config", "gate.json",
                         "--no-drift"])
        self.assertNotIn("skill --diff", out)

    def test_cli_no_drift_without_gate_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--no-drift"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_check_config_unpinned_drift_checks_nothing_extra(self):
        # No skills/promptsmith/SKILL.md exists here — an unpinned
        # config must not invent a drift check that fails on it.
        self._tmp_cwd()
        self._write("skills/good/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("gate.json", json.dumps({"paths": ["skills/"]}))
        out = self._run(["skill", "--check", "--config", "gate.json"])
        self.assertIn("Gate verdict: PASS", out)
        self.assertNotIn("Skill drift", out)

    def test_default_drift_exported(self):
        import promptsmith
        self.assertIn("DEFAULT_DRIFT_PATHS", promptsmith.__all__)
        self.assertEqual(promptsmith.DEFAULT_DRIFT_PATHS,
                         ["skills/promptsmith/SKILL.md"])

    def test_exported_skill_documents_default_drift(self):
        self.assertIn("--no-drift", render_skill())
        self.assertIn("default", render_skill())


class TestSkillGateDriftPaths(unittest.TestCase):
    """v1.46.0: `skill --gate --drift PATH` guards extra installed
    copies from the CLI, no config needed — extras join the default
    copy (or the config's pinned list), deduplicated; --drift needs
    --gate, disagrees with --no-drift, and paths with spaces are
    shell-quoted in the printed workflow and hook."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_cli_gate_drift_joins_default_copy(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate", "--drift",
                         "vendor/promptsmith/SKILL.md"])
        # workflow + hook each guard both copies
        self.assertEqual(out.count(
            "skill --diff skills/promptsmith/SKILL.md --fail"), 2)
        self.assertEqual(out.count(
            "skill --diff vendor/promptsmith/SKILL.md --fail"), 2)

    def test_cli_gate_drift_is_repeatable_in_order(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate",
                         "--drift", "b/SKILL.md",
                         "--drift", "a/SKILL.md"])
        self.assertLess(out.index("skill --diff b/SKILL.md"),
                        out.index("skill --diff a/SKILL.md"))

    def test_cli_gate_drift_deduplicates(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate",
                         "--drift", "skills/promptsmith/SKILL.md",
                         "--drift", "vendor/SKILL.md",
                         "--drift", "vendor/SKILL.md"])
        self.assertEqual(out.count(
            "skill --diff skills/promptsmith/SKILL.md --fail"), 2)
        self.assertEqual(out.count(
            "skill --diff vendor/SKILL.md --fail"), 2)

    def test_cli_gate_drift_appends_to_config_list(self):
        self._tmp_cwd()
        self._write("gate.json",
                    json.dumps({"drift": ["pinned/SKILL.md"]}))
        out = self._run(["skill", "--gate", "--config", "gate.json",
                         "--drift", "extra/SKILL.md"])
        self.assertIn("skill --diff pinned/SKILL.md --fail", out)
        self.assertIn("skill --diff extra/SKILL.md --fail", out)
        self.assertNotIn("skills/promptsmith/SKILL.md", out)

    def test_cli_gate_drift_overrides_config_opt_out(self):
        self._tmp_cwd()
        self._write("gate.json", json.dumps({"drift": []}))
        out = self._run(["skill", "--gate", "--config", "gate.json",
                         "--drift", "extra/SKILL.md"])
        self.assertIn("skill --diff extra/SKILL.md --fail", out)
        self.assertNotIn("skills/promptsmith/SKILL.md", out)

    def test_cli_gate_drift_config_without_key_uses_default(self):
        self._tmp_cwd()
        self._write("gate.json", json.dumps({"paths": ["skills/"]}))
        out = self._run(["skill", "--gate", "--config", "gate.json",
                         "--drift", "extra/SKILL.md"])
        self.assertIn(
            "skill --diff skills/promptsmith/SKILL.md --fail", out)
        self.assertIn("skill --diff extra/SKILL.md --fail", out)

    def test_cli_drift_without_gate_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--drift", "extra/SKILL.md"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_drift_with_no_drift_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--gate", "--no-drift",
                       "--drift", "extra/SKILL.md"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_drift_empty_path_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--gate", "--drift", "  "])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_gate_drift_path_with_spaces_is_quoted(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate", "--drift",
                         "my skills/promptsmith/SKILL.md"])
        self.assertEqual(out.count(
            "skill --diff 'my skills/promptsmith/SKILL.md' --fail"), 2)

    def test_renderers_quote_check_paths_with_spaces(self):
        from promptsmith.skill_gate import (render_precommit_hook,
                                            render_workflow)
        workflow = render_workflow(70, ["my skills/"], [])
        hook = render_precommit_hook(70, ["my skills/"], [])
        self.assertIn("skill --check 'my skills/' --fail", workflow)
        self.assertIn("skill --check 'my skills/' --fail", hook)

    def test_exported_skill_documents_drift_flag(self):
        self.assertIn("--drift <path>", render_skill())


class TestSkillCheckDriftPaths(unittest.TestCase):
    """v1.47.0: `skill --check --drift PATH` diffs named installed
    copies against the fresh export right now — the local twin of
    the drift step `skill --gate --drift` prints for CI. A stale
    copy fails --fail the same way a weak skill does; copies join a
    config's pinned list; no config needed."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _fresh_copy(self, path="fresh/SKILL.md"):
        self._write(path, render_skill())
        return path

    def _stale_copy(self, path="vendor/SKILL.md"):
        # A truncated install: sections missing vs the fresh export.
        self._write(path, "\n".join(render_skill().splitlines()[:20]))
        return path

    def test_check_drift_fresh_copy_in_sync(self):
        self._tmp_cwd()
        out = self._run(["skill", "--check", "--drift",
                         self._fresh_copy()])
        self.assertIn("Skill drift", out)
        self.assertIn("In sync", out)

    def test_check_drift_stale_copy_reports_drift(self):
        self._tmp_cwd()
        out = self._run(["skill", "--check", "--drift",
                         self._stale_copy()])
        self.assertIn("Drifted — reinstall", out)

    def test_check_drift_stale_copy_fails_with_fail(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "--fail", "--drift",
                       self._stale_copy()])
        self.assertEqual(cm.exception.code, 1)

    def test_check_drift_fresh_copy_passes_with_fail(self):
        self._tmp_cwd()
        out = self._run(["skill", "--check", "--fail", "--drift",
                         self._fresh_copy()])
        self.assertIn("In sync", out)

    def test_check_drift_is_repeatable(self):
        self._tmp_cwd()
        out = self._run(["skill", "--check",
                         "--drift", self._fresh_copy("a/SKILL.md"),
                         "--drift", self._stale_copy("b/SKILL.md")])
        self.assertEqual(out.count("Skill drift"), 2)
        self.assertIn("In sync", out)
        self.assertIn("Drifted — reinstall", out)

    def test_check_drift_json_payload(self):
        self._tmp_cwd()
        out = self._run(["skill", "--check", "--json", "--drift",
                         self._stale_copy()])
        payload = json.loads(out)
        self.assertIn("drift", payload)
        self.assertFalse(payload["drift"]["drift"]["passed"])
        self.assertEqual(
            payload["drift"]["results"][0]["path"],
            "vendor/SKILL.md")

    def test_check_drift_missing_copy_fails(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "--fail", "--drift",
                       "nope/SKILL.md"])
        self.assertEqual(cm.exception.code, 1)

    def test_check_path_with_drift(self):
        self._tmp_cwd()
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "skills", "--fail",
                       "--drift", self._stale_copy()])
        self.assertEqual(cm.exception.code, 1)

    def test_check_config_drift_appends_cli_copies(self):
        self._tmp_cwd()
        self._write("gate.json",
                    json.dumps({"drift": [self._fresh_copy()]}))
        out = self._run(["skill", "--check", "--config", "gate.json",
                         "--drift", self._stale_copy()])
        self.assertEqual(out.count("Skill drift"), 2)
        self.assertIn("Gate verdict:", out)
        self.assertIn("FAIL", out)

    def test_check_config_cli_drift_without_config_drift(self):
        self._tmp_cwd()
        self._write("gate.json", json.dumps({"min_score": 70}))
        out = self._run(["skill", "--check", "--config", "gate.json",
                         "--drift", self._fresh_copy()])
        self.assertIn("In sync", out)
        self.assertIn("PASS", out)

    def test_drift_with_no_drift_on_check_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "--no-drift",
                       "--drift", "extra/SKILL.md"])
        self.assertEqual(cm.exception.code, 1)

    def test_exported_skill_documents_check_drift(self):
        self.assertIn("`skill --check` diffs each named copy",
                      render_skill())


class TestAnnotations(unittest.TestCase):
    """v1.39.0: `skill --check` findings as GitHub annotations — one
    ::warning/::error line per finding, so a weak part shows inline on
    the pull request, on the skill file it belongs to."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _make_folder(self):
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("skills/weak-one/SKILL.md",
                    TestSkillEnhance.WEAK_SKILL)
        self._write("skills/stubborn/SKILL.md",
                    TestSkillBatch.STUBBORN_SKILL)
        return "skills"

    # --- escaping ---

    def test_escape_data(self):
        from promptsmith.annotations import escape_data
        self.assertEqual(escape_data("a%b\nc\rd"), "a%25b%0Ac%0Dd")
        self.assertEqual(escape_data("plain: with, commas"), "plain: with, commas")

    def test_escape_property(self):
        from promptsmith.annotations import escape_property
        self.assertEqual(escape_property("a%b:c,d\n"),
                         "a%25b%3Ac%2Cd%0A")

    # --- one line per finding ---

    def test_no_annotations_for_perfect_skill(self):
        from promptsmith.annotations import annotation_lines
        from promptsmith.skill_check import check_skill_file
        self._tmp_cwd()
        self._write("good/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        result = check_skill_file("good/SKILL.md")
        self.assertEqual(result["score"], 100)
        self.assertEqual(annotation_lines(result, "good/SKILL.md", 70), [])

    def test_one_line_per_finding(self):
        from promptsmith.annotations import annotation_lines
        from promptsmith.skill_check import check_skill_file
        self._tmp_cwd()
        self._write("weak/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        result = check_skill_file("weak/SKILL.md")
        self.assertEqual(result["score"], 15)
        lines = annotation_lines(result, "weak/SKILL.md", 70)
        self.assertEqual(len(lines), len(result["findings"]))
        self.assertGreater(len(lines), 0)

    def test_error_below_line_warning_above_it(self):
        from promptsmith.annotations import annotation_lines
        from promptsmith.skill_check import check_skill_file
        self._tmp_cwd()
        self._write("weak/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        result = check_skill_file("weak/SKILL.md")
        below = annotation_lines(result, "weak/SKILL.md", 70)
        self.assertTrue(all(l.startswith("::error ") for l in below))
        above = annotation_lines(result, "weak/SKILL.md", 5)
        self.assertTrue(all(l.startswith("::warning ") for l in above))

    def test_line_shape_and_no_line_number(self):
        from promptsmith.annotations import annotation_lines
        from promptsmith.skill_check import check_skill_file
        self._tmp_cwd()
        self._write("weak/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        result = check_skill_file("weak/SKILL.md")
        lines = annotation_lines(result, "weak/SKILL.md", 70)
        for line in lines:
            self.assertIn("file=weak/SKILL.md,", line)
            self.assertIn("title=promptsmith%3A SKILL.md 15/100 (weak)",
                          line)
            # No line= : the rubric's "Vague line N" counts body lines,
            # not file lines — a number here would point at the wrong line.
            self.assertNotIn(",line=", line)
            self.assertIn("::", line)

    # --- folder / config ---

    def test_folder_annotations_join_paths(self):
        from promptsmith.annotations import annotations_for_folder
        from promptsmith.skill_check import check_folder
        self._tmp_cwd()
        folder = self._make_folder()
        summary = check_folder(folder)
        lines = annotations_for_folder(summary, folder, 70)
        self.assertTrue(any("file=skills/weak-one/SKILL.md" in l
                            for l in lines))
        self.assertTrue(any("file=skills/stubborn/SKILL.md" in l
                            for l in lines))
        self.assertFalse(any("py-helper" in l for l in lines))

    def test_config_annotations_cover_file_and_folder(self):
        from promptsmith.annotations import annotations_for_config
        from promptsmith.skill_check import check_skill_file
        from promptsmith.skill_gate import gate_payload
        from promptsmith.skill_check import check_folder
        self._tmp_cwd()
        folder = self._make_folder()
        self._write("solo/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        folder_payload = gate_payload(check_folder(folder), 70)
        file_result = check_skill_file("solo/SKILL.md")
        lines = annotations_for_config(
            [folder_payload, file_result], [folder, "solo/SKILL.md"], 70)
        self.assertTrue(any("file=skills/weak-one/SKILL.md" in l
                            for l in lines))
        self.assertTrue(any("file=solo/SKILL.md" in l for l in lines))

    # --- CLI ---

    def test_cli_annotations_folder_prints_lines(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--annotations"])
        self.assertIn("::error file=skills/weak-one/SKILL.md", out)
        self.assertIn("::error file=skills/stubborn/SKILL.md", out)
        anno = [l for l in out.splitlines() if l.startswith("::")]
        self.assertTrue(anno)
        # the perfect skill gets no annotation lines at all
        self.assertFalse(any("py-helper" in l for l in anno))

    def test_cli_annotations_warning_when_above_line(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--annotations",
                         "--min-score", "5"])
        self.assertIn("::warning file=skills/weak-one/SKILL.md", out)

    def test_cli_annotations_single_file(self):
        self._tmp_cwd()
        self._write("weak/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        out = self._run(["skill", "--check", "weak/SKILL.md",
                         "--annotations"])
        self.assertIn("::error file=weak/SKILL.md", out)
        self.assertIn("No frontmatter", out)

    def test_cli_annotations_json_schema(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--annotations",
                         "--json"])
        data = json.loads(out)
        self.assertIn("annotations", data)
        self.assertTrue(all(l.startswith("::") for l in
                            data["annotations"]))
        self.assertTrue(any("weak-one" in l for l in
                            data["annotations"]))

    def test_cli_annotations_config_json(self):
        self._tmp_cwd()
        folder = self._make_folder()
        self._write("gate.json",
                    json.dumps({"min_score": 90, "paths": [folder]}))
        out = self._run(["skill", "--check", "--config", "gate.json",
                         "--annotations", "--json"])
        data = json.loads(out)
        self.assertIn("annotations", data)
        self.assertTrue(any("stubborn" in l for l in
                            data["annotations"]))

    def test_cli_annotations_without_check_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--annotations"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_annotations_with_gate_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--gate", "--annotations"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_annotations_self_check_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "--annotations"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_gate_workflow_includes_annotations(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate"])
        self.assertIn("promptsmith skill --check skills/ --fail "
                      "--min-score 70 --annotations", out)

    def test_annotations_exports(self):
        import promptsmith
        for name in ("annotations_for_file", "annotations_for_folder",
                     "annotations_for_config"):
            self.assertIn(name, promptsmith.__all__)
            self.assertTrue(callable(getattr(promptsmith, name)))

    def test_exported_skill_documents_annotations(self):
        from promptsmith.skills import render_skill
        self.assertIn("--annotations", render_skill())

    def test_self_check_still_100_after_skill_edit(self):
        from promptsmith.skills import check_skill
        checked = check_skill()
        self.assertEqual(checked["score"], 100)
        # The references scorer leaves one informational finding even at
        # 100 ("No file references mentioned") — that predates this
        # change; it is not a defect, and the CLI hides it at 100.
        self.assertTrue(all(
            f == "No file references mentioned — nothing to check."
            for f in checked["findings"]))


class TestSummary(unittest.TestCase):
    """v1.40.0: `skill --check` as a Markdown summary for the PR body —
    a score table, the weakest skills and their top findings, ready to
    paste into a PR or append to the run summary."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _make_folder(self):
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("skills/weak-one/SKILL.md",
                    TestSkillEnhance.WEAK_SKILL)
        self._write("skills/stubborn/SKILL.md",
                    TestSkillBatch.STUBBORN_SKILL)
        return "skills"

    def _folder_summary(self, min_score=80):
        from promptsmith.skill_check import check_folder
        self._tmp_cwd()
        folder = self._make_folder()
        return check_folder(folder), folder

    # --- single file ---

    def test_file_summary_pass_verdict(self):
        from promptsmith.summary import summary_for_file
        from promptsmith.skill_check import check_skill_file
        self._tmp_cwd()
        self._write("good/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        result = check_skill_file("good/SKILL.md")
        text = summary_for_file(result, "good/SKILL.md", 70)
        self.assertIn("## PromptSmith skill check — good/SKILL.md", text)
        self.assertIn("**Verdict: PASS**", text)
        self.assertIn("100/100 (excellent)", text)
        self.assertIn("No findings", text)

    def test_file_summary_fail_verdict(self):
        from promptsmith.summary import summary_for_file
        from promptsmith.skill_check import check_skill_file
        self._tmp_cwd()
        self._write("weak/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        result = check_skill_file("weak/SKILL.md")
        text = summary_for_file(result, "weak/SKILL.md", 80)
        self.assertIn("**Verdict: FAIL**", text)
        self.assertIn("15/100 (weak)", text)
        self.assertIn("### Findings", text)
        self.assertIn("No frontmatter", text)
        self.assertIn("Generated by `promptsmith skill --check`", text)

    def test_file_summary_lists_top_3_findings(self):
        from promptsmith.summary import summary_for_file
        from promptsmith.skill_check import check_skill_file
        self._tmp_cwd()
        self._write("weak/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        result = check_skill_file("weak/SKILL.md")
        self.assertEqual(len(result["findings"]), 11)
        text = summary_for_file(result, "weak/SKILL.md", 80)
        bullets = [l for l in text.splitlines()
                   if l.startswith("- ") and "more finding" not in l]
        self.assertEqual(len(bullets), 3)
        self.assertIn("...and 8 more findings", text)

    # --- folder ---

    def test_folder_summary_table_weakest_first(self):
        from promptsmith.summary import summary_for_folder
        summary, folder = self._folder_summary()
        text = summary_for_folder(summary, 80)
        self.assertIn("## PromptSmith skill check — skills", text)
        self.assertIn("**Verdict: FAIL**", text)
        self.assertIn("folder average 41/100", text)
        self.assertIn("2 of 3 skills below the line", text)
        rows = [l for l in text.splitlines() if l.startswith("| ")]
        self.assertEqual(len(rows), 5)  # header + separator + 3 skills
        self.assertIn("stubborn/SKILL.md | 9", rows[2])
        self.assertIn("weak-one/SKILL.md | 15", rows[3])
        self.assertIn("py-helper/SKILL.md | 100", rows[4])

    def test_folder_summary_below_section(self):
        from promptsmith.summary import summary_for_folder
        summary, folder = self._folder_summary()
        text = summary_for_folder(summary, 80)
        section = text.split("### Below the line")[1]
        self.assertIn("**stubborn/SKILL.md** — 9/100 (weak)", section)
        self.assertIn("**weak-one/SKILL.md** — 15/100 (weak)", section)
        self.assertIn("...and 28 more findings", section)
        self.assertNotIn("py-helper", section)

    def test_folder_summary_pass_when_all_above_line(self):
        from promptsmith.summary import summary_for_folder
        summary, folder = self._folder_summary()
        text = summary_for_folder(summary, 5)
        self.assertIn("**Verdict: PASS**", text)
        self.assertIn("0 of 3 skills below the line", text)
        self.assertNotIn("Below the line", text)

    def test_folder_summary_empty_folder(self):
        from promptsmith.summary import summary_for_folder
        text = summary_for_folder(
            {"folder": "empty", "count": 0, "files": []}, 70)
        self.assertIn("No skill files found under empty", text)

    def test_table_escapes_pipes(self):
        from promptsmith.summary import summary_for_folder
        summary = {"folder": "s", "count": 1, "average": 50,
                   "files": [{"file": "a|b/SKILL.md", "score": 50,
                              "grade": "okay", "parts": {},
                              "findings": ["x | y"],
                              "weakest": "examples"}]}
        text = summary_for_folder(summary, 70)
        self.assertIn("a\\|b/SKILL.md | 50", text)
        self.assertNotIn("a|b/SKILL.md | 50", text)

    # --- config ---

    def test_config_summary_sections_and_gate_heading(self):
        from promptsmith.summary import summary_for_config
        from promptsmith.skill_check import check_skill_file
        from promptsmith.skill_gate import gate_payload
        summary, folder = self._folder_summary()
        self._write("one/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        one = check_skill_file("one/SKILL.md")
        one = {**one, "min_score": 80,
               "passed": one["score"] >= 80}
        text = summary_for_config(
            [gate_payload(summary, 80), one], ["skills", "one/SKILL.md"],
            80)
        self.assertIn("## PromptSmith skill gate — FAIL "
                      "(3 of 4 skills below 80)", text)
        self.assertIn("### skills", text)
        self.assertIn("### one/SKILL.md", text)
        self.assertIn("**Verdict: FAIL** — pass line 80/100 — "
                      "15/100 (weak)", text)

    def test_config_summary_pass_heading(self):
        from promptsmith.summary import summary_for_config
        from promptsmith.skill_gate import gate_payload
        summary, folder = self._folder_summary()
        text = summary_for_config([gate_payload(summary, 5)],
                                  ["skills"], 5)
        self.assertIn("## PromptSmith skill gate — PASS "
                      "(0 of 3 skills below 5)", text)

    def test_config_summary_no_payloads(self):
        from promptsmith.summary import summary_for_config
        self.assertIn("No skills checked.",
                      summary_for_config([], [], 70))

    # --- CLI ---

    def test_cli_summary_folder_prints_markdown(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--summary",
                         "--min-score", "80"])
        self.assertIn("## PromptSmith skill check — skills", out)
        self.assertIn("| stubborn/SKILL.md | 9 |", out)
        self.assertIn("### Below the line", out)
        # The table print still comes first — the summary follows it.
        self.assertLess(out.index("Skill check"),
                        out.index("## PromptSmith skill check"))

    def test_cli_summary_single_file(self):
        self._tmp_cwd()
        self._write("weak/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        out = self._run(["skill", "--check", "weak/SKILL.md",
                         "--summary", "--min-score", "80"])
        self.assertIn("## PromptSmith skill check — weak/SKILL.md", out)
        self.assertIn("**Verdict: FAIL**", out)

    def test_cli_summary_json_schema(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--summary",
                         "--min-score", "80", "--json"])
        payload = json.loads(out)
        self.assertIsInstance(payload["summary"], str)
        self.assertTrue(payload["summary"].startswith(
            "## PromptSmith skill check — skills"))
        self.assertIn("| weak-one/SKILL.md | 15 |", payload["summary"])

    def test_cli_summary_config_json(self):
        self._tmp_cwd()
        folder = self._make_folder()
        self._write("skill-gate.json", json.dumps(
            {"min_score": 80, "paths": [folder]}))
        out = self._run(["skill", "--check", "--config",
                         "skill-gate.json", "--summary", "--json"])
        envelope = json.loads(out)
        self.assertIn("## PromptSmith skill gate — FAIL",
                      envelope["summary"])
        self.assertIn("### skills", envelope["summary"])

    def test_cli_summary_without_check_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--summary"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_summary_with_gate_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--gate", "--summary"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_summary_self_check_exits_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "--summary"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_summary_and_annotations_together(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--summary",
                         "--annotations", "--min-score", "80"])
        self.assertIn("::error ", out)
        self.assertIn("## PromptSmith skill check — skills", out)
        self.assertLess(out.index("::error "),
                        out.index("## PromptSmith skill check"))

    def test_cli_gate_workflow_includes_summary_step(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate"])
        self.assertIn("promptsmith skill --check skills/ --summary "
                      "--min-score 70 >> $GITHUB_STEP_SUMMARY", out)
        self.assertIn("if: always()", out)

    def test_summary_exports(self):
        import promptsmith
        for name in ("summary_for_file", "summary_for_folder",
                     "summary_for_config"):
            self.assertIn(name, promptsmith.__all__)
            self.assertTrue(callable(getattr(promptsmith, name)))

    def test_exported_skill_documents_summary(self):
        from promptsmith.skills import render_skill
        self.assertIn("--summary", render_skill())

    def test_self_check_still_100_after_skill_edit(self):
        from promptsmith.skills import check_skill
        checked = check_skill()
        self.assertEqual(checked["score"], 100)
        # The references scorer leaves one informational finding even at
        # 100 ("No file references mentioned") — that predates this
        # change; it is not a defect, and the summary hides it at 100.
        self.assertTrue(all(
            f == "No file references mentioned — nothing to check."
            for f in checked["findings"]))


class TestSarif(unittest.TestCase):
    """v1.41.0: `skill --check` as a SARIF 2.1.0 report — one rule per
    rubric part, one result per finding — so GitHub code scanning shows
    each finding on the skill file it belongs to."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _make_folder(self):
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("skills/weak-one/SKILL.md",
                    TestSkillEnhance.WEAK_SKILL)
        self._write("skills/stubborn/SKILL.md",
                    TestSkillBatch.STUBBORN_SKILL)
        return "skills"

    def _weak_result(self):
        from promptsmith.skill_check import check_skill_file
        self._tmp_cwd()
        self._write("weak/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        return check_skill_file("weak/SKILL.md")

    # --- tagged findings ---

    def test_tagged_findings_match_findings_in_order(self):
        from promptsmith.skill_enhance import score_skill_tagged
        overall, parts, tagged = score_skill_tagged(
            TestSkillEnhance.WEAK_SKILL, "/tmp")
        self.assertEqual(overall, 15)
        self.assertEqual(len(tagged), 11)
        self.assertEqual([t["part"] for t in tagged],
                         ["frontmatter", "instructions", "instructions",
                          "instructions", "instructions", "examples",
                          "workflow", "workflow", "workflow",
                          "references", "constraints"])

    def test_check_result_carries_tagged_findings(self):
        result = self._weak_result()
        self.assertEqual([t["finding"] for t in result["tagged_findings"]],
                         result["findings"])
        self.assertEqual(result["tagged_findings"][0]["part"],
                         "frontmatter")
        self.assertEqual(result["tagged_findings"][0]["finding"],
                         result["findings"][0])

    def test_tagged_fallback_uses_weakest_part(self):
        # a hand-built result without tagged_findings still reports —
        # every finding under the weakest part, never silently dropped
        from promptsmith.sarif import sarif_for_file
        result = {"file": "x/SKILL.md", "score": 15, "grade": "weak",
                  "parts": {"frontmatter": 0, "instructions": 25,
                            "examples": 0, "workflow": 0,
                            "references": 75, "constraints": 10},
                  "findings": ["No frontmatter — add one."],
                  "weakest": "frontmatter"}
        doc = sarif_for_file(result, "x/SKILL.md", 70, "1.41.0")
        self.assertEqual(len(doc["runs"][0]["results"]), 1)
        self.assertEqual(doc["runs"][0]["results"][0]["ruleId"],
                         "promptsmith-frontmatter")

    # --- document shape ---

    def test_sarif_document_shape(self):
        from promptsmith.sarif import sarif_for_file
        result = self._weak_result()
        doc = sarif_for_file(result, "weak/SKILL.md", 80, "1.41.0")
        self.assertEqual(
            doc["$schema"],
            "https://json.schemastore.org/sarif-2.1.0.json")
        self.assertEqual(doc["version"], "2.1.0")
        run = doc["runs"][0]
        driver = run["tool"]["driver"]
        self.assertEqual(driver["name"], "PromptSmith")
        self.assertEqual(driver["version"], "1.41.0")
        self.assertEqual(driver["semanticVersion"], "1.41.0")
        self.assertEqual(driver["informationUri"],
                         "https://github.com/realhassanabbasi/promptsmith")
        self.assertEqual(run["properties"],
                         {"minScore": 80, "passed": False})

    def test_rules_are_the_six_parts(self):
        from promptsmith.sarif import sarif_for_file
        result = self._weak_result()
        doc = sarif_for_file(result, "weak/SKILL.md", 80, "1.41.0")
        rules = doc["runs"][0]["tool"]["driver"]["rules"]
        self.assertEqual([r["id"] for r in rules],
                         ["promptsmith-frontmatter",
                          "promptsmith-instructions",
                          "promptsmith-examples",
                          "promptsmith-workflow",
                          "promptsmith-references",
                          "promptsmith-constraints"])
        for rule in rules:
            self.assertIn("shortDescription", rule)
            self.assertIn("fullDescription", rule)
            self.assertIn("help", rule)
            self.assertEqual(rule["defaultConfiguration"]["level"],
                             "warning")

    def test_level_mapping(self):
        from promptsmith.sarif import level_for_part
        self.assertEqual(level_for_part(0, 70), "error")
        self.assertEqual(level_for_part(69, 70), "error")
        self.assertEqual(level_for_part(70, 70), "warning")
        self.assertEqual(level_for_part(85, 70), "warning")
        self.assertEqual(level_for_part(90, 70), "note")
        self.assertEqual(level_for_part(100, 70), "note")

    # --- single file ---

    def test_file_results_count_and_rule_ids(self):
        from promptsmith.sarif import sarif_for_file
        result = self._weak_result()
        doc = sarif_for_file(result, "weak/SKILL.md", 80, "1.41.0")
        results = doc["runs"][0]["results"]
        self.assertEqual(len(results), 11)
        self.assertEqual([r["ruleId"] for r in results],
                         [f"promptsmith-{t['part']}" for t in
                          result["tagged_findings"]])
        self.assertEqual(results[0]["message"]["text"],
                         result["findings"][0])

    def test_file_result_levels_follow_part_scores(self):
        from promptsmith.sarif import sarif_for_file
        result = self._weak_result()
        # at 80 every part of the weak skill is below the line: all error
        doc = sarif_for_file(result, "weak/SKILL.md", 80, "1.41.0")
        levels = [r["level"] for r in doc["runs"][0]["results"]]
        self.assertEqual(levels, ["error"] * 11)
        # at 70 the references part (75) clears the line: one warning
        doc = sarif_for_file(result, "weak/SKILL.md", 70, "1.41.0")
        levels = [r["level"] for r in doc["runs"][0]["results"]]
        self.assertEqual(levels.count("warning"), 1)
        self.assertEqual(levels.count("error"), 10)
        warning = [r for r in doc["runs"][0]["results"]
                   if r["level"] == "warning"][0]
        self.assertEqual(warning["ruleId"], "promptsmith-references")

    def test_file_locations_carry_path_and_no_region(self):
        from promptsmith.sarif import sarif_for_file
        result = self._weak_result()
        doc = sarif_for_file(result, "weak/SKILL.md", 80, "1.41.0")
        for res in doc["runs"][0]["results"]:
            loc = res["locations"][0]["physicalLocation"]
            self.assertEqual(loc["artifactLocation"]["uri"],
                             "weak/SKILL.md")
            # no region on purpose: "Vague line N" counts body lines,
            # not file lines — a line number would point wrong
            self.assertNotIn("region", loc)

    def test_perfect_skill_has_no_results(self):
        from promptsmith.sarif import sarif_for_file
        from promptsmith.skill_check import check_skill_file
        self._tmp_cwd()
        self._write("good/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        result = check_skill_file("good/SKILL.md")
        doc = sarif_for_file(result, "good/SKILL.md", 80, "1.41.0")
        self.assertEqual(doc["runs"][0]["results"], [])
        self.assertTrue(doc["runs"][0]["properties"]["passed"])

    # --- folder ---

    def test_folder_sarif_rejoins_paths(self):
        from promptsmith.sarif import sarif_for_folder
        from promptsmith.skill_check import check_folder
        self._tmp_cwd()
        folder = self._make_folder()
        doc = sarif_for_folder(check_folder(folder), folder, 80, "1.41.0")
        results = doc["runs"][0]["results"]
        # weak-one 11 + stubborn 31; the 100/100 skill contributes none
        self.assertEqual(len(results), 42)
        uris = {r["locations"][0]["physicalLocation"]
                ["artifactLocation"]["uri"] for r in results}
        self.assertEqual(uris, {"skills/weak-one/SKILL.md",
                                "skills/stubborn/SKILL.md"})
        self.assertFalse(doc["runs"][0]["properties"]["passed"])

    def test_folder_passed_when_all_above_line(self):
        from promptsmith.sarif import sarif_for_folder
        from promptsmith.skill_check import check_folder
        self._tmp_cwd()
        folder = self._make_folder()
        doc = sarif_for_folder(check_folder(folder), folder, 5, "1.41.0")
        self.assertTrue(doc["runs"][0]["properties"]["passed"])
        # findings still reported — the gate passed, the flaws did not
        # vanish; levels follow the part scores against the low line
        self.assertEqual(len(doc["runs"][0]["results"]), 42)

    # --- config ---

    def test_config_sarif_mixes_folder_and_file(self):
        from promptsmith.sarif import sarif_for_config
        from promptsmith.skill_check import check_folder, check_skill_file
        from promptsmith.skill_gate import gate_payload
        self._tmp_cwd()
        folder = self._make_folder()
        self._write("solo/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        payloads = [gate_payload(check_folder(folder), 80),
                    {**check_skill_file("solo/SKILL.md"),
                     "min_score": 80, "passed": False}]
        doc = sarif_for_config(payloads, [folder, "solo/SKILL.md"],
                               80, "1.41.0")
        results = doc["runs"][0]["results"]
        self.assertEqual(len(results), 42 + 11)
        uris = {r["locations"][0]["physicalLocation"]
                ["artifactLocation"]["uri"] for r in results}
        self.assertIn("solo/SKILL.md", uris)
        self.assertIn("skills/weak-one/SKILL.md", uris)
        self.assertFalse(doc["runs"][0]["properties"]["passed"])

    def test_config_sarif_empty(self):
        from promptsmith.sarif import sarif_for_config
        doc = sarif_for_config([], [], 80, "1.41.0")
        self.assertEqual(doc["runs"][0]["results"], [])
        self.assertTrue(doc["runs"][0]["properties"]["passed"])

    # --- CLI ---

    def test_cli_sarif_prints_pure_json(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--sarif",
                         "--min-score", "80"])
        data = json.loads(out)  # the whole stdout parses — no table
        self.assertEqual(data["version"], "2.1.0")
        self.assertEqual(len(data["runs"][0]["results"]), 42)
        self.assertNotIn("Skill check", out)
        self.assertFalse(data["runs"][0]["properties"]["passed"])

    def test_cli_sarif_single_file(self):
        self._tmp_cwd()
        self._write("weak/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        out = self._run(["skill", "--check", "weak/SKILL.md", "--sarif",
                         "--min-score", "80"])
        data = json.loads(out)
        self.assertEqual(len(data["runs"][0]["results"]), 11)
        self.assertEqual(
            data["runs"][0]["results"][0]["locations"][0]
            ["physicalLocation"]["artifactLocation"]["uri"],
            "weak/SKILL.md")

    def test_cli_sarif_with_json_key(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--sarif", "--json",
                         "--min-score", "80"])
        data = json.loads(out)
        self.assertIn("sarif", data)
        self.assertEqual(data["sarif"]["version"], "2.1.0")
        self.assertEqual(len(data["sarif"]["runs"][0]["results"]), 42)
        self.assertIn("gate", data)

    def test_cli_sarif_with_annotations_and_summary_under_json(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--sarif",
                         "--annotations", "--summary", "--json",
                         "--min-score", "80"])
        data = json.loads(out)
        self.assertIn("sarif", data)
        self.assertIn("annotations", data)
        self.assertIn("summary", data)
        self.assertEqual(len(data["annotations"]), 42)

    def test_cli_sarif_without_check_exits_1(self):
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--sarif"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_sarif_with_gate_exits_1(self):
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--gate", "--sarif"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_sarif_on_self_check_exits_1(self):
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "--sarif"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_sarif_with_annotations_without_json_exits_1(self):
        self._tmp_cwd()
        folder = self._make_folder()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", folder, "--sarif",
                       "--annotations"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_sarif_with_summary_without_json_exits_1(self):
        self._tmp_cwd()
        folder = self._make_folder()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", folder, "--sarif",
                       "--summary"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_sarif_fail_exits_1_below_line(self):
        self._tmp_cwd()
        folder = self._make_folder()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", folder, "--sarif", "--fail",
                       "--min-score", "80"])
        self.assertEqual(cm.exception.code, 1)
        out = self._run(["skill", "--check", folder, "--sarif", "--fail",
                         "--min-score", "5"])
        self.assertEqual(len(json.loads(out)["runs"][0]["results"]), 42)

    def test_cli_sarif_config(self):
        self._tmp_cwd()
        folder = self._make_folder()
        self._write("gate.json",
                    '{"min_score": 80, "paths": ["skills/"]}')
        out = self._run(["skill", "--check", "--config", "gate.json",
                         "--sarif"])
        data = json.loads(out)
        self.assertEqual(len(data["runs"][0]["results"]), 42)
        self.assertFalse(data["runs"][0]["properties"]["passed"])

    # --- workflow + skill + exports ---

    def test_workflow_uploads_sarif(self):
        from promptsmith.skill_gate import render_workflow
        text = render_workflow(80, ["skills/"])
        self.assertIn("promptsmith skill --check skills/ --sarif "
                      "--min-score 80 > promptsmith-sarif.json", text)
        self.assertIn("github/codeql-action/upload-sarif@v3", text)
        self.assertIn("sarif_file: promptsmith-sarif.json", text)
        self.assertIn("if: always()", text)

    def test_workflow_names_sarif_files_per_path(self):
        from promptsmith.skill_gate import render_workflow
        text = render_workflow(80, ["skills/", "more/"])
        self.assertIn("sarif_file: promptsmith-sarif-0.json", text)
        self.assertIn("sarif_file: promptsmith-sarif-1.json", text)

    def test_exported_skill_documents_sarif(self):
        from promptsmith.skills import render_skill
        self.assertIn("--sarif", render_skill())
        self.assertIn("code scanning", render_skill())

    def test_sarif_exports(self):
        import promptsmith
        for name in ("sarif_for_file", "sarif_for_folder",
                     "sarif_for_config", "score_skill_tagged"):
            self.assertIn(name, promptsmith.__all__)
            self.assertTrue(callable(getattr(promptsmith, name)))


class TestJunit(unittest.TestCase):
    """v1.42.0: `skill --check` as a JUnit XML report — one testsuite
    per skill file, one testcase per rubric part, one <failure> per
    finding — so CI test viewers show each finding as a failed test
    case."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _make_folder(self):
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("skills/weak-one/SKILL.md",
                    TestSkillEnhance.WEAK_SKILL)
        self._write("skills/stubborn/SKILL.md",
                    TestSkillBatch.STUBBORN_SKILL)
        return "skills"

    def _weak_result(self):
        from promptsmith.skill_check import check_skill_file
        self._tmp_cwd()
        self._write("weak/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        return check_skill_file("weak/SKILL.md")

    def _parse(self, text):
        import xml.etree.ElementTree as ET
        return ET.fromstring(text)

    # --- document shape ---

    def test_junit_document_shape(self):
        from promptsmith.junit import junit_for_file
        result = self._weak_result()
        root = self._parse(junit_for_file(result, "weak/SKILL.md", 80))
        self.assertEqual(root.tag, "testsuites")
        self.assertEqual(len(root), 1)
        suite = root[0]
        self.assertEqual(suite.tag, "testsuite")
        self.assertEqual(suite.get("name"), "weak/SKILL.md")
        self.assertEqual(suite.get("tests"), "6")
        self.assertEqual(suite.get("errors"), "0")
        self.assertEqual(suite.get("skipped"), "0")
        props = {p.get("name"): p.get("value")
                 for p in suite.find("properties")}
        self.assertEqual(props,
                         {"minScore": "80", "score": "15",
                          "passed": "false"})

    def test_six_testcases_in_rubric_order(self):
        from promptsmith.junit import junit_for_file
        result = self._weak_result()
        root = self._parse(junit_for_file(result, "weak/SKILL.md", 80))
        cases = root[0].findall("testcase")
        self.assertEqual(len(cases), 6)
        self.assertEqual([c.get("name") for c in cases],
                         ["frontmatter", "instructions", "examples",
                          "workflow", "references", "constraints"])
        for case in cases:
            self.assertEqual(case.get("classname"), "weak/SKILL.md")

    def test_failure_elements_carry_finding_and_type(self):
        from promptsmith.junit import junit_for_file
        result = self._weak_result()
        root = self._parse(junit_for_file(result, "weak/SKILL.md", 80))
        failures = root[0].findall(".//failure")
        self.assertEqual(len(failures), 11)
        self.assertEqual([f.get("type") for f in failures],
                         [f"promptsmith-{t['part']}" for t in
                          result["tagged_findings"]])
        self.assertEqual(failures[0].get("message"),
                         result["findings"][0])
        self.assertEqual(failures[0].text, result["findings"][0])

    def test_failures_counts_parts_not_findings(self):
        from promptsmith.junit import junit_for_file
        result = self._weak_result()
        root = self._parse(junit_for_file(result, "weak/SKILL.md", 80))
        # all six parts fail on the weak skill, but only six testcases
        # fail — the eleven findings are the failure elements
        self.assertEqual(root[0].get("failures"), "6")
        self.assertEqual(len(root[0].findall(".//failure")), 11)

    def test_perfect_skill_is_six_passes(self):
        from promptsmith.junit import junit_for_file
        from promptsmith.skill_check import check_skill_file
        self._tmp_cwd()
        self._write("good/SKILL.md", TestSkillEnhance.GOOD_SKILL)
        result = check_skill_file("good/SKILL.md")
        root = self._parse(junit_for_file(result, "good/SKILL.md", 80))
        self.assertEqual(root[0].get("failures"), "0")
        self.assertEqual(root[0].findall(".//failure"), [])
        props = {p.get("name"): p.get("value")
                 for p in root[0].find("properties")}
        self.assertEqual(props["passed"], "true")

    def test_tagged_fallback_uses_weakest_part(self):
        # a hand-built result without tagged_findings still reports —
        # every finding under the weakest part, never silently dropped
        from promptsmith.junit import junit_for_file
        result = {"file": "x/SKILL.md", "score": 15, "grade": "weak",
                  "parts": {"frontmatter": 0, "instructions": 25,
                            "examples": 0, "workflow": 0,
                            "references": 75, "constraints": 10},
                  "findings": ["No frontmatter — add one."],
                  "weakest": "frontmatter"}
        root = self._parse(junit_for_file(result, "x/SKILL.md", 70))
        failures = root[0].findall(".//failure")
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].get("type"),
                         "promptsmith-frontmatter")

    def test_special_characters_are_escaped(self):
        from promptsmith.junit import junit_for_file
        result = {"file": "x/SKILL.md", "score": 15, "grade": "weak",
                  "parts": {"frontmatter": 0, "instructions": 25,
                            "examples": 0, "workflow": 0,
                            "references": 75, "constraints": 10},
                  "findings": ["Use <tags> & \"quotes\" — fix it."],
                  "weakest": "frontmatter"}
        text = junit_for_file(result, "x/SKILL.md", 70)
        root = self._parse(text)  # still well-formed XML
        failure = root[0].findall(".//failure")[0]
        self.assertEqual(failure.get("message"),
                         "Use <tags> & \"quotes\" — fix it.")
        self.assertEqual(failure.text,
                         "Use <tags> & \"quotes\" — fix it.")

    # --- folder ---

    def test_folder_junit_counts(self):
        from promptsmith.junit import junit_for_folder
        from promptsmith.skill_check import check_folder
        self._tmp_cwd()
        folder = self._make_folder()
        root = self._parse(junit_for_folder(check_folder(folder), folder,
                                            80))
        self.assertEqual(len(root), 3)
        self.assertEqual({s.get("name") for s in root},
                         {"skills/py-helper/SKILL.md",
                          "skills/weak-one/SKILL.md",
                          "skills/stubborn/SKILL.md"})
        # weak-one 11 + stubborn 31; the 100/100 skill contributes none
        self.assertEqual(len(root.findall(".//failure")), 42)
        # failing testcases: 0 + 6 + 6; tests: 6 per skill
        self.assertEqual(sum(int(s.get("failures")) for s in root), 12)
        self.assertEqual(sum(int(s.get("tests")) for s in root), 18)

    def test_folder_passed_property_follows_line(self):
        from promptsmith.junit import junit_for_folder
        from promptsmith.skill_check import check_folder
        self._tmp_cwd()
        folder = self._make_folder()
        root = self._parse(junit_for_folder(check_folder(folder), folder,
                                            5))
        for suite in root:
            props = {p.get("name"): p.get("value")
                     for p in suite.find("properties")}
            self.assertEqual(props["passed"], "true")
        # findings still reported — the gate passed, the flaws did not
        # vanish
        self.assertEqual(len(root.findall(".//failure")), 42)

    # --- config ---

    def test_config_junit_mixes_folder_and_file(self):
        from promptsmith.junit import junit_for_config
        from promptsmith.skill_check import check_folder, check_skill_file
        from promptsmith.skill_gate import gate_payload
        self._tmp_cwd()
        folder = self._make_folder()
        self._write("solo/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        payloads = [gate_payload(check_folder(folder), 80),
                    {**check_skill_file("solo/SKILL.md"),
                     "min_score": 80, "passed": False}]
        root = self._parse(junit_for_config(
            payloads, [folder, "solo/SKILL.md"], 80))
        self.assertEqual(len(root), 4)
        self.assertEqual(len(root.findall(".//failure")), 42 + 11)
        self.assertEqual({s.get("name") for s in root},
                         {"skills/py-helper/SKILL.md",
                          "skills/weak-one/SKILL.md",
                          "skills/stubborn/SKILL.md",
                          "solo/SKILL.md"})

    def test_config_junit_empty(self):
        from promptsmith.junit import junit_for_config
        root = self._parse(junit_for_config([], [], 80))
        self.assertEqual(root.tag, "testsuites")
        self.assertEqual(len(root), 0)

    # --- CLI ---

    def test_cli_junit_prints_pure_xml(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--junit",
                         "--min-score", "80"])
        root = self._parse(out)  # the whole stdout parses — no table
        self.assertEqual(len(root.findall(".//failure")), 42)
        self.assertNotIn("Skill check", out)

    def test_cli_junit_single_file(self):
        self._tmp_cwd()
        self._write("weak/SKILL.md", TestSkillEnhance.WEAK_SKILL)
        out = self._run(["skill", "--check", "weak/SKILL.md", "--junit",
                         "--min-score", "80"])
        root = self._parse(out)
        self.assertEqual(len(root.findall(".//failure")), 11)
        self.assertEqual(root[0].get("name"), "weak/SKILL.md")

    def test_cli_junit_with_json_key(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--junit", "--json",
                         "--min-score", "80"])
        data = json.loads(out)
        self.assertIn("junit", data)
        root = self._parse(data["junit"])
        self.assertEqual(len(root.findall(".//failure")), 42)
        self.assertIn("gate", data)

    def test_cli_junit_with_annotations_summary_and_sarif_under_json(self):
        self._tmp_cwd()
        folder = self._make_folder()
        out = self._run(["skill", "--check", folder, "--junit", "--sarif",
                         "--annotations", "--summary", "--json",
                         "--min-score", "80"])
        data = json.loads(out)
        self.assertIn("junit", data)
        self.assertIn("sarif", data)
        self.assertIn("annotations", data)
        self.assertIn("summary", data)
        self.assertEqual(len(data["annotations"]), 42)
        self.assertEqual(
            len(self._parse(data["junit"]).findall(".//failure")), 42)
        self.assertEqual(len(data["sarif"]["runs"][0]["results"]), 42)

    def test_cli_junit_without_check_exits_1(self):
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--junit"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_junit_with_gate_exits_1(self):
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--gate", "--junit"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_junit_on_self_check_exits_1(self):
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", "--junit"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_junit_with_annotations_without_json_exits_1(self):
        self._tmp_cwd()
        folder = self._make_folder()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", folder, "--junit",
                       "--annotations"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_junit_with_summary_without_json_exits_1(self):
        self._tmp_cwd()
        folder = self._make_folder()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", folder, "--junit",
                       "--summary"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_junit_with_sarif_without_json_exits_1(self):
        self._tmp_cwd()
        folder = self._make_folder()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", folder, "--junit", "--sarif"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_junit_fail_exits_1_below_line(self):
        self._tmp_cwd()
        folder = self._make_folder()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--check", folder, "--junit", "--fail",
                       "--min-score", "80"])
        self.assertEqual(cm.exception.code, 1)
        out = self._run(["skill", "--check", folder, "--junit", "--fail",
                         "--min-score", "5"])
        self.assertEqual(
            len(self._parse(out).findall(".//failure")), 42)

    def test_cli_junit_config(self):
        self._tmp_cwd()
        folder = self._make_folder()
        self._write("gate.json",
                    '{"min_score": 80, "paths": ["skills/"]}')
        out = self._run(["skill", "--check", "--config", "gate.json",
                         "--junit"])
        root = self._parse(out)
        self.assertEqual(len(root.findall(".//failure")), 42)

    # --- workflow + skill + exports ---

    def test_workflow_publishes_junit(self):
        from promptsmith.skill_gate import render_workflow
        text = render_workflow(80, ["skills/"])
        self.assertIn("promptsmith skill --check skills/ --junit "
                      "--min-score 80 > promptsmith-junit.xml", text)
        self.assertIn("mikepenz/action-junit-report@v6", text)
        self.assertIn("report_paths: 'promptsmith-junit.xml'", text)
        self.assertIn("if: always()", text)

    def test_workflow_names_junit_files_per_path(self):
        from promptsmith.skill_gate import render_workflow
        text = render_workflow(80, ["skills/", "more/"])
        self.assertIn("report_paths: 'promptsmith-junit-0.xml'", text)
        self.assertIn("report_paths: 'promptsmith-junit-1.xml'", text)

    def test_workflow_notes_checks_write_permission(self):
        from promptsmith.skill_gate import render_workflow
        text = render_workflow(80, ["skills/"])
        self.assertIn("checks: write", text)

    def test_exported_skill_documents_junit(self):
        from promptsmith.skills import render_skill
        self.assertIn("--junit", render_skill())
        self.assertIn("test viewers", render_skill())

    def test_junit_exports(self):
        import promptsmith
        for name in ("junit_for_file", "junit_for_folder",
                     "junit_for_config"):
            self.assertIn(name, promptsmith.__all__)
            self.assertTrue(callable(getattr(promptsmith, name)))


class TestSkillDiff(unittest.TestCase):
    """v1.43.0: `skill --diff` — an installed SKILL.md against the fresh
    export, section by section plus the version stamp, so a stale
    install is caught before it ships."""

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd()
        os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _fresh_path(self):
        self._tmp_cwd()
        self._write("installed/SKILL.md", render_skill())
        return "installed/SKILL.md"

    # --- diff_skill ---

    def test_fresh_install_is_in_sync(self):
        from promptsmith.skills import diff_skill
        path = self._fresh_path()
        result = diff_skill(path)
        self.assertFalse(result["drifted"])
        self.assertEqual(result["added"], [])
        self.assertEqual(result["removed"], [])
        self.assertEqual(result["changed"], [])
        self.assertEqual(result["installed_version"], "1.53.0")
        self.assertEqual(result["current_version"], "1.53.0")

    def test_stale_version_drifts(self):
        from promptsmith.skills import diff_skill
        path = self._fresh_path()
        with open(path, encoding="utf-8") as f:
            stale = f.read().replace("version: 1.53.0", "version: 1.40.0")
        self._write(path, stale)
        result = diff_skill(path)
        self.assertTrue(result["drifted"])
        self.assertEqual(result["installed_version"], "1.40.0")
        self.assertEqual(result["added"], [])
        self.assertEqual(result["removed"], [])
        self.assertEqual(result["changed"], [])

    def test_missing_version_stamp_drifts(self):
        from promptsmith.skills import diff_skill
        path = self._fresh_path()
        with open(path, encoding="utf-8") as f:
            text = f.read().replace("version: 1.53.0\n", "")
        self._write(path, text)
        result = diff_skill(path)
        self.assertTrue(result["drifted"])
        self.assertIsNone(result["installed_version"])

    def test_changed_section_is_named(self):
        from promptsmith.skills import diff_skill
        path = self._fresh_path()
        with open(path, encoding="utf-8") as f:
            text = f.read()
        changed = text.replace(
            "Score any prompt with these before writing the final version:",
            "Score any prompt with these before writing the final version. "
            "New line.",
        )
        self.assertNotEqual(changed, text)
        self._write(path, changed)
        result = diff_skill(path)
        self.assertTrue(result["drifted"])
        self.assertEqual(
            result["changed"],
            ["The 5 checks (20 points each, 100 total)"])

    def test_removed_section_is_named(self):
        # "removed" is from the fresh export's point of view: the
        # installed copy still has a section the export dropped
        from promptsmith.skills import diff_skill
        path = self._fresh_path()
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self._write(path, text + "\n## Extra notes\n\nSomething new.\n")
        result = diff_skill(path)
        self.assertTrue(result["drifted"])
        self.assertEqual(result["removed"], ["Extra notes"])

    def test_added_section_is_named(self):
        # "added" is from the fresh export's point of view: the export
        # gained a section the installed copy is missing
        from promptsmith.skills import diff_skill
        path = self._fresh_path()
        with open(path, encoding="utf-8") as f:
            text = f.read()
        start = text.index("## Rebuild recipe")
        missing = text[:start].rstrip() + "\n"
        self._write(path, missing)
        result = diff_skill(path)
        self.assertTrue(result["drifted"])
        self.assertEqual(result["added"], ["Rebuild recipe"])

    def test_missing_file_raises(self):
        from promptsmith.skills import diff_skill
        self._tmp_cwd()
        with self.assertRaises(FileNotFoundError):
            diff_skill("nope/SKILL.md")

    def test_diff_payload_schema(self):
        from promptsmith.skills import diff_skill, skill_diff_payload
        path = self._fresh_path()
        payload = skill_diff_payload(diff_skill(path))
        self.assertEqual(payload["path"], path)
        self.assertEqual(payload["installed_version"], "1.53.0")
        self.assertEqual(payload["current_version"], "1.53.0")
        self.assertFalse(payload["drifted"])
        self.assertEqual(payload["added"], [])
        self.assertEqual(payload["removed"], [])
        self.assertEqual(payload["changed"], [])

    def test_render_documents_diff(self):
        self.assertIn("--diff", render_skill())
        self.assertIn("stale install", render_skill())

    def test_diff_exports(self):
        import promptsmith
        for name in ("diff_skill", "skill_diff_payload"):
            self.assertIn(name, promptsmith.__all__)
            self.assertTrue(callable(getattr(promptsmith, name)))

    # --- CLI ---

    def test_cli_diff_in_sync_text(self):
        path = self._fresh_path()
        out = self._run(["skill", "--diff", path])
        self.assertIn("In sync", out)
        self.assertIn("Installed version: 1.53.0", out)
        self.assertIn("Current version:   1.53.0", out)

    def test_cli_diff_drifted_text_and_fail(self):
        from promptsmith.cli import main
        path = self._fresh_path()
        with open(path, encoding="utf-8") as f:
            stale = f.read().replace("version: 1.53.0", "version: 1.40.0")
        self._write(path, stale)
        out = self._run(["skill", "--diff", path])
        self.assertIn("Drifted", out)
        self.assertIn("Installed version: 1.40.0", out)
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stdout(io.StringIO()):
                main(["skill", "--diff", path, "--fail"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_diff_json_schema(self):
        path = self._fresh_path()
        data = json.loads(self._run(["skill", "--diff", path, "--json"]))
        self.assertEqual(data["path"], path)
        self.assertEqual(data["installed_version"], "1.53.0")
        self.assertEqual(data["current_version"], "1.53.0")
        self.assertFalse(data["drifted"])
        self.assertEqual(data["added"], [])
        self.assertEqual(data["removed"], [])
        self.assertEqual(data["changed"], [])

    def test_cli_diff_missing_file_exits_1(self):
        from promptsmith.cli import main
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()):
                    main(["skill", "--diff", "nope/SKILL.md"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_diff_needs_path(self):
        from promptsmith.cli import main
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()):
                    main(["skill", "--diff"])
        self.assertEqual(cm.exception.code, 1)

    def test_cli_diff_rejects_check_combo(self):
        from promptsmith.cli import main
        path = self._fresh_path()
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stdout(io.StringIO()):
                with contextlib.redirect_stderr(io.StringIO()):
                    main(["skill", "--diff", path, "--check"])
        self.assertEqual(cm.exception.code, 1)



class TestSkillGateCheck(unittest.TestCase):
    """v1.49.0: `skill --gate --check` runs the printed gate locally
    in one command — default/config/CLI drift copies diffed, config
    paths graded, exit 1 on a weak skill or stale/missing copy."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd(); os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def _fresh(self, path="skills/promptsmith/SKILL.md"):
        self._write(path, render_skill()); return path

    def _stale(self, path="vendor/SKILL.md"):
        self._write(path, "\n".join(render_skill().splitlines()[:20]))
        return path

    def test_resolve_unpinned_guards_default(self):
        from promptsmith.skill_gate import (DEFAULT_DRIFT_PATHS,
                                            resolve_gate_drift)
        self.assertEqual(resolve_gate_drift(None), DEFAULT_DRIFT_PATHS)

    def test_resolve_pinned_empty_and_no_drift_opt_out(self):
        from promptsmith.skill_gate import resolve_gate_drift
        self.assertEqual(resolve_gate_drift([]), [])
        self.assertEqual(resolve_gate_drift(None, no_drift=True), [])

    def test_resolve_cli_copies_join_and_dedupe(self):
        from promptsmith.skill_gate import resolve_gate_drift
        self.assertEqual(
            resolve_gate_drift(["a.md"], ["b.md", "a.md"]),
            ["a.md", "b.md"])

    def test_resolve_drift_plus_no_drift_raises(self):
        from promptsmith.skill_gate import resolve_gate_drift
        with self.assertRaises(ValueError):
            resolve_gate_drift(None, ["a.md"], no_drift=True)

    def test_gate_check_fresh_default_passes(self):
        self._tmp_cwd(); self._fresh()
        out = self._run(["skill", "--gate", "--check"])
        self.assertIn("in sync", out); self.assertIn("Gate: PASS", out)

    def test_gate_check_missing_default_fails_exit_1(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--gate", "--check"])
        self.assertEqual(cm.exception.code, 1)

    def test_gate_check_stale_cli_copy_fails(self):
        self._tmp_cwd(); self._fresh()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--gate", "--check",
                       "--drift", self._stale()])
        self.assertEqual(cm.exception.code, 1)

    def test_gate_check_no_drift_passes_empty(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate", "--check", "--no-drift"])
        self.assertIn("nothing to check", out)
        self.assertIn("Gate: PASS", out)

    def test_gate_check_json_payload(self):
        self._tmp_cwd(); self._fresh()
        payload = json.loads(self._run(
            ["skill", "--gate", "--check", "--json"]))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["paths"],
                         ["skills/promptsmith/SKILL.md"])
        self.assertEqual(payload["drifted"], [])

    def test_gate_check_config_paths_graded(self):
        self._tmp_cwd()
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("gate.json", json.dumps(
            {"paths": ["skills"], "drift": []}))
        out = self._run(["skill", "--gate", "--check",
                         "--config", "gate.json"])
        self.assertIn("Gate verdict:", out); self.assertIn("PASS", out)

    def test_gate_check_rejects_annotations(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--gate", "--check", "--annotations"])
        self.assertEqual(cm.exception.code, 1)

    def test_exported_skill_documents_gate_check(self):
        self.assertIn("skill --gate --check", render_skill())


class TestSkillGateFix(unittest.TestCase):
    """v1.49.0: `skill --gate --check --fix` re-exports stale or
    missing guarded copies in place, then re-runs the gate."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd(); os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_fix_stale_default_in_place(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", "old\n")
        out = self._run(["skill", "--gate", "--check", "--fix"])
        self.assertIn("re-exported", out)
        self.assertIn("Gate: PASS", out)
        with open("skills/promptsmith/SKILL.md") as f:
            self.assertEqual(f.read(), render_skill())

    def test_fix_missing_creates_parents(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate", "--check", "--fix"])
        self.assertIn("Gate: PASS", out)
        self.assertTrue(os.path.isfile("skills/promptsmith/SKILL.md"))

    def test_fix_fresh_copy_untouched(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", render_skill())
        before = os.stat("skills/promptsmith/SKILL.md").st_mtime_ns
        out = self._run(["skill", "--gate", "--check", "--fix"])
        self.assertNotIn("re-exported", out)
        self.assertEqual(
            os.stat("skills/promptsmith/SKILL.md").st_mtime_ns, before)

    def test_fix_gate_function_and_payload(self):
        self._tmp_cwd()
        self._write("vendor/SKILL.md", "old\n")
        from promptsmith.skill_gate import fix_gate, gate_check_payload
        check = fix_gate([], ["vendor/SKILL.md"])
        self.assertEqual(check["fixed"], ["vendor/SKILL.md"])
        self.assertEqual(check["fix_errors"], [])
        self.assertTrue(check["summary"]["passed"])
        payload = gate_check_payload(check)
        self.assertEqual(payload["fixed"], ["vendor/SKILL.md"])
        self.assertTrue(payload["ok"])

    def test_fix_unwritable_is_error_not_crash(self):
        self._tmp_cwd()
        os.makedirs("vendor/SKILL.md")
        from promptsmith.skill_gate import fix_gate
        check = fix_gate([], ["vendor/SKILL.md"])
        self.assertEqual(check["fixed"], [])
        self.assertEqual(len(check["fix_errors"]), 1)
        self.assertFalse(check["summary"]["passed"])

    def test_fix_cli_json_names_fixed(self):
        self._tmp_cwd()
        payload = json.loads(self._run(
            ["skill", "--gate", "--check", "--fix", "--json"]))
        self.assertEqual(payload["fixed"],
                         ["skills/promptsmith/SKILL.md"])
        self.assertTrue(payload["ok"])

    def test_fix_no_drift_guards_nothing(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate", "--check", "--fix",
                         "--no-drift"])
        self.assertIn("Gate: PASS", out)
        self.assertFalse(os.path.exists("skills"))

    def test_fix_only_with_gate_check(self):
        self._tmp_cwd()
        for argv in (["skill", "--check", "--fix"],
                     ["skill", "--gate", "--fix"],
                     ["skill", "--fix"]):
            with self.assertRaises(SystemExit) as cm:
                self._run(argv)
            self.assertEqual(cm.exception.code, 1)

    def test_fix_config_paths_grade_fresh_copy(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", "old\n")
        self._write("gate.json", json.dumps(
            {"paths": ["skills"],
             "drift": ["skills/promptsmith/SKILL.md"]}))
        out = self._run(["skill", "--gate", "--check", "--fix",
                         "--config", "gate.json"])
        self.assertIn("re-exported", out)
        self.assertIn("PASS", out)

    def test_fix_config_json_envelope(self):
        self._tmp_cwd()
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("gate.json", json.dumps(
            {"paths": ["skills"], "drift": ["vendor/SKILL.md"]}))
        payload = json.loads(self._run(
            ["skill", "--gate", "--check", "--fix",
             "--config", "gate.json", "--json"]))
        self.assertEqual(payload["fixed"], ["vendor/SKILL.md"])
        self.assertTrue(payload["passed"])

    def test_plain_gate_check_payload_has_no_fixed(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", render_skill())
        payload = json.loads(self._run(
            ["skill", "--gate", "--check", "--json"]))
        self.assertNotIn("fixed", payload)

    def test_exported_skill_documents_gate_fix(self):
        self.assertIn("skill --gate --check", render_skill())
        self.assertIn("`--fix`", render_skill())



class TestSkillGateDryRun(unittest.TestCase):
    """v1.50.0: `skill --gate --check --fix --dry-run` previews the
    repair — names every copy --fix would re-export, writes nothing,
    and the verdict describes the state as it stands."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd(); os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_dry_run_stale_names_copy_writes_nothing(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", "old\n")
        with self.assertRaises(SystemExit) as cm:
            self._run(["skill", "--gate", "--check", "--fix",
                       "--dry-run"])
        self.assertEqual(cm.exception.code, 1)
        with open("skills/promptsmith/SKILL.md") as f:
            self.assertEqual(f.read(), "old\n")

    def test_dry_run_output_says_would_and_nothing_written(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", "old\n")
        buf = io.StringIO()
        from promptsmith.cli import main
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit):
                main(["skill", "--gate", "--check", "--fix",
                      "--dry-run"])
        out = buf.getvalue()
        self.assertIn("would re-export", out)
        self.assertIn("nothing written", out)
        self.assertIn("Gate: FAIL", out)

    def test_dry_run_missing_creates_nothing(self):
        self._tmp_cwd()
        with self.assertRaises(SystemExit):
            self._run(["skill", "--gate", "--check", "--fix",
                       "--dry-run"])
        self.assertFalse(os.path.exists("skills"))

    def test_dry_run_fresh_copy_passes(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", render_skill())
        out = self._run(["skill", "--gate", "--check", "--fix",
                         "--dry-run"])
        self.assertNotIn("would re-export", out)
        self.assertIn("Gate: PASS", out)

    def test_preview_function_and_payload(self):
        self._tmp_cwd()
        self._write("vendor/SKILL.md", "old\n")
        from promptsmith.skill_gate import (gate_check_payload,
                                            preview_fix_gate)
        check = preview_fix_gate([], ["vendor/SKILL.md"])
        self.assertEqual(check["would_fix"], ["vendor/SKILL.md"])
        self.assertTrue(check["dry_run"])
        self.assertFalse(check["summary"]["passed"])
        payload = gate_check_payload(check)
        self.assertEqual(payload["would_fix"], ["vendor/SKILL.md"])
        self.assertTrue(payload["dry_run"])
        self.assertNotIn("fixed", payload)
        with open("vendor/SKILL.md") as f:
            self.assertEqual(f.read(), "old\n")

    def test_dry_run_cli_json(self):
        self._tmp_cwd()
        buf = io.StringIO()
        from promptsmith.cli import main
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit):
                main(["skill", "--gate", "--check", "--fix",
                      "--dry-run", "--json"])
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["would_fix"],
                         ["skills/promptsmith/SKILL.md"])
        self.assertTrue(payload["dry_run"])
        self.assertFalse(payload["ok"])
        self.assertFalse(os.path.exists("skills"))

    def test_dry_run_no_drift_guards_nothing(self):
        self._tmp_cwd()
        out = self._run(["skill", "--gate", "--check", "--fix",
                         "--dry-run", "--no-drift"])
        self.assertIn("Gate: PASS", out)
        self.assertFalse(os.path.exists("skills"))

    def test_dry_run_only_with_gate_check_fix(self):
        self._tmp_cwd()
        for argv in (["skill", "--gate", "--check", "--dry-run"],
                     ["skill", "--gate", "--fix", "--dry-run"],
                     ["skill", "--check", "--fix", "--dry-run"],
                     ["skill", "--dry-run"]):
            with self.assertRaises(SystemExit) as cm:
                self._run(argv)
            self.assertEqual(cm.exception.code, 1)

    def test_dry_run_config_paths_writes_nothing(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", "old\n")
        self._write("gate.json", json.dumps(
            {"paths": ["skills"],
             "drift": ["skills/promptsmith/SKILL.md"]}))
        buf = io.StringIO()
        from promptsmith.cli import main
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit):
                main(["skill", "--gate", "--check", "--fix",
                      "--dry-run", "--config", "gate.json"])
        self.assertIn("would re-export", buf.getvalue())
        with open("skills/promptsmith/SKILL.md") as f:
            self.assertEqual(f.read(), "old\n")

    def test_dry_run_config_json_envelope(self):
        self._tmp_cwd()
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("gate.json", json.dumps(
            {"paths": ["skills"], "drift": ["vendor/SKILL.md"]}))
        buf = io.StringIO()
        from promptsmith.cli import main
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit):
                main(["skill", "--gate", "--check", "--fix",
                      "--dry-run", "--config", "gate.json",
                      "--json"])
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["would_fix"], ["vendor/SKILL.md"])
        self.assertTrue(payload["dry_run"])
        self.assertNotIn("fixed", payload)
        self.assertFalse(os.path.exists("vendor"))

    def test_plain_fix_payload_has_no_would_fix(self):
        self._tmp_cwd()
        payload = json.loads(self._run(
            ["skill", "--gate", "--check", "--fix", "--json"]))
        self.assertNotIn("would_fix", payload)
        self.assertNotIn("dry_run", payload)

    def test_exported_skill_documents_dry_run(self):
        self.assertIn("`--dry-run`", render_skill())
        self.assertIn("preview that repair", render_skill())



class TestSkillGateBackup(unittest.TestCase):
    """v1.51.0: `skill --gate --check --fix --backup` keeps each
    existing copy the fix overwrites beside it as <path>.bak, so a
    hand-edited vendored copy is never lost to the repair."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd(); os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_stale_copy_backed_up_byte_for_byte(self):
        self._tmp_cwd()
        os.makedirs("vendor")
        with open("vendor/SKILL.md", "wb") as f:
            f.write(b"hand edits \xff\xfe\n")
        from promptsmith.skill_gate import fix_drift_detailed
        fixed, errors, backups = fix_drift_detailed(
            ["vendor/SKILL.md"], backup=True)
        self.assertEqual(fixed, ["vendor/SKILL.md"])
        self.assertEqual(errors, [])
        self.assertEqual(backups, ["vendor/SKILL.md.bak"])
        with open("vendor/SKILL.md.bak", "rb") as f:
            self.assertEqual(f.read(), b"hand edits \xff\xfe\n")
        with open("vendor/SKILL.md", encoding="utf-8") as f:
            self.assertEqual(f.read(), render_skill())

    def test_missing_copy_gets_no_backup(self):
        self._tmp_cwd()
        from promptsmith.skill_gate import fix_drift_detailed
        fixed, errors, backups = fix_drift_detailed(
            ["vendor/SKILL.md"], backup=True)
        self.assertEqual(fixed, ["vendor/SKILL.md"])
        self.assertEqual(backups, [])
        self.assertFalse(os.path.exists("vendor/SKILL.md.bak"))

    def test_fresh_copy_untouched_no_backup(self):
        self._tmp_cwd()
        self._write("vendor/SKILL.md", render_skill())
        from promptsmith.skill_gate import fix_drift_detailed
        fixed, errors, backups = fix_drift_detailed(
            ["vendor/SKILL.md"], backup=True)
        self.assertEqual((fixed, errors, backups), ([], [], []))
        self.assertFalse(os.path.exists("vendor/SKILL.md.bak"))

    def test_default_fix_writes_no_backup_and_old_api_holds(self):
        self._tmp_cwd()
        self._write("vendor/SKILL.md", "old\n")
        from promptsmith.skill_gate import fix_drift
        fixed, errors = fix_drift(["vendor/SKILL.md"])
        self.assertEqual(fixed, ["vendor/SKILL.md"])
        self.assertEqual(errors, [])
        self.assertFalse(os.path.exists("vendor/SKILL.md.bak"))

    def test_unwritable_backup_leaves_original_alone(self):
        self._tmp_cwd()
        self._write("vendor/SKILL.md", "hand edits\n")
        os.makedirs("vendor/SKILL.md.bak")
        from promptsmith.skill_gate import fix_drift_detailed
        fixed, errors, backups = fix_drift_detailed(
            ["vendor/SKILL.md"], backup=True)
        self.assertEqual(fixed, [])
        self.assertEqual(backups, [])
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["path"], "vendor/SKILL.md")
        with open("vendor/SKILL.md") as f:
            self.assertEqual(f.read(), "hand edits\n")

    def test_fix_gate_and_payload_carry_backups(self):
        self._tmp_cwd()
        self._write("vendor/SKILL.md", "old\n")
        from promptsmith.skill_gate import fix_gate, gate_check_payload
        check = fix_gate([], ["vendor/SKILL.md"], backup=True)
        self.assertEqual(check["backups"], ["vendor/SKILL.md.bak"])
        self.assertTrue(check["summary"]["passed"])
        payload = gate_check_payload(check)
        self.assertEqual(payload["backups"], ["vendor/SKILL.md.bak"])

    def test_plain_fix_payload_has_no_backups_key(self):
        self._tmp_cwd()
        payload = json.loads(self._run(
            ["skill", "--gate", "--check", "--fix", "--json"]))
        self.assertNotIn("backups", payload)
        self.assertNotIn("would_backup", payload)

    def test_cli_backup_text_names_bak(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", "old\n")
        out = self._run(["skill", "--gate", "--check", "--fix",
                         "--backup"])
        self.assertIn("re-exported", out)
        self.assertIn("skills/promptsmith/SKILL.md.bak: "
                      "previous copy kept here", out)
        self.assertIn("Gate: PASS", out)
        with open("skills/promptsmith/SKILL.md.bak") as f:
            self.assertEqual(f.read(), "old\n")

    def test_cli_backup_json(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", "old\n")
        payload = json.loads(self._run(
            ["skill", "--gate", "--check", "--fix", "--backup",
             "--json"]))
        self.assertEqual(payload["backups"],
                         ["skills/promptsmith/SKILL.md.bak"])
        self.assertTrue(payload["ok"])

    def test_dry_run_backup_previews_writes_nothing(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", "old\n")
        buf = io.StringIO()
        from promptsmith.cli import main
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit):
                main(["skill", "--gate", "--check", "--fix",
                      "--backup", "--dry-run"])
        out = buf.getvalue()
        self.assertIn("would keep the previous copy here", out)
        self.assertIn("nothing written", out)
        self.assertFalse(os.path.exists(
            "skills/promptsmith/SKILL.md.bak"))
        with open("skills/promptsmith/SKILL.md") as f:
            self.assertEqual(f.read(), "old\n")

    def test_dry_run_backup_json_would_backup(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", "old\n")
        buf = io.StringIO()
        from promptsmith.cli import main
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit):
                main(["skill", "--gate", "--check", "--fix",
                      "--backup", "--dry-run", "--json"])
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["would_backup"],
                         ["skills/promptsmith/SKILL.md.bak"])
        self.assertNotIn("backups", payload)
        self.assertFalse(os.path.exists(
            "skills/promptsmith/SKILL.md.bak"))

    def test_backup_only_with_gate_check_fix(self):
        self._tmp_cwd()
        for argv in (["skill", "--gate", "--check", "--backup"],
                     ["skill", "--gate", "--fix", "--backup"],
                     ["skill", "--check", "--fix", "--backup"],
                     ["skill", "--backup"]):
            with self.assertRaises(SystemExit) as cm:
                self._run(argv)
            self.assertEqual(cm.exception.code, 1)

    def test_backup_config_paths_and_exported_skill_docs(self):
        self._tmp_cwd()
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("vendor/SKILL.md", "old\n")
        self._write("gate.json", json.dumps(
            {"paths": ["skills"], "drift": ["vendor/SKILL.md"]}))
        payload = json.loads(self._run(
            ["skill", "--gate", "--check", "--fix", "--backup",
             "--config", "gate.json", "--json"]))
        self.assertEqual(payload["backups"], ["vendor/SKILL.md.bak"])
        with open("vendor/SKILL.md.bak") as f:
            self.assertEqual(f.read(), "old\n")
        self.assertIn("`--backup`", render_skill())
        self.assertIn("local edits to a vendored copy survive",
                      render_skill())



class TestSkillGateRestore(unittest.TestCase):
    """v1.53.0: `skill --gate --check --restore` undoes a
    --fix --backup, putting each guarded copy back byte-for-byte
    from its <path>.bak."""

    def _tmp_cwd(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        prev = os.getcwd(); os.chdir(tmp.name)
        self.addCleanup(os.chdir, prev)

    def _run(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main(argv)
        return buf.getvalue()

    def _run_exit(self, argv):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as cm:
                main(argv)
        self.assertEqual(cm.exception.code, 1)
        return buf.getvalue()

    def _write(self, path, text):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_restore_byte_for_byte_and_bak_kept(self):
        self._tmp_cwd()
        self._write("vendor/SKILL.md", render_skill())
        os.makedirs("vendor", exist_ok=True)
        with open("vendor/SKILL.md.bak", "wb") as f:
            f.write(b"hand edits \xff\xfe\n")
        from promptsmith.skill_gate import restore_drift
        restored, errors = restore_drift(["vendor/SKILL.md"])
        self.assertEqual(restored, ["vendor/SKILL.md"])
        self.assertEqual(errors, [])
        with open("vendor/SKILL.md", "rb") as f:
            self.assertEqual(f.read(), b"hand edits \xff\xfe\n")
        with open("vendor/SKILL.md.bak", "rb") as f:
            self.assertEqual(f.read(), b"hand edits \xff\xfe\n")

    def test_identical_copy_untouched(self):
        self._tmp_cwd()
        self._write("vendor/SKILL.md", "same\n")
        self._write("vendor/SKILL.md.bak", "same\n")
        before = os.stat("vendor/SKILL.md").st_mtime_ns
        from promptsmith.skill_gate import restore_drift
        self.assertEqual(restore_drift(["vendor/SKILL.md"]), ([], []))
        self.assertEqual(os.stat("vendor/SKILL.md").st_mtime_ns, before)

    def test_missing_bak_is_error_not_crash(self):
        self._tmp_cwd()
        self._write("vendor/SKILL.md", render_skill())
        from promptsmith.skill_gate import restore_drift
        restored, errors = restore_drift(["vendor/SKILL.md"])
        self.assertEqual(restored, [])
        self.assertEqual(len(errors), 1)
        self.assertIn("no backup at vendor/SKILL.md.bak",
                      errors[0]["error"])

    def test_missing_copy_restored_with_parents(self):
        self._tmp_cwd()
        self._write("vendor/deep/SKILL.md.bak", "hand edits\n")
        from promptsmith.skill_gate import restore_drift
        restored, errors = restore_drift(["vendor/deep/SKILL.md"])
        self.assertEqual((restored, errors),
                         (["vendor/deep/SKILL.md"], []))
        with open("vendor/deep/SKILL.md") as f:
            self.assertEqual(f.read(), "hand edits\n")

    def test_restore_gate_payload_and_honest_verdict(self):
        self._tmp_cwd()
        self._write("vendor/SKILL.md", render_skill())
        self._write("vendor/SKILL.md.bak", "old\n")
        from promptsmith.skill_gate import (gate_check_payload,
                                            restore_gate)
        check = restore_gate([], ["vendor/SKILL.md"])
        self.assertEqual(check["restored"], ["vendor/SKILL.md"])
        self.assertFalse(check["summary"]["passed"])
        payload = gate_check_payload(check)
        self.assertEqual(payload["restored"], ["vendor/SKILL.md"])
        self.assertEqual(payload["restore_errors"], [])

    def test_plain_payload_has_no_restore_keys(self):
        self._tmp_cwd()
        payload = json.loads(self._run(
            ["skill", "--gate", "--check", "--fix", "--json"]))
        self.assertNotIn("restored", payload)
        self.assertNotIn("would_restore", payload)

    def test_cli_restore_text(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", render_skill())
        self._write("skills/promptsmith/SKILL.md.bak", "old\n")
        out = self._run_exit(["skill", "--gate", "--check",
                              "--restore"])
        self.assertIn("skills/promptsmith/SKILL.md: restored from "
                      "skills/promptsmith/SKILL.md.bak", out)
        self.assertIn("Gate: FAIL", out)
        with open("skills/promptsmith/SKILL.md") as f:
            self.assertEqual(f.read(), "old\n")

    def test_cli_restore_json(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", render_skill())
        self._write("skills/promptsmith/SKILL.md.bak", "old\n")
        payload = json.loads(self._run_exit(
            ["skill", "--gate", "--check", "--restore", "--json"]))
        self.assertEqual(payload["restored"],
                         ["skills/promptsmith/SKILL.md"])
        self.assertFalse(payload["ok"])

    def test_dry_run_preview_writes_nothing(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", render_skill())
        self._write("skills/promptsmith/SKILL.md.bak", "old\n")
        out = self._run(["skill", "--gate", "--check", "--restore",
                         "--dry-run"])
        self.assertIn("would restore from", out)
        self.assertIn("nothing written", out)
        self.assertIn("Gate: PASS", out)
        with open("skills/promptsmith/SKILL.md") as f:
            self.assertEqual(f.read(), render_skill())

    def test_dry_run_json_would_restore(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", render_skill())
        self._write("skills/promptsmith/SKILL.md.bak", "old\n")
        payload = json.loads(self._run(
            ["skill", "--gate", "--check", "--restore",
             "--dry-run", "--json"]))
        self.assertEqual(payload["would_restore"],
                         ["skills/promptsmith/SKILL.md"])
        self.assertTrue(payload["dry_run"])
        self.assertNotIn("restored", payload)

    def test_restore_conflicts_exit_1(self):
        self._tmp_cwd()
        for argv in (["skill", "--restore"],
                     ["skill", "--gate", "--restore"],
                     ["skill", "--check", "--restore"],
                     ["skill", "--gate", "--check", "--restore",
                      "--fix"],
                     ["skill", "--gate", "--check", "--restore",
                      "--backup"]):
            self._run_exit(argv)

    def test_missing_bak_cli_exits_1_even_when_gate_passes(self):
        self._tmp_cwd()
        self._write("skills/promptsmith/SKILL.md", render_skill())
        out = self._run_exit(["skill", "--gate", "--check",
                              "--restore"])
        self.assertIn("could not restore", out)
        self.assertIn("Gate: PASS", out)

    def test_restore_config_paths_and_exported_skill_docs(self):
        self._tmp_cwd()
        self._write("skills/py-helper/SKILL.md",
                    TestSkillEnhance.GOOD_SKILL)
        self._write("vendor/SKILL.md", render_skill())
        self._write("vendor/SKILL.md.bak", "old\n")
        self._write("gate.json", json.dumps(
            {"paths": ["skills"], "drift": ["vendor/SKILL.md"]}))
        payload = json.loads(self._run_exit(
            ["skill", "--gate", "--check", "--restore",
             "--config", "gate.json", "--json"]))
        self.assertEqual(payload["restored"], ["vendor/SKILL.md"])
        with open("vendor/SKILL.md") as f:
            self.assertEqual(f.read(), "old\n")
        self.assertIn("`skill --gate --check --restore`",
                      render_skill())
        self.assertIn("a restored hand edit usually drifts again",
                      render_skill())


class TestShowcase(unittest.TestCase):
    """docs/index.html is the public demo page: it must track the real tool —
    current version, current test count, and every CLI command.

    NOTE: the "372 tests passing" figure is a literal, like the README badge.
    Bump it (and the showcase metric + README badge) whenever the suite grows.
    """

    @classmethod
    def setUpClass(cls):
        from promptsmith.cli import build_parser
        parser = build_parser()
        actions = parser._subparsers._group_actions
        cls.commands = sorted(actions[0].choices.keys())
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(repo_root, "docs", "index.html"), encoding="utf-8") as f:
            cls.page = f.read()

    def test_showcase_shows_current_version_and_test_count(self):
        import promptsmith
        self.assertIn(promptsmith.__version__, self.page)
        # the metric renders as <strong data-count="N">N</strong> + "tests passing"
        self.assertIn('<strong data-count="671">671</strong>', self.page)
        self.assertIn("tests passing", self.page)

    def test_showcase_documents_every_command(self):
        self.assertEqual(len(self.commands), 30)
        for cmd in self.commands:
            self.assertIn(cmd, self.page, f"showcase never mentions `{cmd}`")


class TestLint(unittest.TestCase):
    GOOD = ("Write a summary for beginners about photosynthesis in "
            "5 bullet points, keep it simple and say when unsure.")
    WEAK = "help essay"

    def _write(self, folder, name, text):
        path = os.path.join(folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_folder_lint_pass_and_fail(self):
        from promptsmith.lint import lint_paths
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "good.md", self.GOOD)
            self._write(d, "weak.md", self.WEAK)
            summary = lint_paths([d])
            self.assertEqual((summary["total"], summary["passed"],
                              summary["failed"]), (2, 1, 1))
            self.assertFalse(summary["ok"])
            weak = [r for r in summary["files"] if not r["passed"]][0]
            self.assertIn(weak["weakest"], weak["breakdown"])
            self.assertTrue(weak["feedback"])

    def test_all_pass_is_ok_and_average(self):
        from promptsmith.lint import lint_paths
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "a.txt", self.GOOD)
            summary = lint_paths([d])
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["average"], float(summary["files"][0]["score"]))

    def test_min_threshold_moves_the_bar(self):
        from promptsmith.lint import lint_paths
        with tempfile.TemporaryDirectory() as d:
            path = self._write(d, "weak.md", self.WEAK)
            self.assertTrue(lint_paths([path], minimum=30)["ok"])
            self.assertFalse(lint_paths([path], minimum=90)["ok"])

    def test_recursive_and_hidden_and_suffix_rules(self):
        from promptsmith.lint import find_prompt_files
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "sub/deep.prompt", self.GOOD)
            self._write(d, ".git/ignored.md", self.GOOD)
            self._write(d, "notes.py", self.GOOD)
            found = find_prompt_files([d])
            self.assertEqual(len(found), 1)
            self.assertTrue(found[0].endswith("deep.prompt"))

    def test_explicit_file_any_suffix_and_dedupe(self):
        from promptsmith.lint import find_prompt_files
        with tempfile.TemporaryDirectory() as d:
            path = self._write(d, "prompt.custom", self.GOOD)
            self.assertEqual(find_prompt_files([path, path, d]), [path])

    def test_missing_path_raises(self):
        from promptsmith.lint import lint_paths
        with self.assertRaises(FileNotFoundError):
            lint_paths(["/nope/missing-prompts"])

    def test_empty_and_non_utf8_fail_without_crash(self):
        from promptsmith.lint import lint_paths
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "empty.md", "  \n")
            with open(os.path.join(d, "binary.md"), "wb") as f:
                f.write(b"\xff\xfe\x00bad")
            summary = lint_paths([d])
            self.assertEqual(summary["failed"], 2)
            self.assertEqual({r["error"].split(":")[0] for r in summary["files"]},
                             {"empty", "unreadable"})

    def test_no_files_is_not_ok(self):
        from promptsmith.lint import lint_paths, format_lint
        with tempfile.TemporaryDirectory() as d:
            summary = lint_paths([d])
            self.assertFalse(summary["ok"])
            self.assertIn("No prompt files found", format_lint(summary))

    def test_bad_minimum_raises(self):
        from promptsmith.lint import lint_paths
        with self.assertRaises(ValueError):
            lint_paths(["."], minimum=101)

    def test_format_names_weakest_and_fixes(self):
        from promptsmith.lint import lint_paths, format_lint
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "weak.md", self.WEAK)
            out = format_lint(lint_paths([d]))
            self.assertIn("FAIL", out)
            self.assertIn("weakest:", out)
            self.assertIn("BELOW THE BAR", out)

    def test_cli_exit_codes(self):
        from promptsmith.cli import main
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "good.md", self.GOOD)
            with contextlib.redirect_stdout(io.StringIO()):
                main(["lint", d])  # passes: no SystemExit
            self._write(d, "weak.md", self.WEAK)
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    main(["lint", d])
            self.assertEqual(ctx.exception.code, 1)

    def test_cli_json_schema(self):
        from promptsmith.cli import main
        with tempfile.TemporaryDirectory() as d:
            self._write(d, "good.md", self.GOOD)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                main(["lint", d, "--json", "--min", "50"])
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["min"], 50)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["files"][0]["grade"], "excellent")

    def test_cli_missing_path_exits_1_plainly(self):
        from promptsmith.cli import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["lint", "/nope/missing-prompts"])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("No such file or folder", buf.getvalue())

