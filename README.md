# 🔨 PromptSmith

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Deps](https://img.shields.io/badge/dependencies-zero-blue?style=flat-square)
![Tests](https://img.shields.io/badge/tests-671%20passing-brightgreen?style=flat-square)
[![Live demo](https://img.shields.io/badge/demo-live%20in%20browser-black?style=flat-square)](https://realhassanabbasi.github.io/promptsmith/)

**Turn rough prompts into engineered ones.** Paste in *"help me with python"*, get back a structured prompt with a role, context slots, requirements, output format, and guardrails — scored before and after. Works **offline**, with **zero dependencies**.

## Try it in your browser

**[Live interactive demo →](https://realhassanabbasi.github.io/promptsmith/)** — the full engine (score, enhance, compare, intent classifier) running in the page, plus the whole 29-command loop documented with a real terminal session. No install, no server.

## Why

Small vague prompts get small vague answers. PromptSmith applies the checklist every prompt-engineering guide agrees on — clarity, context, specificity, output format, guardrails — automatically. It even detects what you're trying to do with a Naive Bayes classifier written from scratch (no sklearn), so the enhancement fits the task.

## Features

- **`init`** — start a PromptSmith project folder in one command: creates `.promptsmith/`, seeds the library with two worked demo prompts (real scorer output, 37 weak → 92 excellent), and drops a `PROMPTS.md` quickstart cheatsheet — new users get a working project, not a blank screen (`--bare` for an empty folder, `--json` for scripts)
- **`improve`** — the one-step loop: score, enhance, and re-score a prompt in one command — before/after table with per-check deltas, what improved, `--log`, `--save`, `--json`
- **`enhance`** — rewrite any rough prompt into a structured, engineered one (+40–55 points on average)
- **`score`** — grade a prompt 0–100 on 5 checks, with concrete fix-it feedback (`--json` for scripts)
- **`batch`** — score every prompt in a file (one per line): averages, weakest prompt, optional `--enhance` that writes `FILE.enhanced.md`, `--log` that records every run in the score history
- **`compare`** — put two prompt versions head-to-head: scores, per-check deltas, a winner verdict, and what the loser should fix first (`--json` for scripts)
- **`diff`** — show exactly what changed, word by word: `diff A.txt B.txt` on its own, or `--diff` on `enhance` and `compare` so a score gain is backed by visible edits (`--json` for scripts)
- **`history`** — log scored runs (`score`/`compare`/`batch --log`) and print per-prompt trend reports (`report`): runs, averages, sparklines, and an improving/steady/slipping verdict (`--json` for dashboards)
- **`stats`** — the whole picture in one glance: total runs and prompts tracked, average/best/worst score, per-intent averages, and library totals (names, versions, best prompt) — `report` shows trends per prompt, `stats` shows the project (`--tags a,b` scopes both halves to one tag, `--json` for dashboards)
- **`library`** — save named prompts as versioned library entries (`save NAME "prompt"`; `--improve` saves the enhanced version too): `library` lists each name's versions/last/best, `library NAME` shows its full version history — your best-scoring prompt is always one glance away (`--tags`, `--json`). Re-saving the exact same prompt text under the same name is refused (it would only double an entry) unless `--force` is given; rollback is exempt, since restoring a version is intentional
- **`tags`** — list every tag in the library with its counts: how many prompt names carry it, how many versions carry it, and the best score among them — so you filter by a tag that exists instead of guessing one (`--json` for scripts). An empty library gets an honest one-liner, not an empty table
- **`lint`** — CI gate for prompt files kept in a repo: `lint prompts/` scores every `.md`/`.txt`/`.prompt` file (recursive, hidden folders skipped) on the same 5-check rubric, names each failure's weakest check with its fixes, and exits 1 when any file is below `--min` (default 70) — a pull request that weakens a prompt fails the same way one that breaks a test does (`--json` for dashboards). Empty and non-UTF-8 files fail plainly, never crash; no prompt files found is a failure, not a silent pass
- **`check`** — regression guard for your saved library: re-scores every prompt against its recorded best and flags regressions (rubric upgrades can't silently change what your prompts score); `--fail-on-regression` exits 1 for CI, `--tags a,b` scopes the guard to one tag (so CI can guard just the production prompts), `--json` for dashboards
- **`audit`** — library health check for the mess `check` never sees: the same prompt saved under two names, keepers whose best version is still weak (below `--weak`, default 50 — the rubric's weak/okay line), names with no tags, and prompts never run through `--improve` — each finding comes with its fix (`--fail` exits 1 for CI, `--json` for dashboards). An empty library gets an honest one-liner, a clean library gets a clean bill of health
- **`doctor`** — folder-integrity check for the `.promptsmith` data files themselves: `history.jsonl` and `library.jsonl` are hand-editable JSONL, so a killed process or a stray edit can leave a half-written line, a record missing its score, or a random file in the folder — the loaders silently skip bad lines, so the damage is invisible until a trend or a version goes missing. `doctor` reports every bad line by number and names stray files; `--fix` drops the bad lines after writing a `.bak` backup of each repaired file (healthy files are never touched, stray files are never deleted — you decide) (`--fail` exits 1 for CI, `--json` for dashboards). No folder yet gets an honest one-liner, a clean folder gets a clean bill of health
- **`skill-enhance`** — score and rewrite an agent skill file (SKILL.md) part by part, the way `improve` does for prompts: frontmatter (name + description), instructions (clear steps, no vague filler), examples (a real input → output pair), workflow (ordered steps, a decision point, a stuck rule), file references (paths the skill mentions must exist), and constraints (what the skill must NOT do). Each part scores 0–100 with its fix named; the rewrite only makes mechanical, safe fixes — missing sections become clearly-marked TODO placeholders, vague lines that cannot be fixed safely are listed with line numbers instead of hidden. By default it writes `<file>.enhanced.md` and leaves the original untouched; `--in-place` overwrites only after a `.bak` backup; `--dry-run` previews it, `--fail` exits 1 when the BEFORE score is below 70 (for CI), `--json` for dashboards. Pass a folder instead of a file and it batches every `<name>/SKILL.md` under it — one table, folder average, weakest/best, skills still below 70 (`--write` saves each enhanced skill, `--in-place` replaces them with `.bak` backups, `--shallow` takes only the folder's own SKILL.md)
- **`refresh`** — upgrade the whole library at once: re-improves every saved prompt and saves the rebuild as a new version ONLY when it beats the recorded best — a zero or negative margin saves nothing, so the library never fills with rewrites that only look better (`--dry-run` previews the gains, `--tags a,b` scopes it to one tag, `--json` for dashboards). A second refresh right after a successful one reports unchanged: the enhancer is idempotent on its own output, so refresh converges instead of stacking versions
- **`prune`** — keep the library lean: `prune` keeps only the best N versions of every saved name (`--keep 2` by default, `--keep 1` keeps just the best) and drops score-history records older than 30 days (`--history-days` to change it) — ties go to the latest version, the versions left behind keep their numbers, and a history record with a missing or unparseable timestamp is never deleted (`--dry-run` previews what goes, `--library-only`/`--history-only` scope it, `--json` for scripts). Refresh grows the library; prune is the half that trims it back
- **`export`** — share your prompt library: `export` prints it as Markdown (one section per prompt, versions with scores and improved text), `--format json` for machine-readable output, `-o FILE` to write to a file, `export NAME` for a single prompt, `--tags a,b` to export only the versions carrying a tag (so a team gets just the coding prompts, not the whole library)
- **`import`** — bring a shared library back in: `import FILE` reads a `export --format json` file into your library — scores preserved exactly as exported, duplicates skipped (never doubled), existing names continue their version numbers (`--json` for scripts)
- **`rollback`** — restore any saved version as a new version: `rollback NAME` brings back the previous version, `rollback NAME --to 2` restores version 2 — history is never rewritten, so a rollback is always undoable, and the restored prompt is scored fresh under the current rubric (`--json` for scripts)
- **`search`** — find a saved prompt without remembering its name: `search QUERY` matches names, prompt text, improved text, and tags (case-insensitive), one row per name with versions/last/best and what matched; `--tags a,b` narrows to names carrying a tag (`--json` for scripts)
- **`delete`** — remove a bad entry from the library: `delete NAME` removes every version, `delete NAME --version 2` removes only that version — the versions left behind keep their numbers, never renumbered, so history stays stable (`--json` for scripts)
- **`rename`** — give a saved prompt a better name: `rename OLD NEW` moves every version under the new name — same version numbers, scores, and tags, nothing re-scored. Renaming onto an existing name is refused (merging two histories would lie about which versions belong to which prompt); unknown names are refused too (`--json` for scripts)
- **`tokens`** — estimate token count and context-window share for any prompt: `tokens "prompt"` prints ~tokens, words, chars, and % of the model's window used (`--model` to pick the model, `--json` for scripts)
- **`templates`** — 8 fill-in-the-blank templates (debug code, explain concepts, learn vocabulary, study plans…)
- **`interactive`** — guided Q&A that builds your prompt with you
- **`skill`** — generate an installable agent skill (SKILL.md) from the real scoring rubric AND the full score→improve→compare/diff→version loop, so coding agents apply the same workflow themselves. `skill --check` grades that exported skill on the same 6-part rubric `skill-enhance` uses — it scores 100/100, every part full marks — and `skill --enhance` prints or installs the skill-enhancer's rewrite of it (`--fail` exits 1 in CI when the score is below 70, `--json` for dashboards). Pass a folder to `skill --check` and it grades every skill in the folder the same way — one table, folder average, weakest/best — read-only, nothing is rewritten (`--shallow` takes only the folder's own SKILL.md, `--fail` exits 1 when any skill is below 70, `--annotations` prints each finding as a GitHub `::warning`/`::error` line so it shows inline on the pull request, `--summary` prints the same check as Markdown — a score table, the weakest skills and their top findings — ready to paste into a PR body, `--sarif` prints the same check as a SARIF 2.1.0 report so GitHub code scanning shows each finding on the skill file it belongs to, `--junit` prints the same check as a JUnit XML report so CI test viewers show each finding as a failed test case). Pin the pass line in a gate config (`--config skill-gate.json`, `--min-score N`) and `skill --gate` prints the GitHub Actions workflow + pre-commit hook that enforce it. A config can also list installed copies under `drift` — the gate diffs each one against the fresh export, so a stale vendored skill fails the gate the same way a weak one does. With no config at all, `skill --gate` still prints the drift step for the default installed copy (`skills/promptsmith/SKILL.md`), so the guard is there from the first paste; `"drift": []` or `--no-drift` opts out, and repeating `--drift PATH` guards extra copies with no config needed — and the same flag on `skill --check` diffs each named copy against the fresh export right now, so the local check and the printed CI gate guard exactly the same copies. And `skill --gate --check` runs that gate locally in one command — config folders graded at the pass line, every guarded copy (default, config, or `--drift`) diffed, `Gate: PASS/FAIL` verdict, exit 1 on a weak skill or a stale or missing copy (`--json` for dashboards) — prove the gate passes before CI does. Add `--fix` and it re-exports every stale or missing guarded copy in place, then re-runs the gate — the verdict describes the state after the repair (`--json` names the fixed copies); `--dry-run` previews that repair, `--backup` keeps each overwritten copy as `<path>.bak` first, and `--restore` undoes the repair byte-for-byte from that `.bak`. And `skill --diff` compares an installed skill against the fresh export — added, removed and changed sections plus the version stamp — so a stale install is caught before it ships (`--fail` exits 1 when it drifted, `--json` for dashboards).
- **From-scratch ML** — intent classifier (Multinomial Naive Bayes) trained on 94 labeled prompts across 8 intents, pure stdlib; shaky guesses fall back to a generic role instead of a confident wrong one
- **Zero dependencies** — only the Python standard library; runs anywhere, even offline

## Quickstart

```bash
# install straight from GitHub (verified clean install, zero dependencies)
pip install git+https://github.com/realhassanabbasi/promptsmith.git

# start a project folder — working demo prompts included
promptsmith init my-prompts && cd my-prompts

# score a prompt
promptsmith score "help me with python"

# enhance it
promptsmith enhance "help me with python"

# or do both in one step — score, enhance, re-score, with proof
promptsmith improve "help me with python" --diff   # also shows the word-level changes

# score a whole list at once (one prompt per line)
promptsmith batch my_prompts.txt
promptsmith batch my_prompts.txt --enhance   # also enhances each, saves my_prompts.txt.enhanced.md

# project totals across history and library
promptsmith stats
promptsmith stats --tags coding   # just the coding prompts

# machine-readable output for scripts and pipelines
promptsmith score "help me with python" --json
promptsmith enhance "help me with python" --json

# compare two versions of a prompt (whole file = one prompt)
promptsmith compare prompt_v1.txt prompt_v2.txt

# see exactly what changed, word by word
promptsmith diff prompt_v1.txt prompt_v2.txt
promptsmith enhance "help me with python" --diff   # also on compare via --diff

# gate prompt files in a repo (CI: exit 1 below the bar)
promptsmith lint prompts/ --min 70

# track scores over time, then see the trend
promptsmith score "help me with python" --log
promptsmith report

# save your best prompts as versioned library entries
promptsmith save py-help "help me with python" --tags coding,debug
promptsmith library
promptsmith library --tags coding   # only names carrying that tag
promptsmith tags   # every tag with its counts — discover before you filter

# guard the library — flag anything that regressed since it was saved
promptsmith check
promptsmith check --fail-on-regression   # for CI: exits 1 on any regression

# upgrade the whole library at once — re-improve every saved prompt, keep only the rebuilds that beat the recorded best
promptsmith refresh
promptsmith refresh --dry-run   # preview the gains, save nothing

# keep the library lean — best versions only, old history out
promptsmith prune
promptsmith prune --dry-run   # preview what goes, delete nothing

# share the library — Markdown for docs/teams, JSON for scripts
promptsmith export
promptsmith export -o library.md
promptsmith export --format json
promptsmith export --tags coding   # only the versions carrying that tag

# bring a teammate's shared library back into yours
promptsmith import shared.json
promptsmith import shared.json --json

# a rewrite turned out worse? bring a saved version back as a new version
promptsmith rollback py-help            # previous version becomes the new latest
promptsmith rollback py-help --to 1     # or pick the exact version

# a bad entry in the library? remove it (one version, or the whole name)
promptsmith delete py-help --version 1
promptsmith delete py-help

# a saved name no longer fits? rename it — every version moves, numbers kept
promptsmith rename py-help python-help

# guided mode
promptsmith interactive
```

Or run without installing:

```bash
git clone https://github.com/realhassanabbasi/promptsmith.git
cd promptsmith
python -m promptsmith score "help me with python"   # python -m promptsmith works too
```

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

Python 3.9+ and you're good. A CI workflow for 3.10 / 3.11 / 3.12 ships with the
repo the moment it's added under `.github/workflows/` (see `.github/workflows/ci.yml`
in the source tree — GitHub Apps can't push workflow files, so this one goes in
by hand).

## Start a project

Real output — a blank folder becomes a working project in one command.
The two seeds are the real scorer's own output, computed at init time:

```
$ promptsmith init my-prompts

PromptSmith project ready: /home/user/my-prompts

  created  .promptsmith/library.jsonl
  created  .promptsmith/history.jsonl
  created  PROMPTS.md

Seed prompts (real scores, from the local scorer):
  demo-rough — 37/100 (weak)
  demo-engineered — 37 → 92/100 (excellent)

Next steps (in this folder):
  promptsmith library demo-engineered   # the worked example
  promptsmith check                     # the regression guard
  promptsmith save my-prompt "..."        # save your own
```

`PROMPTS.md` is a one-page cheatsheet of the loop; `promptsmith init --bare`
creates only `.promptsmith/`; re-running without `--force` refuses instead of
overwriting your library.

## Batch mode

Real output — a file with one prompt per line:

```
$ promptsmith batch my_prompts.txt

Scored 3 prompts from my_prompts.txt

   1.  37/100 (weak    ) help me with python
   2.  94/100 (excellent) Write a cover letter for a data science internship. …
   3.  61/100 (okay    ) explain recursion with an example

Average: 64.0/100
Weakest: "help me with python" (37/100)
```

`--enhance` also rewrites every prompt, reports the average gain, and saves all
enhanced prompts to `my_prompts.txt.enhanced.md`. `--log` records every scored run in `.promptsmith/history.jsonl` (with `--enhance`, the enhanced rewrite logs as its own run, mirroring `improve --log`), so a bulk run feeds `report` and `stats`:

```
$ promptsmith batch my_prompts.txt --log

Scored 2 prompts from my_prompts.txt

   1.  37/100 (weak    ) help me with python
   2.  61/100 (okay    ) explain recursion with an example

Average: 49.0/100
Weakest: "help me with python" (37/100)
Logged: 2 run(s) to .promptsmith/history.jsonl
``` `--json` on `score`, `enhance`
or `batch` prints machine-readable JSON for scripts and pipelines.

## Compare mode

Real output — two prompt versions, one question ("did my rewrite help?"):

```
$ promptsmith compare prompt_v1.txt prompt_v2.txt

Compare: prompt_v1.txt  vs  prompt_v2.txt

  A:  37/100 (weak     )  "help me with python"
  B:  94/100 (excellent)  "Write a guide to learning python for beginners.
Give m…"

Verdict: B wins by 57 points.

  check           A    B  delta
  clarity        20   20    +0
  context         3   14   +11
  specificity     5   20   +15
  format          4   20   +16
  guardrails      5   20   +15

Fix A first:
  • Too short to carry context. Add 2-3 sentences of background.
  • Be specific: names, numbers, versions, examples of what 'good' looks like.
  • Say what the answer should look like: bullets, table, code, steps…
  • Add one guardrail: tone, length limit, or 'say when unsure'.
```

`--json` gives the same comparison as machine-readable JSON
(`a`, `b`, `deltas`, `winner`, `margin`) for scripts and pipelines.

## Improve mode

Real output — the most common loop in one command (score → enhance → re-score):

```
$ promptsmith improve "help me with python"

Detected intent: code (confidence 0.38)
Score: 37 (weak) → 92 (excellent)  (+55)

  check        before  after  delta
  clarity          20     12     -8
  context           3     20    +17
  specificity       5     20    +15
  format            4     20    +16
  guardrails        5     20    +15

What improved: context (+17), format (+16), specificity (+15)

— Improved prompt (copy everything below) —

You are a senior software engineer who writes clean, well-commented code.

Task: help me with python

Context: (add 2-3 sentences of background here — who this is for, what you've tried)

Requirements:
- Handle edge cases
- Add brief comments on the tricky parts

Output format: Provide the code first, then a short explanation of how it works.
Guardrails: if you are unsure about something, say so instead of guessing.
```

It's honest about the trade too: the engineered prompt opens with a role
sentence, so `clarity` dips 20→12 while the total climbs 37→92.

Real output — `improve --diff` appends the word changes after the improved
prompt (same block as `enhance --diff`, handy when the margin is small and
you want to see what actually moved):

```
$ promptsmith improve "help me with python" --diff
# score table and improved prompt as above, then:

What changed: 4 → 70 words (+66 / -0)

+ You are a senior software engineer who writes clean, well-commented code.
+ Task:
help me with python
+ Context: (add 2-3 sentences of background here — who this is for, what you've tried)
+ Requirements:
+ - Handle edge cases
+ - Add brief comments on the tricky parts
+ Output format: Provide the code first, then a short explanation of how it works.
+ Guardrails: if you are unsure about something, say so instead of guessing.
```

`--log` records both the before and after runs in the score history
(`promptsmith report` shows them as a two-run trend), `--save FILE` writes
the improved prompt, and `--json` gives the full result
(`prompt`, `intent`, `before`, `after`, `deltas`, `margin`, `enhanced`
— plus a `diff` payload with `--diff`)
for scripts and pipelines.

## Change diff

Scores say a rewrite is better; the diff shows *what* changed.
`diff FILE_A FILE_B` compares two prompts on their own, and `--diff`
adds the word-level changes to `enhance`, `compare`, and `improve`:

```
$ promptsmith diff draft.txt rewrite.txt

Diff: draft.txt  →  rewrite.txt

What changed: 4 → 5 words (+2 / -1)

help me -with- +learn+ python+today+
```

Real output — `enhance --diff` on the classic weak prompt
(enhanced prompt shown in full under Improve mode above):

```
$ promptsmith enhance "help me with python" --diff

What changed: 4 → 70 words (+66 / -0)

+ You are a senior software engineer who writes clean, well-commented code.
+ Task:
help me with python
+ Context: (add 2-3 sentences of background here — who this is for, what you've tried)
+ Requirements:
+ - Handle edge cases
+ - Add brief comments on the tricky parts
+ Output format: Provide the code first, then a short explanation of how it works.
+ Guardrails: if you are unsure about something, say so instead of guessing.
```

The rule of thumb: the changed words should map to the checks that were
weak before the rewrite. If untouched checks also changed, the rewrite added
noise instead of focus.

## Regression check

Scores say a rewrite is better; the diff shows *what* changed; `check`
makes sure your *saved* prompts still score what they used to. It re-scores
each library entry's keeper text with the **current** rubric and compares it
to the best score that prompt ever recorded. The scorer is deterministic, so
a negative delta means the rubric moved — a PromptSmith upgrade made it
stricter (or fairer) — and the regressed prompts deserve a re-pass before
they ship again.

Real output (the stored best of 98 came from an older, looser rubric, so the
current 92 reads as a regression — this is exactly what a rubric upgrade
looks like):

```
$ promptsmith check py-help

Prompt health — 1 checked (re-scored against recorded best)

  name                      ver  now best    Δ  verdict
  py-help                     1   92   98   -6▼  regressed

1 regressed — re-pass them before shipping: improve, verify, re-save.
```

- `check` — health table for the whole library, regressed first
- `check --fail-on-regression` — exits 1 when any prompt scores below its
  recorded best; drop it into CI so a rubric upgrade can't silently change
  what your prompts score
- `check --json` — machine-readable `{results, checked, regressed, steady,
  improved}` for dashboards

Scope the guard to one tag when only part of the library ships — the same
any-match, case-insensitive rule as `library --tags`, and a miss names the
tags that do exist instead of printing an empty table:

```
$ promptsmith check --tags coding

Prompt health — 1 checked (re-scored against recorded best)

  name                      ver  now best    Δ  verdict
  py-help                     1   37   37   +0▬  steady

$ promptsmith check --tags music
No saved prompts carry tag(s): music.
Saved tags: poetry, coding, debug.
```

`check NAME --tags ...` shows that name's health only if it carries one of
the tags, and says so plainly when it doesn't. A name's recorded best still
counts every version — the filter applies after scoring, never before.

## Lint prompt files

`check` guards the saved library; `lint` guards the prompt *files* you keep
in git next to the code. Point it at files or folders — folders are walked
recursively for `.md`, `.txt` and `.prompt` files (hidden folders like
`.git` are skipped), each file is scored whole on the same 5-check rubric,
and the command exits 1 when any file is below `--min` (default 70), so CI
fails a pull request that weakens a prompt the same way it fails one that
breaks a test.

Real output:

```
$ promptsmith lint prompts/

Linting 2 prompt file(s), minimum 70/100
  PASS  prompts/good.md  88/100 (excellent)
  FAIL  prompts/weak.md  37/100 (weak)  weakest: context 3/20
        • Too short to carry context. Add 2-3 sentences of background.
        • Be specific: names, numbers, versions, examples of what 'good' looks like.
        • Say what the answer should look like: bullets, table, code, steps…
        • Add one guardrail: tone, length limit, or 'say when unsure'.
1/2 passed, average 62.5/100 — BELOW THE BAR
```

- `lint PATH...` — files and/or folders; an explicit file is taken as given,
  whatever its suffix; duplicates are linted once
- `lint prompts/ --min 85` — raise the bar to the excellent line
- `lint prompts/ --json` — machine-readable `{min, files, total, passed,
  failed, average, ok}` for dashboards
- Empty and non-UTF-8 files fail with the reason named, never a crash; a
  folder with no prompt files fails too — a gate that checks nothing must
  not pass silently

## Refresh the library

`check` tells you a saved prompt regressed; `refresh` fixes it — and fixes
the whole library in one command. It takes each saved prompt's keeper text
(the enhanced version when saved with `--improve`, else the prompt), runs
the improve pipeline on it, and saves the rebuild as a new version ONLY when
the rebuilt score beats the recorded best. A zero or negative margin saves
nothing: the same rule the exported skill teaches in step 3 — demand a
positive margin before shipping.

Real output (the library starts with one weak saved prompt):

```
$ promptsmith refresh

Library refresh — 1 refreshed

  name                      ver best  now    Δ  verdict
  py-help                     1   37   92  +55▲  improved — saved as v2

1 improved — new versions saved; the library just got better on its own.
```

A second refresh right after reports unchanged — the enhancer is idempotent
on its own output, so refresh converges instead of stacking versions:

```
$ promptsmith refresh

Library refresh — 1 refreshed

  name                      ver best  now    Δ  verdict
  py-help                     2   92   92   +0▬  unchanged
```

- `refresh NAME` — refresh one saved prompt; an unknown name gets an honest
  one-liner, not an empty table
- `refresh --dry-run` — show what would improve, save nothing
- `refresh --tags a,b` — refresh only the names carrying one of those tags
  (same any-match, case-insensitive rule as `library --tags` and
  `check --tags`); a miss names the tags that do exist
- `refresh --json` — machine-readable `{results, refreshed, improved,
  unchanged}` for dashboards

## Score history

Real output — log runs with `--log`, then watch trends with `report`:

```
$ promptsmith score "help me with python" --log

Prompt score: 37/100 (weak)

  clarity      ██████████  20/20
  context      █░░░░░░░░░   3/20
  specificity  ██░░░░░░░░   5/20
  format       ██░░░░░░░░   4/20
  guardrails   ██░░░░░░░░   5/20

How to improve:
  • Too short to carry context. Add 2-3 sentences of background.
  • Be specific: names, numbers, versions, examples of what 'good' looks like.
  • Say what the answer should look like: bullets, table, code, steps…
  • Add one guardrail: tone, length limit, or 'say when unsure'.

$ promptsmith report

Score history — 2 runs, 2 prompt(s) tracked

  prompt                                     runs   avg best last    Δ  trend   verdict
  help me with python                           1  37.0   37   37   +0  ▄       baseline —
  Write a Python function that sorts a lis…     1  58.0   58   58   +0  ▄       baseline —
```

Re-score the same prompt over days and the verdict column reads
`improving ▲`, `steady ▬`, or `slipping ▼` with a sparkline — the honest
answer to "are my prompts getting better?" `compare --log` logs both
versions. Records live in `.promptsmith/history.jsonl` (git-ignored), and
`report --json` gives the same table as JSON for dashboards.

## Project stats

Real output — `report` shows trends per prompt; `stats` shows the whole project:

```
$ promptsmith stats

Project stats

  Score history — 2 runs, 2 prompt(s) tracked
    average 47.5   best 58 (Write a Python function that sorts a lis…)   worst 37 (help me with python)
    code: 2 runs, avg 47.5
  Library — 3 name(s), 3 version(s)
    best 92 (demo-engineered)
```

`score --log` and `compare --log` now record each run's intent, so the
per-intent lines only cover runs logged with this version — older records
(with no intent stored) are counted in the totals but not in any intent row.
`stats --json` gives the same totals as JSON for dashboards.

Scope it to one tag — the library is filtered version by version, and
history runs count when their prompt text matches a tagged saved version
(history records carry no tags of their own, so the prompt-text match is
the link):

```
$ promptsmith stats --tags coding

Project stats — tag(s): coding

  Score history — 1 runs, 1 prompt(s) tracked
    average 37.0   best 37 (help me with python)   worst 37 (help me with python)
    code: 1 runs, avg 37.0
  Library — 1 name(s), 1 version(s)
    best 37 (py-help)
```

A tag no saved prompt carries prints `No saved prompts carry tag(s): music.`
plus the saved tags, exactly like `library`/`check`/`export --tags`.

## Prompt library

Real output — save prompts by name; re-saving adds a version:

```
$ promptsmith save py-help "help me with python" --tags coding,debug

Saved: py-help v1 — 37/100 (weak)
Tags: coding, debug
Library: /home/user/project/.promptsmith/library.jsonl

$ promptsmith save py-help --improve "write a python function that sorts a list"

Saved: py-help v2 — 92/100 (excellent)
Improved version saved too: 53/100 → 92/100.
  "You are a senior software engineer who writes clean, well-commented code. …"
Library: /home/user/project/.promptsmith/library.jsonl

$ promptsmith library

Prompt library — 2 version(s), 1 prompt(s) saved

  name                      ver last best    Δ  tags
  py-help                     2   92   92  +55▲  coding, debug

$ promptsmith library py-help

py-help — 2 version(s)

  ver score grade     saved
  v1   37/100 (weak    ) 2026-10-16
       "help me with python"
  v2   92/100 (excellent) 2026-10-16
       "write a python function that sorts a list"
       → improved: "You are a senior software engineer who writes clean, well-commen…"
```

The library answers "which version of my prompt is the best?" — `library`
lists every name's last/best score and the Δ since the first save, `library NAME`
shows the full version history. Records live in `.promptsmith/library.jsonl`
(git-ignored, same folder as score history), and `--json` gives the same data
for scripts. `--improve` saves both the original and its enhanced rewrite,
with the before→after proof stored on the record.

Filter the list by tag — same any-match, case-insensitive rule as
`search --tags`, so the two flags agree:

```
$ promptsmith library --tags coding

Prompt library — 1 version(s), 1 prompt(s) saved

  name                      ver last best    Δ  tags
  py-help                     1   37   37   +0▬  coding, debug

$ promptsmith library --tags music

No saved prompts carry tag(s): music.
Saved tags: coding, debug, writing.
```

A miss names the tags that do exist, so you can retry instead of guessing.
`library NAME --tags ...` shows that name's history only if it carries one
of the tags, and says so plainly when it doesn't.

## List every tag

Real output — `tags` answers "what tags do I even have?" before you filter
by one. Counts are per tag: names carrying it, versions carrying it, and
the best score among those versions. Tag matching is case-insensitive
(the same rule as `--tags`), so `Coding` and `coding` count as one tag:

```
$ promptsmith tags

Tags — 3 tagged version(s), 3 tag(s)

  tag                      names versions best
  coding                       1        1 37/100
  debug                        1        1 37/100
  writing                      1        1 37/100
```

`tags --json` gives the same rows for scripts. An empty library prints
"No tags yet — save a prompt with --tags to start tagging."

## Duplicate guard

Real output — an exact duplicate under the same name is refused, not silently doubled:

```
$ promptsmith save py-help "help me with python" --tags coding,debug

Saved: py-help v1 — 37/100 (weak)
Tags: coding, debug
Library: /home/user/project/.promptsmith/library.jsonl

$ promptsmith save py-help "help me with python"
Save refused: 'py-help' already has this exact prompt saved as v1 — use --force to save it again

$ promptsmith save py-help "help me with python" --force

Saved: py-help v2 — 37/100 (weak)
Library: /home/user/project/.promptsmith/library.jsonl
```

The guard compares the exact prompt text under the same name only — the same
text under a different name, or a different text under the same name, always
saves normally. Rollback is exempt: restoring a saved version re-saves its
text on purpose, so it never trips the guard. This matches `import`, which
already skips duplicates instead of doubling them.

## Export

Real output — share the library as Markdown or JSON:

```
$ promptsmith export

# Prompt Library

_Exported 2026-10-22 with promptsmith._

## email-writer (2 version(s), best 92/100)

### v1 — 37/100 (weak) — 2026-10-22

> write a good email

### v2 — 92/100 (excellent) — 2026-10-22

> write a professional business email

**Improved version:**

> You are a professional writer with a clear, natural voice. …

$ promptsmith export --format json | head -12
{
  "exported": "2026-10-22T17:31:23+00:00",
  "tool": "promptsmith",
  "prompts": [
    {
      "name": "email-writer",
      "versions": 2,
      "best": 92,
```

`export NAME` exports one prompt, `-o FILE` writes to a file instead of
stdout. The Markdown is ready to paste into docs or share with a team;
the JSON has the full version history for scripts and backups.

## Scope the export

Real output — the same any-match, case-insensitive `--tags` rule as
`library` and `check`, but at the version level: a name is exported only
with the versions that carry a wanted tag, so untagged versions never
ride along. A miss is honest, not empty:

```
$ promptsmith export --tags coding

# Prompt Library

_Exported 2026-11-01 with promptsmith._

## py-help (1 version(s), best 37/100)

### v1 — 37/100 (weak) — 2026-11-01

> help me with python

_Tags: coding_

$ promptsmith export --tags music
No saved prompts carry tag(s): music.
Saved tags: coding, poetry.
```

`export NAME --tags coding` keeps that name's history only if one of its
versions carries the tag, and refuses honestly otherwise — no silent
flag-ignoring anywhere.

## Import

Real output — the round trip: a teammate exports, you import, nothing
gets doubled:

```
$ promptsmith import shared.json
Imported 1 prompt version(s) into: py-help (0 skipped as duplicates).

$ promptsmith import shared.json
Nothing new to import (1 skipped as duplicates).

$ promptsmith library

Prompt library — 1 version(s), 1 prompt(s) saved

  name                      ver last best    Δ  tags
  py-help                     1   37   37   +0▬  —
```

Import keeps the exported scores exactly (the point of sharing is proven
prompts, not re-scoring them), continues version numbers for names you
already have, and refuses anything that is not a promptsmith export —
no half-imports, no silent overwrites.

## Rollback

Real output — the mechanism, shown on a two-version library: the
previous version comes back as a new version, history untouched. (In
real use you roll back when a rewrite turns out worse than the version
it replaced — here v2 happens to score higher, so this demo shows the
mechanism, not a rescue.)

```
$ promptsmith library py-help

py-help — 2 version(s)

  ver score grade     saved
  v1   37/100 (weak    ) 2026-10-26
       "help me with python"
  v2   45/100 (weak    ) 2026-10-26
       "help me with python 3 and pip"

$ promptsmith rollback py-help

Rolled back: py-help v1 → v3 — 37/100 (weak)
  "help me with python"
Library: /tmp/rb-demo/.promptsmith/library.jsonl
```

`rollback NAME --to N` restores exactly version N; rolling back to
the version you are already on, or to a version that does not exist, is
refused instead of silently duplicating. The restored version keeps the
original's tags and is scored fresh under the current rubric, so a
rollback after a rubric upgrade tells you what the old prompt scores now.

## Search

Real output — the library grows, and names get forgotten. Search finds the
prompt by any word in it:

```
$ promptsmith search python

Search results — 1 match(es) for "python"

  name                      ver last best  matched   tags
  py-help                     2   92   92  prompt, improved  coding, debug

$ promptsmith search python --tags debug --json
{
  "query": "python",
  "tags": ["debug"],
  "results": [
    {
      "name": "py-help",
      "versions": 2,
      "last": 92,
      "best": 92,
      "delta": 55,
      "tags": ["coding", "debug"],
      "matched": ["prompt", "improved"]
    }
  ]
}
```

One row per matching name, best score first (same order as `library`).
`matched` says where the word hit: `name`, `prompt`, `improved`, or `tag`.
No match gets an honest one-liner, not an empty table — and an empty query
lists everything, so `search ""` doubles as a quick library scan.

## Delete

Real output — the library keeps every version you save, including the bad
ones. Delete removes them; the versions left behind keep their numbers:

```
$ promptsmith save py-help "help me with python" --tags coding,debug
Saved: py-help v1 — 37/100 (weak)
$ promptsmith save py-help "help me with python 3 and pip" --tags coding,debug
Saved: py-help v2 — 45/100 (weak)
$ promptsmith delete py-help --version 1
Deleted: py-help v1 — v2 still saved.
$ promptsmith library py-help
py-help — 1 version(s)

  ver score grade     saved
  v2   45/100 (weak    ) 2026-10-27
       "help me with python 3 and pip"
$ promptsmith delete py-help
Deleted: py-help v2 — nothing left under that name.
```

`delete NAME` removes the whole name; `--version N` removes only that
version. Unknown names and unknown versions are refused with an honest
message and exit 1 — nothing is deleted on a typo. A deleted version is
gone for good (the library file is plain JSONL, so copy it first if the
entry matters).

## Rename

Real output — a name that made sense when you saved it doesn't always
age well. Rename moves the whole entry, not a copy of it:

```
$ promptsmith save py-help "help me with python" --tags coding,debug
Saved: py-help v1 — 37/100 (weak)
$ promptsmith save py-help "help me with python 3 and pip" --tags coding,debug
Saved: py-help v2 — 45/100 (weak)
$ promptsmith rename py-help python-help
Renamed: py-help → python-help — 2 version(s) (v1, v2) moved.
$ promptsmith library python-help
python-help — 2 version(s)

  ver score grade     saved
  v1   37/100 (weak    ) 2026-10-28
       "help me with python"
  v2   45/100 (weak    ) 2026-10-28
       "help me with python 3 and pip"
```

Same version numbers, same scores, same tags — a rename is a label
change, not a new version, so nothing is re-scored. Two refusals, both
honest with exit 1: an unknown old name, and a new name that already
exists (renaming onto it would merge two histories into one, and merged
histories lie about which versions belong to which prompt). Score
history is untouched — it is keyed by prompt text, not by library name.

## Prune the library

Real output — `refresh` grows the library, and nothing ever trimmed it
back. Prune keeps the best versions and drops the rest; the versions
left behind keep their numbers:

```
$ promptsmith save py-help "help me with python" --tags coding,debug
Saved: py-help v1 — 37/100 (weak)
$ promptsmith save py-help "help me with python 3 and pip" --tags coding,debug
Saved: py-help v2 — 45/100 (weak)
$ promptsmith save py-help "help me write an essay about climate change" --improve --tags writing
Saved: py-help v3 — 92/100 (excellent)
Improved version saved too: 37/100 → 92/100.
$ promptsmith prune --dry-run
Library prune — 1 name(s), 1 version(s) dropped (dry run — nothing deleted)

  name                             kept      dropped
  py-help                        v2, v3           v1

History: dropped 0 record(s) older than 30 day(s), 1 kept (dry run — nothing deleted).
$ promptsmith prune
Library prune — 1 name(s), 1 version(s) dropped

  name                             kept      dropped
  py-help                        v2, v3           v1

History: dropped 0 record(s) older than 30 day(s), 1 kept.
$ promptsmith library py-help
py-help — 2 version(s)

  ver score grade     saved
  v2   45/100 (weak    ) 2026-11-15
       "help me with python 3 and pip"
  v3   92/100 (excellent) 2026-11-15
       "help me write an essay about climate change"
       → improved: "You are a professional writer with a clear, natural voice.

Task…"
```

`--keep N` sets how many best versions survive per name (default 2,
`--keep 1` keeps just the best); `--history-days N` sets the history
cutoff (default 30). A tie on score goes to the latest version — the
fresher text at the same score wins. A history record with a missing or
unparseable timestamp is never deleted: prune drops only what it can
date. `--library-only` and `--history-only` scope the run to one half;
`--dry-run` shows the table and deletes nothing. Bad flags are refused
with an honest message and exit 1.

## Audit the library

Real output — `check` guards regressions, but four kinds of mess never
regress a score: the same prompt saved under two names, a keeper whose
best version is still weak, a name with no tags, and a prompt never run
through `--improve`. Audit finds all four and prints the fix for each:

```
$ promptsmith save py-help "help me with python" --tags coding,debug
Saved: py-help v1 — 37/100 (weak)
$ promptsmith save py-help-copy "help me with python"
Saved: py-help-copy v1 — 37/100 (weak)
$ promptsmith save essay-help "help me write an essay about climate change" --improve --tags writing
Saved: essay-help v1 — 92/100 (excellent)
Improved version saved too: 37/100 → 92/100.
$ promptsmith audit

Library audit — 3 name(s), 3 version(s), 6 issue(s)

  Duplicates — same prompt saved under two names:
    py-help, py-help-copy (2 versions)
      "help me with python"
      Fix: keep one name — `promptsmith delete py-help-copy`

  Weak keepers — best version below 50/100:
    py-help                  best  37/100 (1 version(s))
    py-help-copy             best  37/100 (1 version(s))
      Fix: `promptsmith improve "..."`, then `save` the rebuild.

  Untagged — no tag on any version:
    py-help-copy             (1 version(s))
      Fix: re-save the keeper with `--tags a,b`.

  Never improved — no version saved via --improve:
    py-help                  (1 version(s))
    py-help-copy             (1 version(s))
      Fix: `promptsmith save NAME "..." --improve`.
```

Duplicate detection compares the keeper text (the improved version when
one was saved with `--improve`, otherwise the prompt itself), ignoring
case and extra whitespace — the same prompt written two ways still
counts as one. `--weak N` moves the bar for weak keepers (default 50,
the rubric's weak/okay line); `--fail` exits 1 when anything is found,
so CI can block a messy library the same way `check --fail-on-regression`
blocks a regressed one. A clean library prints "Library looks healthy"
and exits 0.

## Doctor the folder

Real output — `audit` checks what the library *contains*; `doctor`
checks the files that *hold* it. A half-written line from a killed
process, a record missing its score, a random file dropped into
`.promptsmith` — the loaders skip bad lines silently, so `doctor`
names every one:

```
$ promptsmith doctor

Folder check — .promptsmith

  file           lines valid corrupt incomplete
  history.jsonl      2     1       1          0
    line 2: not valid JSON
  library.jsonl      2     1       0          1
    line 2: record is missing a required field

  Stray files — not part of the data folder:
    notes.txt
    Fix: move or delete them yourself — doctor never deletes files.

  3 issue(s) — re-run with --fix to drop the bad lines (a .bak backup is written first).
```

`--fix` drops the bad lines (blank lines go too) and writes a `.bak`
backup of each repaired file first — the original is never lost.
Healthy files are left untouched, and stray files are only named,
never deleted. `--fail` exits 1 when anything is still wrong after
any repair, so CI can block a damaged folder the same way
`audit --fail` blocks a messy library. A missing folder gets an
honest one-liner; a clean folder prints "Folder looks healthy".

## Skill-enhance

Real output — a real skill file (the Roast Room gate skill, 55/100 before)
scored part by part, then rewritten. The rewrite never invents content:
the missing frontmatter becomes a marked TODO placeholder, and the broken
file references the skill mentions (paths from another folder) are only
flagged, never fixed or hidden:

```
$ promptsmith skill-enhance weak-skill.md --dry-run

Skill enhance — weak-skill.md

  frontmatter  ░░░░░░░░░░   0/100 → 90
  instructions ██████████ 100/100
  examples     ░░░░░░░░░░   0/100 → 75
  workflow     ██████████ 100/100
  references   ░░░░░░░░░░   0/100
  constraints  ██████████ 100/100

Skill score: 55 → 84  (+29) (okay → good)

What changed:
  • Frontmatter: added --- block (name + description placeholder) — the skill would not load without it.
  • Examples: added an Example section template — fill in one real input → output pair.

Dry run — nothing written. Re-run without --dry-run to write the enhanced skill.
```

By default the enhanced skill goes to `weak-skill.enhanced.md` and the
original is never touched. `--in-place` overwrites the original only after
writing a `.bak` backup of it, the same safety rule `doctor --fix` uses.
`--output FILE` picks the destination. `--fail` exits 1 when the BEFORE
score is below 70, so CI can block a weak skill the same way
`audit --fail` blocks a messy library. File references are checked
relative to the skill file's own folder; a skill that references another
folder's paths will see those flagged — fix the path or move the skill,
the enhancer never guesses.

### Batch: a whole folder of skills at once

Skill collections ship as folders of `<name>/SKILL.md` files — pass the
folder instead of a file and every skill in it is scored and enhanced in
one pass. Real output, three skills (one excellent, one weak, one
stubborn — 20 vague lines the rewriter cannot safely fix plus four
missing file references):

```
$ promptsmith skill-enhance skills/

Skill enhance — batch — skills/ (3 skills)

  skill               before  after  gain  changes
  py-helper/SKILL.md     100    100    +0  0
  stubborn/SKILL.md        9     68   +59  4
  weak-one/SKILL.md       15     84   +69  5

Folder average: 41 → 84  (+128 total)

Weakest: stubborn/SKILL.md (68/100)
Best:    py-helper/SKILL.md (100/100)

Still below 70: stubborn/SKILL.md

Dry run — nothing written. Re-run with --write to save the enhanced skills, or --in-place to replace the originals (a .bak backup is written first).
```

The batch report is a dry run by default — nothing is written.
`--write` saves each enhanced skill as `SKILL.enhanced.md` next to its
original; `--in-place` replaces the originals, one `.bak` backup per
skill. `--shallow` only takes the folder's own `SKILL.md`, not the ones
in subfolders, and `--fail` exits 1 when any skill's AFTER score is still
below 70 — the stubborn one above would fail CI even after enhancement,
which is the honest result: its vague lines and missing references need
a human, not a rewriter. With no path at all, `skill-enhance` enhances
`SKILL.md` in the current folder, or batches the folder when skill
folders live there instead. `--json` prints the batch as
machine-readable JSON (per-skill scores, averages, weakest/best, the
files still below 70) for dashboards.

## Skill self-check

The tool grades the skill it exports, on the same rubric — dogfooding,
not a claim. Real output:

```
$ promptsmith skill --check

Skill self-check — the skill this tool exports, scored on the skill-enhance rubric

  frontmatter  ██████████ 100/100
  instructions ██████████ 100/100
  examples     ██████████ 100/100
  workflow     ██████████ 100/100
  references   ██████████ 100/100
  constraints  ██████████ 100/100

Skill score: 100  (excellent)

No findings — the exported skill passes every part.
```

It was not 100 on the first run of the check: the worked example had no
explicit input → output pair (examples 65/100), and the workflow text
named two file paths that do not exist next to an installed skill
(`.promptsmith/history.jsonl`, `<file>.enhanced.md` — references 50/100).
Both were fixed in the skill itself — the example now labels its Input
and Output, and the paths are described as runtime files in the project
folder instead of named as files — and the check now passes every part.
`skill --enhance` prints (or, with `--out`, installs) the
skill-enhancer's rewrite of the exported skill; a skill already at full
marks comes back unchanged, gain 0. `--fail` exits 1 when the score is
below 70, so CI can block a regressed skill the same way `audit --fail`
blocks a messy library, and `--json` prints the report for dashboards.

### Check a whole folder at once

`skill-enhance` rewrites; `skill --check` only grades — pass it a folder
and it scores every skill in it on the same 6-part rubric, read-only,
nothing written. That is the CI gate for a skills collection: the folder
ships only when every skill clears 70. Real output, the same three skills
as the batch section above (one excellent, one weak, one stubborn):

```
$ promptsmith skill --check skills/

Skill check — skills/ (3 skills)

  skill               score  grade     weakest
  py-helper/SKILL.md    100  excellent —
  stubborn/SKILL.md       9  weak      frontmatter
  weak-one/SKILL.md      15  weak      frontmatter

Folder average: 41  (good line: 70)

Weakest: stubborn/SKILL.md (9/100)
Best:    py-helper/SKILL.md (100/100)

Below 70: stubborn/SKILL.md, weak-one/SKILL.md
```

A single file gets its part scores instead of the table — the same bars
`skill --check` prints for the exported skill, with the findings that
name the fix. `--shallow` only takes the folder's own `SKILL.md`,
`--fail` exits 1 when any checked skill is below 70 (the two weak ones
above would fail CI before any rewrite is attempted), and `--json`
prints the whole report — per-skill scores, part breakdowns, findings,
weakest part — for dashboards.

### Gate a skills folder in CI

70 is the default line, not a rule — pin your own. `--min-score N`
moves the line for one run; a gate config pins it for the whole team.
`skill-gate.json` is plain JSON — a minimum score, the folders to
check, whether to stay shallow, and the installed copies to keep
fresh:

```json
{"min_score": 80, "paths": ["skills/"], "shallow": false,
 "drift": ["skills/promptsmith/SKILL.md"]}
```
```bash
promptsmith skill --check --config skill-gate.json
```

Real output, the same three skills as the folder section above, with
the line raised to 80:

```
$ promptsmith skill --check --config skill-gate.json

Skill check — skills/ (3 skills)

  skill               score  grade     weakest
  py-helper/SKILL.md    100  excellent —
  stubborn/SKILL.md       9  weak      frontmatter
  weak-one/SKILL.md      15  weak      frontmatter

Folder average: 41  (good line: 80)

Weakest: stubborn/SKILL.md (9/100)
Best:    py-helper/SKILL.md (100/100)

Below 80: stubborn/SKILL.md, weak-one/SKILL.md

Gate verdict: FAIL  (every skill at or above 80)
```

Add `--fail` and the run exits 1 on a FAIL — that is the whole CI
contract: one command, one config, every push. A config that lists a
folder that no longer exists warns and grades the rest instead of
crashing, and a malformed config fails loudly instead of silently
gating at the wrong line. The CLI line always wins over the config's,
so a stricter run is one flag away (`--min-score 90`).

`skill --gate` prints the automation that enforces the config — a
GitHub Actions workflow that runs the check on every push or PR that
touches a `SKILL.md`, plus a pre-commit hook that blocks the commit
when a staged skill scores below the line. Copy the workflow to
`.github/workflows/skill-gate.yml`, the hook to `.git/hooks/pre-commit`
(`chmod +x` it), and the gate runs itself from then on. When the
config lists installed copies under `drift`, the printed workflow and
hook each gain a `skill --diff <path> --fail` step for every copy, so
a stale vendored skill blocks the run the same way a weak one does.
No config is needed for the common case: leave `drift` unpinned and
the printed automation guards the copy `skill --out skills/` installs
by default — real lines from `promptsmith skill --gate`, no config:

```
      - run: promptsmith skill --check skills/ --fail --min-score 70 --annotations
      - run: promptsmith skill --diff skills/promptsmith/SKILL.md --fail
  promptsmith skill --diff skills/promptsmith/SKILL.md --fail || exit 1
```

Guard extra copies without writing a config at all: repeat
`--drift PATH` on `skill --gate` and each copy joins the default in
the printed workflow and hook (deduplicated; with a config, extras
append to its pinned list). Real lines from
`promptsmith skill --gate --drift vendor/promptsmith/SKILL.md`:

```
      - run: promptsmith skill --diff skills/promptsmith/SKILL.md --fail
      - run: promptsmith skill --diff vendor/promptsmith/SKILL.md --fail
```

The same flag runs the check locally, right now: repeat
`--drift PATH` on `skill --check` and each named copy is diffed
against the fresh export alongside the grading — no config needed,
and with a config the copies append to its pinned list. Real output
— the exported skill scores 100/100, the vendored copy is at 1.40.0:

```
$ promptsmith skill --check --drift vendor/SKILL.md

Skill score: 100  (excellent)

No findings — the exported skill passes every part.


Skill drift — vendor/SKILL.md

  Installed version: 1.40.0
  Current version:   1.52.0

Drifted — reinstall with `promptsmith skill --out DIR` to bring the installed copy up to date.
```

Add `--fail` and a stale copy exits 1 the same way a weak skill
does — so the check you run by hand and the gate CI runs guard
exactly the same copies.

Pin `"drift": []` in the config, or pass `--no-drift`, to print the
automation without that step. Paths with spaces are shell-quoted in
the printed automation, so the pasted workflow and hook run as
written. The default lives only in the printed
workflow and hook, where you review it before copying it in —
`skill --check --config` still diffs exactly the copies your config
lists, never a surprise extra.

A score gate alone cannot catch a stale install — a copy installed at
1.40.0 still scores 100/100 on the rubric, because the rubric grades
the text, not its age. The drift check is what catches it. Real
output — the folder above scores 100/100, the vendored copy is at
1.40.0:

```
$ promptsmith skill --check --config skill-gate.json

Skill drift — skills/promptsmith/SKILL.md

  Installed version: 1.40.0
  Current version:   1.52.0

Drifted — reinstall with `promptsmith skill --out DIR` to bring the installed copy up to date.

Drifted: skills/promptsmith/SKILL.md
Gate verdict: FAIL  (every skill at or above 80)
```

Add `--fail` and the run exits 1 on a FAIL — the same contract covers
both halves of the gate: weak skills and stale installs. A listed
copy that cannot be read (moved or deleted) fails the gate too, with
its error named, instead of silently passing as current. Under
`--json` the drift report joins the payload under the `"drift"` key —
per-copy results plus the verdict — so dashboards see both halves.

Or run the whole printed gate locally in one command —
`skill --gate --check` grades the config folders and diffs every
guarded copy (default, config, or `--drift`), with a
`Gate: PASS/FAIL` verdict and exit 1 on a weak skill or a stale or
missing copy. Add `--fix` and stale or missing copies are
re-exported in place first, then the gate re-runs — add
`--dry-run` to preview that repair before it touches disk, and
`--backup` to keep each existing copy the fix overwrites beside
it as `<path>.bak` first (the same naming `skill-enhance
--in-place` uses), so hand edits to a vendored copy survive the
repair. Real output, a vendored copy left behind:

```
$ promptsmith skill --gate --check --fix --backup --dry-run
  skills/promptsmith/SKILL.md: would re-export (was stale or missing)
  skills/promptsmith/SKILL.md.bak: would keep the previous copy here
Dry run — nothing written. Re-run without --dry-run to apply the fix.
  skills/promptsmith/SKILL.md: drifted (installed 1.51.0, current 1.52.0, 1 section(s) differ)
Gate: FAIL
$ promptsmith skill --gate --check --fix --backup
  skills/promptsmith/SKILL.md: re-exported (was stale or missing)
  skills/promptsmith/SKILL.md.bak: previous copy kept here
  skills/promptsmith/SKILL.md: in sync (1.52.0)
Gate: PASS
```

In-sync copies are untouched, a missing copy gets no backup
(there is nothing to keep), a backup that cannot be written
leaves the original alone and is named in `fix_errors` instead
of crashing, and plain `--check` stays read-only — `--fix` only
works with `--gate --check`, and `--dry-run` / `--backup` only
ride on that fix. Under `--json` the kept backups join the
payload as `backups` (preview: `would_backup`).

Changed your mind about the repair? `--restore` undoes it — each
guarded copy is put back byte-for-byte from its `<path>.bak`
(kept, not deleted, so the undo can be repeated or inspected),
then the gate re-runs and reports the restored state honestly:
a restored hand edit usually drifts again, so the verdict is
FAIL and the exit code is 1 until you fix it for real. Real
output, continuing the repair above:

```
$ promptsmith skill --gate --check --restore --dry-run
  skills/promptsmith/SKILL.md: would restore from skills/promptsmith/SKILL.md.bak
Dry run — nothing written. Re-run without --dry-run to apply the restore.
  skills/promptsmith/SKILL.md: in sync (1.52.0)
Gate: PASS
$ promptsmith skill --gate --check --restore
  skills/promptsmith/SKILL.md: restored from skills/promptsmith/SKILL.md.bak
  skills/promptsmith/SKILL.md: drifted (installed 1.51.0, current 1.52.0, 0 section(s) differ)
Gate: FAIL
```

A copy already identical to its `.bak` is untouched, a missing
`.bak` is named in `restore_errors` (exit 1, never a crash), and
`--restore` refuses to combine with `--fix` / `--backup` —
restore first, review the verdict, then fix again if you still
want the fresh export. Under `--json` the restored copies join
the payload as `restored` (preview: `would_restore`).

### Skill drift check

A skill is installed once and then goes stale as the tool moves on —
new sections land, old ones are dropped, the rubric tightens, and the
agent keeps following the old copy. The exported skill carries a
`version:` stamp in its frontmatter, and `skill --diff` compares an
installed copy against the fresh export, section by section, so the
drift is named instead of guessed. Real output — a copy installed at
1.40.0, missing the Rebuild recipe section the export gained since:

```
$ promptsmith skill --diff skills/stale/SKILL.md

Skill drift — skills/stale/SKILL.md

  Installed version: 1.40.0
  Current version:   1.52.0

  + added section: Rebuild recipe

Drifted — reinstall with `promptsmith skill --out DIR` to bring the installed copy up to date.
```

`+` is a section the fresh export gained since the install, `-` one
it dropped, `~` one whose text changed. A version stamp behind the
current one is drift on its own, even when every section still
matches — and a copy with no stamp at all (installed before the stamp
existed) drifts too, honestly, instead of passing as current. Add
`--fail` and the run exits 1 when the installed copy drifted, so CI
blocks on a stale skill the same way it blocks on a weak one; `--json`
prints the same report — installed and current versions, drifted flag,
the three section lists — for dashboards. Nothing is written: the fix
is a reinstall (`skill --out DIR`), which overwrites the stale copy
with the fresh export.

### Annotations on the pull request

A failing gate tells you *that* a skill is weak; `--annotations` tells
you *where*, inline on the PR. One `::warning`/`::error` line per
finding, on the skill file it belongs to — a skill below the pass line
is an `::error`, one above it but still imperfect is a `::warning`, a
skill at 100/100 prints nothing. It works on a file, a folder, or a
whole config (`--config skill-gate.json --annotations`), and with
`--json` the lines go in the payload's `"annotations"` key instead of
stdout, so dashboards still get pure JSON. The workflow `skill --gate`
prints already passes `--annotations`, so a gated repo gets this
without any extra step.

Real output — the weak skill from the folder above, checked alone
against a line of 80 (first 3 of its 11 annotation lines; the rest
follow the same shape, one per finding):

```
$ promptsmith skill --check skills/weak-one/SKILL.md --annotations --min-score 80
...
::error file=skills/weak-one/SKILL.md,title=promptsmith%3A SKILL.md 15/100 (weak) — weakest%3A frontmatter::No frontmatter — the skill will not load in Claude Code. Add a --- block with name + description.
::error file=skills/weak-one/SKILL.md,title=promptsmith%3A SKILL.md 15/100 (weak) — weakest%3A frontmatter::Instructions have no numbered steps or imperative lines — write what to do as steps.
::error file=skills/weak-one/SKILL.md,title=promptsmith%3A SKILL.md 15/100 (weak) — weakest%3A frontmatter::Vague line 3: 'Be helpful and do your best.' — say what to do instead.
```

No `line=` is printed on purpose: the rubric's "Vague line N" counts
lines in the skill body (after the frontmatter block), not lines in
the file, so a line number here would point at the wrong line. GitHub
still attaches the annotation to the file, which is the part a
reviewer needs.

### Markdown summary for the pull request

Annotations tell you *where*; `--summary` tells you *what*, in one
place a reviewer can read without opening the run log. It prints the
check as Markdown: a verdict line, a score table (weakest first), and
the below-line skills with their top three findings each — the rest
are counted, not hidden ("...and 8 more findings"). It works on a
file, a folder, or a whole config (`--config skill-gate.json
--summary`), and with `--json` the Markdown goes in the payload's
`"summary"` key instead of stdout, so dashboards still get pure
JSON. The workflow `skill --gate` prints appends the same Markdown
to the run summary (`>> $GITHUB_STEP_SUMMARY`, `if: always()` so it
posts even when the gate fails the run).

Real output — the same three-skill folder as the gate section above,
checked at a line of 80 (the terminal table above it is the normal
`--check` output; the summary follows it):

```
$ promptsmith skill --check skills/ --summary --min-score 80
...
## PromptSmith skill check — skills/

**Verdict: FAIL** — pass line 80/100 — folder average 41/100, 2 of 3 skills below the line.

| skill | score | grade | weakest |
| --- | ---: | --- | --- |
| stubborn/SKILL.md | 9 | weak | frontmatter |
| weak-one/SKILL.md | 15 | weak | frontmatter |
| py-helper/SKILL.md | 100 | excellent | — |

### Below the line

- **stubborn/SKILL.md** — 9/100 (weak), weakest: frontmatter
  - No frontmatter — the skill will not load in Claude Code. Add a --- block with name + description.
  - Instructions have no numbered steps or imperative lines — write what to do as steps.
  - Vague line 3: 'Use your judgment as needed.' — say what to do instead.
  - ...and 28 more findings
- **weak-one/SKILL.md** — 15/100 (weak), weakest: frontmatter
  - No frontmatter — the skill will not load in Claude Code. Add a --- block with name + description.
  - Instructions have no numbered steps or imperative lines — write what to do as steps.
  - Vague line 3: 'Be helpful and do your best.' — say what to do instead.
  - ...and 8 more findings

_Generated by `promptsmith skill --check` — fix with `promptsmith skill-enhance`._
```

A skill at 100/100 lists no findings in the summary — there is
nothing to fix. (`--summary` without `--check`, with `--gate`, or on
the exported self-check exits 1 with a plain message, the same rule
`--annotations` follows.)

### SARIF report for code scanning

Annotations tell you *where* on the PR and `--summary` tells you
*what* in the PR body — but neither puts the findings where a
reviewer triages code quality. `--sarif` prints the same check as a
SARIF 2.1.0 report: one rule per rubric part (frontmatter,
instructions, examples, workflow, references, constraints), one
result per finding, with the level taken from the finding's part
score — below the pass line is an `error`, below 90 a `warning`,
the rest a `note`. It works on a file, a folder, or a whole config
(`--config skill-gate.json --sarif`), and with `--json` the document
goes in the payload's `"sarif"` key instead of stdout, so dashboards
still get pure JSON. Upload it and every finding shows as a
code-scanning alert on the skill file it belongs to. The workflow
`skill --gate` prints already does this:

```
      - run: promptsmith skill --check skills/ --sarif --min-score 80 > promptsmith-sarif.json
        if: always()
      - uses: github/codeql-action/upload-sarif@v3
        if: always()
        with:
          sarif_file: promptsmith-sarif.json
```

`--sarif` owns stdout: without `--json` it prints ONLY the SARIF
document, no grade table — the table would corrupt the file the
scanner reads. Combine it with `--annotations` or `--summary` only
under `--json`, where all three live in the payload.

Real output — the first result of the report for the same weak skill,
checked at a line of 80 (the full document carries 6 rules and 11
results; the 100/100 skill contributes none):

```json
{
  "ruleId": "promptsmith-frontmatter",
  "level": "error",
  "message": {
    "text": "No frontmatter \u2014 the skill will not load in Claude Code. Add a --- block with name + description."
  },
  "locations": [
    {
      "physicalLocation": {
        "artifactLocation": {
          "uri": "skills/weak-one/SKILL.md"
        }
      }
    }
  ]
}
```

No line number is reported on purpose: the rubric's "Vague line N"
numbers count lines in the skill body (after the frontmatter block),
not lines in the file, so a line number here would point at the wrong
line — the finding still lands on the right file, which is the part
code scanning needs. A skill at 100/100 produces no results.
(`--sarif` without `--check`, with `--gate`, or on the exported
self-check exits 1 with a plain message, the same rule
`--annotations` follows.)

### JUnit XML report for CI test viewers

SARIF puts the findings in code scanning — but no report puts them
where a CI test viewer shows them, as test cases. `--junit` prints
the same check as a JUnit XML report: one test suite per skill file
(named after the file), one test case per rubric part (frontmatter,
instructions, examples, workflow, references, constraints), one
`<failure>` per finding on that part's test case — the failure's
message and text are the finding itself, typed
`promptsmith-<part>`. It works on a file, a folder, or a whole
config (`--config skill-gate.json --junit`), and with `--json` the
document goes in the payload's `"junit"` key instead of stdout, so
dashboards still get pure JSON. Publish it and every finding shows
as a failed test in the PR check, with the skill file as the suite
and the rubric part as the test case. The workflow `skill --gate`
prints already does this:

```
      - run: promptsmith skill --check skills/ --junit --min-score 80 > promptsmith-junit.xml
        if: always()
      - uses: mikepenz/action-junit-report@v6
        if: always()
        with:
          report_paths: 'promptsmith-junit.xml'
```

The publish step needs `checks: write` permission on the workflow
(or `annotate_only: true` for forks and read-only tokens).

`--junit` owns stdout: without `--json` it prints ONLY the XML
document, no grade table — the table would corrupt the file the
report action reads. Combine it with `--annotations`, `--summary`
or `--sarif` only under `--json`, where all of them live in the
payload.

Real output — the frontmatter test case of the report for the same
weak skill, checked at a line of 80 (the full document carries 6
test cases and 11 failures; the 100/100 skill contributes none):

```xml
<testsuite name="skills/weak-one/SKILL.md" tests="6" failures="6" errors="0" skipped="0">
  <testcase classname="skills/weak-one/SKILL.md" name="frontmatter">
    <failure message="No frontmatter — the skill will not load in Claude Code. Add a --- block with name + description." type="promptsmith-frontmatter">No frontmatter — the skill will not load in Claude Code. Add a --- block with name + description.</failure>
  </testcase>
```

The suite's `failures` counts the parts that failed (test cases with
a failure), not the findings — that is the JUnit convention; all
eleven findings are in the failure elements. No line number is
reported on purpose: the rubric's "Vague line N" numbers count
lines in the skill body (after the frontmatter block), not lines in
the file, so a line number here would point at the wrong line — the
finding still lands on the right file, which is the part a test
viewer needs. A skill at 100/100 is a suite of six passes.
(`--junit` without `--check`, with `--gate`, or on the exported
self-check exits 1 with a plain message, the same rule
`--annotations` follows.)

## Agent skill export

Coding agents (Claude Code, Codex, Cursor) can use PromptSmith's rubric
directly — no CLI calls needed:

```bash
# print the skill, or write it to a skills folder:
promptsmith skill
promptsmith skill --out ~/.claude/skills
```

This writes `~/.claude/skills/promptsmith/SKILL.md`: the 5-check rubric
(clarity, context, specificity, format, guardrails — 20 points each), all 8
intent roles with their formats, **the improvement loop** (score → rebuild →
prove the margin → keep versions → track trends, with the CLI commands each
step maps to), and a real worked example. The skill is generated from the
actual code — the example is produced by a real `improve()` call at render
time — so it always matches the current version, nothing to keep in sync by
hand.

Real `promptsmith skill` output (excerpt):

```markdown
## Worked example (real output)

Input: "help me write an essay about climate change"

Output: scored 37/100 (weak) → improved 92/100 (excellent), margin +55 points,
intent `write` (confidence 0.69).

Biggest gains: context +17, format +16, specificity +15.
```

## Demo

![PromptSmith terminal demo](assets/demo.svg)

Real output, copied from the terminal — no mockups:

```
$ promptsmith score "help me with python"

Prompt score: 37/100 (weak)

  clarity      ██████████  20/20
  context      █░░░░░░░░░   3/20
  specificity  ██░░░░░░░░   5/20
  format       ██░░░░░░░░   4/20
  guardrails   ██░░░░░░░░   5/20

How to improve:
  • Too short to carry context. Add 2-3 sentences of background.
  • Be specific: names, numbers, versions, examples of what 'good' looks like.
  • Say what the answer should look like: bullets, table, code, steps…
  • Add one guardrail: tone, length limit, or 'say when unsure'.
```

```
$ promptsmith enhance "help me with python"

Detected intent: code (confidence 0.38)
Score: 37 → 92  (+55)

— Enhanced prompt (copy everything below) —

You are a senior software engineer who writes clean, well-commented code.

Task: help me with python

Context: (add 2-3 sentences of background here — who this is for, what you've tried)

Requirements:
- Handle edge cases
- Add brief comments on the tricky parts

Output format: Provide the code first, then a short explanation of how it works.
Guardrails: if you are unsure about something, say so instead of guessing.
```

More pairs in [`examples/before_after.md`](examples/before_after.md).

## How the scoring works

| Check (20 pts each) | What it looks for |
|---|---|
| Clarity | Opens with a clear action verb (write, explain, analyze…) |
| Context | Enough background — who, what, what you've tried |
| Specificity | Concrete details: names, numbers, versions |
| Format | Says what the answer should look like (bullets, table, code…) |
| Guardrails | Tone, length limits, "say when unsure" |

## Architecture

```
                        +------------------+
                        |      cli.py      |  argparse: score / enhance / batch /
                        +--------+---------+    templates / interactive /
                                 |                skill / compare / diff / report /
                                                  stats / improve / save / library /
                                                  rollback / search / tokens / cost /
                                                  check / export / import / init /
                                                  delete / rename / refresh / prune
            +--------------------+--------------------+
            |                    |                    |
     +------v------+      +------v------+      +------v------+
     | classifier  |      |   scorer    |      |  enhancer   |
     | Naive Bayes |      | 5-check     |      | intent ->   |
     | from scratch|      | rubric 0-100|      | role, reqs, |
     +------+------+      +------+------+      | format,     |
            |                    |             | guardrails  |
   training_prompts.json         |             +------+------+
   (94 labeled prompts,          +----> before/after scores -+
    8 intents)              compare reuses the scorer for A vs B
```

Design decisions, stated plainly:

- **From-scratch Naive Bayes instead of sklearn** — the math is ~60 lines and fully auditable, and it keeps the tool at zero dependencies. For 8 intents and 94 examples, a hand-rolled classifier is the right-sized tool, not a shortcut.
- **Low-confidence fallback instead of confident wrong guesses** — when intent confidence drops below 0.35, the enhancer uses the generic `chat` role rather than the top guess. A wrong role and format actively harms the output; an honest generic one doesn't.
- **Zero dependencies as a hard constraint** — the audience is students on free tiers. `pip install` should never pull a dependency tree, and the tool must run offline.
- **Rule-based scorer, not an LLM judge** — deterministic, instant, explainable. The point is teaching prompt craft, so the feedback must be inspectable. The honest cost of this choice is in Limitations below.
- **Enhancement by gap-filling, not rewriting** — the enhancer wraps *your* task text with a role, requirements, format and guardrails instead of replacing your intent. Your words stay yours.

## Limitations

Honest ones, verified against the code:

- **English only.** The tokenizer keeps `[a-z]+` and every scoring keyword list is English. Non-English prompts will score badly and misclassify — that's the tool's boundary, not yours.
- **Tiny training set.** 94 labeled prompts across 8 intents (10–16 per intent). Holdout accuracy (last example per intent, retrained) is 6/8 — both misses were low-confidence guesses, exactly the case the 0.35 fallback now catches by using the generic `chat` role. Unusual prompts will still misclassify; that's the tool's boundary, not yours.
- **Scores are heuristic, not measured.** The rubric is a hand-written checklist. The "37 → 92" gain is computed by the *same* scorer that shaped the enhancement — self-reported progress, not an independent measurement of answer quality.
- **No model calls, ever.** PromptSmith never talks to an LLM, so it can't verify that an enhanced prompt actually gets better answers. That final check is yours.
- **Terminal needed for two modes.** `interactive` and `templates --show` read from `input()` — they need a real terminal, not a pipe.

## Project structure

```
promptsmith/
├── .github/
│   └── workflows/
│       └── ci.yml           # tests on Python 3.10 / 3.11 / 3.12
│                            # (add by hand — GitHub Apps can't push workflow files)
├── promptsmith/
│   ├── __init__.py        # public API
│   ├── __main__.py        # `python -m promptsmith`
│   ├── cli.py             # argparse CLI (score/enhance/batch/templates/interactive/skill/skill-enhance/compare/diff/report/stats/improve/save/library/rollback/search/tokens/cost/check/audit/doctor/export/init/import/delete/rename/refresh/prune/lint)
│   ├── audit.py           # `promptsmith audit` — duplicates, weak keepers, untagged and never-improved prompts
│   ├── doctor.py          # `promptsmith doctor` — folder integrity: corrupt/incomplete lines, stray files, --fix with .bak backup
│   ├── check.py           # `promptsmith check` — re-score the library, flag regressions
│   ├── lint.py            # `promptsmith lint` — score prompt files in a repo, exit 1 below --min (CI gate)
│   ├── refresh.py         # `promptsmith refresh` — re-improve every saved prompt, save better rebuilds as new versions
│   ├── prune.py           # `promptsmith prune` — keep the best N versions per name, drop old history (undatable records never deleted)
│   ├── cost.py            # `promptsmith cost` — offline API cost estimates (11-model price snapshot)
│   ├── diff.py            # `promptsmith diff` + `--diff` — word-level change diffs, stdlib difflib
│   ├── export.py          # `promptsmith export` — library to Markdown/JSON
│   ├── init.py            # `promptsmith init` — project folder with demo seeds + PROMPTS.md cheatsheet
│   ├── importing.py       # `promptsmith import` — shared JSON export back into the library (scores kept, duplicates skipped)
│   ├── tokens.py          # offline token estimation + context-window share
│   ├── classifier.py      # Naive Bayes intent classifier, from scratch (+0.35 fallback)
│   ├── compare.py         # `promptsmith compare` — head-to-head, per-check deltas
│   ├── enhancer.py        # enhancement pipeline (role → structure → guardrails)
│   ├── history.py         # `score/compare/batch --log` + `promptsmith report` — score history & trends
│   ├── improve.py         # `promptsmith improve` — score, enhance, re-score in one step
│   ├── library.py         # `promptsmith save` + `promptsmith library` — versioned prompt library
│   ├── rollback.py        # `promptsmith rollback` — restore any saved version as a new version
│   ├── search.py          # `promptsmith search` — find saved prompts by word or tag
│   ├── delete.py          # `promptsmith delete` — remove a prompt or one version (numbers never renumbered)
│   ├── rename.py          # `promptsmith rename` — rename a saved prompt, every version moves (never merged onto an existing name)
│   ├── scorer.py          # 5-check rubric, 0-100
│   ├── skills.py          # `promptsmith skill` — renders an installable agent skill (rubric + improvement loop) with a `version:` stamp in the frontmatter; `--check` grades the export on the skill-enhance rubric, `--enhance` rewrites it, `--diff` compares an installed copy against the fresh export (added/removed/changed sections + version stamp)
│   ├── skill_enhance.py   # `promptsmith skill-enhance` — score + rewrite a SKILL.md part by part (frontmatter, instructions, examples, workflow, references, constraints); default writes .enhanced.md, --in-place after .bak backup
│   ├── batch_skill.py     # `promptsmith skill-enhance <folder>` — score + enhance every <name>/SKILL.md under a folder (dry-run report by default, --write / --in-place, --shallow, --fail on any AFTER below 70)
│   ├── skill_check.py     # `promptsmith skill --check <path>` — grade one SKILL.md or a whole folder on the 6-part rubric, read-only (--shallow, --fail on any below 70)
│   ├── skill_gate.py      # `promptsmith skill --check --config` + `--gate` — pin the pass line in a JSON gate config (min_score, paths, shallow, drift), `--min-score` to move it on the CLI, `--gate` prints the GitHub Actions workflow + pre-commit hook that enforce it, the config's `drift` list is diffed against the fresh export so a stale vendored skill fails the gate, and unpinned drift guards the default installed copy in the printed automation (`--no-drift` opts out)
│   ├── annotations.py     # `promptsmith skill --check --annotations` — one GitHub ::warning/::error line per finding (error below the pass line, warning above it, nothing at 100/100); --json puts them in the payload's "annotations" key
│   ├── summary.py         # `promptsmith skill --check --summary` — the same check as Markdown (verdict, score table weakest-first, below-line skills with top 3 findings); --json puts it in the payload's "summary" key; the `skill --gate` workflow appends it to the run summary
│   ├── sarif.py           # `promptsmith skill --check --sarif` — the same check as a SARIF 2.1.0 report (one rule per rubric part, one result per finding, level from the part score vs the pass line, no line numbers — see the module docstring); --json puts it in the payload's "sarif" key; the `skill --gate` workflow uploads it with codeql-action/upload-sarif
│   ├── junit.py           # `promptsmith skill --check --junit` — the same check as a JUnit XML report (one testsuite per skill file, one testcase per rubric part, one <failure> per finding; failures counts parts, not findings — see the module docstring); --json puts it in the payload's "junit" key; the `skill --gate` workflow publishes it with mikepenz/action-junit-report
│   ├── stats.py           # `promptsmith stats` — project totals across history + library
│   ├── templates.py       # 8 ready-made templates
│   └── data/
│       └── training_prompts.json  # labeled set (94 prompts, 8 intents)
├── tests/
│   └── test_promptsmith.py  # 671 unit tests (scorer, classifier, enhancer, CLI, batch, packaging, skill, compare, diff, history, improve, library, tokens, cost, check, export, init, import, stats, rollback, search, delete, rename, duplicate-guard, library-tags, check-tags, export-tags, stats-tags, tags, batch-log, showcase, refresh, prune, audit, doctor, skill-enhance, skill-self-check, skill-batch, skill-check, skill-gate, skill-gate-drift, skill-gate-default-drift, skill-gate-drift-paths, skill-check-drift-paths, skill-gate-check, skill-gate-fix, skill-gate-dry-run, skill-gate-backup, skill-gate-restore, annotations, summary, sarif, junit, skill-diff, lint)
├── docs/
│   └── index.html         # live interactive showcase (score/enhance/compare in-browser + full 29-command loop)
├── examples/
│   └── before_after.md    # real before/after pairs
├── demo.py                # end-to-end demo, no args needed
├── pyproject.toml
└── LICENSE                # MIT
```

## Tech stack

Python 3.9+ · standard library only · unittest

## Author

**Hassan Abbasi** — AI Engineer. I build AI-powered products with excellent user experiences.
