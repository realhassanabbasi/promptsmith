"""JUnit XML report — `skill --check` findings as a JUnit test report.

A failing gate tells you *that* a skill is weak, `--annotations` tells
you *where* inline on the PR, `--summary` tells you *what* in the PR
body, `--sarif` puts the findings in code scanning. None of them puts
the findings where a CI test viewer shows them — as test cases.
`--junit` prints the same check as JUnit XML, so any test-report
action shows each finding as a failed test case:

    promptsmith skill --check skills/ --junit > promptsmith-junit.xml

Publish it with the mikepenz/action-junit-report step the workflow
`skill --gate` prints, and every finding shows as a failed test in
the PR check, with the skill file as the suite and the rubric part
as the test case. With `--json` the document goes in the payload's
"junit" key instead of stdout, so dashboards still get pure JSON.

One testsuite per skill file (named after the file), one testcase
per rubric part (frontmatter, instructions, examples, workflow,
references, constraints), one `<failure>` per finding on that part's
testcase — the failure's message and text are the finding itself,
typed `promptsmith-<part>`. A part with no findings is a passing
testcase; a skill at 100/100 is a suite of six passes — the
references scorer leaves one informational finding even at 100 when
a skill mentions no files, and that is not a defect (same rule as
SARIF). The suite's `failures` counts the parts that failed (testcases with a failure),
not the findings — that is the JUnit convention; the findings
themselves are all in the failure elements.

No line numbers on purpose — the same reason as annotations and
SARIF: the rubric's "Vague line N" numbers count lines in the skill
body (after the frontmatter block), not lines in the file, so a line
number here would point at the wrong line. A failure still carries
its file (as suite name and testcase classname), which is the part a
test viewer needs.

`--junit` owns stdout: without `--json` it prints ONLY the XML
document, no grade table — the table would corrupt the file the
report action reads. Combine it with `--annotations`, `--summary`
or `--sarif` only under `--json`, where all of them live in the
payload. `--fail` still exits 1 below the line.
"""

import xml.etree.ElementTree as ET

PARTS = ("frontmatter", "instructions", "examples",
         "workflow", "references", "constraints")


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


def _suite(result, path, min_score):
    """One <testsuite> for a checked skill: six testcases, one per part."""
    # A skill at 100/100 is six passes — the references scorer leaves
    # one informational finding even at 100 when a skill mentions no
    # files, and that is not a defect (same rule as SARIF).
    tagged = [] if result["score"] >= 100 else _tagged(result)
    by_part = {part: [] for part in PARTS}
    for item in tagged:
        by_part[item["part"]].append(item["finding"])
    failed_parts = [part for part in PARTS if by_part[part]]
    suite = ET.Element("testsuite", {
        "name": path,
        "tests": str(len(PARTS)),
        "failures": str(len(failed_parts)),
        "errors": "0",
        "skipped": "0",
    })
    properties = ET.SubElement(suite, "properties")
    ET.SubElement(properties, "property", {
        "name": "minScore", "value": str(min_score)})
    ET.SubElement(properties, "property", {
        "name": "score", "value": str(result["score"])})
    ET.SubElement(properties, "property", {
        "name": "passed",
        "value": "true" if result["score"] >= min_score else "false"})
    for part in PARTS:
        case = ET.SubElement(suite, "testcase", {
            "classname": path, "name": part})
        for finding in by_part[part]:
            failure = ET.SubElement(case, "failure", {
                "message": finding, "type": f"promptsmith-{part}"})
            failure.text = finding
    return suite


def _document(suites):
    """The <testsuites> envelope around a list of suite elements."""
    root = ET.Element("testsuites")
    for suite in suites:
        root.append(suite)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            + ET.tostring(root, encoding="unicode"))


def junit_for_file(result, path, min_score):
    """A JUnit XML document for one checked skill file, at its given path."""
    return _document([_suite(result, path, min_score)])


def junit_for_folder(summary, folder, min_score):
    """A JUnit XML document for every skill in a `check_folder` summary.

    Each suite is named after its file relative to the folder it was
    checked under, rejoined here — `skills/weak-one/SKILL.md` — the
    path the test viewer shows.
    """
    import os
    suites = [_suite(result, os.path.join(folder, result["file"]),
                     min_score)
              for result in summary["files"]]
    return _document(suites)


def junit_for_config(payloads, paths, min_score):
    """A JUnit XML document for a `--config` run's payloads, in path order.

    `payloads` are the per-path results `_cmd_skill_check_config`
    collects (folder payloads from `gate_payload`, single-file dicts
    from `check_skill_file`); `paths` are the config's paths in the
    same order. A folder payload's files are relative to its folder,
    a single-file payload's `file` is just its basename — so the
    config path is rejoined for folders and used as-is for files.
    """
    import os
    suites = []
    for payload, path in zip(payloads, paths):
        if "files" in payload:
            for result in payload["files"]:
                suites.append(_suite(
                    result, os.path.join(path, result["file"]), min_score))
        else:
            suites.append(_suite(payload, path, min_score))
    return _document(suites)
