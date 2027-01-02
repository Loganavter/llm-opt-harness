# AGENTS.md — the harness (read this before quoting any number here)

This tree is the **evidence machinery**: the measurements, the instruments that produce them, and the suite that pins
the code. It is not a static doc pile, and it is not uniformly fresh: some pages were
written last month and some yesterday. This file tells you which is which, in what order to read, and which command
regenerates what.

## Read order (and why each step exists)

1. **`harness/README.md`** — what the harness *is*: records, the three-state probes, the A/A gate, the commands. Five
   minutes, and it prevents the most common mistake below ("treat prose as a number").
2. **`harness/docs/wsp/READING.md`** — how to read the evidence corpus. It names the four layers (records -> page ->
   verdict -> view), the fact that **the DB is a cache and the files are truth**, and the one rule that answers "is this
   still true": follow `superseded_by` in the verdict registry, **never** the position of a line in the ledger.
3. **`harness/docs/wsp/verdicts.yaml`** (or `python3 -m harness.cli verdicts`) — the current conclusions, each with a
   status, a scope and its evidence. If a page and a current verdict disagree, the verdict is the answer and the page is
   history.
4. **`harness/model/esrgan-compact/pages/<lane>.txt`** — the page for one question: what was asked, the arms, the run command and
   the `@claim` lines that cite record ids. Read the page when you need the *mechanism* behind a verdict.
5. **`harness/model/esrgan-compact/docs/FRAME-BUDGET.md`, `MODEL.md`, `MODEL-FIT.md`** — reference pages
   by subject, not by date. **Every one of them is a snapshot**: generated pages name their input log and
   records in the header and can be rebuilt with `--check`. Before quoting a line from one of these, find the
   record or lane behind it and check the verdict; do not assume a snapshot's decomposition is current.
6. **`harness/model/esrgan-compact/docs/claims-*.txt`** (plus `harness/docs/wsp/claims-example.txt`) — **legacy**. The old
   claim files are superseded by the record corpus; the migrate gate
   (`python3 -m harness.migrate "harness/model/esrgan-compact/docs/claims-*.txt"`) prints their unprotected lines.
   Never quote a number from them.

**Staleness rule.** A page, a budget or a comment is a *proposition*; a record is the measurement. A number is a record:
`(value, unit, population item-set, instrument, config, session, n, statistic)`. If you cannot name the record id (or the
`verdicts.yaml` entry) behind a number, do not quote it — re-measure or say "unmeasured". This is why the repo has
withdrawn ten published conclusions: each was a number computed on one population applied to another.

## The DB (`ledger.db`) — a cache with commands, never a source

```bash
python3 -m harness.cli db build        # drop and rebuild from the files (no network needed)
python3 -m harness.cli db current      # what is current, per lane
python3 -m harness.cli db lane <name>  # one lane's records and page
python3 -m harness.cli db lineage <id> # where a record came from, and what cites it
python3 -m harness.cli db orphans      # records nothing cites
python3 -m harness.cli db stale        # current claims whose records moved
python3 -m harness.cli db summary      # counts
python3 -m harness.cli db export-md    # the whole index as one markdown file (ledger-export.md)
```

`ledger.db` is derived and gitignored: a stale DB is not an error, a *quoted* stale DB is. The corpus files
under `harness/model/esrgan-compact/` (pages, records, logs, artifacts, docs) and `harness/docs/wsp/verdicts.yaml`
are the truth; delete the DB and rebuild.

## The gates you will trip (and the commands that answer them)

```bash
python3 -m harness.cli check harness/model/esrgan-compact/pages/<lane>.txt --records harness/model/esrgan-compact/records/<lane>.jsonl
python3 -m harness.cli verdicts        # the registry refuses an unreadable or cycling chain
python3 -m harness.cli scope           # what these gates do NOT check - a green run is a floor, not a ceiling
python3 -m harness.cli source-check <file>   # what a measurement's input actually IS (bit rate, tags, contamination)
python3 -m harness.cli env-check       # the docs' claims about THIS machine, against it
python3 harness/scripts/gen_wsp_reading.py --check   # READING.md is generated in part; re-run after editing it
python3 harness/scripts/check_artifacts.py           # every record artifact resolves and its digest matches
python3 -m harness.journal render --check            # JOURNAL.md is a view of journal.jsonl
python3 -m harness.cli db export-md --no-evidence     # regenerate the view; the suite pins it byte-for-byte
python3 harness/scripts/check_report_locators.py --fix   # RVE REPORT.md locators and README/ledger counts after moving code (needs RVE_ROOT)
python3 harness/scripts/check_reference_declarations.py  # render-pair reference debt (baselined entries only; new ones fail)
```

RVE production locators resolve through `harness/rve_bridge.py`'s versioned layout map; recorded
offline/debt baselines are in `harness/docs/wsp/*-baseline.json` (RVE locators, artifacts, reference
declarations, migrate) and new entries fail their gates. `tests/conftest.py` puts the repo root plus
the explicit `RVE_ROOT` checkout's product import roots (`harness/rve_bridge.py` policy) on
`sys.path`; tests that need production source skip without a checkout, and there is no `PYTHONPATH` to
set. The tier gate requires **every** test file to have a `TYPE_MARKERS` entry and the README counts
to match the tree, so a new test file edits `tests/conftest.py` and `harness/README.md` too. A clone cell has no `pytest-randomly`, so its runs need `-o addopts=""`.

## The instruments (`harness/scripts/` + model lane, 233 files)

`harness/scripts/` holds the 12 shared gates and utilities; the 221 model-lane probes, sweeps, emitters and
helpers live in `harness/model/esrgan-compact/scripts/`. Each script's docstring is its own manual: what it
measures, the population it measures on, and the record file it emits into the corpus root's `records/`
directory (`harness/model/esrgan-compact/records/`; the roots are declared in `harness/corpus.yaml`). The loop
for a new measurement is: write the probe in the lane's `scripts/` directory, emit records, write the page
(`harness/model/esrgan-compact/pages/<lane>.txt` with its `@claim` lines), add the verdict to `verdicts.yaml`,
and record the test run with `test-journal.sh`. Never edit
`harness/model/esrgan-compact/docs/RESEARCH-LEDGER.md` below its generated block; never hand-edit `READING.md`'s
counts.

## Rules that exist because someone lost a day to them

- **One GPU job at a time**: `flock -n /var/tmp/opencode/gpu.lock <command>`. A second render invalidates both numbers;
  `nvidia-smi` utilisation is not an idle check.
- **n = 1 is a smoke test**, not a measurement. 0.000 % on one frame became 0.019 %, then 0.174 %, on a spread sample.
- **A/A before A/B**: render the unchanged configuration twice and require byte identity.
- **Name the population in the claim**: clip, frame, card, commit, session. "1.6x faster" without them is not a fact.
- **Comments are history, not evidence.** A comment in `backend/` that states a number is the author's belief at that
  commit: `harness/docs/wsp/READING.md` records a case where a comment quoted `+0.61 ms/frame` while the shipped default
  read a negative delta.
- **A citation into a generated file names a row or a record, never an absolute line.** `READING.md`, `FRAME-BUDGET.md`,
  `MODEL-FIT.md`, `JOURNAL.md` and `ledger-export.md` are rebuilt by their generators, so a line that resolves today
  moves on the next rebuild; cite the table row, the section heading or the record id instead.
- **Fix the record, not the prose.** When a number moves, the record and the verdict change; the old page keeps its date
  and stays as history.

## Where the knowledge that is NOT here lives

The project's board, sessions, investigations and precedents are in the framework checkout
(`projects/rve/docs/...`: `backlog/queue.yaml`, `dev/sessions/`, `dev/notes/`, `dev/qt/precedents.md`). This tree holds
the measurements and the suite; those hold the *decisions* and the *reasons*. A task usually needs both: the queue row
says why, the record says how much.
