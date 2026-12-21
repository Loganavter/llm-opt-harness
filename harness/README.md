# The harness

Evidence machinery for this repo: every number that leaves a measurement is a **record** (value, unit, population
item-set, instrument, config, session, statistic), prose cites a record's id instead of restating the value, and a
verdict citing an `assumed` record fails mechanically.

```
harness/
    cli.py        the commands: check, scope, db, verdicts, source-check, below-report
    core.py       Record / Store / Population: the tuple, the claim text, the item-set hash
    gates.py      the checks a claim has to pass; bars
    run.py        three-state probes and the A/A gate (a refusal is only valid against a base that passed its own)
    db.py         the index over records/claims/verdicts, and the ledger view
    migrate.py    the gate over the legacy claims files
    astcheck.py   dead stores / use-before-assignment in the instruments
    source.py     the clip manifest check (a `contaminated` clip taints every record that names it)
    verdicts.py   the verdict registry loader
    docs/wsp/     shared registry and generated views: verdicts.yaml, journal.jsonl/JOURNAL.md, READING.md,
                  ledger-export.md, claims-bars.json, claims-example.txt, artifacts-baseline.json
    model/esrgan-compact/
                  the model lane: 128 pages, 148 record files, 216 scripts (208 Python, 5 CUDA, 3 shell),
                  its 728 logs, 51 artifacts and 28 docs
    scripts/      12 shared utilities: gates, reading generator, suite shards, claim/ffmpeg/artifact checks
    tests/        the suite: 18 files (the harness-owned checks extracted with this package)
```

## The tests are ours too

The 17 files that exist today are the harness-owned tests under `tests/harness`, `tests/gate` and
`tests/product`; `tests/conftest.py` is the eighteenth file in the counted tree (the helper
`tests/tools` is excluded from the suite count). They are the harness-owned checks extracted from RVE
(records, corpus gates, gate self-tests). `tests/conftest.py` puts this repository root and the explicit
`RVE_ROOT` checkout on `sys.path`; missing RVE roots fail closed.

The CPU-only harness tests run in seconds:

```bash
RVE_ROOT=/path/to/REAL-Video-Enhancer python3 -m pytest tests/harness tests/product tests/tools \
    -q -o addopts="" -p no:cacheprovider
```

`tests/gate` additionally resolves a sibling RVE checkout for `REPORT.md` locators and the
ffmpeg-call-site list, so run it against a matching `RVE_ROOT` checkout. For a change that touches one
area, the targeted files are still the fastest loop; `harness/scripts/run_suite_shards.sh 4` shards a
run across four processes when needed.

## Why the model instruments live with the lane

`harness/scripts/` holds the shared machinery: generic gates, the reading generator, claim/record
helpers and the suite shard runner. The model-lane probes, sweeps, emitters and their CUDA/Triton
helpers live in `harness/model/esrgan-compact/scripts/` (216 scripts), beside the pages, records, logs,
artifacts and docs they produce. That keeps the shared harness small enough to audit and keeps a model
lane's instruments with its evidence. The old `harness/scripts/` mixed both; after the move, prose that
still names an old instrument path is stale, and `tests/harness/test_wsp_reading.py` checks instrument
mentions resolve.

So the rule is not "a file that imports the harness belongs in it" - it is **shared or lane-specific**.
Shared gates and utilities live in `harness/scripts/`; model-lane measurement code lives in the lane's
own `scripts/` directory.

## Running

```bash
python3 -m harness.cli scope
python3 -m harness.cli check harness/model/esrgan-compact/pages/<file>.txt --records harness/model/esrgan-compact/records/<file>.jsonl
python3 -m harness.cli db build && python3 -m harness.cli db write-block harness/model/esrgan-compact/docs/RESEARCH-LEDGER.md
python3 harness/model/esrgan-compact/scripts/frame_budget.py --check
python3 harness/model/esrgan-compact/scripts/model_fit_report.py --check
python3 harness/scripts/gen_wsp_reading.py --check
python3 harness/scripts/check_artifacts.py
```

Each instrument carries a self-contained bootstrap derived from `__file__` that puts the repo root **and**
the script's own directory on `sys.path`, so it runs by path from anywhere and may import its siblings
(`price_predictor_probe` imports `cut_channels_naive`, and 88 such edges exist). That replaced five different
conventions the files had accumulated - `sys.path.insert(0, "scripts")`, `os.path.join(REPO, "scripts")`, two
hardcoded absolute paths, the script-dir form, and a repo-root constant computed with a fixed number of
`dirname` calls that became wrong the moment the file moved down a level. The layout move updated those
depth constants; new scripts should derive their roots from `__file__` rather than a working directory.

Instruments that need torch run with the app's interpreter, not the system one:

```bash
/opt/rve-runtime/python/python/bin/python3 harness/model/esrgan-compact/scripts/<probe>.py
```
