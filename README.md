# llm-opt-harness

Evidence and measurement harness for model/engine optimization work.

A number in a report is not a scalar: it is only meaningful with its unit,
population item set, instrument, configuration, session, sample size and
statistic. This repository makes those fields mandatory, checks every claim
against a stored record, gives conclusions a lifetime (`current` /
`superseded` / `refuted`) and rebuilds its SQLite/markdown views from the files.
The protocol and evidence checks are CPU-only and mostly stdlib; optional probe
scripts may import project-specific runtime libraries.

## Record model

The central object is `harness.core.Record`:

`(value, unit, population, instrument, config, session, statistic, tier)`

- `population.items` is hashed into `items_sha`; `Store.load()` refuses a
  stated hash that does not match the items, and `Store.ratio()` refuses a
  ratio across different populations, units, instruments, configs, statistics
  or sessions (cross-session ratios are downgraded to `assumed`).
- `tier` is `measured`, `derived` or `assumed`; a derived record carries
  `formula` and `inputs` and is recomputed by `Store.verify_derived()`.
  An `assumed` record cannot justify a bar or a verdict.
- `statistic` is a closed vocabulary (`worst_of`, `median`, `mean`, `max`,
  `min`, `sum`, ...), not prose. A `worst_of` bar cannot be compared with a
  single sample or a `median`.
- A `measured` record must name its run or its artifact. An artifact is a
  repo-relative path whose SHA-256 is stored in the record; a digest pointing
  outside the tree or at a changed file fails the artifact gate.

## Layers

| Layer | Where | Checked by |
|---|---|---|
| Records | `harness/model/esrgan-compact/records/<lane>.jsonl` (and the other `*.jsonl` record files in that root) | `Record.validate()` on load/use; duplicate ids and forged `items_sha` refused |
| Pages | `harness/model/esrgan-compact/pages/<lane>.txt` | `@claim`, `@below`, `@ratio`, `@cause`, `@verdict` directives checked field-for-field by `python3 -m harness.cli check` |
| Verdicts | `harness/docs/wsp/verdicts.yaml` | `harness.cli verdicts`: mandatory scope/date/statement/evidence; `superseded`/`refuted` must point to a current verdict; loops refused |
| Views | `harness/docs/wsp/ledger.db`, `READING.md`, `ledger-export.md`, `JOURNAL.md` | generated from the files; the DB is a disposable cache, `db build` rebuilds it offline |

`harness/docs/wsp/READING.md` is the guide to the corpus (four layers, record
fields, reading procedure, gates and what they do **not** check).
`harness/AGENTS.md` is the operational guide for editing the corpus.

## Worked reference: ESRGAN Compact

The harness has already been exercised end to end on RealESRGAN Compact
(`harness/model/esrgan-compact/`): its model lane is the largest worked corpus
here — 128 pages, 148 record files, 216 scripts, 726 logs, 43 artifacts and 24
docs (plus 4 legacy claim files) covering the fp16 engine, the int8 body and its kernels, PReLU
forms/fusion, frame budget, model fit, performance and the hop-level
investigations. Use that lane as the reference for how probes, records, pages,
verdicts and generated views fit together; the remaining model lanes follow the
same shape.

## Repository layout

```
harness/
  core.py          Record, Population, Store, units/statistics/tiers
  gates.py         bars, claims, ratios, causes, verdicts, Scope coverage
  verdicts.py      verdict registry and supersession chains
  db.py            SQLite index and markdown views (a cache over the files)
  cli.py           check / below-report / scope / db / verdicts / env-check / source-check
  paths.py         corpus roots and repo-relative path resolution
  source.py        source-clip identity and contamination checks
  run.py           three-state probes and artifact parsers
  provenance.py    commit/worktree provenance for records
  migrate.py       legacy claims migration and debt report
  astcheck.py      static checks for probe scripts
  docs/wsp/        shared registry and views: verdicts.yaml, journal, READING.md,
                   ledger-export.md, claims-bars.json, claims-example.txt, artifacts-baseline.json
  model/esrgan-compact/
                   the model lane: pages/, records/, logs/, artifacts/, docs/ and scripts/
                   (legacy claim files live in docs/claims-*.txt)
  scripts/         12 shared gates, generated-view helpers and the suite shard runner
tests/harness/     CPU-only evidence, redteam and view tests
tests/gate/        artifact/ffmpeg/reference gates that may resolve a sibling RVE checkout
tests/product/     product-contract checks
tests/tools/       helper-tool checks
```

## Quick start

```bash
# Validate the verdict registry and list current conclusions
python3 -m harness.cli verdicts

# Rebuild the disposable index from the files and inspect it
python3 -m harness.cli db build
python3 -m harness.cli db summary
python3 -m harness.cli db current
python3 -m harness.cli db lane trt-rtx

# Check one page against its records and the shared bars
python3 -m harness.cli check \
  harness/model/esrgan-compact/pages/trt-rtx-activation-fusion.txt \
  --records harness/model/esrgan-compact/records/trt-rtx-activation-fusion.jsonl \
  --bars harness/docs/wsp/claims-bars.json

# Gate artifacts, generated reading pages and the CPU test suite
python3 harness/scripts/check_artifacts.py
python3 harness/scripts/gen_wsp_reading.py --check
python3 harness/model/esrgan-compact/scripts/frame_budget.py --check
python3 harness/model/esrgan-compact/scripts/model_fit_report.py --check
python3 -m pytest tests/harness tests/product tests/tools -q -o addopts="" -p no:cacheprovider
```

A few report-locator tests resolve a sibling product checkout to verify
production-source citations; the evidence/gate suite itself is standalone.

## Adding a measurement

1. Write or use a probe that emits `harness.core.Record` tuples with a real
   population, config, session, statistic and run/artifact.
2. Put the records in a lane `.jsonl` and add a page with a `Records:` line
   plus `@claim`/`@below`/`@ratio` directives pointing at record ids.
3. Run `python3 -m harness.cli check ... --bars harness/docs/wsp/claims-bars.json`
   (must print `PASS`); run `check_artifacts.py` when artifacts are cited.
4. Add or update a `current` verdict in `verdicts.yaml`; supersede an older
   verdict with `superseded_by` instead of rewriting history.
5. Regenerate the views: `python3 -m harness.cli db build`, then
   `python3 harness/scripts/gen_wsp_reading.py` and
   `python3 -m harness.cli db export-md --no-evidence`.

## What the gates refuse

- a scalar claim without its record id and tuple;
- ratios across different populations, units, instruments, configs, statistics
  or sessions without declaring the downgrade;
- forged `items_sha`, stale artifact digests, artifacts outside the tree,
  `NaN`/non-finite values, measured records with no run or artifact;
- derived records whose arithmetic does not recompute;
- `@below` against a bar with a different unit, statistic, `of`, or `min_n`;
- a green claims file with an expected directive kind left unchecked;
- unreadable verdict registries, missing scopes/dates and supersession loops;
- generated reading/export pages that drift from the files.

## License

GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`). See
[LICENSE](LICENSE).
