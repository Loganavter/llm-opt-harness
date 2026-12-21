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
| Records | `harness/docs/wsp/verified/records/<lane>.jsonl` and `harness/model/esrgan-compact/records/*.jsonl` | `Record.validate()` on load/use; duplicate ids and forged `items_sha` refused |
| Pages | `harness/docs/wsp/verified/<lane>.txt` (and model-lane pages) | `@claim`, `@below`, `@ratio`, `@cause`, `@verdict` directives checked field-for-field by `python3 -m harness.cli check` |
| Verdicts | `harness/docs/wsp/verdicts.yaml` | `harness.cli verdicts`: mandatory scope/date/statement/evidence; `superseded`/`refuted` must point to a current verdict; loops refused |
| Views | `harness/docs/wsp/ledger.db`, `READING.md`, `ledger-export.md` | generated from the files; the DB is a disposable cache, `db build` rebuilds it offline |

`harness/docs/wsp/READING.md` is the guide to the corpus (four layers, record
fields, reading procedure, gates and what they do **not** check).
`harness/AGENTS.md` is the operational guide for editing the corpus.

## Worked reference: ESRGAN Compact

The harness has already been exercised end to end on RealESRGAN Compact
(`harness/model/esrgan-compact/`): its model lane is the largest worked corpus
here — 123 record files and ~465 pages, records, logs and research notes
covering the fp16 engine, the int8 body and its kernels, PReLU forms/fusion,
frame budget, model fit, performance and the hop-level investigations. Use that
lane as the reference for how probes, records, pages, verdicts and generated
views fit together; the remaining model lanes follow the same shape.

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
  docs/wsp/        canonical corpus: records, pages, verdicts, history, views
  docs/claims-bars.json  shared bars
  docs/claims-*.txt      legacy prose claims (history only; not numbers to quote)
  model/           model-lane corpus and page/record roots
  scripts/         probe, gate, index and report scripts (each script's docstring is its manual)
tests/harness/     CPU-only evidence, gate, redteam and view tests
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
  harness/docs/wsp/verified/trt-rtx-activation-fusion.txt \
  --records harness/docs/wsp/verified/records/trt-rtx-activation-fusion.jsonl \
  --bars harness/docs/claims-bars.json

# Gate artifacts, generated reading pages and the CPU test suite
python3 harness/scripts/check_artifacts.py
python3 harness/scripts/gen_wsp_reading.py --check
python3 -m pytest tests/harness -q -o addopts="" -p no:cacheprovider
```

A few report-locator tests resolve a sibling product checkout to verify
production-source citations; the evidence/gate suite itself is standalone.

## Adding a measurement

1. Write or use a probe that emits `harness.core.Record` tuples with a real
   population, config, session, statistic and run/artifact.
2. Put the records in a lane `.jsonl` and add a page with a `Records:` line
   plus `@claim`/`@below`/`@ratio` directives pointing at record ids.
3. Run `python3 -m harness.cli check ... --bars harness/docs/claims-bars.json`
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
