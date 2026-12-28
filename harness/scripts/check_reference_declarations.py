"""Every render-pair record must say which side is the reference. List the ones that do not.

Why this is a checker and not a paragraph: the mistake it prevents is invisible from the number. A
comparison against an FP16 ENGINE RENDER reads like a measurement of the quantiser, and it is not - the
engine deviates from the model by 0.055-0.087% and the colour pipe alone moves 0.21% of pixels past the
8-level bar, while the quantiser's own error against the MODEL is 0.004-0.019%. Nothing in the resulting
figure says which one you are looking at, so the declaration has to be part of the record.

Exit 1 lists the undeclared records that are NOT in the recorded baseline (a new debt); exit 0 when every
render-pair record carries `extra.reference_kind` or is an explicitly recorded baseline entry in
`harness/docs/wsp/reference-declarations-baseline.json` (each entry names why it is debt). An entry that
no longer reproduces is reported so the ratchet can shrink.

Usage:
  python harness/scripts/check_reference_declarations.py                 # human list
  python harness/scripts/check_reference_declarations.py --quiet         # exit code only
  python harness/scripts/check_reference_declarations.py --write-baseline
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import sys

# gate_sweep is the only emitter that writes this suffix into `instrument`; it is the marker that a record
# came from a decoded render pair rather than from a kernel, a log line or a plan.
MARKER = "px blocks"
VALID = ("model", "engine-render", "config")
ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_BASELINE = ROOT / "harness" / "docs" / "wsp" / "reference-declarations-baseline.json"


def undeclared(paths: list[str]) -> list[tuple[str, str, str]]:
    """[(file, id, instrument)] for render-pair records with no (or an invalid) reference_kind."""
    out = []
    for path in paths:
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if MARKER not in str(rec.get("instrument", "")):
                continue
            kind = (rec.get("extra") or {}).get("reference_kind")
            if kind not in VALID:
                out.append((os.path.basename(path), rec.get("id", "?"),
                            str(rec.get("instrument", ""))[:70]))
    return out


def _key(file: str, rid: str) -> str:
    return f"{file}|{rid}"


def load_baseline(path: str | os.PathLike[str] = DEFAULT_BASELINE) -> dict[str, dict]:
    baseline_path = pathlib.Path(path)
    if not baseline_path.is_file():
        return {}
    data = json.loads(baseline_path.read_text(encoding="utf-8"))
    return {item["key"]: item for item in data.get("known", [])}


def write_baseline(bad: list[tuple[str, str, str]], path: str | os.PathLike[str] = DEFAULT_BASELINE) -> dict[str, dict]:
    baseline_path = pathlib.Path(path)
    previous = load_baseline(baseline_path)
    entries = []
    for file, rid, instrument in bad:
        key = _key(file, rid)
        entries.append({
            "key": key,
            "file": file,
            "id": rid,
            "instrument": instrument,
            "reason": previous.get(key, {}).get(
                "reason", "recorded via --write-baseline; re-emit with an explicit reference_kind"),
        })
    payload = {
        "why": "Known render-pair records missing structured extra.reference_kind: legacy debt recorded "
               "explicitly so new undeclared records fail the gate. The instrument string of these entries "
               "names the reference kind that was intended; the record was emitted before gate_sweep wrote "
               "the structured field. Remove entries as records are re-emitted; never add silently.",
        "known": sorted(entries, key=lambda item: item["key"]),
    }
    baseline_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {item["key"]: item for item in payload["known"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default="harness/model/esrgan-compact/records/*.jsonl")
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--write-baseline", action="store_true",
                    help="record today's undeclared render-pair records as known debt")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    paths = sorted(glob.glob(args.records))
    bad = undeclared(paths)
    total = sum(1 for p in paths for line in open(p) if MARKER in line)
    if args.write_baseline:
        write_baseline(bad, args.baseline)
        if not args.quiet:
            print(f"baseline written: {len(bad)} known undeclared record(s) -> {args.baseline}")
        return 0
    known = load_baseline(args.baseline)
    present = {_key(file, rid) for file, rid, _ in bad}
    new = [(file, rid, instrument) for file, rid, instrument in bad if _key(file, rid) not in known]
    fixed = sorted(set(known) - present)
    if not args.quiet:
        print(f"render-pair records: {total} in {len(paths)} files; undeclared: {len(bad)} "
              f"({len(new)} new, {len(bad) - len(new)} baselined)")
        for name, rid, instr in bad:
            tag = "NEW" if _key(name, rid) not in known else "baselined"
            print(f"  [{tag}] {name} {rid}: {instr}")
        if new:
            print("  -> these cannot say what they measure. Re-emit with "
                  "`gate_sweep.py --reference-kind {model|engine-render|config}`.")
        if fixed:
            print(f"  {len(fixed)} baseline entry(ies) no longer reproduce - delete them so the ratchet shrinks:")
            for key in fixed[:10]:
                print(f"    {key}")
    return 1 if new else 0


if __name__ == "__main__":
    raise SystemExit(main())
