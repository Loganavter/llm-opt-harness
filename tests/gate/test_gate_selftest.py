"""Every gate proves it can be red: one fixture per rule, cut from the history that carried the violation.

This file proves the gate: each rule is run through its own entry point over a fixture it MUST fail on, and
then the same gate is run over the current tree and must exit zero. A rule with no fixture, a fixture that
stopped being red, and a gate that cannot be green are three different failures, and each has its own test
here.

The fixtures live under `tests/fixtures/` and carry a header: `provenance:` names the commit and the lines the
body was cut from, or says `NONE`; `@findings` is how many findings the check must report. A history claim is
verified against `git show`, so an authored body that cites a commit is refused - see `fixtures/README.md`
for the contract.

Nothing here needs Qt, a display, cv2 or torch: the gates are AST walks.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from harness import astcheck, rve_bridge

HARNESS_ROOT = Path(__file__).resolve().parents[2]
ROOT = HARNESS_ROOT
RVE_ROOT = rve_bridge.candidate_root()
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"

#: `#@check: dead store` and `#@findings: 1` - the machine-readable half of the header.
_DIRECTIVE_RE = re.compile(r"^#\s*@(?P<key>[a-z]+):\s*(?P<value>.+)$")

#: `# provenance: path/to/file.py:12-34 @ 0123abcd` - one commit and one range.
_PROVENANCE_RE = re.compile(r"^(?P<path>.+):(?P<start>\d+)-(?P<end>\d+) @ (?P<sha>[0-9a-f]{7,40})$")

_FREE_TEXT_RE = re.compile(r"^#\s*(?P<key>provenance|provenance-note):\s*(?P<value>.+)$")

PY_FIXTURES = sorted(p for p in FIXTURES.rglob("*.py") if p.is_file())


# --- the header contract -----------------------------------------------------------------------------------

def split_fixture(path: Path) -> tuple[dict[str, str], str]:
    """`(header, body)` for one fixture: the leading comment block, a blank line, then the code.

    The header carries free prose lines and the directives; the body is everything after the separator, which
    is what a provenance claim is checked against.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    header: dict[str, str] = {}
    index = 0
    while index < len(lines) and lines[index].startswith("#"):
        directive = _DIRECTIVE_RE.match(lines[index])
        free = _FREE_TEXT_RE.match(lines[index])
        if directive:
            header[directive["key"]] = directive["value"].strip()
        elif free:
            header[free["key"]] = free["value"].strip()
        index += 1
    assert index < len(lines) and not lines[index].strip(), f"{path}: the header must end with one blank line"
    body = "\n".join(lines[index + 1:])
    assert body.strip(), f"{path}: a fixture without a body proves nothing"
    return header, body.rstrip("\n") + "\n"


def _undent(chunk: str) -> str:
    """Remove the slice's own indentation, taken from its first non-blank line."""
    first = next((line for line in chunk.splitlines() if line.strip()), "")
    prefix = first[:len(first) - len(first.lstrip())]
    return "\n".join(line[len(prefix):] if prefix and line.startswith(prefix) else line
                     for line in chunk.splitlines())


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    # Fixture provenance cites RVE history, so the object store is the product checkout.
    # Without an RVE checkout the fixture's provenance assertion must still fail closed.
    if not RVE_ROOT.is_dir():
        return subprocess.CompletedProcess(["git", *args], 1, "", "RVE checkout not available")
    return subprocess.run(["git", *args], cwd=RVE_ROOT, capture_output=True, text=True)


def history_slice(provenance: str) -> str:
    """The body `provenance` claims, read back from the commit it names."""
    match = _PROVENANCE_RE.match(provenance)
    assert match, f"not a provenance header: {provenance!r} (use `<path>:<start>-<end> @ <sha>` or `NONE`)"
    sha, path = match["sha"], match["path"]
    start, end = int(match["start"]), int(match["end"])
    assert _git("cat-file", "-e", f"{sha}^{{commit}}").returncode == 0, f"{sha} is not a commit in this clone"
    shown = _git("show", f"{sha}:{path}")
    assert shown.returncode == 0, f"{path} does not exist at {sha}: {shown.stderr.strip()}"
    lines = shown.stdout.splitlines()
    assert 1 <= start <= end <= len(lines), f"{path} at {sha} has {len(lines)} lines, not {start}-{end}"
    return _undent("\n".join(lines[start - 1:end])).rstrip("\n") + "\n"


def verify_fixture(path: Path) -> dict[str, str]:
    """The header, after proving a history claim byte-for-byte and accepting `NONE` on its own terms."""
    header, body = split_fixture(path)
    provenance = header.get("provenance")
    assert provenance, f"{path}: every fixture states `provenance:` - history or NONE"
    if provenance == "NONE":
        assert header.get("provenance-note"), f"{path}: `NONE` must say why there is no history to cite"
    else:
        assert body == history_slice(provenance), (
            f"{path}: the body is not the lines {provenance} names - an authored fixture may not claim history")
    return header


def _astcheck_fixtures() -> list[Path]:
    return [p for p in PY_FIXTURES if p.parent.parent.name == "astcheck"]


def _id(path: Path) -> str:
    return f"{path.parent.name}/{path.stem}"


# --- completeness: every rule has a fixture, in the directory its header names ---------------------------------

def test_every_astcheck_rule_has_a_fixture() -> None:
    covered = {verify_fixture(path)["check"] for path in _astcheck_fixtures()}
    assert covered == {"dead store", "used before assignment", "unreachable code"}


@pytest.mark.parametrize("fixture", PY_FIXTURES, ids=_id)
def test_every_fixture_is_parsable_and_carries_its_header(fixture: Path) -> None:
    header = verify_fixture(fixture)
    assert "findings" in header and int(header["findings"]) >= 1
    compile(fixture.read_text(encoding="utf-8"), str(fixture), "exec")


@pytest.mark.parametrize("fixture", _astcheck_fixtures(), ids=_id)
def test_an_astcheck_fixture_sits_in_its_rules_directory(fixture: Path) -> None:
    check = verify_fixture(fixture)["check"]
    assert fixture.parent.name == check.replace(" ", "_"), f"{fixture}: directory and @check disagree"


def test_an_authored_fixture_claiming_history_is_refused(tmp_path: Path) -> None:
    """The other direction of the provenance contract: citing a commit is not a way to look historical."""
    fake = tmp_path / "authored.py"
    fake.write_text(
        "# provenance: harness/astcheck.py:1-2 @ 542b55379cc3\n"
        "#@check: dead store\n"
        "#@findings: 1\n"
        "\n"
        "x = 1\n",
        encoding="utf-8")
    with pytest.raises(AssertionError, match="not a commit|not the lines"):
        verify_fixture(fake)


def test_a_missing_sha_is_refused(tmp_path: Path) -> None:
    fake = tmp_path / "stale.py"
    fake.write_text(
        "# provenance: harness/astcheck.py:1-2 @ deadbeefdead\n"
        "#@check: dead store\n"
        "#@findings: 1\n"
        "\n"
        "x = 1\n",
        encoding="utf-8")
    with pytest.raises(AssertionError, match="not a commit"):
        verify_fixture(fake)


def test_a_none_fixture_must_say_why() -> None:
    """`NONE` is accepted without pretending it is history - but only with the reason written down."""
    none_headers = [verify_fixture(path) for path in PY_FIXTURES
                    if split_fixture(path)[0]["provenance"] == "NONE"]
    assert none_headers, "the authored fixtures are part of the contract, not an exception to it"
    assert all(header["provenance-note"] for header in none_headers)


# --- red: the gate's own exit code over its fixture --------------------------------------------------------

@pytest.mark.parametrize("fixture", _astcheck_fixtures(), ids=_id)
def test_astcheck_exits_non_zero_on_its_fixture(fixture: Path, capsys: pytest.CaptureFixture[str]) -> None:
    header = verify_fixture(fixture)
    assert astcheck.main([str(fixture)]) == 1
    out = capsys.readouterr().out
    assert header["check"] in out
    assert len(astcheck.check_paths([str(fixture)])) == int(header["findings"])


# --- green: the same gate over the current tree ------------------------------------------------------------

def test_astcheck_is_clean_on_the_harness_core(capsys: pytest.CaptureFixture[str]) -> None:
    """The documented invocation: the harness's own modules, dead stores and use-before-assign."""
    files = sorted(str(path) for path in (ROOT / "harness").glob("*.py"))
    assert files
    assert astcheck.main(files) == 0
    assert "no dead stores, no use-before-assignment" in capsys.readouterr().out
