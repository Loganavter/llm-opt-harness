# Gate fixtures: one real violation per rule, cut from the history that carried it

`tests/gate/test_gate_selftest.py` runs every gate over the fixtures here and requires a **non-zero exit**,
then runs the same gate over the current tree and requires **zero**. A gate that cannot be made red is not
proven by this directory; it is reported as missing.

## The header contract

Every `.py` fixture starts with a comment header, a blank line, then the body:

```
# why this shape is the violation the gate names
# provenance: path/to/file.py:12-34 @ 9bbcd776ecd9
# provenance-note: which commit fixed it, or why the history is not in this clone
#@check: dead store
#@findings: 1
```

* `provenance` - either `<repo-relative path>:<first>-<last> @ <sha>` or the literal `NONE`.
  * A **history** claim is verified, not trusted: the selftest runs `git show <sha>:<path>`, takes lines
    `<first>..<last>`, un-indents them by the first line's own indent, and requires the fixture body to equal
    that slice exactly. An edit to a historical fixture, or an authored body that cites a commit, fails the
    selftest. A cut is a *copy*, never a retelling.
  * `NONE` is a first-class answer: the fixture is authored to the gate's shape and the header says so. It
    must carry a `provenance-note` explaining why no history was available.
* `provenance-note` - where the bug came from and which commit retired it, or why the historical lines are
  out of reach.
* `@check` - for `harness/astcheck.py`: `dead store`, `used before assignment` or `unreachable code`.
* `@findings` - how many findings of **that** check the fixture must produce. The selftest asserts the exact
  count, so a fixture that stops being red, or a rule that silently widens, both fail.

## What each fixture is

| fixture | gate | provenance |
|---|---|---|
| `astcheck/dead_store/calib_fade_records_log.py` | dead store | `calib_fade_records.py:34-46` @ `f0c47ca5744d` |
| `astcheck/dead_store/quantise_pre_relu_head.py` | dead store | `NONE` (the founding probe is not in this object store) |
| `astcheck/used_before_assignment/c2_probe.py` | used before assignment | `NONE` (authored to the rule's docstring) |
| `astcheck/unreachable_code/dead_body_behind_return.py` | unreachable code | `NONE` |
