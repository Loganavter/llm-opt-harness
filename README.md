# llm-opt-harness

Standalone optimization harness extracted from REAL-Video-Enhancer: evidence records,
probes, gates, generated views and model-lane tooling.

The harness works against an explicit RVE checkout through `RVE_ROOT` (or
`--rve-root`). Product code stays in RVE; this repository keeps the `harness/`
package at its root so existing internal paths continue to work.

Development quick check:

```bash
RVE_ROOT=../REAL-Video-Enhancer python3 -m pytest tests/harness -q
```

Raw evidence and media-specific logs are retained in the private evidence archive;
public packaging/sanitization is tracked in the extraction plan in the framework.
