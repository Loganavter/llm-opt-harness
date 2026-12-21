# llm-opt-harness

Standalone optimization harness: evidence records, probes, gates, generated views and model-lane tooling.

The harness keeps its `harness/` package at the repository root so existing internal paths continue to work.

Development quick check:

```bash
python3 -m pytest tests/harness -q
```

Raw evidence and media-specific logs are retained in the private evidence archive;
public packaging/sanitization is tracked in the extraction plan in the framework.

## License

GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later). See [LICENSE](LICENSE).
