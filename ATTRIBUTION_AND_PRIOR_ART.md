# Attribution and Prior Art

`this-already-exists-dont-rebuild-it` is an independent Python/PyPI capability-reuse research laboratory maintained by Taylor Scott Amarel (`@Amarel-Taylor-Scott`).

## Upstream Interfaces, Standards, and Adjacent Research

- **PyPA Simple Repository API (PEP 503 / PEP 691)**: Official specification used for standards-compliant Python package index discovery rather than scraping HTML project pages (`https://packaging.python.org/specifications/simple-repository-api/`).
- **PyPI JSON API and PyPI BigQuery Datasets**: Official metadata sources (`https://docs.pypi.org/api/json/`, `https://docs.pypi.org/api/bigquery/`); treated strictly as unverified metadata evidence until static inspection or execution receipts corroborate distribution contents.
- **Information Retrieval and Rank Fusion Baselines**: Builds on standard SQLite FTS5, TF-IDF sparse scoring, deterministic blocking, and reciprocal rank fusion baselines (detailed further in [docs/research_landscape.md](docs/research_landscape.md)).
- **Google Gemma 4 E2B**: Referenced as the optional small generative arm in Kaggle notebook workflows (`https://ai.google.dev/gemma/docs/core`), while deterministic verification remains authoritative.
- **Taedri**: Adjacent existing-code semantic compiler architecture; this repository remains an independent benchmark and experimentation lab where Taedri is a system under test rather than benchmark truth.

## Ecosystem Links

- Local Multi-Silo Org Brain generator: [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator)
- Free Teleion Labs Multi-Silo Org Brain and 0-100 Org Grader: [teleionlabs.com](https://teleionlabs.com/) | [app.teleionlabs.com/grader](https://app.teleionlabs.com/grader)

## Licensing Status

No repository license has been selected yet. Upstream package records retain their original license evidence; public availability is not assumed to grant redistribution rights.
