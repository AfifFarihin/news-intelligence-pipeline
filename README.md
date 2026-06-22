# Automated News Intelligence Pipeline

An end-to-end data and machine-learning portfolio project that collects public
RSS metadata, validates and deduplicates articles, classifies topics, stores
results in DuckDB, builds SQL analytics, and serves them through an API and
dashboard.

The project extends an AG News deep-learning assignment into a deployable,
observable pipeline. The original coursework compared a Text CNN and BiLSTM;
the selected CNN achieved 0.917 macro F1 on the official AG News test split.
This repository adds the engineering work that a notebook alone does not show.

![Live pipeline dashboard](demo/assets/dashboard.png)

## Results

The deployed candidate is a TF-IDF plus averaged SGD logistic classifier. It
was selected using a 12,000-record validation subset of the official training
split, refit on all 120,000 training records, and evaluated once on the
untouched 7,600-record test split.

| Model | Validation macro F1 | Official test macro F1 | Role |
|---|---:|---:|---|
| SGD logistic classifier | **0.923** | **0.916** | Operational pipeline |
| Complement Naive Bayes | 0.913 | Not inspected | Candidate |
| Coursework multi-kernel CNN | 0.923 | **0.917** | Deep-learning reference |

The operational artifact is approximately 8.4 MB and finishes only 0.001 macro
F1 behind the coursework CNN, making it the more practical choice for a
containerized portfolio service. On the recorded local run it refit on all
120,000 training records in 20.6 seconds and classified the 7,600-record test
set at approximately 12,200 articles per second. These timings are
hardware-dependent and are published as operational evidence, not guarantees.

![Normalized confusion matrix](outputs/figures/confusion_matrix.png)

## What It Demonstrates

- Configurable collection from live RSS sources with retries and timeouts.
- Typed data contracts, validation, canonical URLs, and deterministic IDs.
- Idempotent storage in an analytical DuckDB warehouse.
- Topic prediction with confidence-based human-review routing.
- Prefect tasks and flow orchestration.
- Versioned SQL transformations for daily trends and source-quality metrics.
- FastAPI endpoints and a Streamlit operations dashboard.
- Container deployment with health checks.
- Offline fixtures and integration tests that do not depend on live websites.

DuckDB is used deliberately as a portable, single-node analytical store for
this portfolio. A multi-instance production deployment should move persistence
to a managed transactional database such as PostgreSQL rather than sharing one
DuckDB file between many writers.

## Architecture

```mermaid
flowchart LR
    A["Public RSS feeds"] --> B["Collect and validate"]
    B --> C["Deduplicate and classify"]
    C --> D["DuckDB warehouse"]
    D --> E["SQL analytics models"]
    D --> F["FastAPI"]
    E --> G["Streamlit dashboard"]
    H["Prefect flow"] --> B
    H --> C
    H --> D
    H --> E
```

## Quick Start

Requirements: Python 3.11 and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --extra api --extra demo --group dev
uv run news-intelligence train --dataset-zip data/raw/ag_news.zip
uv run news-intelligence run
uv run uvicorn news_intelligence.api:app --reload
uv run streamlit run demo/app.py
```

The AG News archive and trained model are intentionally not committed. Place
the original archive at `data/raw/ag_news.zip` before training.

## Repository Layout

```text
config/                 Versioned RSS source configuration
sql/                    Warehouse schema and analytical transformations
src/news_intelligence/  Collection, ML, storage, orchestration, API, and CLI
demo/                   Streamlit operations and prediction dashboard
tests/                  Offline unit and end-to-end pipeline tests
outputs/metrics/        Aggregate, publication-safe model evidence
data/                   Ignored raw inputs and local DuckDB warehouse
```

## Responsible Use

The pipeline stores feed metadata only: title, summary, link, timestamps, and
source. It does not scrape full article bodies. Topic predictions are routing
signals, not factuality, political-bias, safety, or editorial-quality scores.

AG News is documented by its distributor for research and other
non-commercial activity. This project is a non-commercial portfolio
demonstration. See [DATA_LICENSES.md](DATA_LICENSES.md) and
[MODEL_CARD.md](MODEL_CARD.md).

## Checks

```powershell
uv run ruff check src tests demo
uv run pytest -q
uv run pip-audit --skip-editable
```

## License

Original code and documentation are released under the [MIT License](LICENSE).
External data and feed content retain their own terms.
