# README Maintenance Assistant

**Cost-aware README maintenance prediction for software pull requests.**

A research implementation combining engineered code-change features, UniXcoder semantic representations, and selective Qwen verification. The application supports local CPU inference and GPU-assisted screening with an interactive Streamlit interface and FastAPI backend.

Developed by **Om Yogeshbhai Patel** and **Bhadri Prasad Chandra Sekhar** for a software engineering research project at the University of Ottawa.

## Overview

Software changes may make project documentation outdated. Instead of invoking a language model for every pull request, the system first screens changes using complementary representations and selectively verifies weaker positive predictions within a fixed budget.

- **CPU screening:** TF-IDF, 80 engineered features, logistic regression.
- **Hybrid screening:** classical and UniXcoder-LoRA predictions combined with 75:25 weights.
- **Selective batch:** verify up to 10% of the entire incoming batch, prioritizing eligible alerts with the lowest hybrid scores.
- **Deep single-PR inspection:** examine one eligible above-threshold PR with change-grounded retrieval and the Qwen verifier; separate from the evaluated batch policy.

Inputs include GitHub PR URLs, JSON/JSONL uploads, and bundled example excerpts. The interface presents model scores, routing decisions, available documentation evidence, CSV/JSON exports and archived research results.

<p align="center"><img src="docs/screenshots/maintenance_alert_pipeline_horizontal.png" alt="Research architecture" width="490"></p>

## Application demonstration

The screenshots below were captured during the working CPU/Colab GPU demonstration. They are application outputs, not additional research benchmarks.

### Configure and analyze

![Application overview](docs/screenshots/application_overview.png)

### Inspect individual decisions

Apache Beam PR #12541 (archived partial excerpt): an initial maintenance alert is rejected by the verifier. This illustrates the decision flow, not independently validated correctness.

![Deep verification](docs/screenshots/deep_verification.png)

### Selective batch verification

Twenty original development PRs were screened, and two were verified (10% budget). Both verified alerts were retained; all 20 final alerts remained. This demonstrates routing and budget enforcement.

![Selective batch](docs/screenshots/selective_batch.png)

## Quick start — CPU application

Python **3.11**, Windows PowerShell (run from the repository root):

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv311\Scripts\python.exe -m unittest discover -s tests -v
.\.venv311\Scripts\python.exe -m uvicorn cpu_api:app --host 127.0.0.1 --port 8000
```

In another terminal, from the same folder:

```powershell
.\.venv311\Scripts\python.exe -m streamlit run portal.py
```

On Linux/macOS, use `python3.11 -m venv .venv311` and `.venv311/bin/python` instead of the Windows executable above.

Open [the application](http://localhost:8501) or [CPU API documentation](http://127.0.0.1:8000/docs). Select CPU screening and an example excerpt. The fitted CPU model is included; no GPU, dataset, or training is needed.

## GPU modes

A CUDA-capable NVIDIA GPU with BF16 support (e.g., L4/A100) is required. Install a CUDA-compatible PyTorch build before installing GPU dependencies. The first neural request downloads the required pretrained base models; the fitted adapters and heads are included.

```bash
python -m pip install -r requirements-gpu.txt
python validate_gpu.py
python -m uvicorn gpu_api:app --host 127.0.0.1 --port 8001
```

Use `http://127.0.0.1:8001` in the portal only when the GPU API runs on the same computer as Streamlit.

For Colab, use [Application_Demo_Colab.ipynb](research/Application_Demo_Colab.ipynb) in an L4 runtime. Upload/extract the repository ZIP or clone the repository; configure the repository path in its first cell. The notebook starts the API and optionally creates a password-protected HTTPS ngrok tunnel. In the local portal, enter the printed HTTPS URL and your chosen password. The username is `docsync`. Verify `/health` before use; close the tunnel when finished. Do not commit passwords or tokens, and never expose the unauthenticated API directly.

## API and inputs

| Endpoint | Function |
|---|---|
| `GET /health` | Service readiness |
| `POST /v1/screen` | CPU screening or GPU hybrid screening |
| `POST /v1/analyze` | GPU deep single-PR inspection |
| `POST /v1/analyze/batch` | GPU selective batch verification |
| `GET /v1/research/summary` | Archived research summaries |

Requests accept `{"records": [...], "urls": [...]}`. The record fields are `repo_name`, `pr_number`, `pr_title`, `pr_description`, `readme_base`, `files_patch`, and `files_changed`. See [example inputs](examples/). Up to 20 live GitHub URLs are supported per request; larger batches may use JSONL. An optional `GITHUB_TOKEN` environment variable can be used for GitHub API access. Live inputs may differ from historical snapshots.

## Research findings

| Metric | Archived result |
|---|---:|
| Eligible PRs / repositories | 27,050 / 805 |
| Hybrid development ROC-AUC | 0.9441 |
| Hybrid retrospective test ROC-AUC | 0.9156 |
| False-positive reduction vs hybrid screening | 15.06% |
| Selective policy test recall | 97.11% |
| Measured speedup vs unrestricted verification | 5.09× |

Structural grounding yielded limited aggregate gains. The predefined recall-preservation criteria were **not satisfied**. Scores predict historical maintenance labels, not independently established documentation inconsistencies. The application does not automatically repair documentation.

For the full methodology, dataset citation, code-to-evidence mapping, and reproducible analysis, see **[Research README](research/README.md)**. The [CPU evidence replay notebook](research/Replay_Reported_Results.ipynb) verifies the principal reported results from saved predictions without retraining.

## Repository layout

```text
README_Maintenance_Assistant/
├── README.md
├── portal.py, research_dashboard.py
├── engine.py, api.py, cpu_api.py, gpu_api.py
├── github_input.py, validate_gpu.py, cpu_policy.json
├── requirements-*.txt
├── src/                  # Research algorithms
├── models/               # Selected fitted inference artifacts
├── dataset/              
├── manifests/            # Original dataset split manifest
├── results/              # Archived experimental evidence
├── figures/              # Original research plots
├── examples/             # Partial archived inputs for demonstrations
├── tests/                # CPU/API acceptance checks
├── research/             # Methodology, portable notebooks, research tests
└── docs/                 # Architecture and genuine demo screenshots
```

Raw data is optional for ordinary application use and evidence replay. See the [data instructions](research/README.md#dataset) before downloading or redistributing it. Original result files, figure files and model weights have been retained. The application was exercised on a Windows Python 3.11 CPU environment and an authenticated Colab GPU service; the archived timings and research evaluation are distinct from these smoke tests.
