# Research implementation and evidence

**Combining Expert and Semantic Representations for Cost-Aware README Maintenance Prediction**

Om Yogeshbhai Patel and Bhadri Prasad Chandra Sekhar — University of Ottawa.

This repository accompanies the course report. The archived numerical results are under [`results/`](../results/), and original plots under [`figures/`](../figures/). The portable notebooks call the readable research source in [`src/`](../src/); they are not personal executed Colab notebooks. They have no saved outputs or hard-coded personal Drive locations. The application loads the selected fitted models without retraining.

## Inspect the reported results without a GPU

From the repository root in a Python 3.11 virtual environment:

```bash
python -m pip install -r requirements-research.txt
python -m jupyterlab
```

Open **[Replay_Reported_Results.ipynb](Replay_Reported_Results.ipynb)** and run all cells. It reads the archived split manifest, recalculates ranking and classification metrics, replays the proposed frozen policy, and displays archived plots, timing measurements and confidence intervals. No raw data, GPU, network, or training is required. It does not produce new experimental claims or overwrite the archive.

## Dataset

Source: H. Gao, H. Y. Lin, C. Treude, G. Gay, and M. Zahedi, *Does My README File Need To Be Updated? Exploring LLM-Based README Maintenance*, arXiv:2603.00489, version 2 (2026). [Paper](https://arxiv.org/abs/2603.00489) · [Released dataset on Zenodo, record 18654598](https://zenodo.org/records/18654598).

The original downloaded archive contains 15,203 positive and 15,188 negative PR records. The final reconstruction retains 27,050 eligible records from 805 repositories after deduplication and eligibility checks. Labels refer to observed historical README edits, not independently validated maintenance requirements.

For full reconstruction or the 20-PR original-input demo, extract the original files into the repository's `dataset/` folder:


Raw data is not bundled and is ignored by Git by default. Alternatively set the environment variable `README_MAINTENANCE_DATA` to the dataset directory or original ZIP. Before publishing raw files, verify the original dataset's redistribution terms, source-code licensing obligations, and individual file sizes; the source link alone is sufficient for the artifact package. For GitHub, use Git LFS for files above the regular Git size limit if redistribution is permitted. Do not re-save or normalize the raw files if exact source-byte matching is desired.

The original file digests are recorded in [`dataset_summary.json`](../results/00_dataset/dataset_summary.json). The original [`dataset_manifest.csv`](../manifests/dataset_manifest.csv) records repository-disjoint membership. The paper's published cohort size differs from the downloaded archive; the report describes the reconstruction of the latter.

| Partition | PRs | Positive | Negative | Repositories |
|---|---:|---:|---:|---:|
| Train | 18,990 | 8,705 | 10,285 | 563 |
| Development | 4,127 | 1,861 | 2,266 | 121 |
| Retrospective test | 3,933 | 1,972 | 1,961 | 121 |

## Research methodology and evidence mapping

### Dataset preparation — report V-B

Inventory, deduplication, eligibility, grouped splits, source/README evidence, token/character lengths and leakage diagnostics. The prediction input excludes historical README edit targets and edit locations.

| Code | Archived evidence |
|---|---|
| [Notebook 00](notebooks/00_Dataset_and_Validity.ipynb), [`data.py`](../src/data.py), [`validity.py`](../src/validity.py), [`features.py`](../src/features.py) | [Dataset summary](../results/00_dataset/dataset_summary.json), [split totals](../results/00_dataset/split_totals.csv), [eligibility audit](../results/00_dataset/eligibility_audit.csv), [duplicates](../results/00_dataset/duplicate_audit.csv), [evidence availability](../results/00_dataset/evidence_availability.csv) |
| `data.inventory`, `data.token_audit`, `data.examples` | [Language distribution](../results/00_dataset/language_distribution.csv), [length statistics](../results/00_dataset/length_statistics.csv), [token sample](../results/00_dataset/token_length_sample.csv), [representative cases](../results/00_dataset/representative_cases.json), [temporal/leakage audit](../results/00_dataset/temporal_and_leakage_audit.csv) |

### RQ1 — Hybrid maintenance screening (report III-B, IV-A, V-D)

Adapt CoCC's engineered feature principles to PR-level data and SEOCD's complementary representation principle to independently trained classifiers. The classical branch combines sparse TF-IDF and 80 numerical features with logistic regression. The semantic branch uses UniXcoder with LoRA and a binary prediction head. The final score is `0.75 * classical + 0.25 * semantic`; fusion is selected on development data. Individual variants, feature families, and adapter rank are compared.

| Code | Archived evidence |
|---|---|
| [Notebook 01](notebooks/01_Hybrid_Screening.ipynb), [`features.py`](../src/features.py), `screening.train_classical` | [Feature dictionary](../results/01_screening/feature_dictionary.csv), [classical metrics](../results/01_screening/classical_metrics.csv), [classical predictions](../results/01_screening/classical_predictions.csv) |
| [`screening.py`](../src/screening.py): `train_semantic`, `finalize_r1` | [Semantic metrics](../results/01_screening/semantic_metrics.csv), [semantic predictions](../results/01_screening/semantic_predictions.csv), [fusion sensitivity](../results/01_screening/fusion_sensitivity.csv), [development predictions](../results/01_screening/development_predictions.csv), [final development metrics](../results/01_screening/final_model_metrics.csv), [repository bootstrap](../results/01_screening/repository_bootstrap.csv), [cumulative recall](../results/01_screening/cumulative_recall.csv) |
| `policy.test` (Notebook 03); CPU evidence replay | [Retrospective R1 test scores](../results/03_cascade/test_r1_scores.csv) |

| Model | Development ROC-AUC / AP | Retrospective test ROC-AUC / AP |
|---|---|---|
| Classical | 0.9352 / 0.9142 | 0.9013 / 0.8893 |
| Joint UniXcoder (rank 16) | 0.9089 / 0.8884 | 0.8639 / 0.8640 |
| Hybrid | **0.9441 / 0.9257** | **0.9156 / 0.9043** |

![Original fusion sensitivity](../figures/01_fusion_sensitivity.png)

### RQ2 — Change-grounded evidence (report III-C, IV-B, V-D)

Adapt Lee et al.'s structural change principle to available PR patches. Candidate declaration/configuration changes guide retrieval of the top three README chunks using BGE; raw queries provide the fallback. The Qwen2.5-Coder-1.5B-Instruct classifier uses QLoRA. S1 compares raw and structured retrieval; S2 adds explicit rule conditioning. Zero-shot inference is an additional comparator from the original study.

| Code | Archived evidence |
|---|---|
| [Notebook 02](notebooks/02_Change_Grounded_Verification.ipynb), [`rules.py`](../src/rules.py), [`retrieval.py`](../src/retrieval.py), `verifier.extract`, `verifier.context_batches` | [Rule coverage](../results/02_verification/rule_coverage.csv), [rule distribution](../results/02_verification/rule_category_distribution.csv), [sample manifest](../results/02_verification/slm_sample_manifest.csv), [retrieval diagnostics](../results/02_verification/retrieval_diagnostics.csv), [retrieval summary](../results/02_verification/retrieval_summary.csv) |
| [`verifier.py`](../src/verifier.py): `train_one`, `evaluate_dev`, `zero_shot` | [Paired scores](../results/02_verification/paired_verifier_scores.csv), [verifier metrics](../results/02_verification/verifier_metrics.csv), [bootstrap](../results/02_verification/verifier_bootstrap.csv), [zero-shot predictions](../results/02_verification/zero_shot_predictions.csv) |
| `policy.test` and `analysis.qualitative` | [Test verifier scores](../results/03_cascade/test_verifier_scores.csv), [test paired decisions](../results/04_analysis/test_paired_decision_changes.csv), [qualitative cases](../results/04_analysis/qualitative_cases.jsonl) |

S1 raw/structured development ROC-AUC: 0.9365/0.9368 on 3,260 matched PRs. Retrospective S1 test ROC-AUC: 0.8512/0.8466 on the same 2,597 above-gate evidence-available records. Retrieval Hit@3 is 0.6543 raw versus 0.6434 structured (1,377 evaluable positives). No aggregate structural advantage was established. Matched test decisions favor structured retrieval modestly: ten historical errors corrected and one introduced. S2 as implemented underperformed S1 on ranking.

The original RQ2 execution encountered a zero-shot quantization loader failure after supervised scoring. The supervised scores were recovered and the zero-shot loader corrected in the original research execution. Notebook 02 includes that same loader correction for a fresh run (exclude `lm_head` and `model.embed_tokens` from quantization). The archived scores are unchanged. No standalone original executed Notebook 02 is claimed.

### RQ3 — Cost-aware selective verification (report III-D, V-D)

The original policy calibrates a screening threshold on development data with grouped folds, then ranks eligible above-gate PRs by ascending hybrid score. The verifier may examine at most `floor(0.10 * N)` PRs. Above-gate predictions with missing evidence or outside the budget remain alerts; below-gate cases remain negative. The selected verifier is S1 with structured retrieval. FrugalGPT is related literature for the cost-aware principle, not a reproduced algorithm.

| Code | Archived evidence |
|---|---|
| [Notebook 03](notebooks/03_Selective_Cascade.ipynb), [`policy.py`](../src/policy.py): `route`, `fit`, `nested`, `calibration` | [Frozen policy](../results/03_cascade/frozen_policy.json), [fold manifest](../results/03_cascade/fold_manifest.csv), [nested metrics](../results/03_cascade/nested_metrics.csv), [budget sensitivity](../results/03_cascade/budget_sensitivity.csv), [matched recall](../results/03_cascade/matched_recall.csv) |
| `policy.test`, `policy.apply`, `policy.metrics`, `policy.paired_decisions` | [Test predictions](../results/03_cascade/final_test_predictions.csv), [test metrics](../results/03_cascade/final_test_metrics.csv), [paired confidence intervals](../results/03_cascade/final_test_bootstrap.csv), [recall assessment](../results/03_cascade/recall_assessment.json) |
| `policy.measure_operational`, [Notebook 04](notebooks/04_Statistical_and_Qualitative_Analysis.ipynb), [`analysis.py`](../src/analysis.py): `qualitative`, `robustness`, `report_figures` | [Operational timing](../results/03_cascade/operational_timing.csv), [runtime summary](../results/04_analysis/operational_summary.csv), [prevalence sensitivity](../results/04_analysis/prevalence_sensitivity.csv), [report tables](../results/04_analysis/) |

| Policy (retrospective test N = 3,933) | FP | Recall | Precision | Verifier calls |
|---|---:|---:|---:|---:|
| Hybrid | 890 | 97.46% | 68.35% | 0 |
| Threshold-only control | 882 | 97.41% | 68.53% | 0 |
| Raw selective | 777 | 97.26% | 71.17% | 393 |
| Unrestricted eligible verification | 818 | 97.01% | 70.05% | 2,597 |
| Proposed selective | **756** | 97.11% | **71.70%** | 393 |

The proposed policy reduces false positives by 15.06% against hybrid screening. Measured runtime decreases from 1,030.72 s to 202.46 s versus unrestricted eligible verification (5.09×). The observed recall of 97.11% and the lower confidence bound for recall change do not satisfy the predefined requirements of at least 98% observed recall and a lower bound strictly greater than −0.5 percentage points.

![Original measured computation](../figures/03_operational_cost.png)

### Application (report IV-D)

[`engine.py`](../engine.py) uses the archived selected classical model, joint rank-16 UniXcoder adapter/head, S1 adapter and frozen policy. [`api.py`](../api.py) exposes inference, [`github_input.py`](../github_input.py) retrieves PR data, [`portal.py`](../portal.py) presents decisions and evidence, and [`research_dashboard.py`](../research_dashboard.py) displays the archived evidence. The CPU-only threshold is an application configuration derived from saved development scores; no separate CPU benchmark is asserted. [`tests/`](../tests/) and [`validate_gpu.py`](../validate_gpu.py) provide implementation checks. See the [main README](../README.md) for demonstrations.

## Optional full reconstruction

The original training and evaluation functions are included for inspection and reruns. For full reconstruction, use a compatible Python 3.11 environment, the original dataset, and sufficient disk space. Install `requirements-research.txt` for CPU work. For tokenizer audits in Notebook 00, also install the pinned `transformers`, `huggingface-hub`, and `tokenizers` versions in `requirements-colab.txt`. For Notebooks 01–03, install a CUDA-compatible PyTorch build and `requirements-gpu.txt` in addition to `requirements-research.txt`. L4/A100 BF16 GPU and network access to base models are required for those stages; CPU is sufficient for 00 and 04. Exact scores or timings can vary with hardware, library versions and nondeterminism.

1. Open Jupyter from the repository root, or set `README_MAINTENANCE_ROOT` to its absolute path. In Colab, first clone/extract the repository and set that variable to its location (no private Drive dependency).
2. Place the raw files under `dataset/` or set `README_MAINTENANCE_DATA`.
3. Run Notebooks 00, 01, 02, 03 and 04 sequentially, using the same `README_MAINTENANCE_RUN` directory (default `research_runs/run_01`). Start a fresh kernel between notebooks. All newly fitted artifacts, manifests and outputs are written separately from the archived results. Never point the run directory at the repository itself.
4. For a new attempt, select a new empty run directory. Keep the dataset location stable within a run. The source consistency guards prevent silently mixing incompatible artifacts.

The portable notebooks retain the original research algorithms; only environment/path setup, the already executed RQ2 correction, and presentation/export steps have been adapted. Human-review generation/aggregation is not included in the final analysis notebook; the original extraction function may still generate blank review templates locally. They are not completed evaluations and should not be published as findings. The archived [review status](../results/04_analysis/human_review_status.json) records zero paired completed reviews. No independent silver-label evaluation or repair experiment is claimed. The source includes optional helper routines that are not reported as completed experiments.

The original frozen policy receipt is retained byte-for-byte. It also records four historical documentation files intentionally omitted from this streamlined distribution. Inference checks all remaining recorded artifacts; only equivalent line-ending differences in text files are tolerated. The original source modules, weights, recorded results and plots are unchanged. Newly reconstructed runs generate their own receipts. Archived provenance may retain the original execution paths; those paths are not runtime requirements.

## Interpretation and limitations

Historical edits are proxy labels, and partial source patches may omit relevant evidence. The previously inspected repository-disjoint test partition is retrospective, not independent confirmatory evidence. Repository bootstrap intervals are conditional on the fitted models/policies. The dataset is positive-enriched, so deployment precision may differ. Full neural training and complete Qwen score parity have not been rerun for this release. The CPU evidence replay and existing automated CPU/API checks passed; the original app was exercised locally and on Colab. The portable full-reconstruction notebooks and revised GPU setup have been syntax-checked, not fully executed end-to-end in this release.

## Research foundations

The following works are already cited in the report (no additional methodological references):

- Gao, Treude, and Zahedi, *Adapting Installation Instructions in Rapidly Evolving Software Ecosystems*, IEEE TSE, 2025. [DOI](https://doi.org/10.1109/TSE.2025.3552614).
- Gao et al., *Does My README File Need To Be Updated? Exploring LLM-Based README Maintenance*, 2026. [Paper](https://arxiv.org/abs/2603.00489); dataset linked above.
- Huang et al., *Are your comments outdated? Toward automatically detecting code-comment consistency*, JSEP, 2025. [DOI](https://doi.org/10.1002/smr.2718).
- Cui et al., *SEOCD: Detecting obsolete code comments by fusing semantic features and expert features*, ESWA, 2025. [DOI](https://doi.org/10.1016/j.eswa.2025.127470).
- Lee, Heo, and Dearstyne, *Can LLMs Update API Documentation?*, IEEE ICSME, 2025. [DOI](https://doi.org/10.1109/ICSME64153.2025.00048).
- Chen, Zaharia, and Zou, *FrugalGPT: How to use large language models while reducing cost and improving performance*, TMLR, 2024. [Paper](https://openreview.net/forum?id=cSimKw5p6R).

The course report contains the complete reference list, including the model and adaptation technologies.
