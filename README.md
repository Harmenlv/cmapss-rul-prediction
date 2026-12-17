# Sensor-Relation-Guided Adaptation of a Frozen Time-Series Foundation Model for RUL Prediction

Reference implementation for remaining useful life (RUL) prediction on the NASA C-MAPSS turbofan degradation benchmark. The proposed hybrid model uses a **frozen Chronos-2** time-series foundation model as a feature extractor and learns a lightweight, sensor-aware adaptation head. The architecture preserves the sensor/token structure of Chronos-2 embeddings, models sensor relationships with graph attention, processes the original multivariate window with a BiLSTM branch, and combines the two representations through adaptive gated fusion.

The repository includes the main training/evaluation implementation and auxiliary scripts for frozen-feature ridge probes and operating-condition error analysis. The supplied `run_final.sh` records the experiment commands used for a subset of the reported experiments; it does **not** launch every experiment described in the paper or supported by the main script. See [Experiment suite](#experiment-suite) for the distinction.

> **Dataset and checkpoints are not distributed here.** Obtain C-MAPSS from its official distribution and download the Chronos-2 weights from Hugging Face (see [Quick start](#quick-start)).

## Contents

- [Method at a glance](#method-at-a-glance)
- [Repository structure](#repository-structure)
- [Environment](#environment)
- [Dataset](#dataset)
- [Quick start](#quick-start)
- [Experiment suite](#experiment-suite)
- [Analysis scripts](#analysis-scripts)
- [Outputs and metrics](#outputs-and-metrics)
- [Reproducibility notes](#reproducibility-notes)
- [Known limitations and implementation notes](#known-limitations-and-implementation-notes)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [Contact](#contact)

## Method at a glance

Each engine is represented by 24 channels: 21 sensor measurements and 3 operational settings. The default window length is `W = 30` cycles. Every eligible sliding window from a training engine is used as a training sample, with the RUL label assigned at the final cycle of that window and capped at `--rmax` (default: 125). For each test engine, only its final window is evaluated. Predictions are clipped to `[0, rmax]`.

The proposed `chronos_bilstm` model follows these steps:

1. **Train-split-fitted feature scaling.** Scaling statistics are estimated from the training split and then applied to validation and test data. With `--cond_norm`, the implementation estimates separate statistics by the `os3` value (not by the full `(os1, os2, os3)` tuple). Groups with fewer than 50 training rows fall back to global statistics. The `os3` feature itself is globally standardised so that its regime information is not removed by within-group normalisation.
2. **Frozen Chronos-2 embeddings.** Each window is passed to Chronos-2 in inference mode. Chronos-2 parameters are not updated. The default `--embed_pool none` retains the sensor/token layout, producing features with sensor and token axes. Embeddings are cached and reused across runs when the cache key matches.
3. **Chronos projection and token pooling.** A trainable projection maps the frozen embeddings to the hidden dimension. A learned attention scorer pools tokens within each sensor. In the `no_temporal_adapter` ablation, this attention pooling is replaced by mean token pooling; the Chronos projection remains in place.
4. **Sensor-relation graph attention.** A dense multi-head graph-attention block operates over the sensor axis. The adjacency is constructed from the training split only, using absolute Pearson correlations, top-k neighbours per node (`--graph_topk`, default 6), symmetrisation, and self-loops. Validation and test samples are not used to estimate the graph.
5. **Chronos-side sensor aggregation.** The graph-adapted sensor representations are averaged over the sensor axis to obtain a Chronos-side sample representation.
6. **Raw-window BiLSTM branch.** A bidirectional LSTM processes the original scaled 24-channel window in its temporal order. A learned temporal attention scorer pools the BiLSTM outputs into a second sample representation.
7. **Adaptive cross-branch fusion.** A learned gate combines the Chronos-side and BiLSTM-side representations. The `no_fusion_gate` ablation replaces the learned gate with a fixed 0.5/0.5 average.
8. **RUL regression and regularisation.** A two-layer MLP predicts RUL. For the proposed hybrid and the `full` Chronos adapter mode, the training objective combines stage-weighted MSE with monotonicity and smoothness penalties. The LSTM-backbone control uses plain MSE instead; see [Model modes and comparison caveat](#model-modes-and-comparison-caveat).

For the main Chronos-adaptation training path, the objective is

\[
\mathcal{L}=\mathcal{L}_{\mathrm{stage\text{-}weighted\ MSE}}
+\lambda_{\mathrm{mono}}\mathcal{L}_{\mathrm{mono}}
+\lambda_{\mathrm{smooth}}\mathcal{L}_{\mathrm{smooth}}.
\]

The three RUL stages are separated at `rmax/3` and `2*rmax/3`. Their weights use **normalised square-root inverse frequency**, rather than unmodified inverse frequency. If `n_k` is the number of training windows in stage `k`, `N` is the total number of training windows, and `K=3`, the implementation first computes `sqrt(N/(K n_k))` and then normalises the three weights to have mean one.

Chronos-2 remains frozen throughout training. Only the adaptation modules, graph-attention block, BiLSTM branch (where present), fusion module, and regression head are trainable. The trainable-parameter fraction is recorded in `metrics.json` as `trainable_fraction_of_total`.

### Model modes and comparison caveat

`--mode` selects the model configuration. The modes are not all trained with an identical objective, so their results should not automatically be interpreted as a controlled comparison that isolates architecture alone.

| `--mode` | Implementation | Description |
|---|---|---|
| `full` | `ChronosRULAdapter` | Frozen Chronos-2 features with temporal projection/pooling and sensor graph attention. No raw-window BiLSTM branch. Uses the main weighted-MSE plus trajectory-penalty training path. |
| `chronos_bilstm` | `ChronosBiLSTMHybrid` | Proposed hybrid: frozen Chronos-2 branch, raw-window BiLSTM branch, and learned cross-branch gate. Uses the main weighted-MSE plus trajectory-penalty training path. |
| `lstm_backbone` | `RULModelLSTM` | Trainable per-sensor LSTM feature backbone followed by a Chronos-style adapter/graph/head. Its implementation is structurally different from the hybrid model and is trained with plain MSE, without the stage weighting, monotonicity penalty, or smoothness penalty. Treat it as an LSTM-backbone control under a different training configuration, not as a strict one-module encoder replacement. |
| `linear_probe` | Linear regressor on pooled frozen features | Evaluates the predictive information in frozen Chronos-2 features with a linear head and no learned nonlinear adaptation. |

The `lstm_backbone` control does not simply replace the Chronos encoder while leaving every other component and optimisation setting unchanged. It encodes each of the 24 channels with a trainable LSTM and then passes the resulting sensor features through an adapter. In addition, its training loop uses plain MSE. Any performance difference from `chronos_bilstm` therefore reflects both architectural and training-objective differences.

## Repository structure

| File | Role |
|---|---|
| `chronos2_rul_routeA_v8.2_fastfix.py` | Main entry point: data preparation, scaling, Chronos-2 embedding/caching, model definitions, training, evaluation, ablations, and run-table generation. |
| `run_final.sh` | Experiment launcher containing the command sequence used for the final run batch. It is environment-specific and does not cover every experiment supported by the main script. |
| `probe_ridge.py` | Ridge regression probe on cached frozen Chronos-2 features for user-specified `subset:fraction:seed` configurations. |
| `probe_export.py` | Batch ridge-probe runner over a predefined configuration grid; writes a consolidated CSV. |
| `cond_report.py` | Groups per-engine test predictions by operating-condition labels from `os1`, `os2`, and `os3`, then reports condition-level errors. |
| `cond_summary.py` | Aggregates condition-level rows by model mode for comparison. |

`requirements.txt` is not included; install the dependencies listed below.

## Environment

Python 3.10 or 3.11 is recommended. PyTorch with CUDA is recommended for practical embedding/training speed; CPU execution is supported but can be substantially slower.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install "chronos-forecasting>=2.0" numpy pandas scikit-learn tqdm
```

Notes:

- `chronos-forecasting>=2.0` provides `Chronos2Pipeline`. The main script checks the embedding output and raises an error if the installed pipeline API returns an incompatible structure.
- Chronos-2 weights are loaded from `--chronos_model`, which defaults to the Hugging Face model ID `amazon/chronos-2`. A local model directory can also be supplied.
- For offline execution, download the model snapshot in advance and set `HF_HOME` and `HF_HUB_OFFLINE=1` as appropriate.
- Install a PyTorch build compatible with the CUDA runtime and driver available on the machine. The example CUDA wheel command above is only an installation example; adjust it to the target environment.

## Dataset

Download the NASA C-MAPSS turbofan dataset from its official distribution and comply with the applicable data terms. The raw dataset files must not be committed to this repository.

Expected layout (`--data_dir` points to the directory containing the text files):

```text
data/cmapss/
├── train_FD001.txt   test_FD001.txt   RUL_FD001.txt
├── train_FD002.txt   test_FD002.txt   RUL_FD002.txt
├── train_FD003.txt   test_FD003.txt   RUL_FD003.txt
└── train_FD004.txt   test_FD004.txt   RUL_FD004.txt
```

`--data_dir` can be omitted if the data are discoverable through the script's fallback locations: `CMAPSS_DATA_DIR`, `/kaggle/input`, and the current working directory.

```bash
# macOS / Linux
export CMAPSS_DATA_DIR="/path/to/cmapss"

# Windows PowerShell
$env:CMAPSS_DATA_DIR = "D:\data\cmapss"
```

## Quick start

Run the proposed hybrid model once on FD001:

```bash
python chronos2_rul_routeA_v8.2_fastfix.py \
  --mode chronos_bilstm --ablation full --cond_norm \
  --window 30 --rmax 125 --subsets FD001 --seeds 42 \
  --data_dir ./data/cmapss --output_dir runs/FD001_s42
```

Run a short end-to-end smoke test (FD001, one seed, 8 epochs):

```bash
python chronos2_rul_routeA_v8.2_fastfix.py \
  --quick_hybrid --data_dir ./data/cmapss --output_dir runs/smoke
```

Before using `run_final.sh` or the analysis scripts, edit the absolute paths near the top of each file. The supplied paths refer to a particular AutoDL environment and will not work on most machines without modification.

| File | Paths/variables to update |
|---|---|
| `run_final.sh` | `PY` (Python executable), `S` (main script if moved), `M` (Chronos-2 model directory), `D` (C-MAPSS data directory), `C` (cache directory), `O` (output directory), and the working directory in `cd`. |
| `probe_ridge.py`, `probe_export.py` | `CC` (Chronos feature cache) and `PC` (preparation cache). |
| `cond_report.py` | `DATA` (C-MAPSS data directory) and `ROOT` (experiment output root). |
| `cond_summary.py` | Input path for `cond_rows.csv`. |

The main script writes the shared Chronos embedding cache under `CACHE/_chronos2_shared_cache_v5/` and the prepared-window/label/graph cache under `CACHE/_prep_cache_v7/`. The analysis scripts expect compatible cache files at those locations. Keep cache directories writable and avoid mixing caches generated with incompatible data, windows, normalisation flags, or code versions.

## Experiment suite

The main script supports a broader experiment suite through command-line arguments. The `run_final.sh` file, however, executes only the configurations listed below. Distinguish experiments supported by the code from experiments actually launched by this particular shell script.

### Experiments supported by the main script

| Experiment | Main-script configuration |
|---|---|
| Multi-subset evaluation | `--subsets FD001 FD002 FD003 FD004` with multiple seeds, e.g. `--seeds 42 43 44`. |
| Reduced-data evaluation | `--data_fractions 0.1 0.3 1.0`. |
| Cross-subset transfer | `--cross_train FD002 --cross_test FD004` (both arguments must be supplied). |
| Frozen-feature linear probe | `--mode linear_probe`; separate ridge probes are provided by `probe_ridge.py` and `probe_export.py`. |
| LSTM-backbone control | `--mode lstm_backbone`. This control has a different architecture and plain-MSE training objective; see the caveat above. |
| Module/objective ablations | `--ablation` supports `no_temporal_adapter`, `no_graph`, `no_fusion_gate`, `no_stage_weighting`, `no_monotonic`, `no_smoothness`, and `all`. |
| Cost and resource accounting | Run metrics include parameter counts/fractions, timing, and peak CUDA memory where available. |

### Configurations launched by `run_final.sh`

The supplied shell script uses `--split_seed 42`, `--cond_norm`, `--window 30`, `--rmax 125`, `--embed_pool none`, `--cache_dtype f16`, and `--amp off`. Its run list is:

- FD002, FD003, and FD004: full-data proposed hybrid runs with seeds 42, 43, and 44.
- FD001: 30%-data proposed hybrid runs with seeds 42, 43, and 44.
- FD001: 30%-data ablations for `no_temporal_adapter`, `no_graph`, `no_fusion_gate`, and `no_stage_weighting`, each with seeds 42, 43, and 44.
- FD001: full-data proposed hybrid runs for seeds 43 and 44. The script assumes any other required FD001 full-data run (for example seed 42) is already available or run separately.
- FD001: 10%-data proposed hybrid runs with seeds 42, 43, and 44.
- FD001: LSTM-backbone control runs at 10%, 30%, and 100% data, each with seed 42 only.

The supplied `run_final.sh` does **not** launch cross-subset transfer, the ridge-probe scripts, `no_monotonic`, or `no_smoothness`. Those experiments require separate commands or scripts if they are part of the reported paper results. Do not describe them as having been executed by `run_final.sh` alone.

The `run_final.sh` script is an experiment record for the original environment, not a portable one-command installer. Check its paths and output directories before execution. It uses `set -u` and logs individual run success/failure, but it does not make the full suite transactional.

## Analysis scripts

### Frozen-feature ridge probe

The ridge scripts fit a standardised ridge regressor to pooled cached Chronos-2 features. Example:

```bash
python probe_ridge.py FD001:0.3:42 FD004:1.0:42
```

`probe_export.py` runs its predefined grid and writes `probe_results.csv` to the path configured in the script.

**Important metric/validation caveats for the current probe scripts:**

- The current `probe_ridge.py` and `probe_export.py` implementations use a NASA-score residual sign convention opposite to the one used by the main script. Their reported NASA values should therefore not be compared with the main model's NASA values until the probe functions are corrected to use the same convention.
- The scripts currently use `RidgeCV(..., cv=5)`, which performs ordinary sample-level cross-validation. Sliding windows from the same engine are correlated, so windows from one engine can be distributed across folds. For an engine-independent model-selection estimate, use an engine-grouped cross-validation procedure (for example, `GroupKFold` with engine IDs) and ensure that group IDs are aligned with the cached training windows.

RMSE and MAE are not affected by the NASA-score sign-convention issue. Nevertheless, probe results should be reported with their own validation protocol and should not be presented as directly equivalent to an engine-grouped evaluation unless the CV procedure is changed.

### Operating-condition error analysis

FD002 and FD004 contain multiple operating regimes. The condition-reporting scripts join per-engine predictions to the test files using `(unit, cycle)` and report error grouped by the operating-setting tuple `(os1, os2, os3)`. This reporting grouping is distinct from the optional training normalisation, which groups by `os3` only.

```bash
python cond_report.py     # writes cond_rows.csv and cond_table.csv
python cond_summary.py    # aggregates condition rows by model mode
```

Update the data and output paths in the scripts before running them.

## Outputs and metrics

A typical run directory contains:

| File | Content |
|---|---|
| `metrics.json` | Scalar metrics and run configuration, including RMSE, MAE, R², NASA score, per-engine NASA, bias, late ratio, p90/worst absolute error, condition diagnostics where applicable, timing, peak CUDA memory, and trainable-parameter fraction. |
| `test_predictions.csv` | `unit, cycle, true_RUL, pred_RUL, error` for the final window of each test engine. |
| `per_engine_metrics.csv` | Per-engine error metrics and diagnostics. |
| `per_condition_metrics.csv` | Condition-level metrics where condition reporting is available (notably FD002/FD004). |
| `training_history.csv` | Epoch-level training/validation history; fields differ slightly between training modes. |

The output root may also contain `all_runs.csv` (one row per run/configuration) and `compare_modes.csv` (metrics compared within protocol groups). `--merge_from` can rebuild/merge run tables from existing output directories without rerunning training.

**Metric conventions.** RMSE and MAE are measured in flight cycles. The NASA scoring function is asymmetric and penalises over-estimating RUL more heavily than under-estimating it. The raw score scales with the number of test engines, so the main script reports both total NASA score and per-engine NASA score. `late_ratio` is the fraction of test predictions for which predicted RUL exceeds true RUL. Always report the subset, data fraction, seed, split seed, RUL cap, window length, model mode, ablation, and training protocol alongside results. Values from different protocols are not automatically comparable.

## Reproducibility notes

- **Engine-wise split:** training and validation engines are disjoint. Windows from a validation engine are not included in the training set.
- **Fixed split seed:** the default `--split_seed` is 42. In the supplied final script it is explicitly fixed at 42 across model seeds. Thus, changing `--seeds` changes model initialisation/training randomness but does not create a new engine-level train/validation split. The current experiment protocol does not characterise variance across split seeds.
- **Train-only preprocessing:** scaling statistics and the sensor graph are estimated from the training split. At data fractions below 1.0, preprocessing is re-fitted on the retained training subset rather than using the dropped engines.
- **Graph construction:** the sensor adjacency is estimated from training windows only and held fixed during model training/evaluation.
- **Chronos caching:** embeddings are cached. If a cache appears stale or a tensor-shape mismatch occurs, rerun with `--force_reembed` and verify the cache directory and configuration flags.
- **Numerical reproducibility:** results may vary with hardware, PyTorch/CUDA/cuDNN versions, mixed precision settings, and cache dtype. The supplied `run_final.sh` sets `--amp off` and `--cache_dtype f16`. Use `--deterministic` when deterministic cuDNN behaviour is required on a compatible machine; this does not guarantee bitwise identity across different hardware/software stacks.
- **External baselines:** values merged through `--baseline_csv` are imported from prior publications or external sources; they are not rerun by this repository. Label them as external baselines and report their original protocols.
- **Training-mode differences:** in particular, the `lstm_backbone` branch uses plain MSE while the main Chronos training path uses stage weighting and trajectory penalties. State this difference when interpreting comparisons.

## Known limitations and implementation notes

- Only one time-series foundation model (Chronos-2) is evaluated. The results do not establish that the same adaptation strategy transfers to other foundation models.
- C-MAPSS is a simulated, single-fleet benchmark. Its results should not be interpreted as guaranteed field performance.
- The optional condition normalisation groups by `os3`, whereas condition-wise test reporting uses the full `(os1, os2, os3)` tuple. These are intentionally different operations and should be described precisely.
- The supplied `run_final.sh` fixes the engine split seed at 42. Variability across alternative engine-level splits is not characterised by that script.
- The LSTM-backbone control differs from the proposed hybrid in both architecture and loss configuration; it is not a perfectly isolated encoder-swap ablation.
- The current ridge-probe scripts have a NASA-score sign-convention inconsistency relative to the main script and use sample-level `RidgeCV` folds. Correct these issues before using probe NASA values as directly comparable evidence.
- The `no_temporal_adapter` switch in the hybrid model disables learned token-attention pooling and uses mean token pooling; it does not remove the Chronos projection layer or the entire Chronos feature-adaptation branch.
- The final shell script runs only the configurations enumerated above. Other experiments supported by the main script must be launched separately and recorded independently.

## Citation

If you use this code, please cite the associated paper and the original C-MAPSS dataset source. The manuscript is currently under review; replace the placeholder bibliographic fields when the publication details become available.

```bibtex
@article{xie2026rul,
  title   = {Sensor-Relation-Guided Adaptation of a Frozen Time-Series Foundation
             Model for Remaining Useful Life Prediction},
  author  = {Xie, C. and Xu, W. and Zhang, M. and Shao, H.},
  journal = {Under Review},
  year    = {2026},
  doi     = {DOI}
}
```

## Acknowledgements

This work benefited from the contributions and support of colleagues and students.

- **Xiang Li**, a graduate student in the research group, contributed to the analysis and organisation of the experimental results and the curation of supporting materials. Her contribution is gratefully acknowledged.
- **The teaching assistants** are thanked for their assistance during the preparation of this work.

## Contact

Publications, citations, and research updates:
[Google Scholar](https://scholar.google.com/citations?user=d3mvChQAAAAJ&hl=en)

If this project is useful in your research, a citation is appreciated.
