# GPU Power Prediction

Estimating instantaneous GPU board power from non-power telemetry (utilisation, clocks, temperature, P-state, PCIe traffic) on a consumer laptop GPU, and measuring how well that estimate generalises to **unseen sessions** and **unseen workloads**.

The project has two parts:

1. **A telemetry collector** that runs controlled synthetic and real GPU workloads while sampling NVML counters in a background thread, with nanosecond-timestamped phase events so every sample can be labelled with the workload that produced it.
2. **A modelling study** that compares a linear model against gradient-boosted trees under three increasingly strict evaluation splits, to separate interpolation from true generalisation.

> **Status:** early-stage research. One GPU, four collection runs, ~23k cleaned samples. The headline numbers below are reproducible from the committed data and notebooks, but come from a small dataset with known gaps, which are described in [Limitations](#limitations-and-threats-to-validity).

---

## Results at a glance

| Evaluation split | Model | Features | MAE (W) | RMSE (W) | MAPE* | R² |
|---|---|---|---:|---:|---:|---:|
| Random 80/20 (leaky upper bound) | Linear | raw + physics | 2.48 | 3.40 | 8.3 % | 0.939 |
| Random 80/20 (leaky upper bound) | XGBoost | EMA + physics | 0.21 | 0.56 | 0.8 % | 0.998 |
| Run holdout | Linear | raw + physics | 5.41 | 6.32 | 13.1 % | 0.724 |
| Run holdout | XGBoost | EMA + physics | **0.38** | 1.27 | 0.8 % | 0.989 |
| Workload holdout (mean of 10 folds) | XGBoost | EMA + physics | **1.60** | — | 5.5 % | — |
| Workload holdout, *matmul family only* | XGBoost | EMA + physics | **5.48** | — | 19.3 % | — |

\*MAPE is computed only on samples with true power > 15 W, to avoid dividing by near-idle readings. For scale: observed power ranges from 1.5 W (idle) to 45.7 W (power cap).

**How to read this table**

- **Same-session and cross-session interpolation is easy.** Within the workload configurations the model has seen, XGBoost tracks power to within about 0.4 W.
- **Generalising to a genuinely new workload is much harder.** The 1.60 W average for workload holdout is flattering, because most folds hold out one *configuration* while sibling configurations of the same family stay in training. The only fold that removes an entire workload family (all matmul configurations) has an error of **5.5 W (19 % MAPE)**, about 14× the run-holdout error. That fold is the most honest estimate available of performance on an unseen application.
- **Non-linearity matters.** XGBoost beats linear regression by 12–14× on both splits where both were evaluated. Note, however, that the two models also use different feature sets (see [Modelling](#3-modelling)), so this is not a clean model-only ablation.

---

## Hardware and software

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (Ada Lovelace), 45 W power limit |
| Driver / CUDA | 566.14 / CUDA 12.6 |
| OS | Windows 11 |
| Python | 3.14 |
| Key packages | torch 2.11.0+cu126, transformers 5.8.0, nvidia-ml-py 13.595, pandas 3.0, pyarrow 24.0, scikit-learn 1.8, xgboost 3.2, matplotlib 3.10 |

Each run writes `metadata.json` containing the GPU name, driver, torch/CUDA versions, hostname and timestamp.

---

## Methodology

### 1. Data collection

#### Sampler ([src/collector/sampler.py](src/collector/sampler.py))

A daemon thread polls NVML for device 0 on a fixed-period schedule. On each tick it records:

| Field | Source | Unit |
|---|---|---|
| `ts_ns` | `time.monotonic_ns()` | ns |
| `power_w` (**target**) | `nvmlDeviceGetPowerUsage` | W |
| `util_gpu`, `util_mem` | `nvmlDeviceGetUtilizationRates` | % |
| `clock_sm`, `clock_mem` | `nvmlDeviceGetClockInfo` | MHz |
| `temp` | `nvmlDeviceGetTemperature` | °C |
| `power_limit_w` | `nvmlDeviceGetPowerManagementLimit` (falls back to the constraints upper bound on laptop GPUs) | W |
| `fan_pct` | `nvmlDeviceGetFanSpeed` | % |
| `pstate` | `nvmlDeviceGetPerformanceState` | P0–P15 |
| `pcie_tx_kbps`, `pcie_rx_kbps` | `nvmlDeviceGetPcieThroughput` | KB/s |

Design choices:

- **Monotonic clock** for every timestamp, so samples and workload events share one time base and are immune to wall-clock adjustments.
- **Drift-free scheduling.** The next deadline is `previous deadline + period` rather than `now + period`. If the sampler falls behind, it resets instead of spinning to catch up.
- **Windows timer resolution** is raised to 1 ms (`timeBeginPeriod(1)`), because the default ~15.6 ms resolution would make a 20 ms sleep unreliable.
- **Per-field fault tolerance.** Any counter that is unsupported on the device is recorded as null rather than aborting the sample.

**Achieved sampling rate.** The target is 50 Hz, but because each tick makes about 11 NVML calls, the achieved rate is **18–20 Hz** (median inter-sample interval 50 ms, p95 57–75 ms). Furthermore, `power_w` changes between consecutive samples only ~45 % of the time, which implies that NVML refreshes the power reading at roughly 10 Hz on this device. The effective temporal resolution of the target is therefore about 100 ms.

#### Workloads ([src/workloads/](src/workloads/))

Every workload implements a `setup → run(duration) → teardown` protocol ([base.py](src/workloads/base.py)). The `run` method emits `phase_start` and `phase_end` events, and calls `torch.cuda.synchronize()` before each one, so that event timestamps bracket the GPU execution and not just the Python-side kernel launches.

| Family | Regime | Configurations in the main sweep |
|---|---|---|
| `matmul` | Compute-bound | N ∈ {2048, 4096} × fp32; N ∈ {4096, 8192} × fp16 |
| `memcopy` | Memory-bandwidth-bound | {256, 512} MB × stride {1, 4} × {fp32, fp16} (5 combinations) |
| `transformer` | Mixed (GPT-2 inference, fp16) | batch ∈ {1, 4, 8} × seq_len 128; batch 8 × seq_len 256 |

The orchestrator ([src/collector/runner.py](src/collector/runner.py)) runs each configuration for 60 s of launch time, followed by a 15 s idle gap so that power returns to baseline between phases. It then writes `samples.parquet` (with a fixed, typed schema), `events.parquet`, and `metadata.json` into `data/runs/<timestamp>/`.

> Because CUDA kernel launches are asynchronous, large matmuls keep queuing work during the 60 s loop. The final `synchronize()` then drains that queue, so matmul phases actually last **66–109 s**. Labels remain correct, because `phase_end` is emitted after the drain, but phase lengths are unequal: matmul makes up 40 % of the cleaned data.

#### Collected data

| Run | Samples | Duration | Contents |
|---|---:|---:|---|
| `20260508_023555` | 1,539 | 79 s | Pilot: 3 matmul configurations (early sampler version, no fan/power-limit fields) |
| `20260508_024406` | 1,485 | 79 s | Pilot: same 3 matmul configurations (no power-limit field) |
| `20260508_025746` | 1,538 | 79 s | Pilot: same 3 matmul configurations |
| `20260509_041311` | 20,301 | 1,108 s | **Full sweep:** all 13 configurations |
| `20260508_022936` | — | — | Empty (aborted run), skipped |

![Full telemetry timeline of the main sweep](results/timeline.png)

*Main sweep (`20260509_041311`). Grey bands are idle gaps; green/red dashed lines are phase start/end events. Matmul runs at a notably lower SM clock (~1.0–1.3 GHz) and power (~25 W) than memcopy (~2.0 GHz). Memory clock rises from 5.5 GHz to 8 GHz partway through the sweep. Transformer batches ≥ 4 sit at the 45 W power cap.*

### 2. Labelling and cleaning ([notebooks/01_explore_data.ipynb](notebooks/01_explore_data.ipynb))

1. **Labelling.** Each sample is assigned the workload whose `[phase_start, phase_end)` window contains its timestamp. All other samples are labelled `idle`. Note that `idle` therefore includes workload setup and teardown (for example, loading GPT-2 onto the GPU), not just a quiescent GPU.
2. **Warm-up exclusion.** The first 2 s of every phase are flagged and dropped (813 samples), so the model is not trained on the transition ramp.
3. **Sensor sanity rules.** A sample is dropped if any of the following holds: `power_w > power_limit_w`, `clock_sm == 0`, `temp > 90 °C`, or `power_w < 1 W`. Only the first rule ever fires (810 samples, 3.3 %). See the limitations section for why this rule is questionable.
4. **Output.** 24,863 raw samples become **23,302 cleaned samples**, written to `data/processed/samples_clean.parquet`.

| Workload | Clean samples | Mean power (W) | Mean SM clock (MHz) | Mean mem clock (MHz) |
|---|---:|---:|---:|---:|
| idle | 4,159 | 6.2 | 563 | 2,215 |
| matmul (4 configurations) | 9,409 | 30.8 | 1,325 | 5,684 |
| memcopy 256 MB s1 fp32 | 1,188 | 22.3 | 2,044 | 5,492 |
| memcopy 512 MB s1 fp32 | 1,134 | 21.4 | 1,976 | 5,487 |
| memcopy 256 MB s4 fp32 | 1,121 | 21.4 | 1,886 | 5,482 |
| memcopy 256 MB s1 fp16 | 748 | 20.6 | 1,834 | 5,487 |
| memcopy 512 MB s4 fp16 | 1,025 | 38.8 | 2,390 | 7,981 |
| transformer b1 s128 | 1,320 | 22.4 | 1,942 | 7,946 |
| transformer b4 s128 | 1,112 | 44.5 | 1,912 | 7,995 |
| transformer b8 s128 | 1,085 | 44.4 | 1,971 | 7,995 |
| transformer b8 s256 | 1,001 | 43.1 | 2,050 | 7,995 |

*Per-workload statistics are computed on the raw labelled samples, before cleaning. Clean-sample counts are after cleaning.*

![Operating-envelope coverage heatmap](results/coverage_heatmap.png)

*Mean power in each (GPU utilisation, SM clock) bin across all non-idle, post-warm-up samples. Only **134 of 819 bins (16 %)** in the plotted range were ever observed. Matmul and memcopy almost all sit in the 100 %-utilisation column, and partial-load behaviour is represented only by the transformer phases at ~1.9–2.4 GHz.*

### 3. Modelling ([notebooks/02_model.ipynb](notebooks/02_model.ipynb))

#### Features

Three layers of features are built:

1. **Raw telemetry:** `util_gpu`, `util_mem`, `clock_sm`, `clock_mem`, `temp`, `pstate`, `pcie_tx_kbps`, `pcie_rx_kbps`.
2. **EMA-smoothed telemetry:** an exponential moving average of each raw counter (α = 0.2, computed per run in timestamp order). The EMA is causal (`adjust=False`), so it could be computed online in a live power monitor.
3. **Physics-motivated terms.** CMOS dynamic power scales as *P ≈ α·C·V²·f*. NVML exposes no voltage, and voltage rises with frequency under DVFS, so activity × frequency and its square serve as proxies:
   - `active_sm = clock_sm_ema × util_gpu_ema / 100`
   - `active_sm_sq = active_sm²`
   - `active_mem = clock_mem_ema × util_mem_ema / 100`

`power_limit_w` is **deliberately excluded** from the features. On a single GPU it is constant (45 W), and it is missing in the two oldest pilot runs, so the only thing it can encode is *which version of the collector recorded the run*. An earlier version of the notebook included it. That inflated linear run-holdout accuracy (MAE 2.99 W instead of 5.41 W), because the held-out pilot run shares the "missing" value with one training pilot run, which let the model shortcut to a per-run intercept. This is a small but instructive case of group leakage through metadata.

The two models use different feature sets:

| Model | Feature set |
|---|---|
| Linear regression | raw + physics (12 features) |
| XGBoost | EMA + physics (11 features) |

XGBoost is configured with `n_estimators=500`, `max_depth=6`, `learning_rate=0.05`, and early stopping after 20 rounds on a 10 % validation slice of the training set.

The strongest single-feature correlations with power are `clock_mem` (r = 0.76), `active_sm` (0.75), `util_gpu` (0.70), `temp` (0.70) and `pstate` (−0.71).

#### Evaluation protocol

Neighbouring 50 ms samples are almost identical, so a naive random split mostly measures interpolation. Three splits of increasing strictness are therefore reported:

| Split | Construction | What it tests |
|---|---|---|
| **Random** | 80/20 shuffle over all samples | Leaky upper bound. Train and test samples interleave in time. Reported only for calibration. |
| **Run holdout** | `GroupShuffleSplit` by `run_id`, 20 % of runs held out | A new session on the same GPU: different thermal state and time of day, same workloads. |
| **Workload holdout** | Leave-one-workload-out over the 10 non-idle labels | A workload the model has never seen. This is the deployment question for a new application. |

Metrics: MAE, RMSE, R², and MAPE restricted to samples with true power > 15 W.

---

## Results

### Run holdout

![Predicted vs actual power, run-holdout XGBoost](results/predicted_vs_actual.png)

With only four runs, the 20 % group split holds out exactly **one** run: `20260508_024406`, a pilot run containing only matmul and idle (1,381 samples). Predictions follow the diagonal across the full 2–45 W range. The largest errors are under-predictions at the 45 W cap, where the cap clamps true power while the counters still indicate a high load.

### Workload holdout

![Per-workload MAE under workload holdout](results/workload_holdout_mae.png)

| Held-out workload | MAE (W) | MAPE | n |
|---|---:|---:|---:|
| **matmul (entire family)** | **5.48** | **19.3 %** | 9,409 |
| memcopy 512 MB s4 fp16 | 4.63 | 12.0 % | 1,025 |
| memcopy 256 MB s1 fp16 | 2.40 | 11.0 % | 748 |
| transformer b1 s128 | 0.73 | 3.2 % | 1,320 |
| transformer b4 s128 | 0.62 | 1.4 % | 1,112 |
| transformer b8 s256 | 0.62 | 1.6 % | 1,001 |
| memcopy 256 MB s1 fp32 | 0.59 | 2.6 % | 1,188 |
| memcopy 256 MB s4 fp32 | 0.42 | 1.9 % | 1,121 |
| memcopy 512 MB s1 fp32 | 0.40 | 1.9 % | 1,134 |
| transformer b8 s128 | 0.10 | 0.2 % | 1,085 |

Errors are large exactly where the held-out workload occupies a region of the operating envelope that nothing else in training covers (compare the coverage heatmap):

- **matmul** is the only workload that runs at 100 % utilisation with a low SM clock (mean 1.3 GHz, down to ~0.6 GHz) and a 5.5 GHz memory clock. Because all four matmul configurations share one label, holding it out removes that entire region from training.
- **memcopy 512 MB s4 fp16** is the only memcopy configuration that ran at the 8 GHz memory clock and 2.4 GHz SM clock. Its siblings in training all ran at 5.5 GHz, and it draws about 17 W more than they do.
- **Transformer and fp32 memcopy configurations** each have close siblings in training, so holding one out is largely interpolation.

The practical conclusion is that the model is an accurate interpolator of the (utilisation, clock, temperature) → power surface, but it does not yet extrapolate to unseen operating points.

### Feature importance

![XGBoost gain-based feature importance](results/feature_importance.png)

Share of total gain for the run-holdout model:

| Feature | Share of gain |
|---|---:|
| `active_sm_sq` | 83 % |
| `temp_ema` | 11 % |
| `util_gpu_ema` | 3 % |
| `active_sm` | 1 % |
| everything else | < 1 % each |

`active_sm` and `active_sm_sq` are monotonic transforms of each other, so for a tree model they offer identical splits, and the way gain is divided between them is arbitrary. Together, the activity × frequency term accounts for **84 %** of the gain, which supports the physics-motivated inductive bias. Temperature ranks second. This is plausibly a mix of real leakage-power dependence and temperature acting as a proxy for sustained load; the current data cannot separate the two.

---

## Limitations and threats to validity

These are listed deliberately. Most are cheap to fix, and they bound how far the numbers above should be trusted.

**Evaluation design**
- **The run holdout covers matmul only.** Three of the four runs are near-identical matmul pilots, so the held-out run is a replicate of configurations seen in training. The 0.38 W figure is not a cross-session estimate for memcopy or transformer workloads.
- **Workload holdout mixes granularities.** Matmul is labelled at family level, while memcopy and transformer are labelled per configuration. The 10-fold mean therefore averages one cross-family test with nine within-family tests. A leave-one-family-out split is the right headline metric.
- **No trivial baseline.** There is no predict-the-mean or per-P-state-lookup baseline yet against which to calibrate the gains.
- **Confounded model comparison.** Linear and XGBoost use different feature sets.

**Data**
- **One GPU, one machine, about 22 minutes of data.** Nothing here speaks to cross-device transfer.
- **Coverage is sparse and clustered.** 84 % of the (utilisation, SM clock) grid is unobserved. The memory-clock state also changed partway through the sweep, so memory clock is partly confounded with sweep order.
- **The over-limit filter removes legitimate samples.** Readings of 45.0–45.7 W against a 45 W cap are normal sensor overshoot. Dropping them (810 samples: 376 matmul and 372 transformer, plus some warm-up overlap) removes data from exactly the power-capped regime.
- **Target resolution.** Power refreshes at about 10 Hz, and sampling runs at about 19 Hz rather than the configured 50 Hz.
- **Provenance.** `git_sha` is null in all run metadata, because the repository had no commits when the runs were collected.

---

## Next steps

- [ ] Use leave-one-family-out as the headline generalisation metric, and add a mean baseline and a P-state lookup baseline.
- [ ] Collect several full sweeps across separate sessions (cold start versus heat-soaked, AC versus battery) so that run holdout covers every workload.
- [ ] Fill coverage gaps with an `idle`/partial-load workload, duty-cycled kernels to vary utilisation, and locked clocks (where the driver permits) to decouple clock from workload.
- [ ] Replace the over-limit filter with a tolerance band, so that power-capped samples stay in the data.
- [ ] Add a causal lag window (counter history over the previous 0.5–1 s) and evaluate a one-step-ahead forecast, not just a nowcast.
- [ ] Move the notebook logic into `src/data` and `src/models`, populate `pyproject.toml`, and add a CLI.

---

## Repository layout

```
configs/                 workloads.yaml (planned, currently empty)
data/
  runs/<timestamp>/      samples.parquet, events.parquet, metadata.json per collection run
  processed/             samples_clean.parquet (output of notebook 01)
notebooks/
  01_explore_data.ipynb  labelling, EDA, coverage, cleaning
  02_model.ipynb         features, models, evaluation splits, figures
results/                 figures referenced above (regenerated by the notebooks)
scripts/                 verify_run.py, plot_timeline.py: single-run sanity checks
src/
  collector/             sampler.py (NVML thread), events.py (event log), runner.py (orchestrator)
  workloads/             base.py (protocol), matmul.py, memcopy.py, transformer.py
  data/, models/, viz/, cli.py   placeholders for refactored pipeline code (currently empty)
```

## Reproducing

Requires an NVIDIA GPU with CUDA and NVML to collect new data. The analysis notebooks run on the committed data without a GPU.

```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; use .venv/bin/activate on Linux
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install transformers nvidia-ml-py pandas pyarrow numpy scikit-learn xgboost matplotlib jupyter

python src/collector/sampler.py      # 5 s self-test: achieved sample rate and field support
python src/collector/runner.py       # full ~18 min sweep, writes to data/runs/<timestamp>/
```

Then run `notebooks/01_explore_data.ipynb` followed by `notebooks/02_model.ipynb`. All splits and models use fixed seeds (`random_state=42`), so the committed results reproduce exactly.
