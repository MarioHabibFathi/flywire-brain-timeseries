# FlyWire Connectome Reservoir & Reinforcement Learning for Time Series (`biocrrl`)

**Biologically-constrained reservoir computing, dopaminergic three-factor synaptic plasticity, and reinforcement learning on the adult *Drosophila melanogaster* whole-brain connectome (FlyWire v783) for time-series classification, early decision-making, and non-stationary forecasting.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Backends: PyTorch & TensorFlow](https://img.shields.io/badge/backends-PyTorch%20%7C%20TensorFlow%202-ee4c2c.svg)](#python-estimator-quickstart)
[![API: scikit-learn compatible](https://img.shields.io/badge/API-scikit--learn%20estimators-f7931e.svg)](#python-estimator-quickstart)
[![Connectome: FlyWire v783](https://img.shields.io/badge/connectome-FlyWire%20v783%20(CC--BY%204.0)-2ea44f.svg)](#connectome-data--attribution)

---

## Overview

Modern sequence models (LSTMs, TCNs, Transformers) rely on dense, homogeneous layers trained end-to-end with backpropagation through time (BPTT). Biological nervous systems instead evolved sparse, modular, heavy-tailed recurrent circuits governed by **Dale's law** and local neuromodulatory reward signals.

`biocrrl` turns the synapse-resolution adult *Drosophila melanogaster* whole-brain connectome (**FlyWire materialization 783**: `136,482` connected proofread neurons and `4,916,231` directed edges at $\theta_{\text{syn}} \ge 3$ across `79` neuropils and `11` functional super-regions, including `29,631` plastic Kenyon-Cell $\to$ Mushroom-Body-Output-Neuron synapses) into:

1. **A Falsifiable Scientific Benchmark Suite** — comparing real biological brain circuits against neuron-, edge-, degree-, weight-, and Dale-matched null surrogates (`Erdős–Rényi`, `Watts–Strogatz`, `Maslov–Sneppen`, and connected-BFS `snowball` subgraphs) without distorting the empirical hub structure (`weight_norm="none"` by default).
2. **A Drop-In `scikit-learn` Time-Series Engine (`BioCRRLClassifier`, `BioCRRLForecaster`)** — strictly decoupled from UI and benchmark loaders so it can be embedded directly into external time-series platforms, with **zero-pickle** `.biocrrl` (`zip` + RFC-8259 JSON + `safetensors`) checkpoints and dual **PyTorch (CUDA/CPU)** and **TensorFlow 2 / Keras 3** sparse backends.
3. **An Interactive 5-Tab Researcher Workbench (`Streamlit`) & Headless Batch CLI** — featuring 1-click dataset downloads (**128 UCR**, **30 UEA**, and **61 Monash** `.tsf` archives), custom CSV/TSV/NPZ uploads, tunable chaotic dynamical simulators (Mackey–Glass, Lorenz-63, Lorenz-96), **offline Top-10 published SOTA leaderboards** (40 UCR classifiers & 27 Monash forecasting models), live `TensorBoard` & `MLflow` tracking, and crash-safe resumable multi-dataset sweeps.

> **Research & PhD Inquiries:** Created by **Mario Habib Fathi**. I am actively seeking **PhD positions and research collaborations** in **Time-Series Machine Learning, Reinforcement Learning, and Connectome-Constrained Computational Neuroscience** — see [Author & PhD Research Opportunities](#author--phd-research-opportunities).

---

## Research Intuition & Core Hypothesis: Why a Biological Brain for Time Series?

Many dominant deep time-series architectures (`ResNet`, `InceptionTime`, 1D-adapted ConvNets, and patch-based Transformers) originated as **spatial 2D Computer Vision** or **discrete-token NLP** backbones that were retrofitted onto continuous 1D temporal signals.

This project starts from a fundamentally different intuition:

1. **Brains Are Native 1D Temporal Signal Processors:** Biological nervous systems did not evolve to process static pixel grids or pre-tokenized text windows—they evolved specifically to process **continuous, noisy, real-time 1D and multichannel temporal signals** (spike trains, graded synaptic potentials, oscillatory rhythms, and delayed recurrent feedback) under strict energy and latency budgets.
2. **Anatomical Specialisation Across 79 Neuropils:** The adult *Drosophila* brain (`FlyWire v783`) is not a uniform recurrent layer. Its `79` neuropils and `11` super-regions evolved specialized circuit motifs for distinct temporal computations—fast sensory filtering in the Antennal Lobe (`AL_AMM`) and Optic Lobes (`OL`), sparse high-dimensional associative expansion and dopaminergic three-factor plasticity in the Mushroom Body (`MB`), ring-attractor and temporal integration dynamics in the Central Complex (`CX`), and premotor control in `VMNP`/`GNATH`.
3. **The Hypothesis:** If biological connectomes evolved specifically for temporal signal communication across specialized regions, then real FlyWire circuits—paired with biologically grounded reward mechanisms (active stopping, local dopaminergic plasticity, and dynamic region routing)—may offer a stronger native **structural inductive bias** on key classes of time-series problems than random recurrent graphs or architectures adapted from 2D vision.
4. **Why Open-Source Community Exploration Is Essential:** Testing this hypothesis rigorously across `79` neuropils (and their combinations), `6` RL/plasticity strategies, `4` topology-matched null controls, and hundreds of classification, early-decision, and non-stationary forecasting benchmarks spans a combinatorial space far too vast for one researcher on a single workstation to exhaust alone. `biocrrl` is therefore built as an **open, falsifiable research workbench**—complete with degree- and Dale-preserving null surrogates and permutation controls—so laboratories and researchers everywhere can explore, challenge, and map which biological circuits excel on which temporal signals.

---

## Current Project Status: What Is Ready to Use

This repository is an **active, fully functional research software release** (`446` automated unit, parity, RL-integrity, and UI tests passing). Additional large-scale empirical analyses and extensions are being added iteratively.

### Ready to Use Today
- **Connectome Extraction & 5-Layer Anatomical Selection Algebra (`biocrrl.connectome`):**
  - Query any individual neuropil (`NO`, `EB`, `FB`, `PB`, `AL_L`), any of the **11 functional super-regions** (`CX`, `MB`, `AL_AMM`, `LX`, `OL`, `SNP`, `INP`, `VLNP`, `VMNP`, `PENP`, `GNATH`), the **full brain** (`ALL`), or compound `+`/`-` expressions (`CX+MB`, `ALL-OL`, `AL_L+AL_R+MB`).
  - Topology-matched null models: `none` (real FlyWire v783), `er`, `ws`, `ms` (degree- & Dale-sign-preserving Maslov–Sneppen rewiring), and `snowball` (connected undirected-BFS subgraphs).
  - Three-tier flyweight circuit cache (CPU RAM + atomic `.npz`/`.json` disk cache + bounded device CSR view) tuned to run full-brain experiments comfortably on **8 GB VRAM / 64 GB RAM**.
- **Six Learning Strategies (`biocrrl.strategies`) — All Operational for Classification & Forecasting:**
  | Strategy Key | Mechanism | Supervision / Reward Boundary |
  | :--- | :--- | :--- |
  | `static_ridge` | Frozen connectome reservoir + column-chunked `float64` Dual/Primal Ridge or Precision-Stabilised Online RLS | Supervised linear readout only |
  | `s1_active_rl` | **Active Timing / Horizon Control:** Action-Masked PPO over cached OSNAP trajectories ($z_t = \Phi x_t$) for early classification (`WAIT` vs. class commit) and Semi-Markov (`SMDP`) adaptive-horizon forecasting | Sealed `RewardOracle` (prior-balanced zero-mean-guess reward) |
  | `s2_plasticity` | **Dopaminergic Three-Factor Plasticity:** Local eligibility traces + persistent reward baseline ($\delta = R - \bar R$, scalar or `PAM`/`PPL1`/`PPL2` compartment routing) + relative row-norm homeostasis on Copy-on-Write `KC->MBON` or subcircuit synapses + online `float64` RLS | Local scalar reward surprise (no BPTT) |
  | `s3_hybrid` | **Joint Synaptic & Policy Co-Adaptation:** Rollout-synchronised live three-factor synaptic plasticity + Action-Masked PPO stopping / horizon policy | Sealed `RewardOracle` + Copy-on-Write synapses |
  | `s4_feedback` | **Closed-Loop Associative Feedback:** Iterative output-to-associative-neuropil feedback refinement (`k_refine` passes with out-of-fold initial pass) | Supervised readout feedback |
  | `s5_routing` | **Dynamic 11-Region Connectome Routing:** Action-Masked PPO router selecting among the 11 calibrated FlyWire super-region experts (`route_every="step"` or `"sequence"` 25% preview) with `ARNF`/`TRCF` metabolic costs and 6 built-in routing controls | Sealed `RewardOracle` + `label_permute` / `reward_permute` negative controls |
- **5-Tab Interactive Researcher Workbench (`biocrrl.app`):**
  1. **Run Experiment** — Fit/score single or dual (`PyTorch vs. TensorFlow`) backends, inspect confusion matrices, early-stopping histograms, S5 brain-region routing shares, forecast trajectories, Top-10 published SOTA leaderboards + toggleable classic baselines (`1-NN ED/DTW` for classification; `Naive`, `Seasonal Naive`, `Drift`, `Mean`, `SES` for forecasting), and export/reload `.biocrrl` checkpoints.
  2. **Data Explorer** — Inspect multi-class waveforms, class imbalance ratios, train/test splits, 3D chaotic phase portraits, and missing-value statistics.
  3. **Connectome Explorer** — Browse the 79-neuropil directory, inspect extracted circuit E:I ratios, log-log in/out degree distributions, Dale-signed weight histograms, `128x128` adjacency density heatmaps, and live **Signal Propagation Latency & SNR Diagnostics**.
  4. **Ablation & Search** — Run (i) Real FlyWire vs. Null Graph topology ablations, (ii) S1 early-stopping `c_wait` Pareto sweeps (`AUC_Pareto` vs. fixed-prefix baselines), (iii) leak-free validation grid/random search, and (iv) **Multi-Dataset & Arbitrary Hyperparameter Range Batch Automation** (`start:stop:step` ranges, resumable disk trials, cross-dataset mean ranks).
  5. **Tracking** — Read-only live MLflow SQLite leaderboard, TensorBoard run browser, and 1-click viewer launch commands.

### Upcoming / In-Progress Roadmap
- Publishing full multi-seed empirical benchmark tables and Critical Difference (`CD`) statistical reports across all 5 anatomical hierarchy layers (`RQ1`–`RQ4`).
- Extending Strategy 5 beyond `routing_variant="readout"` to `input` and `separate` sub-reservoir routing variants.
- Packaging thin adapter wrappers for plug-and-play registration in companion multi-model time-series suites.

---

## Installation & Connectome Setup

### 1. Create a Virtual Environment & Install Dependencies

```bash
git clone https://github.com/MarioHabibFathi/flywire-brain-timeseries.git
cd flywire-brain-timeseries

python -m venv .venv
```

Activate the environment and install `biocrrl` with your desired extras:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
pip install -e ".[ui,benchmarks,tracking,nulls,rl,dev]"

# Optional: add TensorFlow 2 alongside PyTorch for dual-backend parity experiments
pip install -e ".[tensorflow]"
```

```bash
# Linux / macOS
source .venv/bin/activate
pip install -e ".[ui,benchmarks,tracking,nulls,rl,dev]"
```

*(For NVIDIA CUDA support on Windows/Linux, install the matching CUDA wheel of `torch` from [pytorch.org](https://pytorch.org/get-started/locally/) prior to `pip install -e .`.)*

### 2. Download the FlyWire v783 Connectome Files

Because raw whole-brain electron-microscopy synapse tables exceed GitHub's file-size limits and are governed by **CC-BY 4.0** attribution, run the included downloader once to fetch both required FlyWire v783 files into `data/connectome/`:

```bash
python download_flywire.py
```

This downloads:
1. **Proofread Synapse Table (`proofread_connections_783.feather`, ~813 MB)** — from [Zenodo Record 10676866](https://zenodo.org/records/10676866):
   `data/connectome/proofread_connections_783.feather`
2. **Schlegel et al. (2024) Neuron & Neurotransmitter Annotations (`Supplemental_file1_neuron_annotations.tsv`, ~30 MB)** — from [`flyconnectome/flywire_annotations`](https://github.com/flyconnectome/flywire_annotations/tree/main/supplemental_files):
   `data/connectome/annotations_schlegel2024/Supplemental_file1_neuron_annotations.tsv`

> **Benchmark Time-Series Datasets:** No manual archive download is required! Both the UI sidebar and the batch CLI can download any of the **128 UCR**, **30 UEA**, and **61 Monash `.tsf`** datasets on demand into `data/aeon_cache/` and `data/monash/`, or load your own uploaded `.csv`, `.tsv`, `.ts`, `.tsf`, or `.npz` files.

---

## Launching the Researcher Workbench & Trackers

### Windows One-Click Launchers
```bat
run_ui.bat           :: Opens Bio-CR-RL Workbench at http://localhost:8501
run_tensorboard.bat  :: Opens TensorBoard at http://localhost:6006
run_mlflow.bat       :: Opens MLflow UI at http://localhost:5000
```

### Cross-Platform CLI Launcher
```bash
python -m biocrrl.app.cli_launch ui
python -m biocrrl.app.cli_launch tensorboard
python -m biocrrl.app.cli_launch mlflow
```

---

## Python Estimator Quickstart

### 1. Classification & RL Early Stopping (`BioCRRLClassifier`)

```python
import numpy as np
from biocrrl import BioCRRLClassifier

# Shape: (n_samples, n_channels, n_timesteps) or list of variable-length (D, T_i) arrays
rng = np.random.default_rng(42)
X_train = rng.standard_normal((40, 1, 100), dtype=np.float32)
y_train = np.arange(40) % 2
X_test = rng.standard_normal((20, 1, 100), dtype=np.float32)

clf = BioCRRLClassifier(
    selection="CX+MB",           # Central Complex + Mushroom Body subcircuit
    strategy="s1_active_rl",     # Action-Masked PPO active early-stopping
    c_wait=0.05,                 # Waiting cost controlling accuracy vs. earliness
    early_norm_mode="causal",    # Strict prefix-only causal normalisation
    backend="pytorch",           # "pytorch" or "tensorflow"
    tracking=("tensorboard", "mlflow"),
    seed=42,
).fit(X_train, y_train)

# Predict class labels + fraction of each series observed before stopping
y_pred, earliness = clf.predict_early(X_test)
print(f"Mean earliness: {earliness.mean():.1%}")

# Safe zero-pickle checkpoint round-trip (.zip + JSON + safetensors)
clf.save("artifacts/cx_mb_s1.biocrrl")
reloaded = BioCRRLClassifier.load("artifacts/cx_mb_s1.biocrrl", backend="pytorch")
```

### 2. Non-Stationary & Multi-Step Forecasting (`BioCRRLForecaster`)

```python
import numpy as np
from biocrrl import BioCRRLForecaster
from biocrrl.data import generate_mackey_glass

# Generate drifting Mackey-Glass chaotic stream (Protocol B: tau drifts in [17, 30])
ds = generate_mackey_glass(protocol="B", n_warmup_b=1000, n_stream_b=500)

forecaster = BioCRRLForecaster(
    selection="MB",              # Mushroom Body with 29,631 plastic KC->MBON synapses
    strategy="s2_plasticity",    # Dopaminergic 3-factor plasticity + stabilised float64 RLS
    plastic_set="kc_mbon",
    protocol="B",
    horizon=24,
    backend="pytorch",
    seed=42,
).fit(ds.u_warmup)

# Static multi-step forecast from forecast origin
y_hat = forecaster.predict(fh=range(1, 25))

# Continuous prequential online adaptation over drifting test stream
stream_out = forecaster.predict_adaptive(ds.u_stream)
```

### 3. Head-to-Head PyTorch vs. TensorFlow Parity (`run_dual_backend_comparison`)

```python
from biocrrl.experiments import run_dual_backend_comparison

parity = run_dual_backend_comparison(
    task_type="classification",
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    selection="NO",
    strategy="static_ridge",
    seed=42,
)
print(f"Max prob diff: {parity.prediction_max_abs_diff:.2e} | Agreement: {parity.agreement_rate:.2%}")
```

### 4. Headless Crash-Safe Multi-Dataset Batch Sweeps

Configure a multi-dataset grid or random search in **Tab 4 (`Ablation & Search` $\to$ `Multi-dataset & hyperparameter batch automation`)**, click **Save specification**, and run or resume overnight from any terminal:

```bash
python -m biocrrl.experiments.batch_cli --spec "artifacts/batch_runs/<batch_name>/batch_spec.json"
```

Finished trials are written atomically to `artifacts/batch_runs/<batch_name>/trials/` and automatically skipped on resume after interruption (`Ctrl+C`).

---

## Architecture & Platform Portability

`biocrrl` enforces a **4-Tier Hexagonal (Ports & Adapters) Directed Acyclic Graph** verified on every test run via AST import scanning (`tests/test_architecture_imports.py`):

```mermaid
flowchart TD
    subgraph Tier3["Tier 3: Portable Estimators, Tracking, Evaluation, Runners & UI"]
        EST["biocrrl.estimators<br/>(BioCRRLClassifier, BioCRRLForecaster)<br/>[Portable Drop-In Engine Boundary]"]
        TRACK["biocrrl.tracking<br/>(Lazy TensorBoard & MLflow Observers)"]
        EVAL["biocrrl.eval<br/>(Metrics, AUC_Pareto, MC/PR, Forgetting)"]
        EXP["biocrrl.experiments<br/>(BatchRunner, SOTA Leaderboards, DualBackendRunner)"]
        APP["biocrrl.app<br/>(5-Tab Streamlit Researcher Workbench)"]
    end

    subgraph Tier2["Tier 2: Reservoir Dynamics, Plasticity, Sealed RL & Strategies"]
        RES["biocrrl.reservoir<br/>(ReservoirStepper, InputEncoder, CopyOnWriteSynapses, Plasticity)"]
        RL["biocrrl.rl<br/>(Sealed RewardOracle, TrajectoryCache, ActionMaskedPPO, RegionExperts)"]
        STRAT["biocrrl.strategies<br/>(Static, S1 Active RL, S2 Plasticity, S3 Hybrid, S4 Feedback, S5 Routing)"]
    end

    subgraph Tier1["Tier 1: Backends, Preprocessing, Connectome & Linear Algebra"]
        BACK["biocrrl.backends<br/>(PyTorchBackend, Lazy TensorFlowBackend)"]
        PREP["biocrrl.preprocessing<br/>(Causal & Full Normalisers, Safe Washout, Padded Batches)"]
        CONN["biocrrl.connectome<br/>(FlyWireIngestor, Taxonomy, SelectionParser, Nulls, Cache)"]
        READ["biocrrl.readouts<br/>(OSNAP / BlockOSNAP, Dual & Primal Ridge, Stabilised RLS)"]
        DATA["biocrrl.data<br/>(UCR, UEA, Monash .tsf, RK4 Chaotic Systems, Downloads)"]
    end

    subgraph Tier0["Tier 0: Immutable Contracts & Guardrails"]
        CORE["biocrrl.core<br/>(Pydantic Configs, Protocols, Seeds, Hardware Fallback Chain)"]
    end

    APP --> EXP & EST & TRACK & EVAL
    EXP --> EST & TRACK & EVAL & DATA
    EST --> STRAT & PREP & CONN & BACK
    STRAT --> RL & RES & READ & PREP & BACK
    RL --> RES & READ & BACK
    RES --> CONN & READ & BACK
    BACK & PREP & CONN & READ & DATA & TRACK --> CORE
```

- **Embeddable Engine Boundary:** `biocrrl.estimators` (+ Tiers 0–2 and `configs/taxonomy/default.yaml`) has **zero imports** from `streamlit`, `aeon`, `biocrrl.data`, `biocrrl.experiments`, or `biocrrl.app`, and lazy-loads `tensorflow`, `numba`, `tensorboard`, and `mlflow` only when requested.
- **Modularity & Safety Guardrails:** Every module under `biocrrl/` is $\le 350$ lines, ground-truth labels are sealed inside `RewardOracle` (never exposed to PPO, Router, or Plasticity signatures), and all model archives use `safetensors` rather than Python `pickle`.

---

## Running Tests & Linting

```bash
ruff check biocrrl tests scripts
pytest tests/test_architecture_imports.py
pytest -q
```

---

## Author & PhD Research Opportunities

**Author:** **Mario Habib Fathi**

This framework was designed and built as an open research platform bridging **time-series machine learning, reinforcement learning, and computational neuroscience**. I am actively pursuing **PhD opportunities and research collaborations** in:
- **Time-Series Analysis, Early Decision-Making & Non-Stationary Forecasting**
- **Connectome-Constrained Neural Computing & Biologically Plausible Learning (Three-Factor Plasticity / Reservoir Computing)**
- **Neuro-Inspired Reinforcement Learning**

If your lab or research group works in time-series ML, computational neuroscience, or neuro-AI, I would be delighted to connect—feel free to reach out via GitHub Issues or my GitHub profile.

---

## Citing This Work

`biocrrl` is released under the permissive **MIT License** so laboratories, students, and practitioners can use, adapt, and extend it freely without legal friction. If this software, workbench, or connectome-RL benchmark contributes to your research, an academic citation is warmly appreciated (GitHub's **"Cite this repository"** button is also enabled via [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{fathi2026biocrrl,
  author       = {Fathi, Mario Habib},
  title        = {{Bio-CR-RL}: FlyWire Connectome Reservoir Computing and Reinforcement Learning for Time Series},
  year         = {2026},
  version      = {14.5.0},
  url          = {https://github.com/MarioHabibFathi/flywire-brain-timeseries},
  license      = {MIT},
  note         = {Open-source framework for whole-brain Drosophila connectome time-series classification and forecasting}
}
```

---

## Connectome Data & Attribution

This software operates on data from the **FlyWire Adult *Drosophila melanogaster* Whole-Brain Connectome (Materialization v783)**, released by the FlyWire Consortium under the **Creative Commons Attribution 4.0 International ([CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/))** license. If you use `biocrrl` with FlyWire connectome data in academic publications, please also cite the primary FlyWire studies:

- **Whole-Brain Connectome:** Dorkenwald, S., Matsliah, A., Sterling, A. R., Schlegel, P., Yu, S.-C., McKellar, C. E., ... & Murthy, M. (2024). Neuronal wiring diagram of an adult brain. *Nature*, 634(8032), 124–138.
- **Cell Types & Hierarchy:** Schlegel, P., Yin, Y., Bates, A. S., Dorkenwald, S., Eichler, K., Brooks, P., ... & Jefferis, G. S. X. E. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature*, 634(8032), 139–152.
- **Neurotransmitter Predictions:** Eckstein, N., Bates, A. S., Champion, A., Du, M., Yin, Y., Schlegel, P., ... & Funke, J. (2024). Neurotransmitter classification from electron microscopy images at synaptic sites in *Drosophila melanogaster*. *Cell*, 187(10), 2574–2594.
- **Whole-Brain Computational Sign Conventions:** Shiu, P. K., Sterne, G. R., Spiller, N., Franconville, R., Sandoval, A., Zhou, J., ... & Scott, K. (2024). A *Drosophila* computational brain model reveals sensorimotor processing. *Nature*, 634(8032), 210–219.
- **Time-Series Benchmark Archives:** Dau, H. A., et al. (2019), *The UCR Time Series Archive* (*IEEE/CAA JAS*); Middlehurst, M., Schäfer, P., & Bagnall, A. (2024), *Bake Off Redux* (*DMKD*); Godahewa, R., et al. (2021), *Monash Time Series Forecasting Archive* (*NeurIPS Datasets & Benchmarks*).

---

## License

- **Source Code (`biocrrl/`, `tests/`, `scripts/`):** Licensed under the **[MIT License](LICENSE)** — Copyright (c) 2026 **Mario Habib Fathi**. Free to use, modify, and integrate with attribution and without restriction.
- **External Connectome & Benchmark Data (`data/`):** Remains under the licenses of the respective original authors (FlyWire v783 under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
