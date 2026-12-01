# ProSiT — Experimental Evaluation

Reproducibility bundle for the experimental evaluation of ProSiT (PROcess SImulation Tool) against four other simulators (Simod, AgentSimulator, RIMS, DSim) on nine event logs.

This branch contains:

- the experiment driver (`run_experiments.py`) and its helpers (`experimental_utils/`),
- the `prosit` library (`src/prosit/`), release 1.0.6 of `prosit-pm` (tag `v1.0.6`),
- three zip archives: the datasets (`data.zip`), the simulated logs of the other methods (`sota_results.zip`) and the results of the run reported here (`results.zip`),
- this README with the full results and running times.

---

## Table of Contents

- [What is in this branch](#what-is-in-this-branch)
- [Installation](#installation)
- [How to reproduce](#how-to-reproduce)
- [Datasets](#datasets)
- [Methods](#methods)
- [Metrics](#metrics)
- [Distance metrics](#distance-metrics)
- [Entropy](#entropy)
- [Cluster-based metrics](#cluster-based-metrics)
- [Resource assignment: decision trees and frequencies](#resource-assignment-decision-trees-and-frequencies)
- [Running times](#running-times)
- [Reproducibility notes](#reproducibility-notes)

---

## What is in this branch

```
.
├── README.md                  ← this file (instructions + result tables)
├── requirements.txt           ← pip dependencies (pinned)
├── environment.yml            ← conda environment (Python 3.10 + pinned pip deps)
│
├── run_experiments.py         ← main entry point: discover → simulate → evaluate
├── experimental_utils/        ← helpers imported by run_experiments.py
│   ├── evaluation.py            log-distance metrics and entropy
│   ├── cluster_metrics.py       cluster-based metrics, one per component of the simulation model
│   ├── ablation.py              ProSiT with frequency-based resource weights
│   └── simulator_loaders.py     loaders for the simulated logs of the other methods
├── tests/
│   └── test_cluster_metrics.py  tests of the cluster-based metrics
│
├── src/prosit/                ← the ProSiT library (prosit-pm 1.0.6)
│
├── data.zip                   ← the 9 datasets (exp_data/)
├── sota_results.zip           ← the 10 simulated logs per (dataset, other method)
└── results.zip                ← per-method JSONs, ProSiT models and simulated logs, running times
```

---

## Installation

**Requirements:** Python 3.10.

### Option 1 — Conda (recommended)

```bash
git clone https://github.com/franvinci/prosit
cd prosit
git checkout experimental-evaluation
conda env create -f environment.yml
conda activate prosit
```

### Option 2 — pip

```bash
git clone https://github.com/franvinci/prosit
cd prosit
git checkout experimental-evaluation
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`run_experiments.py` always uses the copy of the library in `src/`, even if another `prosit-pm` is installed in the environment.

---

## How to reproduce

### Step 1 — Unzip the data and the simulated logs of the other methods

```bash
unzip data.zip            # → exp_data/<dataset>/{log_train.xes, log_test.xes, model.pnml}
unzip sota_results.zip    # → agentsimulator/, simod/, RIMS/, RESULT_RIMS_SPECIAL_ISSUE/
```

`sota_results.zip` recreates the four directory trees that `simulator_loaders.py` reads from. The other simulators do not need to be installed: the bundle ships their simulated logs (10 per dataset and method).

### Step 2 — (a) Re-run the full pipeline

```bash
python run_experiments.py --workers 10
```

For each dataset this:

1. discovers the ProSiT simulation model from `log_train.xes` (`max_depth_tree=5`, `random_state=72`),
2. simulates 10 logs, each with as many cases as the test log and starting at the earliest start timestamp of the test log; simulation `i` is seeded with `1000 + i`,
3. simulates the same 10 logs with frequency-based resource weights instead of decision trees (the variant `prosit_res_freq`, see [Resource assignment](#resource-assignment-decision-trees-and-frequencies)),
4. loads the 10 simulated logs of each other method,
5. evaluates every simulated log against `log_test.xes`: distance metrics, entropy and cluster-based metrics.

Outputs land in `results/`:

```
results/
├── <dataset>/
│   ├── prosit.json                    per metric: mean, std and the 10 values
│   ├── prosit_res_freq.json           the same for the variant with frequency-based resource weights
│   ├── simod.json, agentsimulator.json, rims.json, dsim.json
│   ├── run_info.json                  versions, seeds, library fingerprint, discovery and simulation times
│   ├── prosit_model.json              discovered model, readable form
│   ├── prosit_model.pkl               discovered model, exact form
│   ├── resource_weights_frequencies.json
│   ├── simulations/prosit/simulated_log_*.csv
│   ├── simulations/prosit_res_freq/simulated_log_*.csv
│   └── cluster_metrics/
│       ├── clusters.json              number and size of the clusters of every unit
│       ├── alignments/                alignments of the training and test logs
│       ├── observations/              observation tables of every evaluated log
│       └── reference.pkl.gz           clusters and test observations used by the metrics
└── summary.json                       one consolidated file across all datasets and methods
```

CLI flags:

- `--datasets <name>...` — restrict to a subset (default: all 9).
- `--workers N` — parallel workers for the evaluation of the simulated logs (default: 10).
- `--no-ablation` — skip the variant with frequency-based resource weights.

The tests of the cluster-based metrics run with `python tests/test_cluster_metrics.py` (three of them use `exp_data/Production`).

### Step 2 — (b) Skip the run, use the pre-computed results

```bash
unzip results.zip
```

The shipped `results/` folder contains everything listed above except `cluster_metrics/observations/` and `cluster_metrics/reference.pkl.gz`, which a full run regenerates. It also contains `results/runtime/summary.json`, the running times of all methods (see [Running times](#running-times)). The numbers in this README are computed from `results/summary.json` and `results/runtime/summary.json`.

---

## Datasets

Nine event logs: four real-life logs and five synthetic ones. Each log is split by case start time into a training log (the earlier cases), used to discover the simulation model, and a test log (the later cases), used as ground truth for the evaluation.

| Label | Folder | Type | Description | Training cases | Test cases |
|---|---|---|---|---|---|
| BPIC12W | `BPI_Challenge_2012_W_Two_TS` | real-life | loan applications of a Dutch financial institution (BPI Challenge 2012), activities of the W subprocess, with start and end timestamps; requested amount as case attribute | 7,416 | 1,200 |
| BPIC17W | `BPI_Challenge_2017_W_Two_TS` | real-life | the same process as BPIC12W, recorded in 2016 (BPI Challenge 2017); requested amount, loan goal and application type as case attributes | 24,487 | 5,789 |
| MP | `Production` | real-life | manufacturing process extracted from an ERP system; part description and work-order quantity as case attributes | 180 | 45 |
| ACR | `ConsultaDataMining201618` | real-life | academic credential recognition process of the Universidad de los Andes, extracted from a BPM system | 773 | 181 |
| CVS | `cvs_pharmacy` | synthetic | generated from the simulation model of a retail pharmacy process | 8,000 | 2,000 |
| C1000 | `confidential_1000` | synthetic | generated from the simulation model of an anonymized confidential process | 841 | 159 |
| C2000 | `confidential_2000` | synthetic | the same simulation model as C1000, larger log | 1,676 | 324 |
| SL | `SynLoan` | synthetic | loan application process; requested amount as case attribute | 1,600 | 400 |
| P2P | `PurchasingExample` | synthetic | public purchase-to-pay example log | 507 | 101 |

Each dataset folder under `exp_data/` ships with `log_train.xes`, `log_test.xes` and `model.pnml`, the Petri net of the process. ProSiT uses that net for discovery and simulation, and the cluster-based metrics use it to align the logs.

---

## Methods

Five methods are compared.

| Method | Type | Resources | Case attributes | Notes |
|---|---|---|---|---|
| **ProSiT** | white-box, decision-tree rules (`max_depth_tree=5`) | yes | yes | this work |
| Simod | white-box | yes | yes (some datasets) | BPMN-based |
| AgentSim (AgentSimulator) | white-box | yes | no | results on 5 datasets |
| RIMS | black-box (LSTM) | no (`role` only) | yes (some datasets) | |
| DSim (DeepSimulator) | black-box (LSTM) | no | no | |

Cells marked `—` in the result tables mean that the method does not produce the signal the metric needs, or that there is no simulated log for that (dataset, method) pair.

Highlight convention used in the comparison tables:

- **bold** — best method on the dataset,
- *italic* — best white-box method (ProSiT, Simod, AgentSim) on the dataset, only when a black-box method is the best.

Values are the mean ± standard deviation over the 10 simulated logs of each method.

---

## Metrics

### Distance metrics (`experimental_utils/evaluation.py`) — lower is better

| Metric | Description |
|---|---|
| `2gd` (2GD) | distance between the frequencies of the activity 2-grams (pairs of consecutive activities in a case) of the two logs: sum of absolute differences, normalised to [0, 1] |
| `2rgd` (2GRD) | the same on the sequence of resources of each case (pairs of consecutive resources); `—` for methods without resources |
| `car` (CAR) | Wasserstein distance between the case arrival times (start of the first event of each case) of the two logs, in hours |
| `ctd` (CTD) | Wasserstein distance between the cycle-time distributions of the two logs, in 1-hour bins |

### Entropy (`experimental_utils/evaluation.py`) — higher is better

`etd_entropy` (ETD-Entropy). For every activity of the test log, the execution times (whole minutes) of the simulated log are counted on bins fixed on the test log (NumPy `bins='auto'`); simulated values outside the range of the test log are dropped. The Shannon entropy (natural logarithm) of that histogram is 0 when no simulated value falls in the bins. The metric is the average over the activities, weighted by their number of events in the test log; activities with fewer than 2 events in the test log are skipped.

### Cluster-based metrics (`experimental_utils/cluster_metrics.py`) — lower is better

Each component of the simulation model is compared between the test log and a simulated log, context by context.

**Observations.** Every log (training, test, each simulated log) is aligned to `model.pnml`. The observation tables are built with the same library functions that ProSiT uses to build its training data, so the units, targets and context features are those of the ProSiT models:

| Metric | Unit | One observation per | Target | Context features |
|---|---|---|---|---|
| Cluster-CFD (routing) | transition | alignment move in which the transition is enabled | 1 if the transition fires | executions of each activity so far in the case; case attributes |
| Cluster-HRD (resources) | resource | event of an activity the resource can perform, if the resource is free when the event is enabled | 1 if the resource performs the event | events performed so far in the case by each resource; activity; case attributes |
| Cluster-ATD (arrivals) | — (one) | pair of consecutive case arrivals | inter-arrival time, in working minutes of the arrival calendar | hour and weekday of the previous arrival |
| Cluster-ETD (execution) | activity | event of the activity | execution time, in working minutes of the resource calendar | executions of each activity; case attributes; hour and weekday of the start; resource |
| Cluster-WTD (waiting) | resource | event performed by the resource | time from the moment the resource is free to the start, in working minutes of the resource calendar | executions of each activity; case attributes; hour and weekday of the moment the resource is free; activity |

Calendars, activities, resources and attribute values are those discovered from the training log. Events with a resource unknown to the training log are left out of the time components.

**Contexts.** For every unit, k-means (scikit-learn, `n_init=10`, seed 72) is run on the training observations of the unit, without the target: constant columns are dropped and the others are scaled to [0, 1] with the minimum and maximum of the training observations. The number of clusters is `k = 4`, reduced to one cluster per 50 training observations (`k_u = max(1, min(k, ⌊n_u / 50⌋))`). Observations of the test log and of a simulated log are assigned to the nearest centroid after the same scaling.

**Distance.** In every cluster: for routing and resources, the absolute difference between the share of observations with target 1 in the test log and in the simulated log; for times, the Wasserstein distance between the two empirical distributions. The metric of a simulated log is the average over all clusters of all units, weighted by the number of test observations in the cluster. A cluster without simulated observations counts with a simulated share of 0 for routing and resources, and is left out for times; a unit without simulated observations is left out; a cluster without test observations has weight 0. A metric is computed for a method only if its simulated logs have all the features of the component.

The JSON files also contain, for every metric, the values with `k = 1, 2, 8` (keys `cluster_cfd_k1`, `cluster_cfd_k2`, `cluster_cfd_k8`, ...), the share of the test observations actually compared (`cluster_*_coverage`) and the share of the events of the test log kept by the alignment (`aligned_events_share`).

---

## Distance metrics

#### `2gd` ↓ — 2-gram distribution distance

| Dataset | ProSiT | Simod | AgentSim | RIMS | DSim |
|---|---|---|---|---|---|
| BPIC12W | **0.401 ± 0.005** | 0.525 ± 0.006 | 0.456 ± 0.006 | 0.525 ± 0.006 | 0.510 ± 0.007 |
| BPIC17W | **0.214 ± 0.003** | 0.424 ± 0.003 | 0.258 ± 0.001 | 0.479 ± 0.003 | 0.549 ± 0.002 |
| MP | **0.438 ± 0.020** | 0.565 ± 0.021 | 0.561 ± 0.023 | 0.764 ± 0.015 | 0.763 ± 0.017 |
| ACR | *0.254 ± 0.021* | 0.279 ± 0.015 | 0.375 ± 0.026 | **0.221 ± 0.020** | 0.266 ± 0.001 |
| CVS | **0.015 ± 0.001** | 0.021 ± 0.002 | — | 0.221 ± 0.003 | 0.256 ± 0.002 |
| C1000 | **0.115 ± 0.011** | 0.189 ± 0.009 | — | 0.180 ± 0.008 | 0.184 ± 0.007 |
| C2000 | **0.102 ± 0.009** | 0.187 ± 0.008 | — | 0.195 ± 0.010 | 0.210 ± 0.012 |
| SL | 0.121 ± 0.008 | **0.113 ± 0.007** | — | 0.400 ± 0.018 | 0.439 ± 0.001 |
| P2P | *0.242 ± 0.028* | 0.253 ± 0.024 | 0.420 ± 0.011 | **0.160 ± 0.016** | 0.439 ± 0.005 |

#### `2rgd` ↓ — 2-gram distance over the resource sequences

| Dataset | ProSiT | Simod | AgentSim | RIMS | DSim |
|---|---|---|---|---|---|
| BPIC12W | **0.638 ± 0.007** | 0.692 ± 0.004 | 0.694 ± 0.021 | — | — |
| BPIC17W | **0.633 ± 0.003** | 0.777 ± 0.001 | 0.827 ± 0.007 | — | — |
| MP | **0.600 ± 0.012** | 0.833 ± 0.011 | 0.845 ± 0.018 | — | — |
| ACR | **0.838 ± 0.009** | 0.962 ± 0.004 | 0.969 ± 0.003 | — | — |
| CVS | **0.016 ± 0.003** | 0.368 ± 0.002 | — | — | — |
| C1000 | **0.129 ± 0.009** | 0.188 ± 0.010 | — | — | — |
| C2000 | **0.121 ± 0.006** | 0.216 ± 0.012 | — | — | — |
| SL | **0.083 ± 0.006** | 0.087 ± 0.006 | — | — | — |
| P2P | **0.381 ± 0.016** | 0.396 ± 0.015 | 0.563 ± 0.019 | — | — |

#### `car` ↓ — case arrival distribution distance

| Dataset | ProSiT | Simod | AgentSim | RIMS | DSim |
|---|---|---|---|---|---|
| BPIC12W | 14.647 ± 10.253 | **14.350 ± 4.883** | 51.408 ± 0.136 | 24.446 ± 4.754 | 23.802 ± 5.022 |
| BPIC17W | *139.244 ± 9.170* | 156.445 ± 7.511 | 178.596 ± 0.128 | 39.051 ± 9.829 | **34.904 ± 10.032** |
| MP | **30.867 ± 15.892** | 69.858 ± 28.931 | 95.884 ± 0.591 | 167.611 ± 3.652 | 167.733 ± 2.623 |
| ACR | *243.821 ± 33.073* | 292.398 ± 26.280 | 368.133 ± 0.037 | 244.998 ± 6.640 | **239.763 ± 8.422** |
| CVS | **3.852 ± 1.059** | 5.184 ± 0.900 | — | 19.287 ± 1.336 | 20.370 ± 1.751 |
| C1000 | 82.041 ± 34.332 | **66.852 ± 30.260** | — | 235.137 ± 9.745 | 236.599 ± 7.354 |
| C2000 | 176.852 ± 46.454 | **49.223 ± 19.658** | — | 646.689 ± 3.856 | 641.835 ± 5.488 |
| SL | **2.922 ± 1.395** | 3.498 ± 2.216 | — | 326.658 ± 3.657 | 326.035 ± 3.963 |
| P2P | 652.480 ± 42.759 | **594.018 ± 34.727** | 787.604 ± 0.000 | 900.444 ± 5.919 | 893.916 ± 9.187 |

#### `ctd` ↓ — cycle time distribution distance

| Dataset | ProSiT | Simod | AgentSim | RIMS | DSim |
|---|---|---|---|---|---|
| BPIC12W | **68.276 ± 5.063** | 77.236 ± 2.594 | 70.855 ± 3.172 | 100.291 ± 2.747 | 163.183 ± 1.692 |
| BPIC17W | **20.362 ± 1.786** | 46.082 ± 1.539 | 67.475 ± 2.660 | 87.000 ± 0.948 | 115.763 ± 0.723 |
| MP | 465.789 ± 46.288 | 410.071 ± 79.595 | *221.173 ± 29.017* | 34.816 ± 6.330 | **21.556 ± 4.580** |
| ACR | 364.163 ± 49.507 | *355.149 ± 28.821* | 470.875 ± 45.046 | **46.610 ± 7.250** | 64.036 ± 1.490 |
| CVS | 144.818 ± 1.143 | *103.121 ± 1.681* | — | 97.901 ± 1.064 | **37.627 ± 0.907** |
| C1000 | *15.997 ± 1.738* | 41.174 ± 12.886 | — | **9.249 ± 0.256** | 10.052 ± 0.281 |
| C2000 | *14.699 ± 1.494* | 78.019 ± 14.557 | — | 2.483 ± 1.483 | **2.369 ± 0.631** |
| SL | **152.993 ± 17.527** | 457.960 ± 27.600 | — | 290.938 ± 16.227 | 467.776 ± 20.804 |
| P2P | **410.614 ± 33.596** | 445.978 ± 22.374 | 448.430 ± 15.507 | 584.773 ± 8.558 | 632.178 ± 4.503 |

---

## Entropy

#### `etd_entropy` ↑ — execution time entropy

| Dataset | ProSiT | Simod | AgentSim | RIMS | DSim |
|---|---|---|---|---|---|
| BPIC12W | **2.891 ± 0.022** | 2.208 ± 0.010 | 2.376 ± 0.035 | 0.298 ± 0.006 | 0.300 ± 0.011 |
| BPIC17W | 2.756 ± 0.007 | 2.108 ± 0.009 | **2.804 ± 0.030** | 0.688 ± 0.006 | 0.512 ± 0.004 |
| MP | **1.682 ± 0.044** | 1.287 ± 0.038 | 1.009 ± 0.083 | 0.914 ± 0.039 | 1.270 ± 0.050 |
| ACR | **0.929 ± 0.020** | 0.712 ± 0.032 | 0.369 ± 0.061 | 0.873 ± 0.019 | 0.786 ± 0.045 |
| CVS | 0.093 ± 0.001 | **0.242 ± 0.003** | — | 0.145 ± 0.004 | 0.056 ± 0.002 |
| C1000 | **1.576 ± 0.008** | 0.762 ± 0.028 | — | 0.296 ± 0.017 | 0.347 ± 0.029 |
| C2000 | **1.800 ± 0.007** | 0.655 ± 0.017 | — | 0.271 ± 0.034 | 0.494 ± 0.025 |
| SL | **2.313 ± 0.007** | 2.260 ± 0.008 | — | 1.057 ± 0.014 | 0.343 ± 0.011 |
| P2P | **1.522 ± 0.021** | 1.102 ± 0.064 | 0.257 ± 0.012 | 0.334 ± 0.027 | 0.595 ± 0.047 |

---

## Cluster-based metrics

`k = 4` clusters per unit.

#### `cluster_cfd` ↓ — routing

| Dataset | ProSiT | Simod | AgentSim | RIMS | DSim |
|---|---|---|---|---|---|
| BPIC12W | **0.084 ± 0.003** | 0.171 ± 0.007 | — | 0.169 ± 0.005 | — |
| BPIC17W | **0.022 ± 0.001** | 0.124 ± 0.002 | — | 0.136 ± 0.002 | — |
| MP | **0.060 ± 0.004** | 0.087 ± 0.008 | — | — | — |
| ACR | **0.115 ± 0.008** | 0.124 ± 0.006 | 0.123 ± 0.008 | 0.134 ± 0.012 | 0.262 ± 0.042 |
| CVS | **0.010 ± 0.001** | 0.014 ± 0.001 | — | 0.137 ± 0.001 | 0.094 ± 0.001 |
| C1000 | **0.032 ± 0.004** | 0.073 ± 0.008 | — | 0.073 ± 0.007 | 0.071 ± 0.006 |
| C2000 | **0.023 ± 0.002** | 0.064 ± 0.005 | — | 0.067 ± 0.007 | 0.063 ± 0.006 |
| SL | **0.025 ± 0.002** | 0.048 ± 0.002 | — | 0.225 ± 0.002 | — |
| P2P | **0.064 ± 0.008** | 0.068 ± 0.007 | 0.068 ± 0.007 | 0.151 ± 0.016 | 0.338 ± 0.004 |

#### `cluster_hrd` ↓ — resource assignment

| Dataset | ProSiT | Simod | AgentSim | RIMS | DSim |
|---|---|---|---|---|---|
| BPIC12W | **0.019 ± 0.000** | 0.020 ± 0.000 | — | — | — |
| BPIC17W | **0.007 ± 0.000** | 0.011 ± 0.000 | — | — | — |
| MP | **0.048 ± 0.002** | 0.073 ± 0.002 | — | — | — |
| ACR | **0.005 ± 0.000** | 0.006 ± 0.000 | 0.006 ± 0.000 | — | — |
| CVS | **0.011 ± 0.002** | 0.220 ± 0.002 | — | — | — |
| C1000 | **0.044 ± 0.006** | 0.065 ± 0.009 | — | — | — |
| C2000 | **0.031 ± 0.002** | 0.101 ± 0.008 | — | — | — |
| SL | **0.061 ± 0.002** | 0.071 ± 0.003 | — | — | — |
| P2P | **0.041 ± 0.002** | 0.044 ± 0.002 | 0.075 ± 0.008 | — | — |

#### `cluster_atd` ↓ — case arrivals (working minutes)

| Dataset | ProSiT | Simod | AgentSim | RIMS | DSim |
|---|---|---|---|---|---|
| BPIC12W | **2.235 ± 0.252** | 5.717 ± 2.776 | 5.021 ± 0.477 | 3.406 ± 0.213 | 4.083 ± 0.192 |
| BPIC17W | **3.026 ± 0.042** | 3.710 ± 0.373 | 4.406 ± 0.267 | 3.243 ± 0.148 | 3.177 ± 0.083 |
| MP | **99.138 ± 13.893** | 376.646 ± 372.006 | 149.552 ± 3.985 | 242.101 ± 7.125 | 242.483 ± 6.552 |
| ACR | **115.325 ± 8.231** | 130.572 ± 12.230 | 147.788 ± 0.679 | 160.935 ± 2.322 | 162.262 ± 3.197 |
| CVS | **0.264 ± 0.034** | 0.265 ± 0.023 | — | 0.653 ± 0.034 | 0.652 ± 0.040 |
| C1000 | **25.936 ± 5.409** | 43.405 ± 6.161 | — | 51.391 ± 1.751 | 52.539 ± 1.423 |
| C2000 | **23.566 ± 2.533** | 179.393 ± 22.067 | — | 73.101 ± 0.842 | 72.571 ± 0.614 |
| SL | **7.665 ± 0.478** | 13.893 ± 1.101 | — | 97.944 ± 1.094 | 97.952 ± 1.047 |
| P2P | 699.984 ± 21.626 | **670.242 ± 25.937** | 807.859 ± 0.000 | 891.483 ± 3.251 | 888.519 ± 4.560 |

#### `cluster_etd` ↓ — execution times (working minutes)

| Dataset | ProSiT | Simod | AgentSim | RIMS | DSim |
|---|---|---|---|---|---|
| BPIC12W | **6.989 ± 0.367** | 11.404 ± 1.564 | — | — | — |
| BPIC17W | **4.851 ± 0.079** | 10.736 ± 0.459 | — | — | — |
| MP | **39.556 ± 3.465** | 130.838 ± 13.133 | — | — | — |
| ACR | **22.892 ± 2.452** | 57.172 ± 10.083 | 50.555 ± 12.655 | — | — |
| CVS | **0.068 ± 0.005** | 0.330 ± 0.016 | — | — | — |
| C1000 | **5.866 ± 0.364** | 20.385 ± 1.988 | — | — | — |
| C2000 | **4.140 ± 0.287** | 42.040 ± 5.541 | — | — | — |
| SL | **3.970 ± 0.229** | 6.509 ± 0.148 | — | — | — |
| P2P | **15.350 ± 1.306** | 47.285 ± 2.513 | 41.321 ± 3.625 | — | — |

#### `cluster_wtd` ↓ — waiting times (working minutes)

| Dataset | ProSiT | Simod | AgentSim | RIMS | DSim |
|---|---|---|---|---|---|
| BPIC12W | 2899.982 ± 516.829 | **1767.147 ± 41.858** | — | — | — |
| BPIC17W | **1602.813 ± 66.284** | 2636.818 ± 36.570 | — | — | — |
| MP | **829.481 ± 83.392** | 1245.843 ± 280.935 | — | — | — |
| ACR | 7645.333 ± 4484.548 | **3587.887 ± 551.222** | 7673.289 ± 1897.087 | — | — |
| CVS | **303.723 ± 1.590** | 995.379 ± 4.897 | — | — | — |
| C1000 | **51.098 ± 4.314** | 117.213 ± 34.059 | — | — | — |
| C2000 | **48.103 ± 5.188** | 290.125 ± 50.731 | — | — | — |
| SL | **1014.098 ± 40.906** | 1641.648 ± 82.221 | — | — | — |
| P2P | **2575.897 ± 166.034** | 3182.668 ± 114.623 | 3342.675 ± 174.593 | — | — |

### Number of clusters

The same metrics with `k = 2, 4, 8` clusters per unit (the reduction to one cluster per 50 training observations applies to every `k`).

<details>
<summary>Values for k = 2, 4, 8</summary>

#### Cluster-CFD (routing)

| k | Method | BPIC12W | BPIC17W | MP | ACR | CVS | C1000 | C2000 | SL | P2P |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | ProSiT | **0.060 ± 0.003** | **0.021 ± 0.001** | **0.053 ± 0.002** | **0.115 ± 0.008** | **0.002 ± 0.001** | **0.026 ± 0.004** | **0.019 ± 0.004** | **0.018 ± 0.001** | **0.058 ± 0.007** |
| 2 | Simod | 0.145 ± 0.004 | 0.123 ± 0.002 | 0.084 ± 0.007 | 0.124 ± 0.006 | 0.006 ± 0.001 | 0.063 ± 0.007 | 0.058 ± 0.004 | 0.040 ± 0.002 | 0.061 ± 0.006 |
| 2 | AgentSim | — | — | — | 0.123 ± 0.009 | — | — | — | — | 0.060 ± 0.006 |
| 2 | RIMS | 0.145 ± 0.005 | 0.134 ± 0.002 | — | 0.136 ± 0.009 | 0.130 ± 0.001 | 0.059 ± 0.005 | 0.060 ± 0.004 | 0.217 ± 0.002 | 0.112 ± 0.008 |
| 2 | DSim | — | — | — | 0.168 ± 0.005 | 0.084 ± 0.001 | 0.060 ± 0.005 | 0.059 ± 0.004 | — | 0.336 ± 0.004 |
| 4 | ProSiT | **0.084 ± 0.003** | **0.022 ± 0.001** | **0.060 ± 0.004** | **0.115 ± 0.008** | **0.010 ± 0.001** | **0.032 ± 0.004** | **0.023 ± 0.002** | **0.025 ± 0.002** | **0.064 ± 0.008** |
| 4 | Simod | 0.171 ± 0.007 | 0.124 ± 0.002 | 0.087 ± 0.008 | 0.124 ± 0.006 | 0.014 ± 0.001 | 0.073 ± 0.008 | 0.064 ± 0.005 | 0.048 ± 0.002 | 0.068 ± 0.007 |
| 4 | AgentSim | — | — | — | 0.123 ± 0.008 | — | — | — | — | 0.068 ± 0.007 |
| 4 | RIMS | 0.169 ± 0.005 | 0.136 ± 0.002 | — | 0.134 ± 0.012 | 0.137 ± 0.001 | 0.073 ± 0.007 | 0.067 ± 0.007 | 0.225 ± 0.002 | 0.151 ± 0.016 |
| 4 | DSim | — | — | — | 0.262 ± 0.042 | 0.094 ± 0.001 | 0.071 ± 0.006 | 0.063 ± 0.006 | — | 0.338 ± 0.004 |
| 8 | ProSiT | **0.087 ± 0.004** | **0.025 ± 0.001** | **0.068 ± 0.006** | **0.122 ± 0.008** | **0.011 ± 0.001** | **0.042 ± 0.005** | **0.028 ± 0.004** | **0.039 ± 0.002** | **0.072 ± 0.008** |
| 8 | Simod | 0.174 ± 0.008 | 0.120 ± 0.001 | 0.119 ± 0.023 | 0.131 ± 0.006 | 0.015 ± 0.001 | 0.089 ± 0.012 | 0.077 ± 0.007 | 0.059 ± 0.003 | 0.077 ± 0.006 |
| 8 | AgentSim | — | — | — | 0.131 ± 0.008 | — | — | — | — | 0.076 ± 0.009 |
| 8 | RIMS | 0.175 ± 0.005 | 0.138 ± 0.002 | — | 0.141 ± 0.012 | 0.137 ± 0.001 | 0.082 ± 0.009 | 0.082 ± 0.009 | 0.251 ± 0.002 | 0.176 ± 0.017 |
| 8 | DSim | — | — | — | 0.270 ± 0.041 | 0.095 ± 0.001 | 0.087 ± 0.012 | 0.077 ± 0.010 | — | 0.356 ± 0.004 |

#### Cluster-HRD (resource assignment)

| k | Method | BPIC12W | BPIC17W | MP | ACR | CVS | C1000 | C2000 | SL | P2P |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | ProSiT | 0.017 ± 0.000 | **0.007 ± 0.000** | **0.044 ± 0.003** | **0.004 ± 0.000** | **0.008 ± 0.002** | **0.032 ± 0.004** | **0.023 ± 0.002** | **0.061 ± 0.003** | **0.031 ± 0.002** |
| 2 | Simod | **0.017 ± 0.000** | 0.009 ± 0.000 | 0.068 ± 0.002 | 0.005 ± 0.000 | 0.218 ± 0.002 | 0.042 ± 0.008 | 0.097 ± 0.008 | 0.069 ± 0.004 | 0.031 ± 0.002 |
| 2 | AgentSim | — | — | — | 0.006 ± 0.000 | — | — | — | — | 0.068 ± 0.008 |
| 4 | ProSiT | **0.019 ± 0.000** | **0.007 ± 0.000** | **0.048 ± 0.002** | **0.005 ± 0.000** | **0.011 ± 0.002** | **0.044 ± 0.006** | **0.031 ± 0.002** | **0.061 ± 0.002** | **0.041 ± 0.002** |
| 4 | Simod | 0.020 ± 0.000 | 0.011 ± 0.000 | 0.073 ± 0.002 | 0.006 ± 0.000 | 0.220 ± 0.002 | 0.065 ± 0.009 | 0.101 ± 0.008 | 0.071 ± 0.003 | 0.044 ± 0.002 |
| 4 | AgentSim | — | — | — | 0.006 ± 0.000 | — | — | — | — | 0.075 ± 0.008 |
| 8 | ProSiT | **0.019 ± 0.000** | **0.007 ± 0.000** | **0.053 ± 0.002** | **0.005 ± 0.000** | **0.015 ± 0.002** | **0.062 ± 0.005** | **0.042 ± 0.002** | **0.063 ± 0.002** | **0.055 ± 0.002** |
| 8 | Simod | 0.021 ± 0.001 | 0.010 ± 0.000 | 0.079 ± 0.002 | 0.005 ± 0.000 | 0.223 ± 0.002 | 0.084 ± 0.008 | 0.106 ± 0.008 | 0.073 ± 0.004 | 0.059 ± 0.003 |
| 8 | AgentSim | — | — | — | 0.006 ± 0.000 | — | — | — | — | 0.085 ± 0.008 |

#### Cluster-ATD (case arrivals)

| k | Method | BPIC12W | BPIC17W | MP | ACR | CVS | C1000 | C2000 | SL | P2P |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | ProSiT | **1.613 ± 0.224** | *3.020 ± 0.042* | **121.342 ± 27.319** | **112.543 ± 8.351** | 0.197 ± 0.049 | **23.105 ± 5.875** | **21.233 ± 3.266** | **7.188 ± 0.404** | 698.325 ± 18.477 |
| 2 | Simod | 5.149 ± 2.668 | 3.342 ± 0.206 | 351.626 ± 327.460 | 122.756 ± 9.838 | **0.197 ± 0.012** | 39.914 ± 7.251 | 111.611 ± 7.646 | 13.247 ± 1.240 | **667.282 ± 22.253** |
| 2 | AgentSim | 4.086 ± 0.440 | 3.472 ± 0.232 | 152.902 ± 8.065 | 148.915 ± 1.284 | — | — | — | — | 802.054 ± 0.000 |
| 2 | RIMS | 2.950 ± 0.188 | 3.066 ± 0.142 | 254.340 ± 36.399 | 159.897 ± 1.924 | 0.612 ± 0.033 | 53.323 ± 1.594 | 73.571 ± 0.835 | 98.000 ± 1.035 | 891.448 ± 2.841 |
| 2 | DSim | 3.519 ± 0.200 | **3.001 ± 0.066** | 246.126 ± 36.247 | 161.127 ± 2.948 | 0.610 ± 0.046 | 54.326 ± 0.907 | 73.169 ± 0.639 | 97.995 ± 0.999 | 888.095 ± 4.669 |
| 4 | ProSiT | **2.235 ± 0.252** | **3.026 ± 0.042** | **99.138 ± 13.893** | **115.325 ± 8.231** | **0.264 ± 0.034** | **25.936 ± 5.409** | **23.566 ± 2.533** | **7.665 ± 0.478** | 699.984 ± 21.626 |
| 4 | Simod | 5.717 ± 2.776 | 3.710 ± 0.373 | 376.646 ± 372.006 | 130.572 ± 12.230 | 0.265 ± 0.023 | 43.405 ± 6.161 | 179.393 ± 22.067 | 13.893 ± 1.101 | **670.242 ± 25.937** |
| 4 | AgentSim | 5.021 ± 0.477 | 4.406 ± 0.267 | 149.552 ± 3.985 | 147.788 ± 0.679 | — | — | — | — | 807.859 ± 0.000 |
| 4 | RIMS | 3.406 ± 0.213 | 3.243 ± 0.148 | 242.101 ± 7.125 | 160.935 ± 2.322 | 0.653 ± 0.034 | 51.391 ± 1.751 | 73.101 ± 0.842 | 97.944 ± 1.094 | 891.483 ± 3.251 |
| 4 | DSim | 4.083 ± 0.192 | 3.177 ± 0.083 | 242.483 ± 6.552 | 162.262 ± 3.197 | 0.652 ± 0.040 | 52.539 ± 1.423 | 72.571 ± 0.614 | 97.952 ± 1.047 | 888.519 ± 4.560 |
| 8 | ProSiT | **2.835 ± 0.248** | **3.215 ± 0.050** | **99.138 ± 13.893** | **129.772 ± 8.048** | **0.332 ± 0.044** | **34.228 ± 4.126** | **28.731 ± 2.780** | **8.783 ± 0.602** | 703.368 ± 19.848 |
| 8 | Simod | 6.603 ± 2.763 | 4.970 ± 0.336 | 376.646 ± 372.006 | 136.131 ± 13.908 | 0.375 ± 0.035 | 52.035 ± 7.668 | 163.294 ± 19.530 | 15.019 ± 1.184 | **673.246 ± 29.376** |
| 8 | AgentSim | 5.893 ± 0.547 | 4.965 ± 0.383 | 149.552 ± 3.985 | 152.204 ± 0.681 | — | — | — | — | 802.994 ± 0.000 |
| 8 | RIMS | 4.450 ± 0.394 | 3.444 ± 0.149 | 242.101 ± 7.125 | 161.664 ± 2.438 | 0.790 ± 0.052 | 53.996 ± 1.788 | 71.916 ± 0.524 | 97.941 ± 1.054 | 890.909 ± 3.883 |
| 8 | DSim | 4.974 ± 0.322 | 3.395 ± 0.079 | 242.483 ± 6.552 | 163.019 ± 2.771 | 0.774 ± 0.053 | 55.465 ± 1.810 | 71.568 ± 0.505 | 97.975 ± 1.008 | 888.045 ± 5.013 |

#### Cluster-ETD (execution times)

| k | Method | BPIC12W | BPIC17W | MP | ACR | CVS | C1000 | C2000 | SL | P2P |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | ProSiT | **6.542 ± 0.324** | **4.750 ± 0.070** | **29.924 ± 3.075** | **22.220 ± 2.121** | **0.054 ± 0.003** | **4.505 ± 0.421** | **2.997 ± 0.156** | **3.138 ± 0.257** | **11.318 ± 0.905** |
| 2 | Simod | 10.565 ± 1.525 | 10.519 ± 0.442 | 122.865 ± 16.622 | 65.648 ± 12.772 | 0.305 ± 0.009 | 19.781 ± 1.850 | 42.393 ± 5.532 | 5.605 ± 0.152 | 44.328 ± 2.292 |
| 2 | AgentSim | — | — | — | 50.501 ± 12.760 | — | — | — | — | 38.255 ± 2.741 |
| 4 | ProSiT | **6.989 ± 0.367** | **4.851 ± 0.079** | **39.556 ± 3.465** | **22.892 ± 2.452** | **0.068 ± 0.005** | **5.866 ± 0.364** | **4.140 ± 0.287** | **3.970 ± 0.229** | **15.350 ± 1.306** |
| 4 | Simod | 11.404 ± 1.564 | 10.736 ± 0.459 | 130.838 ± 13.133 | 57.172 ± 10.083 | 0.330 ± 0.016 | 20.385 ± 1.988 | 42.040 ± 5.541 | 6.509 ± 0.148 | 47.285 ± 2.513 |
| 4 | AgentSim | — | — | — | 50.555 ± 12.655 | — | — | — | — | 41.321 ± 3.625 |
| 8 | ProSiT | **7.526 ± 0.677** | **4.922 ± 0.082** | **50.881 ± 3.481** | **22.778 ± 2.765** | **0.096 ± 0.005** | **7.189 ± 0.361** | **5.909 ± 0.331** | **5.157 ± 0.221** | **17.602 ± 1.329** |
| 8 | Simod | 11.145 ± 1.602 | 10.914 ± 0.475 | 136.433 ± 9.117 | 52.532 ± 10.971 | 0.360 ± 0.023 | 21.373 ± 1.639 | 45.236 ± 6.580 | 7.801 ± 0.319 | 50.900 ± 4.012 |
| 8 | AgentSim | — | — | — | 43.839 ± 13.503 | — | — | — | — | 43.500 ± 3.655 |

#### Cluster-WTD (waiting times)

| k | Method | BPIC12W | BPIC17W | MP | ACR | CVS | C1000 | C2000 | SL | P2P |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | ProSiT | 2846.175 ± 488.279 | **1435.660 ± 53.872** | **828.584 ± 82.586** | 7588.144 ± 4520.525 | **303.077 ± 1.295** | **49.529 ± 4.774** | **46.469 ± 5.380** | **940.778 ± 36.307** | **2660.013 ± 158.310** |
| 2 | Simod | **1832.280 ± 31.726** | 2447.799 ± 33.469 | 1647.715 ± 409.042 | **3519.980 ± 519.521** | 994.884 ± 4.921 | 115.904 ± 33.461 | 287.044 ± 49.329 | 1634.965 ± 83.184 | 3261.329 ± 105.330 |
| 2 | AgentSim | — | — | — | 7634.803 ± 1844.802 | — | — | — | — | 3415.062 ± 151.043 |
| 4 | ProSiT | 2899.982 ± 516.829 | **1602.813 ± 66.284** | **829.481 ± 83.392** | 7645.333 ± 4484.548 | **303.723 ± 1.590** | **51.098 ± 4.314** | **48.103 ± 5.188** | **1014.098 ± 40.906** | **2575.897 ± 166.034** |
| 4 | Simod | **1767.147 ± 41.858** | 2636.818 ± 36.570 | 1245.843 ± 280.935 | **3587.887 ± 551.222** | 995.379 ± 4.897 | 117.213 ± 34.059 | 290.125 ± 50.731 | 1641.648 ± 82.221 | 3182.668 ± 114.623 |
| 4 | AgentSim | — | — | — | 7673.289 ± 1897.087 | — | — | — | — | 3342.675 ± 174.593 |
| 8 | ProSiT | 3045.405 ± 508.594 | **1762.537 ± 57.534** | **832.313 ± 82.883** | 7624.788 ± 4491.074 | **304.483 ± 1.608** | **51.923 ± 4.315** | **48.943 ± 5.337** | **989.443 ± 33.232** | **2997.511 ± 159.875** |
| 8 | Simod | **1765.283 ± 36.313** | 2609.772 ± 32.597 | 1251.301 ± 282.123 | **3695.530 ± 573.137** | 986.420 ± 4.459 | 120.639 ± 33.379 | 294.421 ± 51.545 | 1641.800 ± 82.892 | 3239.224 ± 98.887 |
| 8 | AgentSim | — | — | — | 7824.182 ± 1958.554 | — | — | — | — | 3427.147 ± 157.716 |

</details>

---

## Resource assignment: decision trees and frequencies

ProSiT chooses the resource of an event with decision trees learned from the training log. The variant `prosit_res_freq` keeps the same discovered model and replaces only those trees with the weights the library computes when decision trees are disabled: for each resource, the share of the executions of the activity it performed among those for which it was a candidate and free (`resource_weights_frequencies.json`). Everything else, seeds included, is unchanged. On CVS and SL ProSiT selected no tree for the resources, so the two variants are the same model and give the same values. The better of the two values is in bold.

| Dataset | 2GRD: trees | 2GRD: frequencies | Cluster-HRD: trees | Cluster-HRD: frequencies |
|---|---|---|---|---|
| BPIC12W | **0.638 ± 0.007** | 0.669 ± 0.005 | **0.019 ± 0.000** | 0.022 ± 0.000 |
| BPIC17W | **0.633 ± 0.003** | 0.685 ± 0.002 | **0.007 ± 0.000** | 0.009 ± 0.000 |
| MP | **0.600 ± 0.012** | 0.654 ± 0.013 | **0.048 ± 0.002** | 0.051 ± 0.001 |
| ACR | **0.838 ± 0.009** | 0.890 ± 0.007 | 0.005 ± 0.000 | **0.004 ± 0.000** |
| CVS | 0.016 ± 0.003 | 0.016 ± 0.003 | 0.011 ± 0.002 | 0.011 ± 0.002 |
| C1000 | **0.129 ± 0.009** | 0.143 ± 0.011 | **0.044 ± 0.006** | 0.046 ± 0.004 |
| C2000 | **0.121 ± 0.006** | 0.139 ± 0.011 | **0.031 ± 0.002** | 0.031 ± 0.003 |
| SL | 0.083 ± 0.006 | 0.083 ± 0.006 | 0.061 ± 0.002 | 0.061 ± 0.002 |
| P2P | **0.381 ± 0.016** | 0.382 ± 0.009 | **0.041 ± 0.002** | 0.045 ± 0.003 |

| Dataset | 2GD: trees | 2GD: frequencies | CAR: trees | CAR: frequencies | CTD: trees | CTD: frequencies |
|---|---|---|---|---|---|---|
| BPIC12W | 0.401 ± 0.005 | **0.397 ± 0.006** | 14.647 ± 10.253 | 14.647 ± 10.253 | 68.276 ± 5.063 | **63.395 ± 5.654** |
| BPIC17W | 0.214 ± 0.003 | **0.212 ± 0.002** | 139.244 ± 9.170 | 139.244 ± 9.170 | **20.362 ± 1.786** | 20.640 ± 1.524 |
| MP | **0.438 ± 0.020** | 0.465 ± 0.037 | 30.867 ± 15.892 | **30.744 ± 15.967** | **465.789 ± 46.288** | 503.898 ± 73.145 |
| ACR | 0.254 ± 0.021 | **0.248 ± 0.021** | 243.821 ± 33.073 | 243.821 ± 33.073 | **364.163 ± 49.507** | 366.991 ± 34.244 |
| CVS | 0.015 ± 0.001 | 0.015 ± 0.001 | 3.852 ± 1.059 | 3.852 ± 1.059 | 144.818 ± 1.143 | 144.818 ± 1.143 |
| C1000 | **0.115 ± 0.011** | 0.119 ± 0.011 | 82.041 ± 34.332 | **82.016 ± 34.319** | 15.997 ± 1.738 | **14.689 ± 2.731** |
| C2000 | **0.102 ± 0.009** | 0.106 ± 0.010 | 176.852 ± 46.454 | **176.812 ± 46.517** | 14.699 ± 1.494 | **14.649 ± 1.959** |
| SL | 0.121 ± 0.008 | 0.121 ± 0.008 | 2.922 ± 1.395 | 2.922 ± 1.395 | 152.993 ± 17.527 | 152.993 ± 17.527 |
| P2P | **0.242 ± 0.028** | 0.250 ± 0.017 | 652.480 ± 42.759 | 652.480 ± 42.759 | 410.614 ± 33.596 | **407.295 ± 38.336** |

All the other metrics of the variant are in `prosit_res_freq.json`.

---

## Running times

Every method was timed on the same machine: AMD Ryzen 7 4700G (8 cores, 16 threads), 61 GiB of RAM, Ubuntu 25.04, CPU only. Each run was a separate process with the machine otherwise idle, one run per method and dataset.

- **Discovery or training**: from reading the training log to the model being ready, hyperparameter tuning included.
- **Simulation**: generating and writing one simulated log with as many cases as the test log. The value is the mean over the logs generated in the run: 10 for ProSiT and AgentSim, 5 for DSim, 1 for Simod and RIMS.
- Not included: starting the interpreter and importing the libraries, loading a stored model before simulating (both reported separately in `results/runtime/summary.json`), converting the process model or the logs to the format of each tool, and the evaluation.
- Time limits: 12 h for discovery or training, 2 h per simulated log.
- RIMS has no training phase of its own: it uses the models trained by DSim. AgentSim is reported on the 5 datasets of its accuracy results.

Wall-clock times. CPU time of the whole process tree and peak memory are in `results/runtime/summary.json`.

#### Discovery or training

| Dataset | ProSiT | Simod | AgentSim | DSim |
|---|---|---|---|---|
| BPIC12W | 27 s | 14.9 min | 4.4 min | 5.7 h |
| BPIC17W | 3.8 min | 68.2 min | 22.9 min | 11.7 h |
| MP | 16 s | 1.0 min | 19 s | 7.5 min |
| ACR | 11 s | 1.8 min | 2.2 min | 14.9 min |
| CVS | 19 s | 19.9 min | — | 3.6 h |
| C1000 | 11 s | 3.3 min | — | 61.9 min |
| C2000 | 19 s | 6.9 min | — | 3.1 h |
| SL | 25 s | 6.5 min | — | 49.5 min |
| P2P | 6.0 s | 1.7 min | 31 s | 41.5 min |

#### Simulation of one log

| Dataset | ProSiT | Simod | AgentSim | RIMS | DSim |
|---|---|---|---|---|---|
| BPIC12W | 0.65 s | 1.6 s | 5.4 s | 44 s | 17 s |
| BPIC17W | 6.5 s | 10 s | 47 s | 2.5 min | 2.5 min |
| MP | 0.06 s | 0.17 s | 0.87 s | 7.0 s | 7.6 s |
| ACR | 0.16 s | 0.22 s | 1.0 s | 9.1 s | 9.8 s |
| CVS | 0.97 s | 3.3 s | — | 1.9 min | 2.3 min |
| C1000 | 0.17 s | 0.51 s | — | 21 s | 24 s |
| C2000 | 0.34 s | 0.99 s | — | 51 s | 39 s |
| SL | 0.46 s | 1.9 s | — | 28 s | 45 s |
| P2P | 0.09 s | 0.37 s | 1.0 s | 10 s | 15 s |

---

## Reproducibility notes

- **Library.** `src/prosit/` is `prosit-pm` 1.0.6. Every `run_info.json` records a SHA-256 fingerprint of the library sources (`prosit_sha256`), the versions of the main packages and the seeds.
- **Seeds.** Discovery uses `random_state=72`; simulation `i` re-seeds `random` and `numpy` with `1000 + i`; k-means uses seed 72.
- **Alignments.** pm4py's alignments break ties between alignments of equal cost differently from one call to the next, so a new discovery gives a slightly different model and slightly different numbers. The shipped models reproduce the shipped simulated logs exactly:

  ```python
  import json, pickle, random, sys
  import numpy as np, pandas as pd
  sys.path.insert(0, "src")
  from prosit.simulator import SimulatorEngine

  ds, i = "PurchasingExample", 0
  sim = json.load(open(f"results/{ds}/run_info.json"))["simulation"]
  params = pickle.load(open(f"results/{ds}/prosit_model.pkl", "rb"))
  random.seed(1000 + i); np.random.seed(1000 + i)
  log = SimulatorEngine(params).apply(n_traces=sim["n_traces"], t_start=pd.Timestamp(sim["t_start"]))
  # log.to_csv(index=False) gives results/PurchasingExample/simulations/prosit/simulated_log_0.csv
  ```

  The alignments of the training and test logs used by the cluster-based metrics are shipped in `cluster_metrics/alignments/` for the same reason.
- **Other methods.** `sota_results.zip` is unchanged from the previous version of this branch.
