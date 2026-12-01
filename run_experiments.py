#!/usr/bin/env python
"""Run PROSIT + SOTA simulator comparison experiments.

For each dataset we:
1. Discover PROSIT simulation parameters from the training log.
2. Generate PROSIT simulation logs.
3. Load up to 10 simulation logs from each of agentsimulator, simod, RIMS, DSIM.
4. Evaluate every log against the test log using the distance metrics in
   ``evaluation.py`` (skipping resource-based metrics when the method has no
   resources).
5. Evaluate every log against the test log context by context, with the
   cluster-based metrics of ``cluster_metrics`` (a metric is left out when the
   log doesn't provide the features it needs).

Results are saved per dataset/method as JSON, plus a single ``summary.json``.
Next to them, for every dataset: the discovered model, the simulated logs of
PROSIT, and under ``cluster_metrics/`` the alignments of training and test
log, the clusters and the observation tables of every evaluated log.
"""

import os
import sys

# The library is the copy shipped in ``src/``. It goes first on the path so
# that a ``prosit-pm`` installed in the environment cannot shadow it.
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.insert(0, SRC_DIR)

# Set before any joblib/multiprocessing fork so child workers inherit the
# silence — warnings.filterwarnings alone only affects the parent process.
os.environ.setdefault("PYTHONWARNINGS", "ignore")

import warnings
warnings.filterwarnings("ignore")

import hashlib
import json
import pickle
import random
import traceback
import argparse
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import metadata

import pm4py
import pandas as pd
import numpy as np

import prosit
from prosit.simulator import SimulatorParameters, SimulatorEngine
from experimental_utils.evaluation import evaluate
from experimental_utils import simulator_loaders, cluster_metrics, ablation

if not os.path.abspath(prosit.__file__).startswith(SRC_DIR + os.sep):
    raise RuntimeError(
        f"prosit was imported from {prosit.__file__}, not from {SRC_DIR}: "
        "the experiments must run on the copy of the library in src/."
    )


EXP_DATA_DIR = "exp_data"
RESULTS_DIR = "results"
N_SIMULATIONS = 10

# Seeds. Discovery takes its seed as a parameter; a simulation draws from the
# global generators of ``random`` and ``numpy``, which are therefore re-seeded
# right before every run: simulation ``i`` uses ``SIMULATION_SEED_BASE + i``.
DISCOVERY_RANDOM_STATE = 72
SIMULATION_SEED_BASE = 1000

DISTANCE_METRICS = ["2gd", "car", "ctd", "etd_entropy"]
RESOURCE_METRICS = ["2rgd"]
CLUSTER_METRIC_KEYS = [cluster_metrics.metric_key(c) for c in cluster_metrics.COMPONENTS]

DATASETS = [
    "BPI_Challenge_2012_W_Two_TS",
    "BPI_Challenge_2017_W_Two_TS",
    "confidential_1000",
    "confidential_2000",
    "ConsultaDataMining201618",
    "cvs_pharmacy",
    "Production",
    "PurchasingExample",
    "SynLoan",
]

PROSIT_METHOD = "prosit"
PROSIT_MAX_DEPTH = 5
METHODS = [PROSIT_METHOD, "agentsimulator", "simod", "rims", "dsim"]
# PROSIT with frequency-based resource weights instead of decision trees
# (ablation on resource assignment). Not one of the compared methods.
ABLATION_METHOD = "prosit_res_freq"


def load_test_df(dataset_path):
    log = pm4py.read_xes(os.path.join(dataset_path, "log_test.xes"), return_legacy_log_object=True)
    return pm4py.convert_to_dataframe(log)


def load_train_log(dataset_path):
    return pm4py.read_xes(os.path.join(dataset_path, "log_train.xes"), return_legacy_log_object=True)


def count_traces(df):
    return df["case:concept:name"].nunique()


def simulation_seed(i):
    return SIMULATION_SEED_BASE + i


def simulate_prosit(params, n_traces, t_start, n=N_SIMULATIONS, label="PROSIT", save_dir=None):
    """Run ``n`` simulations, each from its own fixed seed.

    Returns ``(logs, info, runs)`` where ``runs`` lists seed and wall time of
    every simulation."""
    engine = SimulatorEngine(params)
    logs = []
    runs = []
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
    for i in range(n):
        seed = simulation_seed(i)
        print(f"  {label} simulation {i + 1}/{n} (seed {seed})...", end=" ", flush=True)
        random.seed(seed)
        np.random.seed(seed)
        started = time.perf_counter()
        sim = engine.apply(n_traces=n_traces, t_start=t_start)
        elapsed = time.perf_counter() - started
        print("done")
        logs.append(sim)
        runs.append({"index": i, "seed": seed, "seconds": elapsed, "events": int(len(sim))})
        if save_dir is not None:
            sim.to_csv(os.path.join(save_dir, f"simulated_log_{i}.csv"), index=False)
    info = {"has_resources": True, "has_case_attrs": bool(params.label_data_attributes)}
    return logs, info, runs


def _without_attrs(df):
    """Copy of ``df`` with empty ``attrs``. A simulated log carries the firing
    sequences of all its cases there, and pandas copies ``attrs`` at every
    operation: the distance metrics get the same values, much faster."""
    out = df.copy()
    out.attrs = {}
    return out


def eval_run(test_df, sim_df, params, info, distance_metrics, reference_path=None, tables_path=None,
             skip_distance=False):
    """Metrics of one simulated log. The cluster-based metrics are computed
    when ``reference_path`` is given; their observation tables go to
    ``tables_path``."""
    merged = {}
    if not skip_distance:
        dist = evaluate(test_df.copy(), _without_attrs(sim_df), metrics_labels=distance_metrics)
        merged.update(dist)
    if reference_path is not None and params is not None:
        try:
            reference = cluster_metrics.load_reference(reference_path)
            merged.update(cluster_metrics.evaluate_log(params, reference, sim_df, info, tables_path=tables_path))
        except Exception as e:
            # The distance metrics of the run are kept; the failure is reported.
            print(f"  ERROR in the cluster-based metrics: {type(e).__name__}: {e}")
    return merged


def _eval_method_parallel(test_df, logs, params, info, distance_metrics,
                          reference_path, tables_dir, skip_distance, workers):
    """Run ``eval_run`` across ``logs`` (max N_SIMULATIONS) in parallel when
    ``workers > 1``. Returns a list of per-run dicts (None on failure)."""
    run_slice = logs[:N_SIMULATIONS]
    total = len(run_slice)
    per_run = [None] * total

    def tables_path(i):
        return None if tables_dir is None else os.path.join(tables_dir, f"simulated_log_{i}.npz")

    if workers and workers > 1 and total > 1:
        with ProcessPoolExecutor(max_workers=min(workers, total)) as ex:
            futures = {
                ex.submit(
                    eval_run, test_df, sim_df, params, info,
                    distance_metrics, reference_path, tables_path(i), skip_distance,
                ): i
                for i, sim_df in enumerate(run_slice)
            }
            for fut in as_completed(futures):
                i = futures[fut]
                try:
                    per_run[i] = fut.result()
                except Exception as e:
                    print(f"  ERROR: {e}")
    else:
        for i, sim_df in enumerate(run_slice):
            try:
                per_run[i] = eval_run(
                    test_df, sim_df, params, info,
                    distance_metrics, reference_path, tables_path(i), skip_distance,
                )
            except Exception as e:
                print(f"  ERROR: {e}")
    return per_run


def build_cluster_reference(params, train_log, train_alignment, test_df, out_dir):
    """Clusters of every unit, fitted on the training log, and the test log
    placed in them. Alignments, observation tables and clusters are saved
    under ``out_dir``; returns the path of the reference."""
    print("\n--- Cluster-based metrics: clusters from the training log ---")
    cluster_metrics.save_alignment(os.path.join(out_dir, "alignments", "train.pkl.gz"), train_alignment)
    train_tables, _, _ = cluster_metrics.build_tables(params, train_log, stored_alignment=train_alignment)
    # The test log goes through the same steps as a simulated log.
    test_tables, test_alignment, test_info = cluster_metrics.build_tables(params, cluster_metrics.event_log(test_df))
    cluster_metrics.save_alignment(os.path.join(out_dir, "alignments", "test.pkl.gz"), test_alignment)
    cluster_metrics.save_tables(os.path.join(out_dir, "observations", "train.npz"), train_tables)
    cluster_metrics.save_tables(os.path.join(out_dir, "observations", "test.npz"), test_tables)
    reference = cluster_metrics.build_reference(train_tables, test_tables)
    reference_path = os.path.join(out_dir, "reference.pkl.gz")
    cluster_metrics.save_reference(reference_path, reference)
    described = cluster_metrics.describe_reference(reference)
    described["test_log"] = test_info
    cluster_metrics.write_json(os.path.join(out_dir, "clusters.json"), described)
    for component, d in described["components"].items():
        print(f"  {cluster_metrics.metric_key(component)}: {d['units']} units, "
              f"by number of clusters {d['units_by_number_of_clusters']}")
    # The worker processes are forked from this one: they find the reference in memory.
    cluster_metrics.use_reference(reference_path, reference)
    return reference_path


def aggregate(per_run):
    """Return {metric: {mean, std, values}} across a list of per-run dicts."""
    out = {}
    if not per_run:
        return out
    keys = set().union(*(d.keys() for d in per_run))
    for k in keys:
        values = [d[k] for d in per_run if k in d and d[k] is not None and isinstance(d[k], (int, float))]
        if not values:
            continue
        out[k] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "values": [float(v) for v in values],
        }
    return out


PROVENANCE_PACKAGES = [
    "pm4py", "pandas", "numpy", "scipy", "scikit-learn", "joblib",
    "log-distance-measures", "river", "tqdm", "graphviz",
]


def _package_versions():
    versions = {}
    for name in PROVENANCE_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_state():
    """Commit of the checkout and whether code or library differ from it."""
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, check=True,
        ).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain", "--", "src", "experimental_utils", "run_experiments.py"],
            cwd=here, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return {"commit": commit, "uncommitted_changes": bool(changed)}
    except Exception:
        return {"commit": None, "uncommitted_changes": None}


def library_fingerprint():
    """SHA-256 over the source files of the copy of the library in ``src/``
    (relative paths and contents): it tells exactly which code produced a run."""
    digest = hashlib.sha256()
    for folder, _, files in sorted(os.walk(os.path.join(SRC_DIR, "prosit"))):
        for name in sorted(files):
            if name.endswith(".py"):
                path = os.path.join(folder, name)
                digest.update(os.path.relpath(path, SRC_DIR).replace(os.sep, "/").encode())
                with open(path, "rb") as f:
                    digest.update(f.read())
    return digest.hexdigest()


def save_prosit_model(params, ds_dir):
    """Save the discovered model next to the results.

    The JSON is the readable form. The pickle is the exact one: the JSON does
    not keep the sample pools of the tree leaves, so a model loaded from it
    simulates differently from the discovered one even with the same seed."""
    params.to_json(os.path.join(ds_dir, "prosit_model.json"))
    with open(os.path.join(ds_dir, "prosit_model.pkl"), "wb") as f:
        pickle.dump(params, f, protocol=pickle.HIGHEST_PROTOCOL)


def write_run_info(ds_dir, dataset_name, n_traces, t_start, discovery_seconds, simulation_runs, ablation=None):
    info = {
        "dataset": dataset_name,
        "prosit_sha256": library_fingerprint(),
        "cluster_metrics": {
            "k": cluster_metrics.K_MAIN,
            "k_sensitivity": list(cluster_metrics.K_VALUES),
            "min_train_per_cluster": cluster_metrics.MIN_TRAIN_PER_CLUSTER,
            "kmeans_n_init": cluster_metrics.KMEANS_N_INIT,
            "scaling": cluster_metrics.SCALING,
            "seed": cluster_metrics.SEED,
        },
        "prosit_version": prosit.__version__,
        "python": platform.python_version(),
        "packages": _package_versions(),
        "git": _git_state(),
        "discovery": {
            "max_depth_tree": PROSIT_MAX_DEPTH,
            "random_state": DISCOVERY_RANDOM_STATE,
            "seconds": discovery_seconds,
        },
        "simulation": {
            "n_traces": int(n_traces),
            "t_start": str(t_start),
            "seed_base": SIMULATION_SEED_BASE,
            "runs": simulation_runs,
        },
    }
    if ablation is not None:
        info["ablation_resource_frequencies"] = ablation
    with open(os.path.join(ds_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)


SOTA_METHODS = ["agentsimulator", "simod", "rims", "dsim"]


def _load_sota_logs(dataset_name, case_attr_cols):
    logs = {}
    logs["agentsimulator"] = simulator_loaders.load_agentsimulator_sims(dataset_name)
    logs["simod"] = simulator_loaders.load_simod_sims(dataset_name, case_attr_cols=case_attr_cols)
    logs["rims"] = simulator_loaders.load_rims_sims(dataset_name, case_attr_cols=case_attr_cols)
    logs["dsim"] = simulator_loaders.load_dsim_sims(dataset_name)
    # Reconcile simod's has_case_attrs flag with what's actually present.
    simod_logs, simod_info = logs["simod"]
    if case_attr_cols and simod_logs:
        has_attrs = all(a in simod_logs[0].columns for a in case_attr_cols)
        simod_info["has_case_attrs"] = bool(has_attrs)
    logs["simod"] = (simod_logs, simod_info)
    return logs


def run_dataset(dataset_name, workers=1, run_ablation=True):
    """Run the full experiment for a dataset.

    Returns the per-method results dict. With ``run_ablation`` the PROSIT
    variant with frequency-based resource weights is simulated and evaluated
    too, under the key ``ABLATION_METHOD``."""
    print(f"\n{'=' * 60}")
    print(f"Dataset: {dataset_name}")
    print(f"{'=' * 60}")

    dataset_path = os.path.join(EXP_DATA_DIR, dataset_name)

    print("Loading training log and process model...")
    train_log = load_train_log(dataset_path)
    net, im, fm = pm4py.read_pnml(os.path.join(dataset_path, "model.pnml"))

    print("Loading test log...")
    test_df = load_test_df(dataset_path)
    n_traces = count_traces(test_df)
    print(f"Test log has {n_traces} traces")

    t_start = test_df["start:timestamp"].min()
    if pd.isna(t_start):
        t_start = test_df["time:timestamp"].min()

    ds_dir = os.path.join(RESULTS_DIR, dataset_name)
    os.makedirs(ds_dir, exist_ok=True)

    # Discover PROSIT parameters and simulate.
    print(f"\nDiscovering PROSIT (max_depth_tree={PROSIT_MAX_DEPTH}, random_state={DISCOVERY_RANDOM_STATE})...")
    prosit_params = SimulatorParameters(net, im, fm)
    started = time.perf_counter()
    # The frequency-based resource weights of the ablation are recorded during
    # this same discovery, from the same training table.
    # The alignment of the training log that the discovery computes is kept:
    # the cluster-based metrics read the training log through the same one.
    with ablation.capture_frequency_resource_weights() as captured, cluster_metrics.library_alignments() as aligned:
        prosit_params.discover_from_eventlog(
            train_log, max_depth_tree=PROSIT_MAX_DEPTH,
            random_state=DISCOVERY_RANDOM_STATE, verbose=True,
        )
    discovery_seconds = time.perf_counter() - started
    if len(aligned.recorded) != 1:
        raise RuntimeError(f"the discovery aligned {len(aligned.recorded)} logs, one was expected")
    train_alignment = aligned.recorded[0]
    save_prosit_model(prosit_params, ds_dir)

    sim_save_dir = os.path.join(ds_dir, "simulations", PROSIT_METHOD)
    print("--- PROSIT simulations ---")
    prosit_sims, prosit_info, prosit_runs = simulate_prosit(
        prosit_params, n_traces, t_start, label="PROSIT",
        save_dir=sim_save_dir,
    )

    # Ablation: same model, resource weights from frequencies instead of
    # trees, same seeds.
    ablation_sims, ablation_runs, ablation_info = [], [], None
    if run_ablation:
        if "weights" not in captured:
            raise RuntimeError("the frequency-based resource weights were not recorded during discovery")
        freq_params = ablation.with_frequency_resource_weights(prosit_params, captured["weights"])
        ablation_info = ablation.describe(prosit_params, captured["weights"])
        print(f"--- PROSIT simulations, resource weights from frequencies ({ablation_info}) ---")
        ablation_sims, _, ablation_runs = simulate_prosit(
            freq_params, n_traces, t_start, label="PROSIT (resource frequencies)",
            save_dir=os.path.join(ds_dir, "simulations", ABLATION_METHOD),
        )
        with open(os.path.join(ds_dir, "resource_weights_frequencies.json"), "w") as f:
            json.dump(freq_params.resource_weights, f, indent=2)

    write_run_info(
        ds_dir, dataset_name, n_traces, t_start, discovery_seconds, prosit_runs,
        ablation={"runs": ablation_runs, "resource_models": ablation_info} if run_ablation else None,
    )

    ref_params = prosit_params
    case_attr_cols = ref_params.label_data_attributes

    cluster_dir = os.path.join(ds_dir, "cluster_metrics")
    try:
        reference_path = build_cluster_reference(ref_params, train_log, train_alignment, test_df, cluster_dir)
    except Exception:
        # The run goes on with the other metrics. Model, simulated logs and the
        # alignment of the training log are on disk: the cluster-based metrics
        # can be computed from them afterwards.
        traceback.print_exc()
        print("ERROR: the clusters could not be built; the cluster-based metrics are skipped for this dataset")
        reference_path = None

    def tables_dir(method):
        return os.path.join(cluster_dir, "observations", method)

    # Load SOTA logs once.
    print("\n--- Loading SOTA simulation logs ---")
    sota_logs = _load_sota_logs(dataset_name, case_attr_cols)
    for m, (logs, _) in sota_logs.items():
        print(f"  {m}: {len(logs)} logs loaded")

    print(f"\n{'-' * 60}")
    print(f"Evaluating methods | out={RESULTS_DIR}/")
    print(f"{'-' * 60}")

    dataset_results = {}

    # PROSIT — full evaluation.
    if prosit_sims:
        print(f"\nEvaluating {PROSIT_METHOD} ({len(prosit_sims)} logs)...")
        distance_metrics = list(DISTANCE_METRICS)
        if prosit_info.get("has_resources"):
            distance_metrics += RESOURCE_METRICS
        per_run = _eval_method_parallel(
            test_df, prosit_sims, ref_params, prosit_info, distance_metrics,
            reference_path, tables_dir(PROSIT_METHOD), skip_distance=False, workers=workers,
        )
        agg = aggregate([m for m in per_run if m is not None])
        if agg:
            mean_str = " ".join(f"{k}={v['mean']:.4f}" for k, v in agg.items())
            print(f"  {mean_str}")
        dataset_results[PROSIT_METHOD] = agg
    else:
        dataset_results[PROSIT_METHOD] = {"note": "method not available"}

    # Ablation variant: same metrics and same procedure as PROSIT.
    if ablation_sims:
        print(f"\nEvaluating {ABLATION_METHOD} ({len(ablation_sims)} logs)...")
        per_run = _eval_method_parallel(
            test_df, ablation_sims, ref_params, prosit_info,
            list(DISTANCE_METRICS) + RESOURCE_METRICS,
            reference_path, tables_dir(ABLATION_METHOD), skip_distance=False, workers=workers,
        )
        agg = aggregate([m for m in per_run if m is not None])
        if agg:
            mean_str = " ".join(f"{k}={v['mean']:.4f}" for k, v in agg.items())
            print(f"  {mean_str}")
        dataset_results[ABLATION_METHOD] = agg

    # SOTA.
    for method, (logs, info) in sota_logs.items():
        if not logs:
            dataset_results[method] = {"note": "method not available"}
            continue
        print(f"\nEvaluating {method} ({len(logs)} logs)...")
        distance_metrics = list(DISTANCE_METRICS)
        if info.get("has_resources"):
            distance_metrics += RESOURCE_METRICS
        per_run = _eval_method_parallel(
            test_df, logs, ref_params, info, distance_metrics,
            reference_path, tables_dir(method), skip_distance=False, workers=workers,
        )
        agg = aggregate([m for m in per_run if m is not None])
        if agg:
            mean_str = " ".join(f"{k}={v['mean']:.4f}" for k, v in agg.items())
            print(f"  {mean_str}")
        dataset_results[method] = agg

    for method, res in dataset_results.items():
        with open(os.path.join(ds_dir, f"{method}.json"), "w") as f:
            json.dump(res, f, indent=2)
    print(f"Per-method results saved under {ds_dir}/")

    return dataset_results


def _print_table(title, col_labels, rows):
    print(title)
    widths = [max(len(str(r[i])) for r in [col_labels] + rows) for i in range(len(col_labels))]
    head = "  ".join(str(c).ljust(w) for c, w in zip(col_labels, widths))
    print(head)
    print("-" * len(head))
    for r in rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))


def print_summary_tables(summary):
    all_metrics = DISTANCE_METRICS + RESOURCE_METRICS + CLUSTER_METRIC_KEYS
    for metric in all_metrics:
        rows = []
        any_value = False
        for dataset in DATASETS:
            row_cells = [dataset]
            for method in METHODS:
                entry = summary.get(dataset, {}).get(method, {})
                if isinstance(entry, dict) and metric in entry and isinstance(entry[metric], dict):
                    cell = f"{entry[metric]['mean']:.3f}±{entry[metric]['std']:.3f}"
                    any_value = True
                else:
                    cell = "—"
                row_cells.append(cell)
            rows.append(row_cells)
        if not any_value:
            continue
        _print_table(f"\n### {metric}\n", ["Dataset"] + METHODS, rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=None,
                        help="Subset of dataset names to run (default: all).")
    parser.add_argument("--workers", type=int, default=10,
                        help="Parallel workers for per-run evaluation (default: 10).")
    parser.add_argument("--no-ablation", action="store_true",
                        help="Skip the PROSIT variant with frequency-based resource weights.")
    args = parser.parse_args()

    datasets = args.datasets or DATASETS
    os.makedirs(RESULTS_DIR, exist_ok=True)

    summary = {}
    for dataset_name in datasets:
        try:
            summary[dataset_name] = run_dataset(
                dataset_name, workers=args.workers, run_ablation=not args.no_ablation,
            )
        except Exception as e:
            print(f"ERROR on {dataset_name}: {e}")
            traceback.print_exc()
            summary[dataset_name] = {"error": str(e)}

    summary_path = os.path.join(RESULTS_DIR, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nFull summary saved to {summary_path}")

    print_summary_tables(summary)


if __name__ == "__main__":
    main()
