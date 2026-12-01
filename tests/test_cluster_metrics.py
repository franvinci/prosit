"""Tests of ``experimental_utils.cluster_metrics``.

The first group uses synthetic observation tables and needs no data. The second group
(``test_library_*``) needs ``exp_data/Production`` (unzip ``data.zip``): it checks on a
small part of that log that the tables built here are the ones the library builds, and
runs the metrics end to end. It is skipped when the data are not there.

Run with ``python -m pytest tests`` or ``python tests/test_cluster_metrics.py``.
"""

import os
import sys
import tempfile
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")

import numpy as np

from experimental_utils import cluster_metrics as cm

DATA = os.path.join(ROOT, "exp_data", "Production")


# ---------------------------------------------------------------------------
# Synthetic tables: one or more units, each with two groups of observations that
# differ both in the features and in the target
# ---------------------------------------------------------------------------

def unit(rng, n, kind, groups=(0, 1)):
    """``n`` observations: feature 0 tells the group (0 or 10, plus noise), feature 1 is
    noise. Target: minutes around 10 or 60 (``kind='time'``), or 0/1 with probability
    0.2 or 0.8 (``kind='frequency'``), depending on the group."""
    g = rng.choice(groups, size=n)
    X = np.column_stack([10.0 * g + rng.normal(0, 0.5, n), rng.normal(0, 1, n)])
    if kind == "time":
        y = np.clip(rng.normal(10 + 50 * g, 1.0), 0, None)
    else:
        y = (rng.random(n) < np.where(g == 1, 0.8, 0.2)).astype(float)
    return X, y, g


def table_of(units):
    """A ``Table`` from ``{unit: (X, y)}``."""
    base, rows, start = [], {}, 0
    for name, (X, y) in units.items():
        base.append(X)
        rows[name] = (np.arange(start, start + len(y)), np.asarray(y, dtype=float))
        start += len(y)
    return cm.Table(["x0", "x1"], np.vstack(base), rows)


def component_for(kind):
    return cm.EXECUTION if kind == "time" else cm.ROUTING


def reference_for(kind, n_train=400, n_test=300, seed=0, k_values=cm.K_VALUES):
    rng = np.random.default_rng(seed)
    component = component_for(kind)
    Xtr, ytr, _ = unit(rng, n_train, kind)
    Xte, yte, gte = unit(rng, n_test, kind)
    train, test = {component: table_of({"u": (Xtr, ytr)})}, {component: table_of({"u": (Xte, yte)})}
    return cm.build_reference(train, test, k_values=k_values), test, (Xte, yte, gte), rng


# ---------------------------------------------------------------------------

def test_number_of_clusters():
    expected = {(0, 4): 1, (49, 4): 1, (50, 4): 1, (99, 4): 1, (100, 4): 2, (149, 4): 2, (150, 4): 3,
                (199, 4): 3, (200, 4): 4, (10000, 4): 4, (10000, 8): 8, (399, 8): 7, (10000, 1): 1, (120, 2): 2}
    for (n, k), want in expected.items():
        assert cm.number_of_clusters(n, k) == want, (n, k)


def test_fit_is_reproducible_and_ignores_the_target():
    rng = np.random.default_rng(1)
    X, _, _ = unit(rng, 500, "time")
    a, b = cm.fit_unit(X, 4), cm.fit_unit(X.copy(), 4)
    assert a.k == b.k == 4
    assert np.array_equal(a.centers, b.centers)
    assert np.array_equal(a.assign(X), b.assign(X))
    assert sum(a.train_sizes) == 500


def test_few_distinct_points_and_constant_features():
    X = np.zeros((400, 3))
    assert cm.fit_unit(X, 4).k == 1                       # nothing varies: one cluster
    X[:200, 0] = 1.0
    two = cm.fit_unit(X, 4)                               # two distinct points only
    assert two.k == 2 and sorted(two.train_sizes) == [200, 200]
    assert two.keep.tolist() == [0]                       # the constant columns are dropped
    small = cm.fit_unit(np.random.default_rng(0).normal(size=(99, 2)), 4)
    assert small.k == 1                                   # fewer than 100 training observations


def test_unseen_values_and_dropped_columns_at_assignment():
    rng = np.random.default_rng(2)
    X = np.column_stack([np.repeat([0.0, 10.0], 200) + rng.normal(0, 0.1, 400), np.zeros(400)])
    clusters = cm.fit_unit(X, 2)
    far = np.array([[10.0, 999.0], [0.0, -999.0], [np.nan, 5.0]])     # column 1 was constant: ignored; NaN -> mean
    labels = clusters.assign(far)
    assert labels[0] != labels[1]
    assert labels.shape == (3,)
    rescaled = clusters.rescale(X)
    assert rescaled.min() == 0.0 and rescaled.max() == 1.0            # training minimum at 0, maximum at 1


def test_rare_column_does_not_get_a_cluster():
    # A column that is 1 on two rows out of 400 and a column that splits the rows in half:
    # the two clusters follow the second one, and none is made of the two rare rows.
    rng = np.random.default_rng(7)
    rare = np.zeros(400)
    rare[[3, 250]] = 1.0
    half = np.repeat([0.0, 1.0], 200)
    X = np.column_stack([rare, half, rng.normal(0, 0.01, 400)])
    clusters = cm.fit_unit(X, 2)
    assert clusters.k == 2 and sorted(clusters.train_sizes) == [200, 200]
    assert len(set(clusters.assign(X)[:200])) == 1


def test_log_against_itself_is_zero():
    for kind in ("time", "frequency"):
        reference, test, _, _ = reference_for(kind)
        values = cm.evaluate_tables(reference, test)
        component = component_for(kind)
        for k in cm.K_VALUES:
            assert values[cm.metric_key(component, k)] == 0.0, (kind, k)
        assert values[cm.metric_key(component) + "_coverage"] == 1.0


def test_same_distribution_is_small_and_permuted_targets_are_large():
    for kind, bound_same, bound_permuted in (("time", 2.0, 15.0), ("frequency", 0.15, 0.2)):
        reference, _, (Xte, yte, _), rng = reference_for(kind, n_train=2000, n_test=1500, seed=3)
        component = component_for(kind)
        Xs, ys, _ = unit(rng, 1500, kind)                              # a second sample of the same process
        same = cm.evaluate_tables(reference, {component: table_of({"u": (Xs, ys)})})
        permuted = cm.evaluate_tables(reference, {component: table_of({"u": (Xte, rng.permutation(yte))})})
        for k in (2, 4, 8):
            assert same[cm.metric_key(component, k)] < bound_same, (kind, k, same)
            assert permuted[cm.metric_key(component, k)] > bound_permuted, (kind, k, permuted)
        # without context (k = 1) the permutation cannot be seen: same targets, other order
        assert permuted[cm.metric_key(component, 1)] < 1e-9, (kind, permuted)


def _clusters_of_groups(reference, component, k=2):
    """Cluster of group 0 and of group 1 of the synthetic unit, for k = 2."""
    clusters = reference.clusters[component][k]["u"]
    labels = clusters.assign(np.array([[0.0, 0.0], [10.0, 0.0]]))
    assert labels[0] != labels[1]
    return int(labels[0]), int(labels[1])


def test_cluster_without_simulated_observations():
    # frequency: the simulated share counts as 0; time: the cluster is left out
    for kind in ("frequency", "time"):
        reference, test, (Xte, yte, gte), rng = reference_for(kind, n_train=1000, n_test=800, seed=4, k_values=(1, 2))
        component = component_for(kind)
        Xs, ys, _ = unit(rng, 600, kind, groups=(0,))                  # the simulated log never shows group 1
        c0, c1 = _clusters_of_groups(reference, component)
        counts, targets = reference.test[component][2]["u"]
        value, coverage = cm.component_metric(component, reference.clusters[component][2],
                                              reference.test[component][2], table_of({"u": (Xs, ys)}))
        n0, n1 = counts[c0], counts[c1]
        assert n0 == (gte == 0).sum() and n1 == (gte == 1).sum()
        if kind == "frequency":
            share0, share1 = targets[c0] / n0, targets[c1] / n1
            expected = (n0 * abs(share0 - ys.mean()) + n1 * share1) / (n0 + n1)
            assert abs(value - expected) < 1e-12
            assert coverage == 1.0
        else:
            from scipy.stats import wasserstein_distance
            assert abs(value - wasserstein_distance(yte[gte == 0], ys)) < 1e-9
            assert abs(coverage - n0 / (n0 + n1)) < 1e-12


def test_unit_without_simulated_observations_is_left_out():
    rng = np.random.default_rng(5)
    component = cm.ROUTING
    a_train, a_test, a_sim = unit(rng, 60, "frequency"), unit(rng, 300, "frequency"), unit(rng, 300, "frequency")
    b_train, b_test = unit(rng, 60, "frequency"), unit(rng, 100, "frequency")
    reference = cm.build_reference({component: table_of({"a": a_train[:2], "b": b_train[:2]})},
                                   {component: table_of({"a": a_test[:2], "b": b_test[:2]})}, k_values=(4,))
    assert reference.clusters[component][4]["a"].k == 1                # 60 training observations: one cluster
    value, coverage = cm.component_metric(component, reference.clusters[component][4], reference.test[component][4],
                                          table_of({"a": a_sim[:2]}))    # unit "b" never simulated
    assert abs(value - abs(a_test[1].mean() - a_sim[1].mean())) < 1e-12
    assert abs(coverage - 300 / 400) < 1e-12
    none, zero = cm.component_metric(component, reference.clusters[component][4], reference.test[component][4],
                                     table_of({"c": a_sim[:2]}))         # no unit in common
    assert none is None and zero == 0.0


def test_mean_is_weighted_by_test_support():
    X = lambda n: np.column_stack([np.arange(n, dtype=float), np.ones(n)])
    ones = lambda n, m: np.r_[np.ones(m), np.zeros(n - m)]
    component = cm.RESOURCES
    train = {component: table_of({"a": (X(60), ones(60, 30)), "b": (X(60), ones(60, 60))})}
    test = {component: table_of({"a": (X(300), ones(300, 150)), "b": (X(100), ones(100, 100))})}
    sim = {component: table_of({"a": (X(40), ones(40, 10)), "b": (X(20), ones(20, 20))})}
    reference = cm.build_reference(train, test, k_values=(4,))
    values = cm.evaluate_tables(reference, sim)
    # unit a: |0.5 - 0.25| on 300 test observations; unit b: |1 - 1| on 100
    assert abs(values[cm.metric_key(component)] - (300 * 0.25 + 100 * 0.0) / 400) < 1e-12


def test_tables_survive_saving():
    reference, test, _, rng = reference_for("time", seed=6)
    Xs, ys, _ = unit(rng, 250, "time")
    Xf, yf, _ = unit(rng, 250, "frequency")
    tables = {cm.EXECUTION: table_of({"u": (Xs, ys)}), cm.ROUTING: table_of({"u": (Xf, yf), "v": (Xf[:7], yf[:7])})}
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "nested", "tables.npz")
        cm.save_tables(path, tables)
        loaded = cm.load_tables(path)
        reference_path = os.path.join(folder, "reference.pkl.gz")
        cm.save_reference(reference_path, reference)
        reloaded = cm.load_reference(reference_path)
    assert list(loaded) == list(tables)
    for component in tables:
        assert loaded[component].names == tables[component].names
        for name in tables[component].units:
            for got, want in zip(loaded[component].of(name), tables[component].of(name)):
                assert np.array_equal(got, want)
    assert cm.evaluate_tables(reloaded, loaded) == cm.evaluate_tables(reference, tables)


def test_available_components():
    class P:
        label_data_attributes = ["amount"]
    class Q:
        label_data_attributes = []
    full = [cm.ARRIVALS, cm.ROUTING, cm.RESOURCES, cm.EXECUTION, cm.WAITING]
    assert cm.available_components(P, {"has_resources": True, "has_case_attrs": True}) == full
    assert cm.available_components(P, {"has_resources": True, "has_case_attrs": False}) == [cm.ARRIVALS]
    assert cm.available_components(P, {"has_resources": False, "has_case_attrs": True}) == [cm.ARRIVALS, cm.ROUTING]
    assert cm.available_components(Q, {"has_resources": True, "has_case_attrs": False}) == full
    assert cm.available_components(Q, {"has_resources": False, "has_case_attrs": False}) == [cm.ARRIVALS, cm.ROUTING]


# ---------------------------------------------------------------------------
# On a small part of a real log, against the library
# ---------------------------------------------------------------------------

N_TRAIN_TRACES, N_TEST_TRACES, N_SIMULATED = 60, 20, 20
_cache = {}


def _small_case():
    """Discovery on the first traces of the training log (the alignment is kept), tables
    of that log and of the first traces of the test log, and one simulated log."""
    if _cache:
        return _cache
    import random
    import pm4py
    from pm4py.objects.log.obj import EventLog
    from prosit.simulator import SimulatorEngine, SimulatorParameters

    def head(path, n):
        log = pm4py.read_xes(path, return_legacy_log_object=True)
        return EventLog([log[i] for i in range(min(n, len(log)))])

    train = head(os.path.join(DATA, "log_train.xes"), N_TRAIN_TRACES)
    test = head(os.path.join(DATA, "log_test.xes"), N_TEST_TRACES)
    net, im, fm = pm4py.read_pnml(os.path.join(DATA, "model.pnml"))
    params = SimulatorParameters(net, im, fm)
    with cm.library_alignments() as hook:
        params.discover_from_eventlog(train, max_depth_tree=2, random_state=72)
    assert len(hook.recorded) == 1                                     # discovery aligns the training log once
    random.seed(1000)
    np.random.seed(1000)
    t_start = pm4py.convert_to_dataframe(test)["start:timestamp"].min()
    simulated = SimulatorEngine(params).apply(n_traces=N_SIMULATED, t_start=t_start)
    _cache.update(train=train, test=test, params=params, train_alignment=hook.recorded[0], simulated=simulated)
    return _cache


def _skip_without_data():
    if not os.path.isdir(DATA):
        try:
            import pytest
            pytest.skip("exp_data/Production not found")
        except ImportError:
            return True
    return False


def test_library_stored_alignment_gives_the_same_tables():
    if _skip_without_data():
        return
    case = _small_case()
    with cm.library_alignments() as hook:
        first, alignment, info = cm.build_tables(case["params"], case["test"])
    assert len(hook.recorded) == 1 and alignment == hook.recorded[0]
    with cm.library_alignments() as hook:
        again, _, _ = cm.build_tables(case["params"], case["test"], stored_alignment=alignment)
    assert hook.recorded == []                                         # nothing computed the second time
    assert 0 < info["events_aligned"] <= info["events"]
    for component in cm.COMPONENTS:
        assert first[component].names == again[component].names
        assert np.array_equal(first[component].base, again[component].base, equal_nan=True)
        assert list(first[component].units) == list(again[component].units)
    try:
        cm.build_tables(case["params"], case["train"], stored_alignment=alignment)
        raise AssertionError("an alignment of another log was accepted")
    except ValueError:
        pass


def test_library_routing_and_resource_tables_are_those_of_the_library():
    if _skip_without_data():
        return
    import prosit.utils.common_utils as library
    from prosit.discovery import cf_discovery, resource_discovery
    case = _small_case()
    p = case["params"]
    tables, _, _ = cm.build_tables(p, case["train"], stored_alignment=case["train_alignment"])
    with cm.library_alignments(case["train_alignment"]):
        frame = library.build_df_features(case["train"], p.net, p.initial_marking, p.final_marking, p.act_to_resources,
                                          p.net_transition_labels, p.resources, p.label_data_attributes)
    categorical = set(p.label_data_attributes_categorical)

    def same_features(table, name, theirs):
        X, y = table.of(name)
        assert len(y) == len(theirs), (name, len(y), len(theirs))
        assert np.array_equal(y, theirs["class"].to_numpy(dtype=float)), name
        for j, column in enumerate(table.names):
            if " = " in column and column.split(" = ")[0] in categorical:
                attribute, value = column.split(" = ", 1)
                want = (theirs[attribute].astype(str) == value).to_numpy(dtype=float)
            else:
                want = theirs[column].to_numpy(dtype=float)
            assert np.array_equal(X[:, j], want, equal_nan=True), (name, column)

    routing = cf_discovery.build_training_datasets(frame, p.net_transition_labels, p.label_data_attributes)
    assert sorted(routing) == list(tables[cm.ROUTING].units)
    for name, theirs in routing.items():
        same_features(tables[cm.ROUTING], name, theirs)

    events = frame[~frame["resource"].isna()]                           # what the resource models are trained on
    resources = resource_discovery.build_training_datasets(events, p.act_to_resources, p.resources, p.max_concurrency,
                                                           p.label_data_attributes)
    assert set(resources) == set(tables[cm.RESOURCES].units)
    for name, theirs in resources.items():
        same_features(tables[cm.RESOURCES], name, theirs)

    n_events = int((~frame["start_t"].isna()).sum())
    assert tables[cm.EXECUTION].size() == n_events == tables[cm.WAITING].size()
    assert tables[cm.ARRIVALS].size() == len(case["train"]) - 1


def test_library_end_to_end():
    if _skip_without_data():
        return
    import pm4py
    case = _small_case()
    p = case["params"]
    train_tables, _, _ = cm.build_tables(p, case["train"], stored_alignment=case["train_alignment"])
    # the test log goes through the same steps as a simulated log
    test_tables, _, _ = cm.build_tables(p, cm.event_log(pm4py.convert_to_dataframe(case["test"])))
    reference = cm.build_reference(train_tables, test_tables)
    info = {"has_resources": True, "has_case_attrs": bool(p.label_data_attributes)}

    # the test log against itself (same tables: an alignment computed again can differ)
    itself = cm.evaluate_tables(reference, test_tables)
    for component in cm.COMPONENTS:
        for k in cm.K_VALUES:
            assert abs(itself[cm.metric_key(component, k)]) < 1e-12, (component, k, itself)
        assert itself[cm.metric_key(component) + "_coverage"] == 1.0

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "simulated.npz")
        values = cm.evaluate_log(p, reference, case["simulated"], info, tables_path=path)
        assert cm.evaluate_tables(reference, cm.load_tables(path)) == {
            k: v for k, v in values.items() if k != "aligned_events_share"}
    assert values["aligned_events_share"] == 1.0                       # a PROSIT log follows the model
    for component in cm.COMPONENTS:
        value = values[cm.metric_key(component)]
        assert np.isfinite(value) and value >= 0
        if component in cm.FREQUENCY_COMPONENTS:
            assert value <= 1
    # a log without resources gets arrivals and routing only (when routing does not need attributes)
    partial = cm.evaluate_log(p, reference, case["simulated"], {"has_resources": False, "has_case_attrs": True})
    assert cm.metric_key(cm.ARRIVALS) in partial and cm.metric_key(cm.RESOURCES) not in partial
    described = cm.describe_reference(reference)
    assert set(described["components"]) == set(cm.COMPONENTS)


if __name__ == "__main__":
    failed = 0
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            try:
                function()
                print("ok      " + name)
            except Exception as exc:                                    # noqa: BLE001
                failed += 1
                import traceback
                traceback.print_exc()
                print("FAILED  " + name + ": " + repr(exc))
    sys.exit(1 if failed else 0)
