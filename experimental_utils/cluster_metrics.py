"""Cluster-based metrics: how close a simulated log is to the test log, context by context.

Five metrics, one per component of a simulation model:

  cluster_cfd   routing          unit = transition   share of times the transition fires when it is enabled
  cluster_hrd   resources        unit = resource     share of events the resource performs, among those for
                                                     which it is a candidate and has no event in progress
  cluster_atd   arrivals         a single unit       working minutes between two consecutive case arrivals
  cluster_etd   execution time   unit = activity     working minutes between start and end of an event
  cluster_wtd   waiting time     unit = resource     working minutes between the moment the resource is free
                                                     and the start of the event

Observations. Every log (training, test, simulated) is aligned to the process model and
turned into the tables PROSIT builds to train its own models, with the library's own
code: one table per component, one row per observation, the features PROSIT uses for
that component and the target above. What the tables need besides the log comes from
the training log alone: activities, resources, candidate resources of each activity,
case attributes, calendars.

Clusters. For every unit, the training observations are clustered on the features, never
on the target: constant columns dropped, the others rescaled between 0 and 1 with their
minimum and maximum in the training observations of the unit, then k-means. The number
of clusters is ``k`` (4), lowered to one cluster every 50 training observations of the
unit, at least 1. An observation of the test log or of a simulated log goes to the
nearest centre.

Comparison. In each cluster the test observations are compared with the simulated ones:
absolute difference between the two shares for routing and resources, Wasserstein
distance between the two samples for the times. The metric is the mean over all clusters
of all units, weighted by the number of test observations in the cluster.

Missing observations. A cluster without simulated observations counts a simulated share
of 0 for routing and resources, and is left out of the mean for the times. A unit without
simulated observations is left out. The share of the test observations that enters the
mean is returned with every metric (``..._coverage``).

A metric is computed for a simulated log only if the log has what the component needs
(resources comparable with those of the test log, case attributes): see
``available_components``.
"""

import contextlib
import gzip
import json
import os
import pickle
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pm4py
from scipy.stats import wasserstein_distance
from sklearn.cluster import KMeans

import prosit.utils.common_utils as _library
from prosit.discovery.time_discovery import build_training_df_arrival, build_training_df_ex, build_training_df_wt

K_MAIN = 4
K_VALUES = (1, 2, 4, 8)             # sensitivity analysis; K_MAIN is one of them
MIN_TRAIN_PER_CLUSTER = 50
KMEANS_N_INIT = 10
SEED = 72
SCALING = "min-max"                 # every feature between 0 and 1 on the training observations of the unit

ROUTING, RESOURCES, ARRIVALS, EXECUTION, WAITING = "cfd", "hrd", "atd", "etd", "wtd"
COMPONENTS = (ROUTING, RESOURCES, ARRIVALS, EXECUTION, WAITING)
FREQUENCY_COMPONENTS = (ROUTING, RESOURCES)     # target 0/1: compared through the share of ones
ARRIVALS_UNIT = "arrivals"


def metric_key(component, k=K_MAIN):
    """Name of the metric in the result files: ``cluster_cfd``, or ``cluster_cfd_k8`` for another k."""
    return "cluster_" + component + ("" if k == K_MAIN else "_k%d" % k)


def available_components(params, info):
    """Components that can be computed for a simulated log. ``info`` says whether the log
    has resources comparable with those of the event log and whether it has the case
    attributes. Arrivals need neither; routing needs the case attributes PROSIT uses, if
    any; resources and times need the resources as well."""
    attrs_ok = bool(info.get("has_case_attrs")) or not params.label_data_attributes
    components = [ARRIVALS]
    if attrs_ok:
        components.append(ROUTING)
        if info.get("has_resources"):
            components += [RESOURCES, EXECUTION, WAITING]
    return components


# ---------------------------------------------------------------------------
# Alignments: computed once by the library, kept, given back
# ---------------------------------------------------------------------------

class _Alignments:
    """Stands in for pm4py's alignment module inside the library: it keeps what the
    library computes, or hands back a stored result instead of computing."""

    def __init__(self, real, stored=None):
        self.real, self.stored, self.recorded = real, stored, []

    def _run(self, name, log, net, im, fm, parameters):
        if self.stored is not None:
            _check_same_cases(log, self.stored)
            return [None if moves is None else {"alignment": moves} for moves in self.stored["moves"]]
        result = getattr(self.real, name)(log, net, im, fm, parameters=parameters)
        self.recorded.append(slim_alignment(log, result))
        return result

    def apply_multiprocessing(self, log, net, im, fm, parameters=None):
        return self._run("apply_multiprocessing", log, net, im, fm, parameters)

    def apply_log(self, log, net, im, fm, parameters=None):
        return self._run("apply_log", log, net, im, fm, parameters)

    def __getattr__(self, name):
        return getattr(self.real, name)


def _case_ids(log):
    return [trace.attributes.get("concept:name") for trace in log]


def _check_same_cases(log, stored):
    if _case_ids(log) != stored["case_ids"]:
        raise ValueError("the stored alignment belongs to another log, or to the same cases in another order")


def slim_alignment(log, aligned):
    """What the library reads of an alignment (the moves of every trace), with the case
    identifiers in the order of the log."""
    return {"case_ids": _case_ids(log),
            "moves": [None if not a else list(a.get("alignment", [])) for a in aligned]}


@contextlib.contextmanager
def library_alignments(stored=None):
    """While active, the alignments the library computes are kept in ``.recorded`` (one
    entry per aligned log); with ``stored``, that alignment is used and nothing is
    computed."""
    hook = _Alignments(_library.alignments, stored)
    _library.alignments = hook
    try:
        yield hook
    finally:
        _library.alignments = hook.real


def save_alignment(path, alignment):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wb") as f:
        pickle.dump(alignment, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_alignment(path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Observation tables
# ---------------------------------------------------------------------------

@dataclass
class Table:
    """Observations of one component in one log: a feature matrix shared by the units,
    and for every unit the rows of the matrix that belong to it, with their targets."""
    names: list         # feature names, one per column of ``base``
    base: np.ndarray    # (rows, features), float64
    units: dict         # unit -> (row indices into ``base``, targets)

    def of(self, unit):
        rows, y = self.units[unit]
        return self.base[rows], y

    def size(self):
        return int(sum(len(y) for _, y in self.units.values()))


def event_log(log_df):
    """A log given as a DataFrame, as the event log the library reads: timestamps in UTC,
    case identifiers and resources as strings."""
    df = log_df.copy()
    df.attrs = {}
    df["start:timestamp"] = pd.to_datetime(df["start:timestamp"], utc=True)
    df["time:timestamp"] = pd.to_datetime(df["time:timestamp"], utc=True)
    df["case:concept:name"] = df["case:concept:name"].astype(str)
    if "org:resource" not in df.columns:
        df["org:resource"] = "unknown"
    df["org:resource"] = df["org:resource"].fillna("unknown").astype(str)
    return pm4py.convert_to_event_log(df)


def _float_matrix(frame):
    """Columns of ``frame`` as float64; a value that is not a number becomes NaN."""
    n = len(frame)
    if frame.shape[1] == 0:
        return np.zeros((n, 0))
    try:
        return frame.to_numpy(dtype=np.float64).reshape(n, frame.shape[1])
    except (TypeError, ValueError):
        return frame.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64).reshape(n, frame.shape[1])


def _attribute_columns(params, df):
    """Case attributes as PROSIT feeds them to its models: the numeric ones as they are,
    the categorical ones as one 0/1 column per value seen in the training log."""
    categorical = list(params.label_data_attributes_categorical)
    numeric = [a for a in params.label_data_attributes if a not in set(categorical)]
    values = params.attribute_values_label_categorical
    onehot_names = [a + " = " + str(v) for a in categorical for v in values[a]]
    n = len(df)
    onehot = np.zeros((n, len(onehot_names)))
    j = 0
    for a in categorical:
        column = df[a]
        for v in values[a]:
            onehot[:, j] = (column == v).to_numpy()
            j += 1
    return numeric, _float_matrix(df[numeric]), onehot_names, onehot


def _history_blocks(params, df):
    """The two blocks of history counts of the feature frame: events performed so far in
    the case by every resource, and executions so far of every activity. They are taken
    by position, because a resource and an activity can have the same name."""
    resources, labels = list(params.resources), list(params.net_transition_labels)
    columns = list(df.columns)
    n_r, n_l = len(resources), len(labels)
    for i in range(len(columns) - n_r - n_l + 1):
        if columns[i:i + n_r] == resources and columns[i + n_r:i + n_r + n_l] == labels:
            return df.iloc[:, i:i + n_r], df.iloc[:, i + n_r:i + n_r + n_l]
    raise KeyError("the feature frame does not have the history columns of resources and activities")


def _workloads(df, dense, resources):
    """For every row of the frame and every resource, the number of events the resource
    has in progress at the enabling time of the row (0 where it is not a candidate, and
    on the rows that are not events)."""
    n = len(df)
    out = np.zeros((n, len(resources)), dtype=np.int64)
    if dense is not None and list(dense["resources"]) == list(resources) and dense["n_rows"] == n:
        out[dense["rows"]] = dense["workloads"]
        return out
    index = {r: j for j, r in enumerate(resources)}
    for i, cell in enumerate(df["candidate_workloads"].tolist()):
        if isinstance(cell, dict):
            for r, value in cell.items():
                j = index.get(r)
                if j is not None:
                    out[i, j] = value
    return out


def routing_table(params, df):
    """One unit per transition: the moves in which the transition was enabled, with
    target 1 where it is the one that fired. Features: case attributes and number of
    executions of every activity so far in the case. Same rows, columns and targets as
    ``prosit.discovery.cf_discovery.build_training_datasets``."""
    labels = list(params.net_transition_labels)
    numeric, numeric_block, onehot_names, onehot = _attribute_columns(params, df)
    base = np.hstack([numeric_block, _float_matrix(_history_blocks(params, df)[1]), onehot])
    rows_of, target_of = {}, {}
    fired = df["transition"].tolist()
    for i, enabled in enumerate(df["prev_enabled_transitions"].tolist()):
        fired_name = fired[i].name
        for t in enabled:
            name = t.name
            rows_of.setdefault(name, []).append(i)
            target_of.setdefault(name, []).append(1.0 if name == fired_name else 0.0)
    units = {name: (np.asarray(rows_of[name], dtype=np.int64), np.asarray(target_of[name]))
             for name in sorted(rows_of)}
    return Table(numeric + labels + onehot_names, base, units)


def resource_table(params, df, workloads):
    """One unit per resource: the events of the activities the resource can perform, at
    whose enabling time the resource had fewer events in progress than its limit, with
    target 1 where it is the resource that performs the event. Features: number of
    events performed so far in the case by every resource, case attributes, activity of
    the event. Same rows, columns and targets as
    ``prosit.discovery.resource_discovery.build_training_datasets`` on the rows that are
    events, which is what PROSIT trains its resource models on."""
    resources = list(params.resources)
    activities = list(params.act_to_resources.keys())
    numeric, numeric_block, onehot_names, onehot = _attribute_columns(params, df)
    labels = df["transition_label"].to_numpy()
    activity_block = np.zeros((len(df), len(activities)))
    for j, a in enumerate(activities):
        activity_block[:, j] = labels == a
    base = np.hstack([_float_matrix(_history_blocks(params, df)[0]), numeric_block, activity_block, onehot])
    names = resources + numeric + ["activity = " + a for a in activities] + onehot_names

    is_event = (~df["resource"].isna()).to_numpy()
    actual = df["resource"].to_numpy()
    activity_index = {a: j for j, a in enumerate(activities)}
    label_index = np.fromiter((activity_index.get(l, -1) for l in labels), dtype=np.int64, count=len(df))
    units = {}
    for j, r in enumerate(resources):
        performs = [activity_index[a] for a, candidates in params.act_to_resources.items() if r in candidates]
        if not performs:
            continue
        eligible = np.zeros(len(activities) + 1, dtype=bool)     # last slot: rows without an activity of the model
        eligible[performs] = True
        rows = np.flatnonzero(is_event & eligible[label_index] & (workloads[:, j] < params.max_concurrency.get(r, 1)))
        if rows.size:
            units[r] = (rows, (actual[rows] == r).astype(np.float64))
    return Table(names, base, units)


def _grouped(frame, unit_column, target):
    names = [c for c in frame.columns if c not in (unit_column, target)]
    y = frame[target].to_numpy(dtype=np.float64)
    units = {unit: (np.asarray(rows, dtype=np.int64), y[rows])
             for unit, rows in frame.groupby(unit_column, sort=True).indices.items()}
    return Table(names, _float_matrix(frame[names]), units)


def time_tables(params, df):
    """Execution-time table (one unit per activity) and waiting-time table (one unit per
    resource), built by the functions PROSIT trains its time models with. Events whose
    resource is not one of the training log are left out, as their working minutes
    cannot be counted on a calendar."""
    known = df["transition_label"].isin(params.net_transition_labels) & df["resource"].isin(params.resources)
    df_time = df[known & ~df["start_t"].isna()]
    if df_time.empty:
        return Table([], np.zeros((0, 0)), {}), Table([], np.zeros((0, 0)), {})
    attrs = (params.label_data_attributes, params.label_data_attributes_categorical,
             params.attribute_values_label_categorical)
    execution = build_training_df_ex(df_time, params.resources, params.net_transition_labels, params.calendars, *attrs)
    waiting = build_training_df_wt(df_time, params.net_transition_labels, params.calendars, *attrs)
    return (_grouped(execution, "activity_executed", "execution_time"),
            _grouped(waiting, "resource", "waiting_time"))


def arrival_table(params, log):
    """A single unit: every pair of consecutive case arrivals, with the working minutes
    between them on the arrival calendar. Features: hour and weekday of the first of the
    two arrivals. Built by the function PROSIT trains its arrival model with."""
    frame = build_training_df_arrival(log, params.arrival_calendar)
    y = frame["arrival_time"].to_numpy(dtype=np.float64)
    names = [c for c in frame.columns if c != "arrival_time"]
    return Table(names, _float_matrix(frame[names]), {ARRIVALS_UNIT: (np.arange(len(frame), dtype=np.int64), y)})


def build_tables(params, log, components=COMPONENTS, stored_alignment=None):
    """Observation tables of ``log`` (an event log) for the given components.

    Returns ``(tables, alignment, info)``: ``alignment`` is the one used (``None`` when no
    component needs it), ``info`` the number of events of the log and of those the
    alignment keeps."""
    tables, alignment, info = {}, None, {}
    if ARRIVALS in components:
        tables[ARRIVALS] = arrival_table(params, log)
    if any(c != ARRIVALS for c in components):
        with library_alignments(stored_alignment) as hook:
            df, dense = _library._build_features(
                log, params.net, params.initial_marking, params.final_marking, params.act_to_resources,
                params.net_transition_labels, params.resources, params.label_data_attributes,
                candidate_dicts=False, dense_queue=False,
            )
        alignment = stored_alignment if stored_alignment is not None else (hook.recorded[-1] if hook.recorded else None)
        n_events = int(sum(len(trace) for trace in log))
        info = {"events": n_events, "events_aligned": int((~df["start_t"].isna()).sum())}
        if ROUTING in components:
            tables[ROUTING] = routing_table(params, df)
        if RESOURCES in components:
            tables[RESOURCES] = resource_table(params, df, _workloads(df, dense, list(params.resources)))
        if EXECUTION in components or WAITING in components:
            execution, waiting = time_tables(params, df)
            if EXECUTION in components:
                tables[EXECUTION] = execution
            if WAITING in components:
                tables[WAITING] = waiting
    return tables, alignment, info


def save_tables(path, tables):
    """Tables of one log in a compressed ``.npz`` file. Only the rows that belong to a
    unit are written."""
    arrays = {"components": np.asarray(list(tables), dtype=str)}
    for component, table in tables.items():
        unit_names = list(table.units)
        lengths = np.asarray([len(table.units[u][1]) for u in unit_names], dtype=np.int64)
        rows = np.concatenate([table.units[u][0] for u in unit_names]) if unit_names else np.zeros(0, dtype=np.int64)
        y = np.concatenate([table.units[u][1] for u in unit_names]) if unit_names else np.zeros(0)
        used, position = np.unique(rows, return_inverse=True)
        arrays[component + "/names"] = np.asarray([str(n) for n in table.names], dtype=str)
        arrays[component + "/base"] = table.base[used] if used.size else np.zeros((0, len(table.names)))
        arrays[component + "/units"] = np.asarray([str(u) for u in unit_names], dtype=str)
        arrays[component + "/lengths"] = lengths
        arrays[component + "/rows"] = position.astype(np.int64)
        arrays[component + "/y"] = y
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_tables(path):
    tables = {}
    with np.load(path) as data:
        for component in data["components"].tolist():
            lengths = data[component + "/lengths"]
            bounds = np.concatenate([[0], np.cumsum(lengths)])
            rows, y = data[component + "/rows"], data[component + "/y"]
            units = {unit: (rows[bounds[i]:bounds[i + 1]], y[bounds[i]:bounds[i + 1]])
                     for i, unit in enumerate(data[component + "/units"].tolist())}
            tables[component] = Table(data[component + "/names"].tolist(), data[component + "/base"], units)
    return tables


# ---------------------------------------------------------------------------
# Clusters
# ---------------------------------------------------------------------------

@dataclass
class UnitClusters:
    """Clusters of one unit, in the coordinates of its rescaled features."""
    keep: np.ndarray        # feature columns that vary in the training observations of the unit
    low: np.ndarray         # their minimum in the training observations
    span: np.ndarray        # maximum minus minimum
    fill: np.ndarray        # their rescaled mean: the place of a missing value
    centers: np.ndarray     # (clusters, kept columns)
    train_sizes: list       # training observations per cluster

    @property
    def k(self):
        return len(self.centers)

    def rescale(self, X):
        """Kept columns of ``X`` with the training minimum at 0 and the training maximum at 1."""
        Z = (X[:, self.keep] - self.low) / self.span
        missing = np.isnan(Z)
        if missing.any():
            Z = np.where(missing, self.fill, Z)
        return Z

    def assign(self, X):
        """Cluster of every row of ``X``: the nearest centre (the first, on a tie)."""
        if self.k == 1 or X.shape[0] == 0:
            return np.zeros(X.shape[0], dtype=np.int64)
        Z = self.rescale(X)
        distances = (Z * Z).sum(axis=1)[:, None] - 2.0 * (Z @ self.centers.T) + (self.centers ** 2).sum(axis=1)[None, :]
        return distances.argmin(axis=1)


def number_of_clusters(n_train, k):
    """``k``, lowered to one cluster every ``MIN_TRAIN_PER_CLUSTER`` training observations, at least 1."""
    return max(1, min(int(k), int(n_train) // MIN_TRAIN_PER_CLUSTER))


def _distinct_rows(Z, limit):
    """Number of distinct rows of ``Z``, counted up to ``limit``."""
    seen = set()
    for row in Z:
        seen.add(row.tobytes())
        if len(seen) >= limit:
            break
    return len(seen)


def fit_unit(X, k, seed=SEED):
    """Clusters of a unit from its training observations ``X`` (rows = observations)."""
    n, d = X.shape
    if n:
        with warnings.catch_warnings():                 # a column without any value: dropped below
            warnings.simplefilter("ignore", RuntimeWarning)
            low, high, mean = np.nanmin(X, axis=0), np.nanmax(X, axis=0), np.nanmean(X, axis=0)
    else:
        low = high = mean = np.zeros(d)
    with np.errstate(invalid="ignore"):
        keep = np.flatnonzero(high > low)
    low, span = low[keep], (high - low)[keep]
    clusters = UnitClusters(keep, low, span, (mean[keep] - low) / span, np.zeros((1, keep.size)), [int(n)])
    k_unit = number_of_clusters(n, k) if keep.size else 1
    if k_unit > 1:
        Z = clusters.rescale(X)
        k_unit = min(k_unit, _distinct_rows(Z, k_unit))
    if k_unit == 1:
        return clusters
    model = KMeans(n_clusters=k_unit, n_init=KMEANS_N_INIT, random_state=seed).fit(Z)
    clusters.centers = model.cluster_centers_.astype(np.float64)
    clusters.train_sizes = np.bincount(clusters.assign(X), minlength=k_unit).tolist()
    return clusters


# ---------------------------------------------------------------------------
# Reference of a dataset: clusters, and the test log seen through them
# ---------------------------------------------------------------------------

@dataclass
class Reference:
    """What is fixed for a dataset: for every component, k and unit, the clusters and the
    test observations that fall in each of them."""
    k_values: tuple
    names: dict         # component -> feature names of its tables
    clusters: dict      # component -> k -> unit -> UnitClusters
    test: dict          # component -> k -> unit -> (test observations per cluster, their targets per cluster)
    seed: int = SEED
    units_without_test: dict = None     # component -> units of the training log that the test log never shows

    def components(self):
        return list(self.clusters)


def _test_summary(component, clusters, X, y):
    labels = clusters.assign(X)
    counts = np.bincount(labels, minlength=clusters.k).astype(np.float64)
    if component in FREQUENCY_COMPONENTS:
        return counts, np.bincount(labels, weights=y, minlength=clusters.k)      # number of ones per cluster
    return counts, [np.sort(y[labels == c]) for c in range(clusters.k)]


def build_reference(train_tables, test_tables, k_values=K_VALUES, seed=SEED):
    """Fit the clusters on the training tables and place the test observations in them.
    A unit that the test log never shows has weight 0 in every metric: no clusters are
    fitted for it."""
    names, clusters, test, without_test = {}, {}, {}, {}
    for component, train in train_tables.items():
        test_table = test_tables[component]
        if test_table.units and test_table.names != train.names:
            raise ValueError("training and test tables of '%s' have different features" % component)
        names[component] = list(train.names)
        clusters[component] = {k: {} for k in k_values}
        test[component] = {k: {} for k in k_values}
        without_test[component] = []
        for unit in train.units:
            if unit not in test_table.units or len(test_table.units[unit][1]) == 0:
                without_test[component].append(str(unit))
                continue
            X_train, _ = train.of(unit)
            X_test, y_test = test_table.of(unit)
            fitted = {}                                 # number of clusters -> clusters: several k can ask for the same
            for k in k_values:
                k_unit = number_of_clusters(X_train.shape[0], k)
                if k_unit not in fitted:
                    unit_clusters = fit_unit(X_train, k_unit, seed)
                    fitted[k_unit] = (unit_clusters, _test_summary(component, unit_clusters, X_test, y_test))
                clusters[component][k][unit], test[component][k][unit] = fitted[k_unit]
    return Reference(tuple(k_values), names, clusters, test, seed, without_test)


def save_reference(path, reference):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wb") as f:
        pickle.dump(reference, f, protocol=pickle.HIGHEST_PROTOCOL)


_REFERENCES = {}


def use_reference(path, reference):
    """Make ``reference`` the one ``load_reference(path)`` returns in this process and in
    the processes forked from it, without reading the file."""
    _REFERENCES[os.path.abspath(path)] = reference


def load_reference(path):
    key = os.path.abspath(path)
    if key not in _REFERENCES:
        with gzip.open(key, "rb") as f:
            _REFERENCES[key] = pickle.load(f)
    return _REFERENCES[key]


def describe_reference(reference, k=K_MAIN):
    """Numbers about the clusters, for the result files: per component, how many units
    have 1, 2, ... clusters, and the sizes of the clusters in training and test."""
    out = {"k": k, "min_train_per_cluster": MIN_TRAIN_PER_CLUSTER, "seed": reference.seed, "scaling": SCALING,
           "components": {}}
    for component in reference.components():
        units = {}
        by_k = {}
        for unit, clusters in reference.clusters[component][k].items():
            counts = reference.test[component][k][unit][0]
            units[str(unit)] = {"clusters": clusters.k, "train": [int(x) for x in clusters.train_sizes],
                                "test": [int(x) for x in counts]}
            by_k[clusters.k] = by_k.get(clusters.k, 0) + 1
        sizes = [s for u in units.values() for s in u["train"]]
        out["components"][component] = {
            "units": len(units),
            "units_of_training_without_test_observations": len((reference.units_without_test or {}).get(component, [])),
            "units_by_number_of_clusters": {str(n): by_k[n] for n in sorted(by_k)},
            "smallest_cluster_train": min(sizes) if sizes else None,
            "test_observations": int(sum(sum(u["test"]) for u in units.values())),
            "per_unit": units,
        }
    return out


# ---------------------------------------------------------------------------
# Metrics of a simulated log
# ---------------------------------------------------------------------------

def component_metric(component, clusters, test, table):
    """Metric of one component for one simulated log, and the share of the test
    observations that enters it.

    ``clusters`` and ``test`` are those of the component for one k (see ``Reference``),
    ``table`` the observations of the simulated log."""
    weighted_sum = weight = support = 0.0
    frequency = component in FREQUENCY_COMPONENTS
    for unit, (counts, targets) in test.items():
        n_test = counts.sum()
        if n_test == 0:
            continue
        support += n_test
        if unit not in table.units:             # the simulated log never shows the unit: left out
            continue
        X, y = table.of(unit)
        if len(y) == 0:
            continue
        labels = clusters[unit].assign(X)
        for c in np.flatnonzero(counts).tolist():
            simulated = y[labels == c]
            if frequency:
                share_test = targets[c] / counts[c]
                share_simulated = float(simulated.mean()) if simulated.size else 0.0
                error = abs(share_test - share_simulated)
            else:
                if simulated.size == 0:         # no simulated observation in the cluster: left out
                    continue
                error = wasserstein_distance(targets[c], simulated)
            weighted_sum += counts[c] * error
            weight += counts[c]
    if weight == 0:
        return None, (0.0 if support else None)
    return float(weighted_sum / weight), float(weight / support)


def evaluate_tables(reference, tables):
    """All metrics of a simulated log from its observation tables: for every component
    of ``tables`` and every k of the reference. Keys as in ``metric_key``; the coverage
    of the main k is under ``<metric>_coverage``."""
    out = {}
    for component, table in tables.items():
        if component not in reference.clusters:
            continue
        if table.units and table.names != reference.names[component]:
            raise ValueError("the table of '%s' does not have the features of the training table" % component)
        for k in reference.k_values:
            value, coverage = component_metric(component, reference.clusters[component][k],
                                               reference.test[component][k], table)
            if value is not None:
                out[metric_key(component, k)] = value
            if k == K_MAIN and coverage is not None:
                out[metric_key(component) + "_coverage"] = coverage
    return out


def evaluate_log(params, reference, log_df, info, tables_path=None):
    """Metrics of a simulated log given as a DataFrame. ``info`` as in
    ``available_components``. With ``tables_path`` the observation tables are saved."""
    components = [c for c in available_components(params, info) if c in reference.clusters]
    tables, _, alignment_info = build_tables(params, event_log(log_df), components)
    if tables_path is not None:
        save_tables(tables_path, tables)
    out = evaluate_tables(reference, tables)
    if alignment_info.get("events"):
        out["aligned_events_share"] = alignment_info["events_aligned"] / alignment_info["events"]
    return out


def recompute(cluster_dir, k_values=K_VALUES, seed=SEED):
    """Metrics of every simulated log of a dataset from the observation tables saved
    under ``cluster_dir`` (``results/<dataset>/cluster_metrics``): the clusters are fitted
    again on ``observations/train.npz``, nothing is aligned. Returns
    ``(reference, {method: [metrics of simulated log 0, of simulated log 1, ...]})``."""
    observations = os.path.join(cluster_dir, "observations")
    reference = build_reference(load_tables(os.path.join(observations, "train.npz")),
                                load_tables(os.path.join(observations, "test.npz")), k_values, seed)
    values = {}
    for method in sorted(os.listdir(observations)):
        folder = os.path.join(observations, method)
        if not os.path.isdir(folder):
            continue
        files = [f for f in os.listdir(folder) if f.startswith("simulated_log_") and f.endswith(".npz")]
        files.sort(key=lambda f: int(f[len("simulated_log_"):-len(".npz")]))
        values[method] = [evaluate_tables(reference, load_tables(os.path.join(folder, f))) for f in files]
    return reference, values


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Recompute the cluster-based metrics of a dataset from its saved observation tables.")
    parser.add_argument("cluster_dir", help="results/<dataset>/cluster_metrics")
    parser.add_argument("--out", default=None, help="JSON file for the values (default: only printed)")
    args = parser.parse_args()
    _, recomputed = recompute(args.cluster_dir)
    for method, runs in recomputed.items():
        print(method)
        for component in COMPONENTS:
            cells = []
            for k in K_VALUES:
                found = [run[metric_key(component, k)] for run in runs if metric_key(component, k) in run]
                cells.append("k=%d: %s" % (k, "--" if not found else "%.4f" % (sum(found) / len(found))))
            print("  %-12s %s" % (metric_key(component), "   ".join(cells)))
    if args.out:
        write_json(args.out, recomputed)

