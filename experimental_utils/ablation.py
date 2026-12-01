"""Ablation on resource assignment.

ProSiT learns, for every resource, a decision tree that returns its allocation
weight. The ablation replaces those trees, and only those, with the weights
the library itself computes when decision trees are disabled: for a resource,
the share of the activity executions it performed among those for which it
was a candidate and free. Everything else in the simulation model (routing
weights, time models, calendars, attribute distributions) is the same object.

The frequency weights are computed by the library on the very training table
of the discovery in progress, so the two variants differ only in
``resource_weights``.
"""

import contextlib
import copy

from prosit.utils.rule_utils import DecisionRules


@contextlib.contextmanager
def capture_frequency_resource_weights():
    """While active, a call to ``discover_from_eventlog`` also records the
    resource weights of the no-tree path of the library, computed on the same
    rows as the trees. Yields the dict that will hold them under ``"weights"``.
    """
    import prosit.simulator as simulator_module

    captured = {}
    real_plan = simulator_module.plan_weight_resources

    def plan_and_capture(df_features, act_to_resources, resources, max_concurrency,
                         max_depths_cv=range(1, 6), *args, **kwargs):
        if max_depths_cv:
            no_tree_plan = real_plan(
                df_features, act_to_resources, resources, max_concurrency, [], *args, **kwargs
            )
            captured["weights"] = dict(no_tree_plan.finish({}))
        return real_plan(
            df_features, act_to_resources, resources, max_concurrency, max_depths_cv, *args, **kwargs
        )

    simulator_module.plan_weight_resources = plan_and_capture
    try:
        yield captured
    finally:
        simulator_module.plan_weight_resources = real_plan


def with_frequency_resource_weights(params, weights):
    """Copy of ``params`` with numeric resource weights. The copy is shallow:
    every other component is shared with ``params``."""
    variant = copy.copy(params)
    variant.resource_weights = {r: float(weights.get(r, 0.0)) for r in params.resources}
    return variant


def root_frequency(model):
    """Share of positive examples in the training set of a resource model,
    read from the model itself: the root of the fitted tree, or the number
    stored when no tree was fitted."""
    if isinstance(model, bool):
        return None
    if isinstance(model, (int, float)):
        return float(model)
    if isinstance(model, DecisionRules) and hasattr(model, "decision_tree"):
        estimator = model.decision_tree
        values = estimator.tree_.value[0, 0, :]
        total = float(values.sum())
        classes = list(estimator.classes_)
        if total <= 0 or 1 not in classes:
            return 0.0
        return float(values[classes.index(1)]) / total
    return None


def describe(params, weights):
    """Numbers that say how much the two variants can differ, and a check:
    the frequency weight of a resource must equal the share of positives at
    the root of its tree, because both are computed on the same rows."""
    n_trees = n_numbers = 0
    max_gap = 0.0
    for resource, model in params.resource_weights.items():
        if isinstance(model, DecisionRules):
            n_trees += 1
        else:
            n_numbers += 1
        root = root_frequency(model)
        if root is not None:
            max_gap = max(max_gap, abs(root - float(weights.get(resource, 0.0))))
    return {
        "resources": len(params.resources),
        "resources_with_tree": n_trees,
        "resources_with_constant_weight": n_numbers,
        "resources_without_model": len(params.resources) - n_trees - n_numbers,
        "max_gap_between_frequency_and_tree_root": max_gap,
    }
