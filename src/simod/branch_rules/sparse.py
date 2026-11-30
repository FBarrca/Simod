"""Sparse executable Prosimos rules with case-level out-of-sample acceptance."""

import json
import re

import numpy as np
import pandas as pd
from gosdt import GOSDTClassifier, Status
from scipy.stats import binomtest
from sklearn.tree import DecisionTreeClassifier

from .types import BranchRule, BranchRules


def _predicates(features, labels):
    """Guess numeric cut points on training cases and preserve the original units."""
    predicates, bits = [], []
    for name, s in features.items():
        words = re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower()
        if re.search(r"(^|[^a-z])(id|uuid|guid|identifier)([^a-z]|$)", words) or s.isna().any():
            continue
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            x = s.to_numpy(dtype=float)
            if not np.isfinite(x).all() or np.abs(x).max() > np.finfo(np.float32).max:
                continue
            guide = DecisionTreeClassifier(max_leaf_nodes=8, min_samples_leaf=5, random_state=0)
            guide.fit(x[:, None], labels)
            learned = guide.tree_.threshold[guide.tree_.children_left >= 0]
            seen = set()
            for t in np.unique(np.r_[learned, np.quantile(x, [0.25, 0.5, 0.75])]):
                bit = x <= t
                if bit.all() or not bit.any():
                    continue
                low, high = x[bit].max(), x[~bit].min()
                # Prefer a readable cutoff if it gives exactly the same training partition.
                for places in range(7):
                    rounded = round(float(t), places)
                    if low <= rounded < high:
                        t = rounded
                        break
                if low not in seen:
                    seen.add(low)
                    predicates.append((name, "<=", str(float(t))))
                    bits.append(bit)
        elif s.map(lambda v: isinstance(v, str)).all() and s.nunique() <= 32:
            for value, count in s.value_counts().items():
                # Prosimos coerces numeric-looking strings for != comparisons.
                if count < 5 or pd.notna(pd.to_numeric(value, errors="coerce")):
                    continue
                predicates.append((name, "=", value))
                bits.append((s == value).to_numpy())
    keep = [i for i, bit in enumerate(bits) if min(bit.sum(), (~bit).sum()) >= 5]
    return [predicates[i] for i in keep], np.asarray([bits[i] for i in keep], dtype=bool).T


def _simplify(path, features):
    """Keep tight numeric bounds and remove inequalities implied by a categorical equality."""
    result = []
    for name in dict.fromkeys(atom.attribute for atom in path):
        atoms = [a for a in path if a.attribute == name]
        equal = [a for a in atoms if a.comparison == "="]
        if equal:
            result.append(equal[0])
            continue
        for op, choose in [("<=", min), (">", max)]:
            bounds = [a for a in atoms if a.comparison == op]
            if bounds:
                result.append(choose(bounds, key=lambda atom: float(atom.value)))
        excluded = [a for a in atoms if a.comparison == "!="]
        if excluded:
            remaining = set(features[name].unique()) - {a.value for a in excluded}
            if len(remaining) == 1:
                result.append(BranchRule(name, "=", remaining.pop()))
            else:
                result.extend(excluded)
    return result


def _learn(features, labels):
    predicates, x = _predicates(features, labels)
    if not predicates:
        return {}
    penalty = max(0.01, 1 / len(labels))
    guide = DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, ccp_alpha=penalty / 2, random_state=0)
    guide.fit(x, labels)
    if x.shape[1] > 48:
        selected = np.argsort(-guide.feature_importances_, kind="stable")[:48]
        predicates, x = [predicates[i] for i in selected], x[:, selected]
        guide.fit(x, labels)

    def cart_node(index):
        tree = guide.tree_
        if tree.children_left[index] < 0:
            return {"prediction": tree.value[index].argmax()}
        return {
            "feature": tree.feature[index],
            "true": cart_node(tree.children_right[index]),
            "false": cart_node(tree.children_left[index]),
        }

    root = cart_node(0)
    classes = guide.classes_

    def objective(predictions, leaves):
        return np.mean(predictions != labels) + penalty * leaves

    guide_loss = objective(guide.predict(x), guide.get_n_leaves())
    # A perfect fit with one leaf per class already meets the sparse objective's
    # lower bound when sacrificing even the smallest class would cost more.
    smallest = np.unique(labels, return_counts=True)[1].min() / len(labels)
    if guide_loss > penalty * len(classes) or smallest < penalty * len(classes):
        model = GOSDTClassifier(regularization=penalty, depth_budget=5, time_limit=2, worker_limit=1)
        try:
            model.fit(x, labels)
            trees = json.loads(model.result_.model)
        except (RuntimeError, json.JSONDecodeError):
            # A bounded native search can finish without an incumbent to decode.
            status = getattr(getattr(model, "result_", None), "status", None)
            if status not in (Status.TIMEOUT, Status.NON_CONVERGENCE, Status.FALSE_CONVERGENCE):
                raise
            trees = []
        if trees:

            def leaf_count(node):
                return 1 if "prediction" in node else leaf_count(node["true"]) + leaf_count(node["false"])

            if objective(model.predict(x), leaf_count(trees[0])) < guide_loss:
                root = trees[0]
    paths = {}

    def visit(node, path):
        if "prediction" in node:
            if path:
                paths.setdefault(classes[node["prediction"]], []).append(_simplify(path, features))
            return
        name, op, value = predicates[node["feature"]]
        visit(node["true"], path + [BranchRule(name, op, value)])
        visit(node["false"], path + [BranchRule(name, {"=": "!=", "<=": ">"}[op], value)])

    visit(root, [])
    return paths


def _matches(clauses, frame):
    matches = []
    for clause in clauses:
        mask = np.ones(len(frame), dtype=bool)
        for atom in clause:
            s = frame.get(atom.attribute, pd.Series(np.nan, index=frame.index))
            if atom.comparison in ("<=", ">"):
                s = pd.to_numeric(s, errors="coerce")
                t = float(atom.value)
                mask &= (s <= t if atom.comparison == "<=" else s > t).to_numpy()
            else:
                mask &= (s.notna() & ((s == atom.value) if atom.comparison == "=" else (s != atom.value))).to_numpy()
        matches.append(mask)
    return matches


def _supported(matches, pred, truth, groups, majority, threshold, n_flows):
    if not matches:
        return False
    if any(len(np.unique(groups[m & truth])) < 3 for m in matches):
        return False
    tp = np.sum(pred & truth)
    if min(len(np.unique(groups[truth])), len(np.unique(groups[~truth]))) < 3:
        return False
    if 2 * tp / (pred.sum() + truth.sum()) < threshold:
        return False
    if pred.mean() == 0 or tp / pred.sum() <= truth.mean():
        return False
    return majority is None or _beats_baseline(truth, pred, groups, majority, 0.05 / n_flows)


def _beats_baseline(truth, pred, groups, majority, alpha):
    # One paired comparison per case also covers gateways visited repeatedly.
    gain = (truth != majority).astype(int) - (truth != pred).astype(int)
    differences = pd.Series(gain).groupby(groups).sum()
    wins, losses = (differences > 0).sum(), (differences < 0).sum()
    return wins > losses and binomtest(wins, wins + losses, alternative="greater").pvalue <= alpha


def fit_gateway(rows, flows, exclusive, threshold, *, gateway=None, diagnostics=None, case_windows=None):
    cases = pd.unique(pd.Series([case for case, _, _ in rows]))
    split = int(0.70 * len(cases))
    train_cases, test_cases = set(cases[:split]), set(cases[split:])
    if case_windows is not None and test_cases:
        cutoff = min(case_windows[c][0] for c in test_cases)
        train_cases = {c for c in train_cases if case_windows[c][1] < cutoff}
    train = [r for r in rows if r[0] in train_cases]
    test = [r for r in rows if r[0] in test_cases]
    x = pd.DataFrame([r[1] for r in train])
    validation = pd.DataFrame([r[1] for r in test])
    groups = np.array([r[0] for r in test])
    report = {
        "gateway": gateway,
        "type": "XOR" if exclusive else "OR",
        "training_cases": len(train_cases),
        "validation_cases": len(test_cases),
        "purged_cases": split - len(train_cases),
        "minimum_f1": threshold,
        "status": "probability_fallback",
        "flows": {},
    }
    if diagnostics is not None:
        diagnostics.append(report)
    if len(cases) < 40 or len(train_cases) < 25:
        report["reason"] = "insufficient distinct cases"
        return []
    if exclusive:
        if any(len(r[2]) != 1 for r in rows):
            report["reason"] = "ambiguous XOR observations"
            return []
        labels = np.array([r[2][0] for r in train])
        if set(labels) != set(flows):
            report["reason"] = "some XOR alternatives were never observed in training"
            return []
        paths = _learn(x, labels)
    result = []
    predictions = np.full(len(test), None, dtype=object)
    for flow in flows:
        train_y = np.array([flow in r[2] for r in train])
        truth = np.array([flow in r[2] for r in test])
        evidence = {"validation_visits": len(test), "observed_positives": int(truth.sum())}
        report["flows"][flow] = evidence
        if not exclusive and train_y.all() and truth.all() and len(train_cases) + len(test_cases) >= 60:
            # Prosimos represents true as an empty conjunction. No fabricated attribute.
            evidence.update(pattern="always observed", precision=1.0, recall=1.0, f1=1.0)
            result.append(BranchRules(flow, [[]]))
            continue
        if (
            min(
                len({r[0] for r, hit in zip(train, train_y) if hit}),
                len({r[0] for r, hit in zip(train, train_y) if not hit}),
            )
            < 5
        ):
            evidence["reason"] = "insufficient distinct training cases for this contrast"
            continue
        clauses = paths.get(flow) if exclusive else _learn(x, train_y.astype(int)).get(1)
        matches = _matches(clauses or [], validation)
        pred = np.logical_or.reduce(matches) if matches else np.zeros(len(test), dtype=bool)
        if matches:
            tp = int(np.sum(pred & truth))
            evidence.update(
                predicted_positives=int(pred.sum()),
                precision=tp / max(1, int(pred.sum())),
                recall=tp / max(1, int(truth.sum())),
                f1=2 * tp / max(1, int(pred.sum() + truth.sum())),
            )
        baseline = None if exclusive else train_y.mean() >= 0.5
        if _supported(matches, pred, truth, groups, baseline, threshold, len(flows)):
            result.append(BranchRules(flow, clauses))
            if exclusive:
                predictions[pred] = flow
        else:
            evidence["reason"] = "no supported predictive rule"
    if exclusive:
        majority = pd.Series(labels).mode().iloc[0]
        truth = np.array([r[2][0] for r in test])
        if len(result) != len(flows):
            report["reason"] = "incomplete XOR rule set"
            return []
        if not _beats_baseline(truth, predictions, groups, majority, 0.05):
            report["reason"] = "no validated improvement over the majority route"
            return []
    report["exported_flows"] = [rule.id for rule in result]
    if result:
        report["status"] = "rules"
    return result
