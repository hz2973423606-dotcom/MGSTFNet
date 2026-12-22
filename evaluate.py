import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


FIELDS = ("fold", "participant", "row", "start", "label", "probability")


def write_predictions(path, fold, samples, probability):
    if len(probability) != len(samples):
        raise ValueError("Prediction count does not match test samples")
    with open(path, "x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for key, y, p in zip(samples.keys, samples.labels, probability):
            writer.writerow((fold, *key, y, float(p)))


def load_predictions(run):
    parts = []
    for i in range(1, 6):
        a = np.genfromtxt(Path(run) / f"fold{i}" / "test.csv", delimiter=",",
                          skip_header=1, ndmin=2)
        if a.shape[1] != 6 or len(a) == 0 or not np.all(a[:, 0] == i):
            raise ValueError(f"Invalid predictions in fold {i}")
        parts.append(a)
    x = np.concatenate(parts)
    if (not np.isfinite(x).all() or not np.isin(x[:, 4], [0, 1]).all()
            or np.any((x[:, 5] < 0) | (x[:, 5] > 1))):
        raise ValueError("Invalid labels or scores")
    if len(np.unique(x[:, 1:4], axis=0)) != len(x):
        raise ValueError("A sample was tested more than once")
    return x[np.lexsort((x[:, 3], x[:, 2], x[:, 1], x[:, 0]))]


def counts(rows):
    y, pred = rows[:, 4].astype(int), rows[:, 5] >= .5
    return np.bincount(2 * y + pred, minlength=4)


def scores(c):
    tn, fp, fn, tp = np.moveaxis(c, -1, 0)
    acc = (tn + tp) / np.maximum(1, c.sum(axis=-1))
    f1 = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    return np.stack((acc, f1), axis=-1)


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    center = (p + z*z / (2*n)) / (1 + z*z/n)
    radius = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return np.array([center - radius, center + radius]).clip(0, 1)


def participant_metrics(x, seed=None, draws=10000, cohort="child"):
    if seed is None:
        seed = {"child": 20261125, "pediatric": 20261125, "adult": 20261126}[cohort]
    if (not len(x) or not np.isfinite(x).all() or not np.isin(x[:, 4], [0, 1]).all()
            or np.any((x[:, 5] < 0) | (x[:, 5] > 1))):
        raise ValueError("Expected binary diagnoses and probabilities in [0,1]")
    grouped = [x[x[:, 1] == p] for p in np.unique(x[:, 1])]
    if any(len(np.unique(g[:, 0])) != 1 or len(np.unique(g[:, 4])) != 1 for g in grouped):
        raise ValueError("Expected one held-out fold and diagnosis per participant")
    y = np.array([g[0, 4] for g in grouped])
    proba = np.array([g[:, 5].mean() for g in grouped])
    pos, neg = proba[y == 1], proba[y == 0]
    m, n = len(pos), len(neg)
    if not m or not n:
        raise ValueError("Both diagnostic groups are required")
    tp, tn = (pos >= .5).sum(), (neg < .5).sum()
    concordance = (pos[:, None] > neg).astype(float) + .5 * (pos[:, None] == neg)
    point = [(tp + tn) / (m+n), tp/m, tn/n, (tp/m + tn/n)/2,
             2*tp/(m+tp+n-tn), concordance.mean()]
    rng = np.random.default_rng(seed)
    wp = rng.multinomial(m, np.full(m, 1/m), size=draws)
    wn = rng.multinomial(n, np.full(n, 1/n), size=draws)
    t, u = wp @ (pos >= .5), wn @ (neg < .5)
    auc = ((wp @ concordance) * wn).sum(axis=1) / (m*n)
    estimates = np.column_stack(((t/m + u/n)/2, 2*t/(m+t+n-u), auc))
    ci = [wilson(tp + tn, m+n), wilson(tp, m), wilson(tn, n)]
    ci.extend(np.quantile(estimates, [.025, .975], axis=0).T)
    names = ("accuracy", "sensitivity", "specificity", "balanced_accuracy", "f1", "auroc")
    results = {"n": m+n, "correct": int(tp+tn), "confusion_HC_ADHD": [[int(tn), int(n-tn)], [int(m-tp), int(tp)]]}
    for name, estimate, interval in zip(names, point, ci):
        scale = 1 if name == "auroc" else 100
        results[name] = {"estimate": float(estimate * scale), "ci95": (interval * scale).tolist()}
    return results


def summarize(x, mode, cohort="child"):
    per_fold = np.array([scores(counts(x[x[:, 0] == i])) for i in range(1, 6)]) * 100
    result = {"unit": "percent except AUROC and counts", "columns": ["accuracy", "f1"],
              "folds": per_fold.tolist(), "mean": per_fold.mean(0).tolist(),
              "sd": per_fold.std(0).tolist()}
    if mode == "independent":
        result["participants"] = participant_metrics(x, cohort=cohort)
    return result


def holm(values):
    p = np.asarray(values)
    order = p.argsort()
    adjusted = np.empty(len(p))
    adjusted[order] = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)).clip(0, 1)
    return adjusted


def accuracy_test(a, b):
    if np.array_equal(a, b):
        return 1.
    return float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", method="auto").pvalue)


def paired(a, b, draws=10000, seed=20261125):
    if not np.array_equal(a[:, :5], b[:, :5]):
        raise ValueError("Comparison requires identical folds, diagnoses and sample keys")
    rng = np.random.default_rng(seed)
    participants, index = np.unique(a[:, 1], return_inverse=True)
    truth = a[:, 4].astype(int)
    if any(len(np.unique(truth[index == p])) != 1 for p in range(len(participants))):
        raise ValueError("Participant has inconsistent diagnoses")
    c = np.zeros((2, len(participants), 5, 4), dtype=np.int64)
    for j, x in enumerate((a, b)):
        np.add.at(c[j], (index, x[:, 0].astype(int)-1, 2*truth + (x[:, 5] >= .5)), 1)
    individual = scores(c.sum(2))[:, :, 0]
    p_acc = accuracy_test(*individual)
    means = scores(c.sum(1)).mean(1)
    delta = means[0] - means[1]
    blocks = []
    for f in range(5):
        part = c[0, :, f]
        for y in (0, 1):
            ids = np.flatnonzero(part[:, y*2:y*2+2].sum(1))
            if len(ids):
                blocks.append(ids)
    independent = (c[0].sum(-1) > 0).sum(-1).max() == 1
    if not independent:
        blocks = [np.flatnonzero(c[0, :, :, y*2:y*2+2].sum((1, 2))) for y in (0, 1)]
    extreme, boot = 0, []
    for start in range(0, draws, 256):
        batch = min(256, draws - start)
        swap = rng.integers(0, 2, size=(batch, len(participants)))
        swapped = np.einsum("bp,pfc->bfc", swap, c[1]-c[0])
        perm = scores(c[0].sum(0) + swapped) - scores(c[1].sum(0) - swapped)
        extreme += int((np.abs(perm[:, :, 1].mean(1)) >= abs(delta[1]) - 1e-12).sum())
        weights = np.zeros_like(swap)
        for group in blocks:
            weights[:, group] = rng.multinomial(len(group), np.full(len(group), 1/len(group)), batch)
        resampled = scores(np.einsum("bp,mpfc->mbfc", weights, c))
        boot.append((resampled[0] - resampled[1]).mean(1))
    intervals = np.quantile(np.concatenate(boot) * 100, [.025, .975], axis=0)
    return {"accuracy_difference_percent": float(delta[0]*100), "accuracy_ci95": intervals[:, 0].tolist(),
            "f1_difference_percent": float(delta[1]*100), "f1_ci95": intervals[:, 1].tolist(),
            "accuracy_p": float(p_acc), "f1_p": (extreme + 1) / (draws + 1)}


def participants(path, cohort):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    codes = sorted({r["participant"].strip() for r in rows})
    if not codes or not codes[0]:
        raise ValueError
    index = {p: i for i, p in enumerate(codes)}
    data, seen = [], set()
    for r in rows:
        p = index[r["participant"].strip()]
        fold = int(r["fold"])
        label = int(r.get("label", r.get("y_true")))
        prob = float(r.get("probability", r.get("prob_1")))
        key = r.get("sample_key", r.get("sample_id"))
        if "row" in r and "start" in r:
            key = (r["row"], r["start"])
        if key is not None:
            if (p, key) in seen:
                raise ValueError
            seen.add((p, key))
        data.append([fold, p, 0, 0, label, prob])
    return participant_metrics(np.asarray(data), cohort=cohort)


def adjust(results, families):
    for indices in families.values():
        corrected = holm([results[i]["accuracy_p"] for i in indices])
        for i, p in zip(indices, corrected):
            results[i]["accuracy_family_size"] = len(indices)
            results[i]["accuracy_p_holm"] = float(p)
    return results


def accuracy_comparisons(path):
    groups = defaultdict(lambda: defaultdict(dict))
    family = {}
    diagnoses = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            ds, protocol, name = r["dataset"], r["protocol"], r["model"].strip()
            if not name or not name.isprintable() or "/" in name or "\\" in name:
                raise ValueError
            if ds not in ("pediatric", "child", "adult") or protocol not in ("sd", "si"):
                raise ValueError
            p = r.get("participant", r.get("subject_id")).strip()
            k, n = int(r["n_correct"]), int(r["n_samples"])
            counts = groups[ds, protocol][name]
            if not p or p in counts or not 0 <= k <= n or n == 0:
                raise ValueError
            truth = r.get("true_label", r.get("label"))
            if truth is not None and diagnoses.setdefault((ds, p), truth) != truth:
                raise ValueError
            counts[p] = (k, n)
            if name != "MGSTFNet":
                group = r.get("accuracy_family", "all")
                if not group or family.setdefault(name, group) != group:
                    raise ValueError
    results, families = [], defaultdict(list)
    for (ds, protocol), models in groups.items():
        ref = models.pop("MGSTFNet")
        if not models:
            raise ValueError
        for name, comp in models.items():
            if comp.keys() != ref.keys():
                raise ValueError
            a, b = [np.array([model[p][0] / model[p][1] for p in ref]) for model in (ref, comp)]
            families[family[name]].append(len(results))
            results.append({"dataset": ds, "protocol": protocol, "comparison": len(results)+1,
                            "baseline": name, "n": len(a),
                            "unequal_sample_counts": sum(ref[p][1] != comp[p][1] for p in ref),
                            "mean_accuracy_difference_percent": float((a-b).mean()*100),
                            "accuracy_p": accuracy_test(a, b)})
    if not results:
        raise ValueError
    return adjust(results, families)


def comparisons(plan):
    with plan.open(encoding="utf-8") as f:
        requests = json.load(f)
    results, groups = [], defaultdict(list)
    for item in requests:
        a = load_predictions(plan.parent / item["model"])
        b = load_predictions(plan.parent / item["comparison"])
        result = paired(a, b)
        groups[item["accuracy_family"]].append(len(results))
        results.append(dict(comparison=len(results)+1, **result))
    for result, p in zip(results, holm([r["f1_p"] for r in results])):
        result["f1_p_holm"] = float(p)
    return adjust(results, groups)


def main():
    parser = argparse.ArgumentParser(prog="evaluate.py")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--participants", type=Path, help="Held-out sample probabilities (CSV)")
    group.add_argument("--counts", type=Path, help="Paired participant accuracy counts (CSV)")
    group.add_argument("--run", type=Path)
    group.add_argument("--comparisons", type=Path)
    parser.add_argument("--cohort", choices=("child", "adult"))
    args = parser.parse_args()
    if bool(args.participants) != bool(args.cohort):
        parser.error("Use --cohort with --participants only")
    try:
        if args.participants:
            output = participants(args.participants, args.cohort)
        elif args.counts:
            output = accuracy_comparisons(args.counts)
        elif args.run:
            settings = json.loads((args.run / "run.json").read_text())
            output = summarize(load_predictions(args.run), settings["mode"], settings["cohort"])
        else:
            output = comparisons(args.comparisons)
        print(json.dumps(output, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, csv.Error):
        parser.error("Check input files, column names, paired participant codes and prediction values.")


if __name__ == "__main__":
    main()
