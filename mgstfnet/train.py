import argparse
import csv
import hashlib
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from config import FINAL_EPOCH, configuration
from evaluate import load_predictions, summarize, write_predictions
from mgstfnet import CHANNELS, MGSTFNet


@dataclass(frozen=True)
class Unit:
    participant: int
    label: int
    row: int
    start: int
    stop: int
    block: int = -1

    def samples(self, cohort):
        return (self.stop - self.start - 640) // 128 + 1 if cohort == "child" else 1


def load_data(directory, cohort):
    directory = Path(directory)
    meta = directory / "dataset_meta.json"
    if meta.exists():
        info = json.loads(meta.read_text(encoding="utf-8-sig"))
        names = info.get("channel_order_19", info.get("selected_channel_order_19"))
        if names is not None and tuple(names) != CHANNELS:
            raise ValueError("Reorder the EEG channels to match mgstfnet.CHANNELS")
    y, subject = (np.load(directory / f"{name}.npy") for name in ("label", "subject_id"))
    if y.ndim != 1 or subject.shape != y.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected paired 1-D subject IDs and binary HC/ADHD labels")
    if subject.dtype.kind not in "iuUS" or np.any(subject.astype(str) == ""):
        raise ValueError("Use nonempty integer or string participant codes")
    codes = {}
    ids = [codes.setdefault(k, len(codes) + 1) for k in subject.tolist()]
    records = []
    if cohort == "adult":
        signal = np.load(directory / "data.npy", mmap_mode="r")
        if signal.shape != (len(y), 200, 19):
            raise ValueError("Expected one 200 x 19 EEG array per trial")
        records = [Unit(ids[i], int(y[i]), i, 0, 200) for i in range(len(y))]
    else:
        which = np.load(directory / "window_raw_index.npy")
        if which.shape != y.shape or which.dtype.kind not in "iu":
            raise ValueError("Missing window-to-record mapping")
        signal = {}
        with np.load(directory / "raw_eeg_by_file.npz") as arrays:
            for row in np.unique(which):
                idx = np.flatnonzero(which == row)
                first = idx[0]
                x = arrays[f"raw_{row}"]
                if x.ndim != 2 or x.shape[1] != 19 or len(x) < 640:
                    raise ValueError("Expected a continuous pediatric recording [time,19]")
                if np.any(y[idx] != y[first]) or np.any(subject[idx] != subject[first]):
                    raise ValueError("Each recording must belong to one participant")
                unit = Unit(ids[first], int(y[first]), int(row), 0, len(x))
                if unit.samples(cohort) != len(idx):
                    raise ValueError("Check the 640-sample window and 128-sample stride")
                signal[int(row)] = x
                records.append(unit)
        if len(records) != len(codes):
            raise ValueError("Supply one pediatric recording per participant")
    labels = {u.participant: u.label for u in records}
    if any(labels[u.participant] != u.label for u in records):
        raise ValueError("A participant has inconsistent diagnoses")
    return signal, records, [codes[k] for k in sorted(codes)]


def signature(records):
    sequence = [(u.participant, u.label, u.row, u.stop) for u in records]
    return hashlib.sha256(json.dumps(sequence).encode()).hexdigest()


def validation_ids(available, labels, config):
    n = max(2, round(len(available) * config["validation_fraction"]))
    _, val = train_test_split(available, test_size=n, random_state=config["seed"] + 202,
                              stratify=[labels[p] for p in available])
    return set(val)


def write_partition(path, records, roles):
    layout = signature(records)
    with open(path, "x", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["participant", "layout", *[f"fold{i}" for i in range(1, 6)]])
        for p in sorted(roles):
            out.writerow([p, layout, *roles[p]])


def make_partition(records, config, participants):
    labels = {u.participant: u.label for u in records}
    order = np.random.RandomState(config["seed"]).permutation(participants)
    rank = {p: i for i, p in enumerate(order)}
    counts = [u.samples(config["cohort"]) for u in records]
    groups = np.repeat([rank[u.participant] for u in records], counts)
    y = np.repeat([u.label for u in records], counts)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=False)
    roles = {p: [] for p in participants}
    for _, held_out in splitter.split(y, y, groups):
        test = set(order[groups[held_out]])
        val = validation_ids(sorted(set(participants) - test), labels, config)
        for p in participants:
            roles[p].append("test" if p in test else "validation" if p in val else "train")
    return roles


def within_blocks(records, config):
    if config["cohort"] == "child":
        chunks = []
        for u in records:
            bounds = np.linspace(u.start, u.stop, 6, dtype=int)
            for k, (a, b) in enumerate(zip(bounds, bounds[1:])):
                if b - a < 640:
                    raise ValueError("Need at least one window per time block")
                chunks.append(replace(u, start=int(a), stop=int(b), block=k))
        return chunks
    rng = np.random.default_rng(config["seed"])
    blocks = {}
    for p in sorted({u.participant for u in records}):
        rows = [u.row for u in records if u.participant == p]
        if len(rows) < 5:
            raise ValueError("Need at least five trials for each participant")
        for i, row in enumerate(rng.permutation(rows)):
            blocks[row] = i % 5
    return [replace(u, block=blocks[u.row]) for u in records]


def split_fold(records, fold, roles=None):
    if fold not in range(1, 6):
        raise ValueError("Fold must be 1 to 5")
    parts = {"train": [], "validation": [], "test": []}
    for u in records:
        if roles is None:
            if u.block not in range(5):
                raise ValueError("Assign blocks before splitting")
            role = {fold - 1: "test", fold % 5: "validation"}.get(u.block, "train")
        else:
            role = roles[u.participant][fold - 1]
        parts[role].append(u)
    if any({u.label for u in group} != {0, 1} for group in parts.values()):
        raise ValueError("Each subset must include both diagnoses")
    intervals = sorted((u.row, u.start, u.stop) for u in records)
    for (row, _, end), (next_row, start, _) in zip(intervals, intervals[1:]):
        if row == next_row and end > start:
            raise ValueError("Raw time intervals overlap")
    return parts


def validate_folds(folds, mode, cohort):
    if len(folds) != 5 or mode not in {"independent", "dependent"}:
        raise ValueError("Expected five folds and an evaluation mode")
    expected = None
    tested = set()
    for parts in folds:
        if set(parts) != {"train", "validation", "test"}:
            raise ValueError("Three subsets are required")
        units = [u for group in parts.values() for u in group]
        if expected is None:
            expected = set(units)
        if set(units) != expected or len(units) != len(expected):
            raise ValueError("Each unit must occur once in every split")
        if tested.intersection(parts["test"]):
            raise ValueError("Repeated held-out unit")
        tested.update(parts["test"])
        people = []
        for group in parts.values():
            if {u.label for u in group} != {0, 1}:
                raise ValueError("Each subset must include both diagnoses")
            people.append({u.participant for u in group})
        if mode == "independent":
            if sum(map(len, people)) != len(set.union(*people)):
                raise ValueError("Participant overlap across subsets")
        elif not people[0] == people[1] == people[2]:
            raise ValueError("Missing within-participant subset")
    if tested != expected:
        raise ValueError("Incomplete held-out coverage")
    end_by_row = {}
    for unit in sorted(expected, key=lambda u: (u.row, u.start)):
        if unit.start < end_by_row.get(unit.row, 0) or unit.stop <= unit.start:
            raise ValueError("Repeated or overlapping EEG segments")
        end_by_row[unit.row] = unit.stop
        if cohort == "adult" and (unit.start, unit.stop) != (0, 200):
            raise ValueError("An adult trial must be assigned intact")
        if cohort == "child" and unit.stop - unit.start < 640:
            raise ValueError("Pediatric block shorter than one window")


def eeg(signal, unit):
    x = np.asarray(signal[unit.row][unit.start:unit.stop], dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite EEG")
    return x


def reference(x):
    return x - x.mean(axis=1, keepdims=True)


def cluster(x, rng, iterations):
    if len(x) < 4:
        raise ValueError("At least four peak maps are required per training unit")
    maps = x[rng.choice(len(x), size=4, replace=False)].copy()
    maps /= np.maximum(np.linalg.norm(maps, axis=1, keepdims=True), 1e-8)
    for _ in range(iterations):
        scores = x @ maps.T
        ids = np.abs(scores).argmax(axis=1)
        for k in range(4):
            mask = ids == k
            if mask.any():
                polarity = np.where(scores[mask, k:k+1] < 0, -1., 1.).astype(np.float32)
                maps[k] = (x[mask] * polarity).mean(axis=0)
            else:
                maps[k] = x[rng.integers(len(x))]
        maps /= np.maximum(np.linalg.norm(maps, axis=1, keepdims=True), 1e-8)
    return maps


def fit_templates(signal, training, config):
    rng = np.random.default_rng(config["template_seed"])
    pool = []
    for unit in training:
        x = reference(eeg(signal, unit))
        gfp = x.std(axis=1, ddof=1)
        peaks = np.flatnonzero((gfp[1:-1] >= gfp[:-2]) & (gfp[1:-1] > gfp[2:])) + 1
        if config["cohort"] == "child" and len(peaks) > 2000:
            peaks = np.sort(peaks[np.argsort(gfp[peaks])[-2000:]])
        pool.append(cluster(x[peaks], rng, 50))
    return cluster(np.concatenate(pool), rng, 100)


def backfit(x, maps):
    ids = np.abs(reference(x) @ maps.T).argmax(axis=1)
    votes = np.eye(4, dtype=np.uint8)[ids]
    counts = votes.copy()
    counts[1:] += votes[:-1]
    counts[:-1] += votes[1:]
    return counts.argmax(axis=1)


def correlations(samples):
    n = np.zeros(4, dtype=np.int64)
    sums = np.zeros((4, 19))
    products = np.zeros((4, 19, 19))
    for x, ids, _ in samples.sequences:
        x = reference(x).astype(np.float64)
        if samples.cohort == "child":
            starts = np.arange(0, len(x) - 639, 128)
            edges = np.zeros(len(x) + 1)
            edges[starts] += 1
            edges[starts + 640] -= 1
            weight = np.cumsum(edges[:-1])
        else:
            weight = np.ones(len(x))
        for k in range(4):
            mask = ids == k
            z = x[mask]
            w = weight[mask, None]
            n[k] += int(w.sum())
            sums[k] += (z * w).sum(axis=0)
            products[k] += z.T @ (z * w)
    result = np.repeat(np.eye(19)[None], 4, axis=0)
    for k in range(4):
        if n[k] < 2:
            continue
        cov = (products[k] - np.outer(sums[k], sums[k]) / n[k]) / (n[k] - 1)
        sd = np.sqrt(np.maximum(np.diag(cov), 0))
        corr = np.abs(cov / np.maximum(np.outer(sd, sd), 1e-8))
        result[k] = np.clip((corr + corr.T) / 2, 0, 1)
        np.fill_diagonal(result[k], 1)
    return torch.from_numpy(result.astype(np.float32))


class Samples(Dataset):
    def __init__(self, signal, units, maps, config, condition="E0"):
        self.cohort = config["cohort"]
        self.condition = condition
        self.frames = 640 if self.cohort == "child" else 200
        self.sequences, self.shifted, self.indices = [], [], []
        keys, labels = [], []
        for j, unit in enumerate(units):
            x = eeg(signal, unit)
            ids = backfit(x, maps)
            self.sequences.append((x, ids, unit))
            shifted = ids
            if condition != "E0":
                rng = np.random.default_rng([config["shift_seed"], unit.row, unit.start])
                d = rng.integers((len(ids) + 3) // 4, 3 * len(ids) // 4 + 1)
                shifted = np.roll(ids, d)
            self.shifted.append(shifted)
            for start in range(0, len(x) - self.frames + 1, 128):
                self.indices.append((j, start))
                keys.append((unit.participant, unit.row, unit.start + start))
                labels.append(unit.label)
        self.keys = np.array(keys)
        self.labels = np.array(labels)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        j, start = self.indices[idx]
        x, ids, unit = self.sequences[j]
        sl = slice(start, start + self.frames)
        original = ids[sl]
        shifted = self.shifted[j][sl]
        graph = shifted if self.condition in ("E1", "E3") else original
        fusion = shifted if self.condition in ("E2", "E3") else original
        return x[sl].copy(), graph, fusion, unit.label


def save_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def train_loader(samples, config, device):
    y = samples.labels
    generator = torch.Generator().manual_seed(config["seed"])
    sampler, weights = None, None
    if config["cohort"] == "adult":
        _, first, inverse, size = np.unique(samples.keys[:, 0], return_index=True,
                                             return_inverse=True, return_counts=True)
        group_size = np.bincount(y[first], minlength=2)
        probability = 1. / (size[inverse] * group_size[y])
        sampler = WeightedRandomSampler(probability, len(y), replacement=True, generator=generator)
    else:
        w = len(y) / (2 * np.bincount(y, minlength=2))
        weights = torch.tensor(w, dtype=torch.float32, device=device)
    loader = DataLoader(samples, batch_size=config["batch_size"], shuffle=sampler is None,
                        sampler=sampler, generator=generator)
    return loader, nn.CrossEntropyLoss(weight=weights)


def pass_batches(model, loader, device, config, optimizer=None, criterion=None):
    active = optimizer is not None
    model.train(active)
    if criterion is None:
        criterion = nn.CrossEntropyLoss()
    probability, correct, n, loss_sum = [], 0, 0, 0.
    with torch.enable_grad() if active else torch.inference_mode():
        for batch in loader:
            x, graph, fusion, y = (v.to(device) for v in batch)
            if active:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x, graph, fusion)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            if active:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config["clip_norm"], error_if_nonfinite=True)
                optimizer.step()
            prob = logits.detach().softmax(1)[:, 1].cpu()
            probability.append(prob)
            correct += int(((prob >= config["threshold"]) == y.cpu()).sum())
            n += len(y)
            loss_sum += loss.item() * len(y)
    return loss_sum / n, correct / n, torch.cat(probability).numpy()


def fit_fold(signal, training, validation, fold, config, condition, directory, device):
    if config["epochs"] != FINAL_EPOCH:
        raise ValueError("The training schedule requires 50 epochs")
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    directory.mkdir()
    maps = fit_templates(signal, training, config)
    train = Samples(signal, training, maps, config, condition)
    connectivity = correlations(train)
    val = Samples(signal, validation, maps, config, condition)
    batches, loss_fn = train_loader(train, config, device)
    val_batches = DataLoader(val, batch_size=config["batch_size"], shuffle=False,
                             generator=torch.Generator().manual_seed(seed))
    model = MGSTFNet(train.frames, connectivity).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"],
                                momentum=config["momentum"], weight_decay=config["weight_decay"],
                                nesterov=config["nesterov"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, config["step_size"], config["gamma"])
    with (directory / "history.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "learning_rate", "train_loss", "train_accuracy",
                         "validation_loss", "validation_accuracy"])
        for epoch in range(1, config["epochs"] + 1):
            lr = optimizer.param_groups[0]["lr"]
            loss, acc, _ = pass_batches(model, batches, device, config, optimizer, loss_fn)
            val_loss, val_acc, _ = pass_batches(model, val_batches, device, config)
            writer.writerow([epoch, lr, loss, acc, val_loss, val_acc])
            f.flush()
            print(f"fold {fold} epoch {epoch} train {acc:.4f} validation {val_acc:.4f}", flush=True)
            scheduler.step()
    torch.save({"epoch": epoch, "fold": fold, "config": config, "condition": condition,
                "templates": torch.from_numpy(maps), "connectivity": connectivity,
                "frames": train.frames, "state_dict": model.state_dict()}, directory / "final.pt")


def evaluate_test(signal, held_out, fold, config, condition, directory, device):
    if (directory / "test.csv").exists():
        raise FileExistsError("This fold has already been evaluated")
    saved = torch.load(directory / "final.pt", map_location="cpu", weights_only=True)
    if (saved["epoch"] != FINAL_EPOCH or saved["fold"] != fold
            or saved["condition"] != condition or saved["config"] != config):
        raise ValueError("Unexpected checkpoint, fold or model configuration")
    model = MGSTFNet(saved["frames"], saved["connectivity"])
    model.load_state_dict(saved["state_dict"], strict=True)
    model.to(device).eval()
    test = Samples(signal, held_out, saved["templates"].numpy(), config, condition)
    test_batches = DataLoader(test, batch_size=config["batch_size"], shuffle=False)
    _, _, probability = pass_batches(model, test_batches, device, config)
    write_predictions(directory / "test.csv", fold, test, probability)


def run_folds(signal, folds, config, condition, output, device):
    for i, parts in enumerate(folds, 1):
        fit_fold(signal, parts["train"], parts["validation"], i, config, condition,
                 output / f"fold{i}", device)
    for i, parts in enumerate(folds, 1):
        evaluate_test(signal, parts["test"], i, config, condition, output / f"fold{i}", device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True, choices=["child", "adult"])
    parser.add_argument("--mode", choices=["independent", "dependent"], default="independent")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--condition", choices=["E0", "E1", "E2", "E3"], default="E0")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.mode == "dependent" and args.condition != "E0":
        parser.error("Timing controls require independent evaluation")
    config = configuration(args.cohort)
    if config["epochs"] != FINAL_EPOCH or config["threshold"] != .5:
        raise ValueError("Check the training schedule and decision threshold")
    signal, records, participants = load_data(args.data, args.cohort)
    roles = None
    if args.mode == "independent":
        roles = make_partition(records, config, participants)
    else:
        records = within_blocks(records, config)
    folds = [split_fold(records, i, roles) for i in range(1, 6)]
    validate_folds(folds, args.mode, args.cohort)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    if roles is not None:
        write_partition(output / "splits.csv", records, roles)
    with (output / "units.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["fold", "role", "participant", "row", "start", "stop", "samples"])
        for i, parts in enumerate(folds, 1):
            for role, units in parts.items():
                for u in units:
                    writer.writerow([i, role, u.participant, u.row, u.start, u.stop, u.samples(args.cohort)])
    save_json(output / "run.json", dict(config, mode=args.mode, condition=args.condition,
                                       plan_only=args.plan_only, torch_version=str(torch.__version__)))
    if args.plan_only:
        return
    run_folds(signal, folds, config, args.condition, output, args.device)
    result = summarize(load_predictions(output), args.mode, args.cohort)
    save_json(output / "metrics.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
