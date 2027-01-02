"""Rebuild the cross-serial labels and score both checkpoints using NumPy alone."""
import argparse
import base64
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics as stats

import numpy as np


HERE = Path(__file__).resolve().parent
ARMS = ("alibi", "rope_only", "quadrify", "half", "folded", "oriented")
SEEDS = (42, 123, 456)
GRID = [(m, s) for m in ARMS for s in SEEDS]
POINTS = ("best", "last")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(seed):
    """Reconstruct the v1 inputs and shifted labels without importing the notebook."""
    rng = np.random.RandomState(seed)
    hashes = []
    for n, depth in [(8000, 5), (1000, 5), (2000, 10)]:
        opens = rng.randint(35, size=(n, depth)).astype("<i8")
        closes = opens + 35
        x = np.column_stack((np.full(n, 70, dtype="<i8"), opens, closes))
        y = np.full_like(x, -100)
        y[:, depth:2*depth] = closes
        hashes.append(hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest())
    return hashes, closes


def read_runs(source):
    records, predictions = [], {}
    for arm, seed in GRID:
        stem = f"{arm}-{seed}"
        record = json.loads((source / (stem + ".json")).read_text())
        history = (source / (stem + ".jsonl")).read_text().splitlines()
        check([json.loads(row) for row in history] == record["epochs"], stem + " log")
        for point in POINTS:
            payload = base64.b64decode(record[point].pop("predictions"), validate=True)
            predictions[f"{arm}_{seed}_{point}"] = np.frombuffer(payload, np.uint8).reshape(2000, 10)
        records.append(record)
    return records, predictions


def read_bundle(source):
    meta = json.loads((source / "records.json").read_text())
    path = source / "predictions.npz"
    check(filehash(path) == meta["predictions_sha256"], "prediction archive hash")
    with np.load(path, allow_pickle=False) as data:
        return meta["runs"], dict(data)


def verify(records, predictions):
    check([(r["method"], r["seed"]) for r in records] == GRID, "wrong run grid")
    keys = {f"{m}_{s}_{p}" for m, s in GRID for p in POINTS}
    check(set(predictions) == keys, "wrong prediction grid")
    hashes = {s: generate(s) for s in SEEDS}
    v1 = filehash(HERE.parent / "v1.ipynb")
    runner = filehash(HERE / "experiment.py")
    by_seed, hits = {}, {}
    systems = set()
    for rec in records:
        m, s = rec["method"], rec["seed"]
        tag = f"{m}-{s}"
        fields = ("python", "numpy", "torch", "threads", "device", "gpu", "cuda")
        systems.add(tuple(rec.get(k) for k in fields))
        check((rec["width"], rec["params"]) == (256, 1614848), tag + " size")
        check((rec["v1_sha"], rec["script_sha"]) == (v1, runner), tag + " source hash")
        splits, truth = hashes[s]
        check(rec["splits"] == splits, tag + " split mismatch")
        epochs = rec["epochs"]
        check([row["epoch"] for row in epochs] == list(range(1, 21)), tag + " epochs")
        for row in epochs:
            lr = 0.00015 * (1 + math.cos(math.pi * row["epoch"] / 20))
            check(math.isclose(row["lr_after"], lr, abs_tol=1e-15), tag + " schedule")
            check(math.isfinite(row["train_loss"]) and row["train_loss"] >= 0, tag + " loss")
            check(0 <= row["val_correct"] <= 5000, tag + " validation range")
        best = max(epochs, key=lambda row: row["val_correct"])
        check(rec["chosen_epoch"] == best["epoch"], tag + " first validation maximum")
        shared = [rec["init_sha"], rec["rng_sha"]] + [row["rng_sha"] for row in epochs]
        check(by_seed.setdefault(s, shared) == shared, tag + " initialization or RNG mismatch")
        for point in POINTS:
            pred = predictions[f"{m}_{s}_{point}"]
            check(pred.dtype == np.uint8 and pred.shape == (2000, 10) and pred.max() < 72,
                  tag + " prediction format")
            ok = hits[m, s, point] = pred == truth
            expected = dict(correct=int(ok.sum()), targets=20000,
                            exact_sequences=int(ok.all(axis=1).sum()),
                            by_position=ok.sum(axis=0).tolist())
            check(rec[point] == expected, tag + " " + point + " score mismatch")
        if rec["chosen_epoch"] == 20:
            check(np.array_equal(predictions[f"{m}_{s}_best"], predictions[f"{m}_{s}_last"]),
                  tag + " checkpoint inconsistency")
    check(len(systems) == 1, "mixed training environments")
    check(len({shared[0] for shared in by_seed.values()}) == 3, "initialization reused across seeds")
    return hits


def as_csv(rows):
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()


def error_rows(predictions):
    """On distinct openings every predicted in-sequence close has a unique source."""
    yield ["method", "seed", "checkpoint", "distinct_sequences", "distinct_correct",
           "one_ahead", "further_ahead", "behind", "outside", "repeated_sequences",
           "repeated_correct", "first_five_correct_distinct", "five_ahead_distinct"]
    for s in SEEDS:
        truth = generate(s)[1]
        distinct = (np.diff(np.sort(truth, axis=1), axis=1) != 0).all(axis=1)
        for m in ARMS:
            for p in POINTS:
                pred = predictions[f"{m}_{s}_{p}"]
                matches = pred[distinct, :, None] == truth[distinct, None, :]
                found = matches.any(axis=2)
                shift = matches.argmax(axis=2) - np.arange(10)
                yield [m, s, p, distinct.sum(), (found & (shift == 0)).sum(),
                       (found & (shift == 1)).sum(), (found & (shift > 1)).sum(),
                       (found & (shift < 0)).sum(), (~found).sum(), (~distinct).sum(),
                       (pred[~distinct] == truth[~distinct]).sum(),
                       (pred[distinct, :5] == truth[distinct, :5]).sum(),
                       (pred[distinct, :5] == truth[distinct, 5:]).sum()]


def source_tables(predictions):
    """Counts by source opening on unambiguous examples at the selected checkpoint."""
    rows = [["method", "seed", "target"] + [f"open_{i}" for i in range(1, 11)] + ["outside"]]
    sums = {m: np.zeros((10, 11), dtype=int) for m in ARMS}
    for s in SEEDS:
        truth = generate(s)[1]
        mask = (np.diff(np.sort(truth, axis=1), axis=1) != 0).all(axis=1)
        for m in ARMS:
            p = predictions[f"{m}_{s}_best"][mask]
            counts = (p[:, :, None] == truth[mask, None, :]).sum(axis=0)
            counts = np.column_stack((counts, mask.sum() - counts.sum(axis=1)))
            sums[m] += counts
            rows.extend([m, s, k, *row] for k, row in enumerate(counts, start=1))
    return as_csv(rows), source_chart(sums)


def source_chart(sums):
    n = int(sums["oriented"][0].sum())
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="864" '
           'viewBox="0 0 1140 864" font-family="DejaVu Sans, sans-serif" fill="#132c3c">',
           '<title>Target closing versus predicted opening, with all opening types distinct</title>',
           '<rect width="1140" height="864" fill="#fff"/>',
           '<text x="28" y="40" font-size="28" font-weight="bold">Which opening did the model close?</text>',
           f'<text x="28" y="73" font-size="18">{n:,} sequences with ten distinct openings. '
           'Rows are target closings. Columns are predicted partners.</text>']
    order = [("half", "Half power"), ("folded", "Folded"), ("oriented", "Oriented"),
             ("alibi", "ALiBi"), ("quadrify", "QuadriFy"), ("rope_only", "RoPE only")]
    for index, (method, label) in enumerate(order):
        x0, y0 = 63 + 375*(index % 3), 155 + 355*(index // 3)
        svg.append(f'<text x="{x0+138}" y="{y0-37}" text-anchor="middle" '
                   f'font-size="21" font-weight="bold">{label}</text>')
        for i in range(10):
            y = y0 + i*27
            svg.append(f'<text x="{x0-10}" y="{y+18}" font-size="15" text-anchor="end">{i+1}</text>')
            for j, count in enumerate(sums[method][i]):
                x = x0 + j*27 + 5*(j == 10)
                if i == 0:
                    heading = j+1 if j < 10 else "–"
                    svg.append(f'<text x="{x+12}" y="{y0-9}" font-size="15" '
                               f'text-anchor="middle">{heading}</text>')
                end = (2, 77, 82) if i == j else (189, 55, 13)
                rgb = [round(245+(a-245)*math.sqrt(count/n)) for a in end]
                fill = "#%02x%02x%02x" % tuple(rgb)
                svg.append(f'<rect x="{x}" y="{y}" width="25" height="25" rx="3" '
                           f'fill="{fill}"><title>{count} of {n}</title></rect>')
    svg.extend(['<rect x="28" y="810" width="17" height="17" fill="#024d52"/>',
                '<text x="56" y="825" font-size="17">Correct</text>',
                '<rect x="147" y="810" width="17" height="17" fill="#bd370d"/>',
                '<text x="175" y="825" font-size="17">Wrong</text>',
                '<text x="277" y="825" font-size="17">Darker cells are more frequent (square-root scale). '
                'A dash means no matching opening.</text>', '</svg>', ''])
    return "\n".join(svg)


def heatmap(hits):
    """Selected-checkpoint accuracy by closing position, pooled over equal test sizes."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="530" '
           'viewBox="0 0 1140 530" font-family="DejaVu Sans, sans-serif">',
           '<title>Depth 10 cross-serial accuracy by closing position</title>',
           '<rect width="1140" height="530" fill="#fff"/>']
    ink = "#132c3c"

    def label(x, y, text, size=18, color=ink, weight=400, align="middle"):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{align}">{text}</text>')

    label(28, 43, "Which closings are hardest to predict?", 28, weight=700, align="start")
    label(28, 77, "Depth 5 → 10    /    Correct predictions (%)    /    6,000 sequences across three seeds",
          18, "#476070", align="start")
    columns = [215 + 75*j for j in range(10)]
    label(28, 128, "Model", 17, weight=700, align="start")
    for j, x in enumerate(columns):
        label(x, 128, j+1, 17, weight=700)
    for x, title in [(981, "Mean"), (1071, "All ten")]:
        label(x, 128, title, 17, weight=700)
    order = [("half", "Half power"), ("folded", "Folded"), ("oriented", "Oriented"),
             ("alibi", "ALiBi"), ("quadrify", "QuadriFy"), ("rope_only", "RoPE only")]
    for row, (m, name) in enumerate(order):
        y = 174 + 52*row + 15*(row >= 3)
        ok = np.vstack([hits[m, s, "best"] for s in SEEDS])
        label(28, y, name, 19, weight=700, align="start")
        for x, value in zip(columns, ok.mean(0)):
            strength = value**3
            rgb = [round(a + strength*(b-a)) for a, b in zip((237, 247, 244), (2, 77, 82))]
            fill = "#%02x%02x%02x" % tuple(rgb)
            svg.append(f'<rect x="{x-36}" y="{y-30}" width="72" height="49" '
                       f'rx="4" fill="{fill}"/>')
            label(x, y, f"{100*value:.1f}", color="#fff" if strength > 0.66 else "#06131a")
        label(981, y, f"{100*ok.mean():.1f}", 19, weight=700)
        label(1071, y, f"{100*ok.all(1).mean():.1f}", 19, weight=700)
    label(28, 504, "Darker cells indicate higher accuracy. All ten counts sequences with every closing correct.",
          17, "#476070", align="start")
    return "\n".join(svg + ["</svg>", ""])


def tables(records, hits, predictions):
    results = [["method", "seed", "selected_epoch", "val_at_selection",
                "token_acc", "sequence_acc", "last_token_acc", "last_sequence_acc"]]
    positions = [["method", "seed", "checkpoint"] + [f"close_{i}" for i in range(1, 11)]]
    pairs = [["seed", "checkpoint", "unit", "both_correct", "oriented_only",
              "folded_only", "both_wrong", "oriented_minus_folded_pp"]]
    for rec in records:
        m, s, k = rec["method"], rec["seed"], rec["chosen_epoch"]
        row = [m, s, k, rec["epochs"][k-1]["val_correct"]/5000]
        for p in POINTS:
            ok = hits[m, s, p]
            row.extend([float(ok.mean()), float(ok.all(1).mean())])
            positions.append([m, s, p, *ok.mean(0)])
        results.append(row)
    for s in SEEDS:
        for p in POINTS:
            a, b = hits["oriented", s, p], hits["folded", s, p]
            for unit, x, y in [("token", a, b), ("sequence", a.all(1), b.all(1))]:
                pairs.append([s, p, unit, (x & y).sum(), (x & ~y).sum(), (~x & y).sum(),
                              (~x & ~y).sum(), f"{100*(x.mean()-y.mean()):.3f}"])
    counts, chart = source_tables(predictions)
    return {"results.csv": as_csv(results), "positions.csv": as_csv(positions),
            "sources.csv": counts, "sources.svg": chart,
            "pairs.csv": as_csv(pairs), "errors.csv": as_csv(error_rows(predictions)),
            "positions.svg": heatmap(hits)}


def report(hits):
    for p in POINTS:
        print(f"\n{p:8}   token accuracy by seed (42, 123, 456)     mean      SD     exact      SD")
        acc = {}
        for m in ARMS:
            ok = [hits[m, s, p] for s in SEEDS]
            a = acc[m] = np.array([x.mean() for x in ok])
            seq = np.array([x.all(1).mean() for x in ok])
            print(f"{m:10}  {a[0]:.5f}  {a[1]:.5f}  {a[2]:.5f}           "
                  f"{a.mean():.5f}  {stats.stdev(a):.5f}  {seq.mean():.5f}  {stats.stdev(seq):.5f}")
        print("Oriented minus comparator in percentage points")
        for m in ("folded", "half", "alibi", "rope_only", "quadrify"):
            delta = 100 * (acc["oriented"] - acc[m])
            print(f"{m:10}  {delta[0]:+7.3f}  {delta[1]:+7.3f}  {delta[2]:+7.3f}"
                  f"           {delta.mean():+7.3f}  {stats.stdev(delta):7.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--runs", type=Path, help="directory containing the full training output")
    src.add_argument("--bundle", type=Path, default=HERE, help="check an existing release")
    ap.add_argument("--save", type=Path, help="write a new release from --runs")
    args = ap.parse_args()
    if args.save and not args.runs:
        ap.error("--save requires --runs")
    records, predictions = read_runs(args.runs) if args.runs else read_bundle(args.bundle)
    hits = verify(records, predictions)
    files = tables(records, hits, predictions)
    if args.save:
        args.save.mkdir(parents=True, exist_ok=False)
        path = args.save / "predictions.npz"
        np.savez_compressed(path, **predictions)
        meta = dict(predictions_sha256=filehash(path), runs=records)
        files["records.json"] = json.dumps(meta, allow_nan=False, indent=2) + "\n"
        for name, data in files.items():
            (args.save / name).write_text(data, encoding="utf-8", newline="\n")
    elif not args.runs:
        for name, data in files.items():
            check((args.bundle / name).read_text(encoding="utf-8") == data, name + " mismatch")
    report(hits)
    print("\nVerified 18 runs, 360 epochs and 720,000 predictions at two checkpoints.")


if __name__ == "__main__":
    main()
