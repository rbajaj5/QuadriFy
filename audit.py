"""Recompute cross-serial scores and validate every archived run with the standard library."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 123, 456)
METHODS = ("alibi", "quadrify", "rope", "rope_only")
PATTERNS = ("nested", "cross_serial", "sequential")


def require(test, msg):
    if not test:
        raise ValueError(msg)


def params(d, vocab, learned):
    # Two untied token matrices, two attention+MLP blocks, final LayerNorm.
    return 2*vocab*d + 2*(12*d*d + 9*d) + 2*d + 512*d*learned


def verify_row(row, vocab, learned):
    require(row["n_params"] == params(row["n_embd"], vocab, learned), row)
    for key, n in [("best_val_acc", 5000), ("extrap_test_acc", 20000)]:
        x = row[key]
        require(0 <= x <= 1 and abs(x*n-round(x*n)) < 1e-7, (key, row))


def archive(version):
    conditions = [""] if version == 1 else ["uniform_closed", "zipfian_all", "split_realistic"]
    methods = ["alibi", "quadrify", "cubify" if version == 1 else "trify", "quartify", "rope"]
    expected = set(itertools.product(conditions, methods, (32,64,128,256), PATTERNS, SEEDS))
    path = ROOT / f"v{version}"
    rows = json.loads(path.with_suffix(".json").read_bytes())
    with path.with_name(path.name+"-display.csv").open(newline="") as f:
        displayed = list(csv.reader(f))[1:]
    require(len(rows) == len(expected) == len(displayed), "incomplete archive")
    scores = {c: {} for c in conditions}
    for i, (r, log) in enumerate(zip(rows, displayed), 1):
        c, m, d, p, s = r.get("condition", ""), r["pos_type"], r["n_embd"], r["pattern"], r["seed"]
        expected.remove((c,m,d,p,s))
        verify_row(r, 72 if version == 1 else 58, m == "rope")
        require(log == [str(i), c.upper(), m.upper(), str(d), p, str(s),
                        format(r["best_val_acc"], ".3f"), format(r["extrap_test_acc"], ".3f")],
                f"v{version} display mismatch at row {i}")
        if d == 256 and p == "cross_serial":
            scores[c][m,s] = r["extrap_test_acc"]
    print(f"v{version} verified {len(rows)} rows, complete grid and notebook readouts")
    return scores


def fresh(folder, methods=METHODS):
    scores = {}
    data = {}
    if folder.is_file():
        records = json.loads(folder.read_bytes())
        data = {(r["method"],r["seed"]): r for r in records}
        require(len(data) == len(records) == len(methods)*len(SEEDS), "expected 12 distinct runs")
    digest = hashlib.sha256((ROOT/"v1.ipynb").read_bytes()).hexdigest()
    for m, seed in itertools.product(methods, SEEDS):
        r = data[m,seed] if data else json.loads((folder/f"{m}-{seed}.json").read_bytes())
        require((r["method"], r["seed"], r["n_embd"], r["pattern"], r["source_sha256"]) ==
                (m,seed,256,"cross_serial",digest), r)
        require(r["pos_type"] == ("rope" if m == "rope_only" else m), r)
        verify_row(r, 72, m == "rope")
        scores[m,seed] = r["extrap_test_acc"]
    return scores


def report(name, scores):
    print(f"\n{name} | cross_serial | width 256 | depth 5 to 10")
    print("method          seed42   seed123   seed456      mean sample_sd")
    for method in dict.fromkeys(m for m,s in scores):
        vals = [scores[method,s] for s in SEEDS]
        print(f"{method:12s}"+''.join(f"{x:10.6f}" for x in [*vals,mean(vals),stdev(vals)]))
    for ref in ["rope", "rope_only"]:
        if (ref,42) in scores:
            delta = [scores["alibi",s] - scores[ref,s] for s in SEEDS]
            print(f"ALiBi minus {ref} (percentage points)   {100*mean(delta):+.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", type=Path, help="also check a complete 12-run folder or JSON file")
    args = parser.parse_args()
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        require(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name)
    for version in (1,2):
        for condition, scores in archive(version).items():
            report(f"v{version} {condition}", scores)
    if args.fresh:
        report("fresh", fresh(args.fresh))


if __name__ == "__main__":
    main()
