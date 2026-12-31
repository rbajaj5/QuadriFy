# QuadriFy

How well does a transformer trained to close five brackets in opening order handle ten? This repository contains Ravi Bajaj’s original synthetic experiments, their 720 saved runs and a separate reproduction harness.

**The original baseline labeled `rope` combines RoPE with a learned absolute position table.** The archived 74.64 percentage-point gap compares ALiBi with that hybrid. A separate `rope_only` run removes the table. See [what the model sees](PROVENANCE.md) and the [audit prompt](GROK.md).

## Archived cross-serial results

Closing-token accuracy at width 256, training depth 5 and test depth 10. Each seed scores 20,000 teacher-forced targets. The means and sample standard deviations below use the original unrounded data.

| v1 model | Seed 42 | Seed 123 | Seed 456 | Mean | SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| ALiBi | 0.94750 | 0.93205 | 0.93955 | 0.93970 | 0.00773 |
| QuadriFy | 0.85740 | 0.80050 | 0.83795 | 0.83195 | 0.02892 |
| RoPE + absolute | 0.21435 | 0.17590 | 0.18965 | 0.19330 | 0.01948 |

[Baseline notebook](v1.ipynb) · [180 rows](v1.json) · [Vocabulary extension](v2.ipynb) · [540 rows](v2.json)

The later eight-pair uniform condition gives 0.87695, 0.80825 and 0.37578 in the same order. The first notebook uses 35 pairs. These are different tasks. The archive also includes nested and sequential controls and two higher powers of distance.

## Recalculate without training

```sh
python audit.py
```

This checks the [input hashes](SHA256SUMS), complete grids, counts and displayed notebook metrics. It prints the seed-level comparisons for every condition using the Python standard library.

## Train from scratch

Use Python 3.12 with a suitable PyTorch build. The script executes the original configuration, generator, position, model and training cells from the included v1 notebook. Review those cells before running. No outside datasets or checkpoints are used.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
for method in alibi quadrify rope rope_only
do
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py --method "$method" --out runs
done
python audit.py --fresh runs
```

Use a clean output directory. The script refuses to overwrite existing results. For one run, specify `--seeds 42`. The full command runs four methods × three seeds × 2,500 updates. CPU and CUDA results can differ. For the complete historical grids, run each notebook separately in a clean directory with Jupyter, Matplotlib and SciPy installed. The notebooks resume from local JSON files if present.

[Method and limitations](PROVENANCE.md) · [Protocol tests](test_protocol.py) · [Independent audit questions](GROK.md)
