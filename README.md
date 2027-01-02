# QuadriFy

How well does a transformer trained to close five brackets in opening order handle ten? This repository contains Ravi Bajaj’s original synthetic experiments, their 720 saved runs and a separate reproduction harness.

**The original baseline labeled `rope` combines RoPE with a learned absolute position table.** The archived 74.64 percentage-point gap compares ALiBi with that hybrid. The fresh runs remove the table in a fourth arm, `rope_only`. ALiBi leads that control on all three seeds. See [what the model sees](PROVENANCE.md) and the [audit prompt](GROK.md).

## Do orientation channels help?

[See the six-model comparison and error maps](reflection/README.md). Across 18 new CPU runs, keeping the sign on two positional channels gave **94.33%** depth-10 closing accuracy, compared with **83.76%** after folding, **89.80%** for the square-root penalty alone and **93.56%** for ALiBi. The gain over ALiBi was small on three seeds. This experiment matches initial weights across all six models, including pure RoPE. It is separate from the earlier runs below.

[Replay the predictions](reflection/README.md#check-the-numbers) · [Check the reflection calculation](reflection/TWIST.md)

## Fresh CPU training

These 12 runs started from random weights and reused the original seeds and synthetic data generator. The first three rows repeat the original v1 setup. The fourth is a new control. Each run completed 20 epochs. The best depth-5 validation checkpoint was scored at depth 10.

| Model | Seed 42 | Seed 123 | Seed 456 | Mean | SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| ALiBi | 0.94475 | 0.92745 | 0.93465 | 0.93562 | 0.00869 |
| QuadriFy | 0.85075 | 0.80590 | 0.83535 | 0.83067 | 0.02279 |
| RoPE + absolute | 0.21555 | 0.17615 | 0.18870 | 0.19347 | 0.02013 |
| RoPE only | 0.28965 | 0.29845 | 0.30785 | 0.29865 | 0.00910 |

The mean ALiBi margin was **+74.215 percentage points** against the hybrid and **+63.70 points** against rotary alone. Removing the learned table changed the rotary model’s mean by +10.52 points. These are descriptive comparisons across three seeds on a fixed synthetic task.

[Per-run records](fresh.json) · [Epoch logs](training.csv) · [Training code](train.py)

Run `python audit.py --fresh fresh.json` to verify the complete saved comparison. The CPU run used Python 3.12.16, PyTorch 2.9.1+cpu, NumPy 2.3.5 and two PyTorch threads per process. The four methods ran concurrently, with seeds run in sequence within each method. The public runner differs from the launch script only in the path of the notebook. The original runs used a Tesla T4. No bitwise agreement across devices is assumed.

## Archived cross-serial results

Closing-token accuracy at width 256, training depth 5 and test depth 10. Each seed scores 20,000 teacher-forced targets. The means and sample standard deviations below use the stored accuracy values.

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
