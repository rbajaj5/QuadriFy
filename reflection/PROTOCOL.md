# Does keeping the side of a mirror help a transformer copy in order?

A sentence with three dependencies can put the partners of A, B, C in the order A′, B′, C′. In a nested construction the order would be C′, B′, A′. [Shieber's Swiss German example](https://www.eecs.harvard.edu/~shieber/Biblio/Papers/shieber85.pdf#page=2) and [these Dutch examples](https://web.stanford.edu/group/cslipublications/cslipublications/LFG/20/papers/lfg15poortvliet.pdf#page=2) give the linguistic motivation. Here the inputs are synthetic tokens. The model has no words, morphology, or case information.

## What changes

Write $d=|i-j|$ for distance from query $i$ to key $j$, with head slopes $m=(1/4,1/16,1/64,1/256)$. In both blocks the bias adds to the scaled dot product before causal masking and softmax.

| Arm | Positional signal |
| --- | --- |
| `alibi` | $-m d$ |
| `rope_only` | Rotate queries and keys using v1 RoPE, base 10,000. No additive bias or learned position table |
| `quadrify` | $-m d^2/(T-1)$ with full v1 input length $T$ including BOS, 11 in training and 21 at test |
| `half` | $-m\sqrt{d}$ |
| `folded` | Half-power bias plus $A\lvert z\rvert$ |
| `oriented` | Half-power bias plus $A\max(z,0)+B\max(-z,0)$ |

For positive powers $|t|^p$ the reflection-negative range on the line with positive half-line is $0<p\leq 1$. See [Jorgensen, Neeb and Ólafsson, Example 4.5](https://arxiv.org/pdf/1601.06668#page=5). This applies to the **distance penalties** of both the square-root base and ALiBi. The extra channels depend on the query position. We make no reflection-negativity claim for the extra terms, learned attention, or the network.

### Where the mirror goes

Splitting $i-j$ into positive and negative parts wastes one channel because causal attention only admits $j\leq i$. Reflect the visible keys $0,\ldots,i$ about their midpoint instead. Counting BOS as position zero, define

$$
z=\frac{2j-i}{\max(i,1)},\quad A=(1,1,-1,-1),\quad B=(1,-1,1,-1).
$$

At $i=8$, keys 2 and 6 have $z=-1/2$ and $+1/2$. The folded addition gives both $A/2$. The oriented addition gives $B/2$ to key 2 and $A/2$ to key 6. There is no learned gain. Both additions sum to zero across heads and have Euclidean norm $2|z|$ for every key. Neither uses the eventual sequence length. QuadriFy retains its original length normalization.

**Primary comparison** — oriented minus folded in percentage points by seed. The only change is the head pattern for keys before the midpoint. This controls the magnitude of the *addition*. It does not control the norm of the combined logits or their interaction with the unequal slopes. The folded model still sees distance and content. A difference measures the effect of this allocation across heads. It cannot establish a universal benefit of directional information.

**Secondary comparisons** — oriented versus the bare half power, all three baselines, and robustness to checkpoint choice. At depth $D$, the $k$-th answer is predicted at $i=D+k-1$ from an opening at $j=k$. Its distance is always $D-1$, while $z=(k-D+1)/(D+k-1)$ changes with $k$. The relevant key moves from the older half through the midpoint at $k=D-1$ to the newer half at $k=D$. Inspect all ten positions, especially the first one, where no gold closing is available.

## Fixed comparison

- Reuse cells 1–5 (zero-based) of [v1](../v1.ipynb) through [train.py](../train.py). The runner checks the notebook hash before executing these cells.
- Seeds 42, 123 and 456. Draw openings independently and uniformly from 35 types with replacement. Generate 8,000 training and 1,000 validation sequences at depth 5, then 2,000 test sequences at depth 10, with one NumPy stream per seed.
- Width 256, 4 heads, 2 layers, 1,614,848 trainable parameters, dropout 0.1, batch size 64. Train every arm for 20 epochs (2,500 updates) with AdamW, initial learning rate 0.0003, cosine decay, weight decay 0.01, gradient norm clipping at 1.
- Start every arm of a given seed with identical trainable tensors. Attach rotary buffers **after** common initialization. In the [earlier reproduction](../PROVENANCE.md) the rotary-only control allocated then removed an absolute table, changing the stream of random draws. Keep the earlier results separate.
- Select the **first** epoch attaining maximum accuracy on the 5,000 depth-5 validation closings. Also score epoch 20. The runner evaluates depth 10 only after training. A separate ALiBi infrastructure check scored one epoch on seed 42 before the comparison. The historical test sets are public and reused.
- Teacher forcing gives the model the preceding correct closings. Token accuracy counts correct predictions out of 20,000. Exact sequence accuracy counts examples with all ten correct out of 2,000. No claim is made about partial credit during free generation.
- Average over the three seeds with equal weights and report sample standard deviations. The independent training replicates are seeds. Tokens in the same sequence are dependent.

## Run on one device

At the repository root use Python 3.12, NumPy and PyTorch. See [requirements.txt](../requirements.txt) for the reference versions. Keep the host's working PyTorch build when repeating on a GPU. There is no custom CUDA build. Use a fresh output directory each time.

```sh
python -m unittest discover -s reflection -v
python reflection/experiment.py --device cpu --out runs/reflection-cpu
```

For a separate GPU replication, run this on a host where PyTorch already sees the device.

```sh
python reflection/experiment.py --device cuda --out runs/reflection-gpu
```

The runner checks for CUDA and refuses to fall back silently. It stores the GPU model and the CUDA version reported by PyTorch for GPU runs. For a single pair, add `--seeds 42 --methods folded oriented`. Use separate directories for different devices. Compare paired effects within each device before comparing across devices. Different builds and hardware can change the optimization trajectory.
