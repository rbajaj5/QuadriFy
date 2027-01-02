# Does keeping the sign help a model copy in order?

**Yes, on this task.** When a transformer trained on five pairs had to close ten, keeping the sign on two positional channels raised closing-token accuracy from **83.76% to 94.33%**. The model went from 14.75% to 58.93% of sequences completely correct. ALiBi was close at 93.56% token accuracy.

Here “cross-serial” means A B C → A′ B′ C′. This is a synthetic ordering task inspired by constructions in Dutch and Swiss German. It tests no natural-language proficiency.

[Protocol and replication commands](PROTOCOL.md) · [Per-run results](results.csv) · [Head swaps and positivity](TWIST.md) · [Verify the scores](#check-the-numbers)

## Six models, three matched seeds

All 18 runs started from scratch on CPU. Each seed used the same initial trainable weights, same examples and same parameter count across models. Width 256, two layers, four heads, 35 bracket types, 20 epochs. The selected checkpoint is the first with the best depth-5 validation accuracy. Each test prediction sees the correct previous closings. “All ten” requires every prediction in a sequence to be right.

| Model | Seed 42 | Seed 123 | Seed 456 | Mean ± SD | All ten ± SD | Epoch 20 mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Oriented** | 94.825 | 94.490 | 93.675 | **94.33 ± 0.59** | **58.93 ± 3.50** | **94.92** |
| ALiBi | 94.470 | 92.740 | 93.465 | 93.56 ± 0.87 | 53.12 ± 4.48 | 93.73 |
| Half power alone | 89.585 | 90.015 | 89.810 | 89.80 ± 0.22 | 37.37 ± 1.81 | 90.10 |
| Folded | 83.950 | 83.825 | 83.495 | 83.76 ± 0.24 | 14.75 ± 0.59 | 83.94 |
| QuadriFy | 85.040 | 80.590 | 83.540 | 83.06 ± 2.26 | 15.13 ± 5.59 | 82.91 |
| RoPE only | 29.945 | 31.175 | 28.285 | 29.80 ± 1.45 | 0.00 ± 0.00 | 20.19 |

All entries are percentages. SD is the sample standard deviation across seeds. The last column scores closing tokens at the final epoch regardless of validation. Pure RoPE reached perfect validation accuracy at epoch 1 on every seed. Its depth-10 score fell with further training. This comparison uses no learned absolute position table and matches RoPE initialization to the other five models. The [previously published results](../README.md#fresh-cpu-training) use a different initialization for pure RoPE.

**How large is the improvement?** Oriented gained 10.57 points over folded but only 4.53 over the bare square-root penalty. The folded addition itself hurt performance. The three margins over ALiBi were +0.355, +1.750 and +0.210 points. Their mean was +0.772 with a sample SD of 0.850 points. The lead is narrow and three training seeds on one fixed task give limited evidence about other settings.

## What changed on the same examples?

For each seed, both models made 20,000 predictions on the same 2,000 sequences with the same preceding gold tokens. Both started with identical trainable weights. Folded adds the magnitude of a position measured relative to the middle of the visible prefix. Oriented keeps the sign on two of the four heads.

| Seed | Oriented only correct | Folded only correct | Net tokens | Gain in percentage points |
| --- | ---: | ---: | ---: | ---: |
| 42 | 2,552 | 377 | +2,175 | +10.875 |
| 123 | 2,498 | 365 | +2,133 | +10.665 |
| 456 | 2,603 | 567 | +2,036 | +10.180 |
| **Total** | **7,653** | **1,309** | **6,344** | **+10.573** |

The first closing gave the two models an identical 6,000/6,000. At closing five the oriented model scored 92.23% versus 71.42%. At closing ten the folded control led 99.90% to 99.02%. Across entire sequences the oriented model got all ten partners right 3,536 times, the folded model 885 times.

![Per-position accuracy across the six models, with the largest improvement over folded around the fifth and sixth closings](positions.svg)

## Where did the errors come from?

This follow-up analysis began after looking at seed 42. On 1,445 of the 6,000 sequences, all ten opening types were distinct. That makes it possible to identify which opening a predicted closing token matches. Each row of the plots below asks for one partner. A correct model would put all its mass on the diagonal.

![Predicted versus requested partner on sequences with ten distinct types. RoPE often predicts five places ahead in the first five rows.](sources.svg)

- **One place ahead.** Of 1,493 folded mistakes in this subset, 1,388 picked the very next opening. With orientation the model made 212 mistakes, 200 of them one place ahead. So the main change here is how often that mistake happens.
- **Five places ahead.** For the first five closings RoPE picked the partner five places ahead on **7,132 of 7,225** trials (98.71%). By seed, the counts were 2,449/2,450, 2,363/2,455 and 2,320/2,320. At epoch 20 it still did so 6,983 times. The other five methods had zero such errors at their selected checkpoints.

For example, suppose the model must close A through J in order. At the first closing the depth-10 target is A′. Picking F′ instead fits the training distance. With zero-based positions and BOS at 0, the query is at 10 and F is at 6, a lag of 4, exactly the lag used at depth 5. A is at 1, a lag of 9. The prediction pattern is consistent with reuse of the training lag. It does not reveal the internal mechanism by itself.

This distinct-opening subset is easier for some models. The headline scores include all sequences, including the 4,555 with repeated types.

## What the orientation channels changed

The square-root model pays a penalty proportional to $\sqrt{|i-j|}$ for attending from position $i$ to position $j$. In a causal model $i-j$ cannot be negative for a visible key. To give both signs something to do, put the mirror at the midpoint of the visible prefix and write $z=(2j-i)/\max(i,1)$. For example, when the query is at 8, keys 2 and 6 are equally far from the mirror. One lies on each side.

The two additions to the four attention heads are

$$
\begin{aligned}
\text{folded}   &= (|z|, |z|, -|z|, -|z|), \\
\text{oriented} &= (|z|, z, -z, -|z|).
\end{aligned}
$$

The additions have the same norm and zero mean across heads. Only heads 2 and 3 change, and only for keys on the older side. The folded model still has access to the ordinary distance penalty.

There is a second way to read the experiment. For $i>0$, $z=1-2(i-j)/i$. A constant added to an entire attention row cancels in the softmax. The two signed channels therefore supply opposite linear preferences for nearer and farther keys, scaled by the current prefix. **This experiment cannot separate a benefit of orientation from a benefit of those linear biases.** The reflection-negativity result applies to the underlying square-root and linear penalties. It gives no guarantee about the full model or its accuracy.

The [twist calculation](TWIST.md) checks every self-inverse permutation of the four heads. Seven give positive semidefinite reflected kernels for both additions. None gives both a nonzero positive kernel. A common orthogonal mixing can do so.

## Check the numbers

From the repository root, the saved scores need only NumPy. The check regenerates the three data splits per seed independently of the notebook. It compares their hashes, checks that initialization and random generator states match across models within each seed, verifies the first best validation epoch and rescores all 720,000 saved predictions. The count includes both checkpoints, which sometimes coincide.

```sh
python reflection/summarize.py
python -m unittest reflection.test_scores -v
```

The [training protocol](PROTOCOL.md) includes separate CPU and GPU commands. After a fresh **full** run, use the directory passed to `--out`. The optional `--save` directory must be new.

```sh
python reflection/summarize.py --runs runs/reflection-cpu --save runs/report-cpu
python reflection/summarize.py --bundle runs/report-cpu
```

| File | What to check |
| --- | --- |
| [results.csv](results.csv) | One row per run, including the selection epoch and both test scores |
| [records.json](records.json) | Training losses, validation counts, environment, hashes and checkpoint metrics |
| [predictions.npz](predictions.npz) | Unsigned 8-bit token IDs in test order. Each key such as `oriented_42_best` has shape 2,000 × 10 |
| [positions.csv](positions.csv) | Per-seed accuracy at each closing, for both checkpoints |
| [pairs.csv](pairs.csv) | Paired outcomes for the same targets and whole sequences |
| [errors.csv](errors.csv) | Error counts by offset on distinct openings, plus counts on sequences with repeats. Five ahead is a subset of further ahead |
| [sources.csv](sources.csv) | Selected-checkpoint counts by requested and predicted partner. Outside means no opening in that example matches the prediction |

The release stores predictions and parameter hashes. Verifying the training trajectories themselves requires retraining. CPU jobs ran four at a time with two PyTorch threads each. Their elapsed times include contention and are unsuitable for comparing throughput. No GPU result is included.
