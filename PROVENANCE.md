# What was recovered

The two notebook exports identify a Tesla T4. Their original environment was not fully pinned. The accompanying result JSON files are byte-for-byte copies. Every source cell, including the exploratory commentary, is preserved. Execution outputs, cell metadata, and browser-specific notebook metadata were stripped and cell IDs normalized. Only the configuration keys and displayed validation and test accuracies were extracted from the sweep logs into the two CSV files. The displayed numbers have three decimal places. They provide a consistency check against the more precise JSON, not independent measurements.

| Original notebook | Public copy | SHA-256 before cleaning |
| --- | --- | --- |
| QuadriFy_Experiments (2).ipynb | [v1.ipynb](v1.ipynb) | `26046a6af2a5ded525ce8429898e0eebf8d33cac512378e0de71b64eadda2b03` |
| Zipfian_v2_Experiments_(1).ipynb | [v2.ipynb](v2.ipynb) | `38d6d39de59cf364148accbbc5240ae2bffa12900e99dd46a73120815f9c913d` |

| Result export | Public copy | Runs | Notebook output |
| --- | --- | ---: | --- |
| results (3).json | [v1.json](v1.json) | 180 | [sweep cell 6](v1-display.csv) |
| v2_results (4).json | [v2.json](v2.json) | 540 | [sweep cell 7](v2-display.csv) |

Cells are indexed from zero, counting Markdown. The source notebook labels are historical. The earlier Zipfian study mentioned in v2's introduction is a different experiment from the 180-run baseline called v1 here. Historical interpretations in the notebooks are hypotheses. In particular, a normalized polynomial attention bias is not an established Taylor approximation to rotary attention. The finite sampling distributions in v2 are design choices.

## Reading the baseline

The model sees BOS, five uniformly sampled opening tokens and their corresponding closing tokens in the same order. At test time there are ten of each. Targets are shifted by one. The ten test scores per example are teacher-forced, so each prediction can use the correct earlier closing tokens. The model never receives the answer at the position being predicted. Accuracy counts correct closing tokens across 2,000 sequences, not fully correct sequences. Neither validation data nor training data have depth 10.

Each run generates 8,000 training and 1,000 validation examples at depth 5. The two-layer, four-head causal model uses dropout 0.1, AdamW at 0.0003 with weight decay 0.01, gradient clipping at 1, a cosine schedule, batch size 64 and 20 epochs. The first epoch achieving the highest depth-5 validation accuracy wins. Inspect the strict greater-than comparison in v1 cell 5. Early perfect validation scores can select early checkpoints.

### Two implementation details that matter

1. The archive's `rope` applies rotary embeddings to queries and keys and also adds a learned 512 × width absolute embedding to inputs. At width 256 this contributes 131,072 extra parameters. The masked last training target and causal attention mean that positions 10 onward receive no task gradient at depth 5. The ten scored depth-10 inputs use positions 10–19. Weight decay can still act on unused rows. The fresh `rope_only` control constructs the same seeded model then removes the table before optimizer creation. Shared weights start identically to the hybrid arm. This control still differs from ALiBi in initialization draws and attention mechanism.
2. For exponent p, the bias is −slope × distance^p / (T−1)^(p−1). T includes BOS and the final closing input. At fixed distance the quadratic bias halves between lengths 11 and 21. This model uses the total sequence length, which the fixed-length task supplies. A fixed-length causal mask test does not establish prefix invariance across lengths.

The v2 design changes the vocabulary to eight structural pairs and 40 available content tokens. Even its uniform condition differs from the 35-pair v1 task. Never pool their scores. Three seeds give limited evidence for robustness. Results apply to these implementations and this synthetic task.
