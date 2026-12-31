# Independent audit prompt

Audit https://github.com/rbajaj5/QuadriFy at a single commit. Report its SHA, files read and commands actually run. Distinguish source inspection, recalculation from saved rows and independent retraining.

1. Independently parse v1.json and v2.json. Check unique grid coverage, parameter counts, the CSV readouts and denominators. Recompute all width-256 cross_serial seed scores, sample deviations and paired ALiBi margins. Keep v2 conditions separate.
2. Trace a concrete depth-5 example through generation, shifted labels, causal masking and checkpoint selection. State what teacher forcing lets the model see. Check whether any answer leaks. Trace the gradient support of the absolute table at training depth against every scored test position.
3. Inspect both attention implementations before naming the baselines. Compare the hybrid and rotary-only arms, including initialization, parameter counts and the role of full sequence length in polynomial normalization. Separate confounding from measured effects.
4. Run the protocol tests. If compute permits, rerun all four methods at all three seeds with train.py into a new directory. Compare with the archived GPU numbers and any fresh CPU file. Report failures, environment, seed reversals and disagreements. Do not treat agreement with a saved file as a fresh run.
5. Return a verdict for each claim with file and cell references. Identify the smallest additional controlled experiment that could change the interpretation. Avoid claims about natural language or general superiority.
