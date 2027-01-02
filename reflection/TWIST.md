# Which head swaps preserve positivity?

This is a check on the **four positional additions in isolation**. No extra model was trained. The twist below is a real permutation of feature coordinates. For the different notion of a graded twisted product, see Jaffe and Janssens, [Reflection Positive Doubles, Definitions II.10 and II.15](https://arxiv.org/pdf/1607.07126#page=10).

## Hold the rule fixed

Let $A=(1,1,-1,-1)$ and $B=(1,-1,1,-1)$. For $0\leq t\leq 1$ the [actual additions](experiment.py) are $v(t)=tA$ and $v(-t)=tC$. The folded model has $C=A$ and the oriented model has $C=B$.

For a head permutation $P$ satisfying $P^2=I$, define the twisted reflected kernel on the positive half of the prefix coordinate by

$$
K_P(s,t)=\langle v(-s),P v(t)\rangle = st\, C^\top P A.
$$

Call this test positive if every finite Gram matrix of $K_P$ is positive semidefinite. For any sample $s_1,\ldots,s_n$ and real coefficients $c_i$, the quadratic form is

$$
\sum_{i,j} c_i c_j K_P(s_i,s_j) = (C^\top P A)\left(\sum_i c_i s_i\right)^2.
$$

So **the test passes exactly when $C^\top P A\geq 0$**. For necessity take a single point $s_1=1$. A zero kernel passes but contains no signal. A positive coefficient yields rank one whenever some sample point is nonzero.

Here are all ten involutions in cycle notation, with heads numbered 1–4. Each entry gives the coefficient multiplying $st$.

| Same permutation on both models | Folded | Oriented |
| --- | ---: | ---: |
| Identity, (12), (34), (12)(34) | 4 | 0 |
| (23) | 0 | 4 |
| (13), (24) | 0 | 0 |
| (14) | 0 | −4 |
| (13)(24), (14)(23) | −4 | 0 |

The swap **(23)** undoes the oriented reflection because it takes $A$ to $B$. It makes the folded kernel zero because $A$ and $B$ are orthogonal. The swap **(14)** sends $A$ to $-B$ and gives a one-point counterexample for the oriented model, $K_P(1,1)=-4$. Being an involution alone does not guarantee positivity.

Seven permutations pass for both models, including cases with zero signal. No common permutation in this table gives a nonzero positive kernel for both. If each model may choose its own rule, the identity for folded and (23) for oriented both give $4st$. The distinction between one fixed rule and two individually chosen rules matters.

## What if we allow head mixing?

The obstruction depends on the word *permutation*. Put $u=A/2$, $w=B/2$. These vectors are orthonormal. Use one orthogonal involution $Q$ defined on their span by

$$
Qu=(u+w)/\sqrt{2}, \qquad Qw=(u-w)/\sqrt{2},
$$

and let it act as the identity on the orthogonal complement. Then $A^\top QA=B^\top QA=2\sqrt{2}$. Both models now have the same nonzero positive kernel under one common rule. This mixing is a mathematical diagnostic only.

The separate distance penalty has unequal head slopes. Neither these identities nor the numerical scores establish reflection positivity of the full logits, the causal softmax, or the trained network.

Run `python -m unittest reflection.test_twist -v` from the repository root. The tests use the actual overlay function, enumerate the permutations and check the common orthogonal example.
