# Horizon-Independent Regret for One-Point Adversarial Submodular Bandits over General Matroids

Qian Peng and Peiwei Wu

Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[LaTeX source](main.tex) | [Verifier](verify.py) | [Repository](https://github.com/zxcipo753/horizon-independent-one-point-adversarial-matroid-submodular-bandits) | [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25750041)

First posted December 29, 2026.

With **one independent set and one reward per round**, the dimension cost of $0.4185$-regret depends on whether the adversary can use past plays. A single polynomial-work learner achieves the optimal orders below. The lower bounds hold even on uniform matroids.

## Rank, confidence and the comparison factor

For all sufficiently large $n$, every $1\le k\le n$ and $0.402\le\beta\le0.4185$, let $L=nk$ for oblivious sequences and $L=nk\log(en/k)$ for nonanticipating adaptive adversaries.

- At every horizon $T$ the minimax expected signed regret is $\Theta(\min\{T,L\})$.
- The optimal bound holding at **all** horizons on one event of probability at least $1-\delta$ is $\Theta(L+n\log(1/\delta))$ for $0<\delta<1/40$.
- Section 12.3 uses deterministic thresholds for an oblivious sequence, grouped hit tests for sparse ranks and randomly oriented cuts near full rank. Retiring frequently chosen labels forces the extra logarithm under adaptation. The comparison is always with one fixed set on the realized sequence.
- Both expected orders extend to every fixed $1/4<\beta\le0.4185$. On a uniform matroid with $n\ge2$, the exact one-round threshold for zero expected regret is $a(n-a)/(n(n-1))$ with $a=\min\{k,\lfloor n/2\rfloor\}$. For $n\ge(1+\varepsilon)k$ with $\varepsilon>0$ fixed, the oblivious expected order in the worst case over all matroids persists for every fixed $0<\beta\le0.4185$.
- Section 4 proves the comparison by a single tangent. For the displayed parameters the finite comparison exceeds $0.41853377$. Section 5 uses $\gamma=0.41852$, leaving $0.41851765740167408$ after losses.
- Appendix B places the optimum $\Gamma$ of a specified class of scalar comparisons between $0.41853445$ and $0.41853447$. With retuned parameters and a finer discretization, the rank and confidence orders hold at every fixed discount in $[0.402,\Gamma)$, including $0.41853445$. The constants depend on the discount. The optimal general discount remains open.

## The game and the guarantees

Before each round's fresh private randomness, the adversary fixes a function on the whole power set with values in $[0,1]$ and diminishing returns. Its empty value may be positive. The adversary can use the past. The learner plays $S_t$ and observes only $Y_t=f_t(S_t)$. Signed regret is the discounted cumulative reward of the best fixed comparator on the realized sequence minus the learner's earnings.

Let $n$ be the ground-set size, $k$ the rank, $\mathcal I$ the independent sets and $N$ the number of nonloops plus $k$. Neither the horizon nor a confidence level is an input to the main learner. For positive rank, with probability at least $1-\delta$, simultaneously for all $T\ge 1$,

$$
R_{0.4185}(T)\le \min\{T,\,1+C_1Nk+C_2N\log(|\mathcal I|/\delta)\}.
$$

For an oblivious sequence the expected signed bound omits the logarithmic term. Exact feedback at rank zero gives nonpositive regret. The offline algorithm uses exact feasible value queries for scaling and comparison.

The practical constants are very large. The proof permits $10^{64}$ batches, $C_1=6.4\cdot10^{103}$ and $C_2=10^{113}$. Polynomial work per round refers to the dependence on $n$ and $\log(t+1)$ with an independence oracle and dyadic comparisons of the earned value.

| Action space | Guarantee | Where to read |
| --- | --- | --- |
| Independent sets, general rewards | The offline corollary uses only independent-set queries. | Sections 2-5 and 12, Appendix A |
| Original bases for both learner and comparator | At $n=2k$, each fixed $0<\alpha<1$ costs $\exp(\Theta_\alpha(k))$ in expectation and at fixed high confidence. | Sections 13-14 |
| Independent sets of size at least $k-r(k)$ | For $k\ge2$ one can achieve $0.4185\,r(k)(r(k)-1)/(k(k-1))$ against all independent sets. At $n=2k$ some positive constant factor has polynomial dimension cost exactly when $\theta_*=\liminf_k r(k)/k>0$. | Section 15 |
| Independent sets, monotone rewards | At $1-1/e$ the oblivious expected bound is $O(\min\{T,(nk^2)^{1/3}T^{2/3},n^3k^2\})$. A simultaneous adaptive bound and an exact zero-minimax criterion also hold. Section 12.3 gives a lower bound of $\Omega_\varepsilon(\min\{T,nk\})$ even on uniform matroids for $k/n\le1-1/e-\varepsilon$. | Sections 6-11 and 12.3 |

For independent-set plays the polynomial-work guarantee also holds for bounded noisy payoffs whose conditional mean equals the underlying value given the complete pre-observation experiment, including latent scores. Section 13 gives an alternative tilted estimator. Transporting its weights through a private prefix handles the minimum-size restriction and can require exponential work. The optimum at intermediate slot fractions remains open.

## Comparison with other access models

[Quinn and Aggarwal](https://arxiv.org/abs/2612.26992v1) obtain a delayed-exchange coefficient of $0.40130636687\ldots$ and horizon-independent expected regret of order $O(nk^2)$ at each fixed smaller discount under unbiased feedback. The nested schedule and label lower bound are discussed in Appendix B and Section 12. The present comparison retains the intersection values throughout deletion and estimates many surviving coordinates together.

[Bacchiocchi, Cesari and Colomboni](https://arxiv.org/abs/2608.12231v3) prove a high-probability lower bound for undiscounted linear losses on sets of prescribed size. Section 12.3 adapts their selection cutoff and one-coordinate comparison to binary rewards and counts the groups represented by surviving labels. [Dewasurendra](https://doi.org/10.5281/zenodo.25695507) studies the number of possible hindsight winners for linear losses. At rank one the adaptive lower bound also follows from [Baliga](https://doi.org/10.5281/zenodo.25261494).

With unrestricted offline set values, [Aggarwal and Du, Corollary 6.4](https://arxiv.org/abs/2610.21072v3) give $2\sqrt3-3-\varepsilon$, exceeding $0.4541$ at $\varepsilon=0.01$. [Aggarwal and Lu](https://arxiv.org/abs/2610.00545v3) use additional projection and decomposition operations. [Correia](https://doi.org/10.5281/zenodo.25274803) reports a deterministic $4/9-\varepsilon$ guarantee. These are comparison results only.

The compulsory-base example refines [Vondr&aacute;k's directed matching](https://doi.org/10.1137/110832318). Appendix C's $0.47730243708\ldots$ is the two-head invariant-density family limit. See [Feldman and Kuhnle on bicriteria maximization](https://arxiv.org/abs/2507.10248), [their stronger hardness result](https://arxiv.org/abs/2610.07387v2) and [Aggarwal and Lu](https://arxiv.org/abs/2610.00545v3) for context, including the latter's threshold near $0.4704$.

## Stage-1 Lean 4 companion

The separate [v1.2.1 archive](https://github.com/zxcipo753/horizon-independent-one-point-adversarial-matroid-submodular-bandits/releases/download/v1.2.1/Bandits-lean4-stage1-v121.tar.gz) proves **10 of 22 numbered results for their stated inputs**. These are Theorems 7, 22 and 23 and Lemmas 8, 9 and 13-17. Theorem 7 uses finite draws and unrestricted state. The binary lower bounds also cover arbitrary probability spaces of private tapes.

Theorems 1, 4, 5 and 6, Corollaries 2 and 3, Propositions 10, 18, 20, 25 and 26, and Lemma 24 have partial proofs. In particular, the adaptive bound assumes a process with the stated moment and path estimates. The archive leaves open the construction of the efficient learners, their full oracle and random-bit costs, and the integration of the component estimates. The quadratic lower bound at $n=2k$ is proved using binary labels. For Theorems 4 and 5 the archive uses shared random shifts for its partial matching argument. The matching upper bound still requires Theorem 1.

The archive pins the source pairs for v1.2.0 and v1.2.1. All 22 statement hashes still match. The tangent proof, the unnumbered rank and confidence theorem, Section 12.3, the prefix equality example, the polynomial-work extension to bounded observations, the parameter limit in Appendix B and the Python checks are outside the formalization. To inspect the archived evidence, extract into a fresh directory and run these commands there.

~~~sh
shasum -a 256 -c SHA256SUMS
python3 -B -W error check_scope.py
~~~

The optional source-directory argument to `check_scope.py` requires one of the two pinned versions. See `SCOPE.md` in the archive for each result's hypotheses.

## Reproduction

From this directory, use Python 3.8 or later with assertions enabled. The verifier uses only the standard library and reads no external data.

~~~sh
OMP_NUM_THREADS=1 python3 -IB -W error verify.py
shasum -a 256 -c SHA256SUMS.txt
~~~

Add `--decimal` to the Python command to repeat the independent directed-rounding check. Its finite lower bound exceeds $0.418529970709$. The default run uses only rational bounds for the comparison.

Appendix D describes the examples for both monotone walks, the two batch modes, signed scores, collisions, deletion, hidden matchings, private prefixes, randomly oriented cuts, the conditional change of measure and label retirement. These tests cover individual calculations. They do not execute the full learner or formally verify the paper. The manifest covers the source, verifier, README and both citation files.

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, formulated the algorithmic framework and proof strategy, reviewed and revised the manuscript, and take responsibility for the content of the paper. AI assistants (Antigravity and Codex) contributed to proof exploration, verification scripting, and manuscript drafting.
