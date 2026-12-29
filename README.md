# Horizon-Independent Regret for One-Point Adversarial Submodular Bandits over General Matroids

Qian Peng and Peiwei Wu · December 29, 2026 · v1.2.1
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

[Paper](main.pdf) · [LaTeX source](main.tex) · [Verifier](verify.py) · [Repository](https://github.com/zxcipo753/horizon-independent-one-point-adversarial-matroid-submodular-bandits) · [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25750041)

For nonnegative submodular rewards, **one independent set and its reward per round** suffice for horizon-independent regret at discount **0.4185** with polynomial work. At twice as many elements as the rank, the worst-case dimension cost is **quadratic**. Every value query in the offline corollary is feasible.

## The game and the guarantees

Before each round's fresh private randomness, the adversary fixes a function on the whole power set with values in $[0,1]$ and diminishing returns. Its empty value may be positive. The adversary can use the past. The learner plays $S_t$ and observes only $Y_t=f_t(S_t)$. Signed regret is the discounted cumulative reward of the best fixed comparator on the realized sequence minus the learner's earnings.

Let $n$ be the ground-set size, $k$ the rank, $\mathcal I$ the independent sets and $N$ the number of nonloops plus $k$. Neither the horizon nor a confidence level is an input to the main learner. For positive rank, with probability at least $1-\delta$, simultaneously for all $T\ge 1$,

$$
R_{0.4185}(T)\le \min\{T,\,1+C_1Nk+C_2N\log(|\mathcal I|/\delta)\}.
$$

For an oblivious sequence the expected signed bound omits the logarithmic term. Exact feedback at rank zero gives nonpositive regret. At $n=2k$ the optimal worst-case dimension cost is $\Theta(k^2)$ throughout $[0.402,0.4185]$ in expectation and at fixed $0<\delta<1/40$. The lower bounds are worst-case statements. The optimal general discount and the full dependence on confidence remain open.

The practical constants are very large. The proof permits $10^{64}$ batches, $C_1=6.4\cdot10^{103}$ and $C_2=10^{113}$. Polynomial work per round refers to the dependence on $n$ and $\log(t+1)$ with an independence oracle and dyadic comparisons of the earned value.

| Action space | Guarantee | Where to read |
| --- | --- | --- |
| Independent sets, general rewards | A finite comparison at $0.41852$ leaves $0.41851765740167408$ after learning and concentration losses. The offline algorithm queries only independent sets. | Sections 2–5 and 12, Appendix A |
| Original bases for both learner and comparator | At $n=2k$, each fixed $0<\alpha<1$ costs $\exp(\Theta_\alpha(k))$ in expectation and at fixed high confidence. | Sections 13–14 |
| Independent sets of size at least $k-r(k)$ | For $k\ge2$ one can achieve $0.4185\,r(k)(r(k)-1)/(k(k-1))$ against all independent sets. At $n=2k$ some positive constant factor has polynomial dimension cost exactly when $\theta_*=\liminf_k r(k)/k>0$. | Section 15 |
| Independent sets, monotone rewards | At $1-1/e$ the oblivious expected bound is $O(\min\{T,(nk^2)^{1/3}T^{2/3},n^3k^2\})$. A simultaneous adaptive bound and an exact zero-minimax criterion also hold. | Sections 6–11 |

The tilted learner for bounded noisy observations and the minimum-size guarantee may require exponential work. The conditional payoff mean must hold given the complete pre-observation experiment, including latent scores. The optimum at intermediate slot fractions remains open.

## Comparison with other access models

[Quinn and Aggarwal](https://arxiv.org/abs/2612.26992v1) develop delayed feasible exchanges. The nested schedule and label lower bound are discussed in Appendix B and Section 12. The present comparison retains the intersection values throughout deletion and estimates many surviving coordinates together.

With unrestricted offline set values, [Aggarwal and Du, Corollary 6.4](https://arxiv.org/abs/2610.21072v3) give $2\sqrt3-3-\varepsilon$, exceeding $0.4541$ at $\varepsilon=0.01$. [Aggarwal and Lu](https://arxiv.org/abs/2610.00545v3) use additional projection and decomposition operations. [Correia](https://doi.org/10.5281/zenodo.25274803) reports a deterministic $4/9-\varepsilon$ guarantee. These are comparison results only.

The compulsory-base example refines [Vondrák's directed matching](https://doi.org/10.1137/110832318). Appendix C's $0.47730243708\ldots$ is the two-head invariant-density family limit. See [Feldman and Kuhnle on bicriteria maximization](https://arxiv.org/abs/2507.10248), [their stronger hardness result](https://arxiv.org/abs/2610.07387v2) and [Aggarwal and Lu](https://arxiv.org/abs/2610.00545v3) for context, including the latter's threshold near $0.4704$.

## Stage-1 Lean 4 companion

The separate archive `Bandits-lean4-stage1-v121.tar.gz` proves **10 of 22 numbered results for their stated inputs**. These are Theorems 7, 22 and 23 and Lemmas 8, 9 and 13–17. Theorem 7 uses finite draws and unrestricted state. The binary lower bounds also cover arbitrary probability spaces of private tapes.

Theorems 1, 4, 5 and 6, Corollaries 2 and 3, Propositions 10, 18, 20, 25 and 26, and Lemma 24 have partial proofs. In particular, the adaptive bound assumes a process with the stated moment and path estimates. The archive leaves open the construction of the efficient learners, their full oracle and random-bit costs, and the integration of the component estimates. The quadratic lower bound is proved. The matching upper bound still requires Theorem 1.

With the archive alongside `main.tex` and `verify.py`, run the following commands from the manuscript directory, using a fresh directory for extraction.

```sh
mkdir Bandits-stage1
tar -xzf Bandits-lean4-stage1-v121.tar.gz -C Bandits-stage1
(
  cd Bandits-stage1
  shasum -a 256 -c SHA256SUMS
  python3 -B -W error check_scope.py ..
)
```

The scope check matches the manuscript and verifier against one of two pinned source pairs, then checks all 22 statement blocks and their line ranges. See `SCOPE.md` in the archive for the hypotheses of each result. These checks inspect archived evidence. The finite computations in `verify.py` are independent of the Lean proofs.

## Reproduction

Run from this directory with Python 3.8 or later and assertions enabled. The verifier uses only the standard library and reads no external files.

~~~sh
python3 -I -B verify.py
shasum -a 256 -c SHA256SUMS.txt
~~~

- The monotone suite checks the scheduled and Euclidean walks, diagonal bounds, probe moments, updates, density witnesses and small lower-bound transcripts.
- The general comparison uses rational series bounds at 2,001 nodes, analytic interpolation and a separate directed-decimal enclosure on 32,768 closed cells. The optimized scalar bound in Appendix B applies only to the specified mixture class.
- Finite examples test both batch modes, signed internal scores, collisions, nonuniform deletion and short single-exchange grids. The action-space tests include the smoothing polynomial, small hidden matchings, contraction products and private ordered prefixes.
- Appendix D specifies the scope of the checks. The universal inequalities and stochastic arguments are analytic. The verifier does not run the full online optimizer or establish a formal proof.

Build the manuscript with Tectonic by running the following command.

~~~sh
SOURCE_DATE_EPOCH=1798502400 TZ=UTC tectonic -Z deterministic-mode main.tex
~~~

A different Tectonic or TeX resource bundle may change the PDF checksum. The manifest covers the PDF, source, verifier, README and citation file.
