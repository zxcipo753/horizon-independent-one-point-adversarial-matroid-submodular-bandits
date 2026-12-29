# Horizon-Independent Regret for One-Point Adversarial Submodular Bandits over General Matroids

Qian Peng and Peiwei Wu · December 29, 2026 · v1.1.1

[Paper](main.pdf) · [LaTeX source](main.tex) · [Verifier](verify.py) · [Repository](https://github.com/zxcipo753/horizon-independent-one-point-adversarial-matroid-submodular-bandits) · [Zenodo concept DOI](https://doi.org/10.5281/zenodo.25750041)

The learner plays one independent set per round and observes only its reward. The benchmark is the best fixed independent set on the realized sequence. Rewards are submodular on the entire power set, take values in $[0,1]$, and may be positive at the empty set. Regret is the discounted benchmark minus the learner's cumulative payoff.

## Results

| Reward class | Discount | Upper bound on signed expected regret for oblivious sequences | Simultaneous bound for nonanticipating adversaries |
| --- | --- | --- | --- |
| Monotone | $1-1/e$ | $O(\min\{T,(nk^2)^{1/3}T^{2/3},n^3k^2\})$ | Proposition 12, Section 7 |
| General, including non-monotone | $201/500=0.402$ | $O(\min\{T,nk^2\})$ | Theorem 14, Section 8 |

Here $n$ is the ground-set size and $k$ is the rank. For each class the learner needs neither a horizon nor a confidence parameter. An adaptive adversary must choose the current reward function before the fresh round randomness.

For the general class let $N$ be the number of nonloops plus $k$ and $q=2^{-14}$. For positive rank, with probability at least $1-\delta$, every $T\ge1$ satisfies

$$
R_{201/500}(T)\le\min\left\{T,1+\frac{1024Nk^2}{q^2}+\frac{2048Nk}{q^2}\log\frac{|\mathcal I|}{\delta}\right\}.
$$

The oblivious expectation bound omits the logarithmic term. Rank zero has nonpositive regret. The implementation uses an independence oracle and compares the earned value with dyadic thresholds. The polynomial work bounds have large constants.

The non-monotone extension uses nested restrictions of a common random base and a finite delayed walk. [Quinn and Aggarwal, Theorem 5.9](https://arxiv.org/abs/2612.26992v1) already obtained bounded oblivious expected regret strictly below their single-delay factor of approximately 0.40130637, including at $1/e$. Sections 8–11 give a comparison at 0.4021 and the two guarantees at 0.402. Section 12 adapts the [Feige–Mirrokni–Vondrák hidden cut](https://doi.org/10.1137/090779346) to paired actions and online transcripts, discusses stronger oracle hardness, and proves a dimension lower bound at 0.402. The optimal discount for the general class and the sharp joint dimension and horizon bounds remain open.

## Reproduction

From the repository root, run the following commands with Python 3.8 or later and assertions enabled. The verifier uses only the standard library.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 verify.py
```

- The monotone checks cover matching, signed greedy optimization, density witnesses, both diagonal estimates, feasible probes, the shifted logarithmic and Euclidean updates, and lower-bound transcripts. For changing laws the scheduled checks use five steps with a measured endpoint correction. The Euclidean tests include two full-length changing walks.
- The non-monotone checks use rational interval bounds for the schedule. Two rank-one profiles on the prescribed grid track scalar inclusion, omission and cost. A separate rank-two directed cut checks the full normalized action and signed field on that grid. Its value lies between 0.402122200309707699890 and 0.402122200309707699892.
- Six short-grid experiments use their own measured factors for the comparison and moment checks. Additional tests cover deletion, support thinning, update inequalities, binary observations and hidden cuts. Appendix A explains the scope. The general proofs are analytic. The script does not implement the full online optimizer.

Build the paper with `tectonic main.tex`. Rebuilding the PDF may change its metadata and checksum.
