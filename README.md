# Horizon-Independent Regret for One-Point Adversarial Submodular Bandits over General Matroids

Qian Peng and Peiwei Wu · December 29, 2026 · v1.0.0  
[Repository](https://github.com/zxcipo753/horizon-independent-one-point-adversarial-matroid-submodular-bandits) · [Paper](main.pdf) · [LaTeX source](main.tex)

For an oblivious sequence of monotone submodular functions on the full power set with values in $[0,1]$, the learner earns and observes one independent-set value per round. It uses an independence oracle and exact comparisons of the observed scalar with dyadic rationals.

The scheduled algorithm bounds signed expected $(1-1/e)$-regret by $O(\min\{T,(nk^2)^{1/3}T^{2/3},n^3k^2\})$, hence also by $O(nk\sqrt T)$. Appendix A gives the Euclidean variant with multiplier $1+1/(64n)$ on the approximation factor. The gain vanishes with dimension. The fixed-matroid dichotomy settles horizon dependence at fixed dimension. For $n=2k$ the long-horizon bounds still range from $\Omega(k^2)$ to $O(k^5)$. The oracle complexity has large polynomial constants.

## Reproduction

From the repository root, check the five distributed files listed in the manifest and run the finite tests.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 -B verify.py
```

The verifier requires Python 3.8 or later with assertions enabled and only the standard library. It uses integer and rational arithmetic. It checks exchange matchings and greedy optimization on 87 labelled positive-rank matroids through four elements, tests the density identity on the 36 loopless ones, and checks both diagonal estimates, probe laws, update inequalities, schedule constants and lower-bound examples.

For the scheduled method, changing laws use five-step walks with the measured endpoint and a separate allowance for the prescribed walk length. Conditional update moments use stationary laws. Euclidean tests include two full-length changing walks, exact and Bernoulli observations, and scaled projection parameters in additional cases. Appendix C details the scope. The general theorems are analytic. The script checks finite examples and does not implement the full online learner.

Build the paper with `tectonic main.tex`. A rebuild can change PDF metadata and therefore its checksum.
