# Ladder duels against a uniform hidden level

Archived version: [doi:10.5281/zenodo.25810599](https://doi.org/10.5281/zenodo.25810599).

A level `T` is drawn uniformly from `[0, 1]`. A *ladder* is a list of `k` points committed in advance; its score is
the largest of its points not above `T` (0 if there is none).

* **The duel.** Two players commit to ladders; the higher score wins (`+1`), a tie pays `0`. The game is symmetric
  and zero-sum. For `k = 1` the equilibrium is the law `P = 1 - (1+U)^-2`, `U` uniform, with distribution function
  `F(p) = (1-p)^(-1/2) - 1` on `[0, 3/4]`. For general `k` a comonotone candidate `p_j = u_j(U)` comes from the linear
  system `w_j' = w_{j+1} - w_j` (`2 <= j <= k`), `w_1' = -2(w_1 - w_2)/(1+U)`, `w_j = 1 - u_j`, with abutting ranges;
  its support ends at `1 - 1/(2(k+1))`. That the candidate is an equilibrium for `k >= 2` is open.
* **Alone against nature.** `n` rounds and a book of `q` pages; a scoring round uses a page. The value satisfies
  `W(n,q) = W(n-1,q) + a sigma_q(n-1)^2` with `a = k/(2(k+1))`, and `a n sigma_q(n) -> y_q`, where `y_0 = 0`,
  `y_q^2 - y_q = y_{q-1}^2`; so `y_2` is the golden ratio.

## What the script checks

`uniform_guessing_duel.py` prints `PASS` or `FAIL` for each claim:

| claim | range checked |
|---|---|
| `k = 1`: `2(1-p)f(p) = 1 + F(p)`; every point `s <= 3/4` pays exactly 0 and `s > 3/4` pays `-2(s - 3/4)`, by the closed formula and by direct integration of the duel payoff over `U` | 200 points `s` |
| no pure equilibrium: a ladder shifted up by `e` beats the original (for `j/(k+1)`: payoff `k/(k+1) - 2ke`) | `k <= 5`, random ladders |
| the candidate: the abutting conditions solved as a linear system in 50-digit decimals; `b_k = 1 - 1/(2(k+1))`; `b = (1 - e/6, 5/6)` for `k = 2`; the listed values for `k = 3, 4`; strictly monotone curves, abutting ranges, the differential equations | `k <= 7` |
| the conjecture, numerically: the best pure ladder against the candidate on a grid (dynamic programming over chains, exact opponent law) gains less than `1e-4`, and the gain shrinks with the mesh | `k <= 5`, meshes `1/200, 1/400, 1/800` |
| one round against nature: `S(x) <= a c^2`, equality exactly at `x_j = 1 - (k+1-j)c/(k+1)`; the ladder `j/(k+1)` | `k <= 6` |
| the table of `W(n,q)` for `k = 3`: recursion and an independent exhaustive grid search of mesh `1/60` (both columns, to 4 decimals); for `k = 2, 4` the grid stays below the recursion by less than `5e-4` | `n <= 4`, `q <= 3` |
| `0 < sigma_1 <= sigma_2 <= ... <= 1`, nonincreasing in `n` | `k <= 7`, `q <= 6`, `n <= 300` |
| `y_1, ..., y_5`; `a n sigma_q(n)` for `k = 7`, `n = 2*10^5` (`0.9999, 1.6179, 2.1934, 2.7496, 3.2946`); the golden-ratio limit of the rung distances; `1 - W(n,1) ~ (2/n)(1 + 1/k)`; `y_q - q/2 - (1/4) ln q -> 0.3232` | `q` up to `2*10^6` |
| the values the game uses: its tabulated support ends for `k = 1..5`, the golden ratio for `k = 2`, the optimal season round | |

The grid search measures the largest gain with Simpson's rule on each grid cell; its values (about `1e-6` to `1e-5`
at mesh `1/200`, falling as the mesh is refined) are discretization error, and their exact size depends on the
quadrature used. This is numerical evidence for the open
equilibrium question, not a proof.

Not rerun here: the races with a fixed number of rounds (zero-sum matrix games solved backwards on grids), and the
conjecture search at mesh `1/1600`.

## Running

```bash
python3 uniform_guessing_duel.py           # all checks, about 15 seconds
python3 uniform_guessing_duel.py --quick   # coarser grids, about 1 second
python3 -m unittest discover -s tests      # unit tests (include the quick run)
```

Python 3.8 or later, standard library only. The exit status is 0 exactly when every check passes. The output of a
full run is in `RESULTS.txt`.

## The game

The research game at <https://liftduel.arith.land> (weightlifters declare their weights before a hidden power)
relies on these values: its rival for one weight is the `k = 1` equilibrium, its rivals for two and three weights
are the candidate tabulated from the linear system, its challenge asks for a ladder that beats the candidate by
`1e-4`, and its season uses the recursion and the golden ratio.

## License: MIT

See `LICENSE`.
