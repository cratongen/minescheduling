# Critical Design Review: `minescheduling`

## 1. Scope of Review

Reviewed all seven design documents in `docs/design/` (`00-architecture.md` and `M1` through `M6`), `README.md`, and `AGENTS.md` against:
1. Web verification of every cited paper, book, and benchmark dataset (authors, year, title, journal/venue, volume, issue, pages, and technical claim).
2. Mathematical and algorithmic soundness (variable definitions, constraints, recurrences, units, edge cases, complexity, realistic scale boundaries for the in-house pure-Rust solver stack, and acceptance test falsifiability).
3. Family consistency with `mineplanning` (`../mineplanning`), the family grid rule (`origin` at the minimum corner of cell `(0, 0, 0)`, $x$ fastest linear index, `(nz, ny, nx)` 3D views), and the owner interview decisions of 2026-11-19. Section 6 records the 2026-11-22 protocol decision.

---

## 2. Errors Found and Fixed

### 2.1 References and Citations

| Location | Error Found | How It Was Fixed |
| --- | --- | --- |
| `M4-underground-strategic-scheduling.md` Section 7 | Cited a non-existent fabric-blended paper: `Carlyle, W. M., and Eurek, K. (2007). Accommodating complex sequencing constraints in underground mine production scheduling. Mining Technology, 116(4), 183-190. (Venue details to verify)`. No such paper exists by Carlyle and Eurek; the citation conflated Carlyle and Eaves (2001) on underground MIP planning at Stillwater with Newman, Rubio, Caro, Weintraub, and Eurek (2010). | Replaced with the two real, verified papers: `Carlyle, W. M., and Eaves, B. C. (2001). Underground planning at Stillwater Mining Company. Interfaces, 31(4), 50-60` and `Newman, A. M., Rubio, E., Caro, R., Weintraub, A., and Eurek, K. (2010). A review of operations research in mine planning. Interfaces, 40(3), 222-245`. |
| `M3-cutoff-stockpiles-and-blending.md` Section 7 | Listed author `Mojtaba Rezakhah` with wrong first initial `Rezakhah, S.` in both `Moreno, Rezakhah, Newman, and Ferreira (2017)` and `Rezakhah, Moreno, and Newman (2020)`. | Corrected author initial to `Rezakhah, M.` in both references. |
| `M3-cutoff-stockpiles-and-blending.md` Section 7 | `Bley, Boland, Froyland, and Zuckerberg (2012)` appended vague parenthetical `(and Computers & Operations Research stockpile LP relaxation formulations)` as if the 2012 preprint appeared in *COR* under that title. | Fixed to cite the exact Optimization Online preprint (`2012/08/3579`). |
| `M1-core-dag-and-openpit-dbs.md` Section 7 | Listed sixth author of `Muñoz et al. (2018)` as `Letelier, O.` instead of `Rivera Letelier, O.`. | Corrected to `Rivera Letelier, O.`. |
| `M5-two-stage-stochastic-scheduling.md` Section 7 | Missing space after hyphen in `-Dimitrakopoulos, R. (2011)` broke Markdown list rendering; `Boland, Dumitrescu, and Froyland (2008)` omitted the Optimization Online preprint identifier. | Fixed Markdown list syntax and added Optimization Online preprint ID `(2008/10/2123)`. |
| `M4` Section 8 and `M5` Section 8 | Referenced dangling external filenames `06-underground-stopes-and-development.md` and `03-stochastic-planning.md` that do not exist in `minescheduling` or `mineplanning`. | Updated `M4` to reference `mineplanning` `docs/design/M4-solver-conflict-graph-and-stope-selection.md` and `docs/design/M6-underground-development-and-dubins.md`, and removed the dangling filename in `M5`. |

All 32 remaining references and MineLib benchmark numbers (`Newman1`: 1,060 blocks; `Zuck_small`: 9,400 blocks; `KD`: 14,153 blocks; `Marvin`: 53,271 blocks; `McLaughlin`: 2,140,342 blocks) were verified on the web and confirmed accurate.

### 2.2 Mathematical Formulations, Algorithms, and Acceptance Tests

| Location | Error Found | How It Was Fixed |
| --- | --- | --- |
| `M1` Section 3.1 (Lower capacity bounds $L_{r,t}$) | Substituted $z_{r,t} \le L_{r,t}$ and $z_{r,t} - \sum_i q_{r,i}(y_{i,t} - y_{i,t-1}) \le 0$ without adding a penalty or Phase-I big-$M$ term on the shortfall $L_{r,t} - z_{r,t}$ in the objective. With no objective pressure on $z_{r,t}$, the solver simply sets $z_{r,t} = 0$, leaving the lower bound $L_{r,t}$ completely unenforced. | Defined $z_{r,t} = L_{r,t} - s^-_{r,t} \in [0, L_{r,t}]$ and added the linear objective term $+M_{r,t}(z_{r,t} - L_{r,t}) = -M_{r,t} s^-_{r,t}$ with explicit user penalty or certified Phase-I big-$M$ weight $M_{r,t}$, raising `InfeasibleSchedule` if $z^*_{r,t} < L_{r,t}$ on a hard lower bound. |
| `M1` Section 6 Test 2 & Test 3 | 1. In Test 2, `schedule_openpit_dbs` delegates $N \cdot T = 96 \le 2{,}000$ directly to `mineplanning`'s branch-and-bound solver, so asserting that `schedule_openpit_dbs` matches `mineplanning`'s branch-and-bound solver on $N \cdot T = 96$ is a tautology (comparing the solver to itself) and never tests the BZ + TopoSort + 2-period window heuristic.<br>2. In Test 2, asserting `period[j] <= period[i]` fails when successor `i` is unmined (`period[i] == -1`) and predecessor `j` is mined (`period[j] >= 0`). | 1. Updated Test 2 to run both `exact_threshold_block_periods=2000` (exact MIP path) and `exact_threshold_block_periods=0` (heuristic BZ + TopoSort + window path) and verify against an independent exhaustive schedule enumeration.<br>2. Scoped the precedence assertion to `period[j] <= period[i]` whenever `period[i] != -1` (and `period[j] != -1` whenever `period[i] != -1`). |
| `M2` Sections 3.1, 3.2, 3.3, and `M4` Section 3.1, `M6` Section 3.1 (Finish-to-start lag off-by-one) | 1. Wrote the finish-to-start constraint as $W_{j,t} - c_{i,\,t - L_{ij}} \le 0$ and the CPM recurrence as $ES_a = \max(EF_i + L_{ia})$. If predecessor $i$ finishes during period $t_f$ ($c_{i,t_f} = 1$) and lag $L_{ij} = 0$, $W_{j,t_f} \le c_{i,t_f} = 1$ allows successor $j$ to be 100% mined in the **same** period $t_f$ as its predecessor, contradicting Section 6 Test 3 ($t_{\text{start}}(j) \ge t_{\text{finish}}(i) + 1 + L_{ij}$).<br>2. In `M4` Section 3.1, $W^{\text{fill}}_{m,t} \le c^{\text{prod}}_{m,t}$ allowed a stope to be 100% backfilled in the same period its production finished. | 1. Corrected the finish-to-start constraint across `M2`, `M4`, and `M6` to $W_{j,t} - c_{i,\,t - 1 - L_{ji}} \le 0$ (and $W^{\text{fill}}_{m,t} \le c^{\text{prod}}_{m,t-1}$ in `M4`), and corrected the CPM recurrence to $ES_a = \max(EF_i + 1 + L_{ai})$ with $c_{a,t} = 0$ for $t < EF_a$.<br>2. Unified arc orientation across `00`, `M1`, `M2`, `M4`, and `mineplanning` to `[succ, pred]` (`succ` depends on `pred`). |
| `M2` Sections 2.1, 2.2, 3.1 (Rate unit mismatch) | `RateEntry` took `rate_per_period: float` (passed as monthly rates in the 24-month usage sketch), but Section 3.1 treated $r_a$ as an annual rate (`units per year`) and multiplied by $\Delta_t = 1/12$, shrinking every rate by a factor of 12. | Updated `RateEntry` to accept either `rate_per_year` (scaled by $\Delta_t$) or `rate_per_period` (used directly, mutually exclusive), and added `stope_cure_lag_days` conversion $L_{\text{cure}}(m) = \lceil \text{cure\_lag\_days}[m] / (365.25 \cdot \Delta_t) \rceil$ matching `mineplanning` M4 output. |
| `M2` Section 3.3 Step 4 (Rate caps in pseudoflow) | Stated that per-period rate difference bounds $W_{a,t} - W_{a,t-1} \le \rho_{a,t}$ enter the closure relaxation, without specifying that $y_u - y_v \le \rho$ with $\rho \in (0, 1)$ is not a valid project-selection closure constraint ($y_u - y_v \le 0$). | Specified explicitly that only pure $y_u - y_v \le 0$ precedence rows enter the Hochbaum pseudoflow closure graph, while per-period rate bounds $W_{a,t} - W_{a,t-1} \le \rho_{a,t}$ and concurrency rows are dualized as side constraints in the BZ master LP. |
| `M3` Section 3.1 (Lane's Bellman equation and balancing median) | 1. In the final period when $\tau = R / Q(g_c) < 1$, divided by full annual discount $(1 + d)$ instead of $(1 + d)^{\tau}$.<br>2. Took $\operatorname{median}(g_m, g_{mh}, g_h, g_{hk}, g_k, g_{mk})$ over 6 values without clamping the three pairwise candidates and without guarding $g_k$ when $T_t / K \ge s$ (where $g_k$ becomes negative or divides by zero). | 1. Discounted fractional final steps by $(1 + d)^{\tau(R, g_c)}$.<br>2. Guarded $g_k = +\infty$ when $s \le T_t / K$, clamped $G_{mh} = \operatorname{clamp}(g_{mh}, g_m, g_h)$, $G_{hk} = \operatorname{clamp}(g_{hk}, g_h, g_k)$, $G_{mk} = \operatorname{clamp}(g_{mk}, g_m, g_k)$, and defined $g^*(t) = \operatorname{median}(G_{mh}, G_{hk}, G_{mk})$ per Lane (1988). |
| `M3` Section 3.2 (SLP Taylor formula and BZ routing variables) | Omitted the explicit first-order Taylor formula for $(Q/M)r$ and did not explain how multi-destination routing $w_{i,d,t}$ avoids blowing up the BZ master LP to $N \cdot D \cdot T$ columns. | Wrote the exact first-order Taylor expansion $\widehat{Q}^{\text{rec},(\nu)}_{k,j,d,q,t}$ in terms of pre-reclaim mass $M_{kj,t}$ and attribute mass $Q^q_{kj,t}$, and specified that BZ pricing selects $d^*_{i,t}(\mu^*) = \arg\max_{d \in \mathcal{D}(i)} \tilde v_{i,d,t}(\mu^*)$ per block-period while the master LP holds only partition-cell split variables and the $K \cdot J \cdot |\mathcal{D}_{\text{proc}}| \cdot T$ reclaim variables. |
| `M5` Section 3.3 Step 2 (CVaR floor multiplier $\xi_t$) | The dual feasibility envelope for $\nu_{t,s}$ included only objective weight $\lambda_{\text{cvar}}$ and omitted the dual multiplier $\xi_t \ge 0$ of the optional period CVaR floor constraint $\text{CVaR}_\alpha(\text{CF}_t) \ge \varepsilon^{\text{cvar}}_t$. | Added $\xi_t \ge 0$ to the dual feasibility envelope ($0 \le \nu_{t,s} \le (\lambda_{\text{cvar}} + \xi_t)p_s / \alpha$, $\sum_s \nu_{t,s} = \lambda_{\text{cvar}} + \xi_t$). |

### 2.3 In-House Solver Realism Assessment and Fixes

Checked the in-house pure-Rust solver stack (`mineplanning-solver`: pseudoflow, revised dual simplex, branch-and-bound; no HiGHS/CBC/GLPK) against every workload size named in the documents:
1. **2-period window MIP on $200\text{k}$ blocks (`M1`, `M3`, `M5`) and $2{,}000$ polygons (`M6`)**: An unrestricted 2-period window on a $200\text{k}$-block, 15-period model has $25\text{k}$ to $50\text{k}$ binary variables, which an in-house branch-and-bound solver cannot solve in reasonable time. Added `max_window_free_vars` (`2000` for open-pit, `600` for underground, `400` for short-term) so window repair fixes period interiors and optimizes only the active boundary blocks/activities ranked by threshold proximity and LP fractionality.
2. **MineLib `McLaughlin` ($2{,}140{,}342$ blocks, $73.1\text{M}$ arcs, $T = 20$ periods in `M3`)**: A 20-period time-expanded graph on the full 2.14M-block model has $42.8\text{M}$ nodes and $1.5\text{B}$ arcs ($\sim 37\text{ GB}$ at 24 B/arc), exceeding a 30 GB machine's 70% RAM budget. Documented in `00-architecture.md` and `M3` that `McLaughlin` must be restricted to its ultimate-pit block envelope before multi-period BZ scheduling.
3. **Two-stage stochastic master LP on $50$ to $100$ realizations (`M5`)**: Instantiating $R \cdot T \cdot S + T \cdot S \approx 3{,}000$ explicit scenario rows in the simplex basis at every BZ iteration would bottleneck the in-house simplex solver. Specified L-shaped / Benders multi-cut aggregation in `00-architecture.md` and `M5` so per-scenario deviations $d^\pm_{r,t,s}$ and VaR quantiles $\eta_t$ are evaluated in closed form in $O(S \log S + S R T)$ time, keeping the master LP at $O(m + R T)$ rows.

### 2.4 Grid convention and sibling handoff (2026-11-19)

The 2026-11-19 pass aligned the grid rule with the family protocol convention, and that rule stays:
- `origin = (x0, y0, z0)` at the **minimum corner** of cell `(0, 0, 0)`, linear index running $x$ fastest then $y$ then $z$ slowest ($p = i_x + n_x(i_y + n_y i_z)$), and 3D array views shaped `(nz, ny, nx)`.
- Scheduling functions stay module-level functions in `minescheduling`. Raw NumPy array arguments stay accepted.
- Tabular period and activity reports are one `table` shape. `M6` no longer defines a separate `PeriodReportTable` class.

Section 6 replaces the shared-container import from that pass with the protocol.

---

## 3. References That Could Not Be Confirmed

All references remaining in `docs/design/` were confirmed on the web. The one unconfirmable reference originally present in `M4-underground-strategic-scheduling.md` (`Carlyle, W. M., and Eurek, K. (2007). Accommodating complex sequencing constraints in underground mine production scheduling. Mining Technology, 116(4), 183-190`) was confirmed to be a hallucinated composite and was replaced with the verified Carlyle and Eaves (2001) and Newman et al. (2010) citations.

---

## 4. Ranked Risks

1. **In-house branch-and-bound stalling on window subproblems or multi-level underground MIPs (High)**: Without commercial presolve, cutting-plane libraries, and parallel RINS heuristics, an in-house MIP solver can stall if fed more than a few hundred coupled binary variables with blending rows. Mitigation: enforce the `max_window_free_vars` boundary-variable cap in every window repair pass, pre-prune variable windows with CPM earliest/latest bounds, and rely on BZ + TopoSort for global multi-period feasibility.
2. **Degeneracy and basis fill-in in the in-house revised dual simplex solver during BZ master and SLP iterations (High)**: As BZ partition cells refine and stockpile reclaim rows couple across periods, the master LP becomes highly degenerate. Mitigation: use L-shaped scenario multi-cuts in M5, prune inactive zero-slack partition cells in M1-M6, and enforce Forrest-Tomlin refactorization intervals with Harris two-pass ratio testing and lexicographic perturbation in `mineplanning-solver`.
3. **Time-expanded closure graph memory footprint on million-block models (Medium)**: At $T = 15$ to $20$ periods, a $10^6$-block model creates $1.5 \times 10^7$ to $2 \times 10^7$ time-expanded nodes and $\sim 2 \times 10^8$ arcs ($\sim 5$ to $8\text{ GB}$). Mitigation: filter blocks to the ultimate pit (and CPM-reachable period windows $[ES_i, LF_i]$) before allocating the time-expanded graph, and fail fast via `available_budget_bytes` before allocation if the budget is exceeded.
4. **Local stationary points in the successive-LP (SLP) stockpile mixing pass (Medium)**: Bilinear pooling $(Q/M)r$ is non-convex, so SLP depends on its trust-region trajectory. Mitigation: start from the certified feasible conservative-edge binned schedule $P_0$, accept steps only upon exact forward-simulated objective improvement and blending feasibility, and report $V_{\text{bin}}$, $V_{\text{true}}(P_0)$, $\Delta V(P_0)$, and $V_{\text{mix}}$ together.
5. **Infeasibility of strict parent-period reconciliation under tight short-term blending bounds (Low)**: Annual average head-grade bounds may not be satisfiable in every weekly bucket without short-term stockpile buffering or soft grade deviations. Mitigation: pre-check availability-scaled capacity totals against parent targets and allow soft bucket-level blending penalties while keeping parent-period mass and metal totals exact.

---

## 5. Open Points Needing the Owner's Decision

1. **Hard lower-bound capacity and blending rows when TopoSort + window repair cannot remove all slack**:
   - *Question*: When a user declares a hard lower bound ($L_{r,t}$ on period ore/metal or a hard head-grade bound) and the BZ LP relaxation is feasible, but integer rounding and 2-period window branch-and-bound repair leave a small residual violation, should the scheduler raise `InfeasibleSchedule` by default or return the best minimal-violation schedule with a warning flag?
   - *Recommended answer*: **Raise `InfeasibleSchedule` by default when `hard=True` (carrying the best minimal-violation schedule on the exception or returning it when `soft_penalty_per_unit` is set)**. This honours the global rule never to hide constraint violations silently while still giving the planner an explicit opt-in soft penalty mode.
2. **Converting underground curing lags from days (`mineplanning`) to discrete periods (`minescheduling`)**:
   - *Question*: `mineplanning` M4 stores `cure_lag_days: float64` on stope tables, whereas `minescheduling` M2/M4 operates on discrete periods of duration $\Delta_t$. When `cure_lag_days` is not an exact multiple of the period duration (for example a 14-day paste backfill cure lag in a monthly $\Delta_t = 30.44$-day schedule), should the period lag round up ($\lceil \text{days} / \text{period\_days} \rceil$) or allow intra-period fractional start after curing?
   - *Recommended answer*: **Round up to integer period lag $L_{\text{cure}} = \lceil \text{cure\_lag\_days} / (365.25 \cdot \Delta_t) \rceil$ in strategic/monthly schedules, and resolve exact day/shift lags in M6 short-term buckets**. Rounding up in coarse strategic periods is conservative for geotechnical safety and preserves the binary completion closure structure $W_{n,t} \le c_{m,t - 1 - L}$.
3. **Sub-blocked `block_model` precedence in open-pit DBS (`M1`)**:
   - *Question*: A `block_model` protocol object supports layouts `"regular"`, `"masked"`, and `"subblocked"`. Should open-pit DBS in `minescheduling` M1 schedule sub-blocks directly on a sub-block precedence graph, or schedule at the parent-block / SMU level after regularizing sub-blocks in `boitata` / `mineplanning`?
   - *Recommended answer*: **Schedule at the parent-block / SMU level (layout `regular` or `masked`, or parent-aggregated sub-blocks), and reject an unaggregated `subblocked` layout in `schedule_openpit_dbs` with a clear message pointing to SMU regularization or design-fraction weighting**. Sub-blocks along geological contacts represent geometry resolution rather than selective mining units (SMUs) and would explode the time-expanded graph with thin slivers below minimum mining width. The owner took this answer on 2026-11-19. `00-architecture.md` section 4.2 records it.

---

## 6. Protocol handoff (2026-11-22)

The owner decided on 2026-11-22 that libraries exchange data through the `__minetypes__` protocol (version 1), Arrow for tables, and plain NumPy. This entry updates `README.md`, `00-architecture.md`, and `M1` through `M6`.

- `numpy` is the only required runtime dependency. `matplotlib` stays behind `minescheduling[plot]`.
- Entry points accept an object whose `__minetypes__()` dict has an accepted `kind`, then raw C-contiguous NumPy arrays. Accepted kinds are `block_model`, `grid`, `table`, `mesh`, and `polylines`.
- Schedule and report results produce kind `table` (`__minetypes__` and `__arrow_c_stream__`). `to_block_model` produces kind `block_model` and leaves the caller's object unchanged.
- Grade and domain realizations enter as `block_model` protocol columns (one 1D column per scenario) or as block-major arrays of shape `(N, S)`, including chunked `(n_chunk, S)` stores.
- The `pyo3` boundary reads those arrays with `PyReadonlyArray` and builds its own views.
- Rust depends on `mineplanning-core` and `mineplanning-solver`. Python does not import the `mineplanning` package.
- The 2026-11-19 grid rule stays. `origin` is the minimum corner of cell `(0, 0, 0)`, the linear index runs $x$ fastest, and 3D views have shape `(nz, ny, nx)`. A CRS or length-unit clash raises `InvalidInput` and names the key.
- Open-pit DBS schedules parent blocks or SMUs and rejects an unaggregated `subblocked` layout.

`AGENTS.md` is local. This entry does not change it.
