*[Lane cut-off policy]: Kenneth Lane's multi-stage cut-off grade theory balancing mining, milling, and refining bottlenecks over a depleting reserve to maximize NPV.
*[stockpile binning]: Partitioning stockpiled ore into discrete grade intervals (bins) so linear programming can track stockpile inflow, closing inventory, and reclaim while bounding grade-mixing error.
*[rehandling]: Loading material previously placed on a stockpile (or growth-medium pile) and hauling it to the processing plant or final landform cap, incurring an extra per-tonne cost.
*[blending constraint]: A lower or upper head-grade or contaminant limit imposed on the combined direct and reclaimed mill feed in each period.
*[primary-secondary colouring]: Assigning adjacent stopes alternating primary and secondary roles (2-colouring the face-adjacency graph) so secondary stopes are mined only after neighbouring primaries are backfilled and cured.
*[backfill cure lag]: The mandatory waiting time after a stope is backfilled before an adjacent secondary or overlying stope can begin extraction, rounded up to whole scheduling periods.
*[two-stage stochastic scheduling]: Picking one first-stage extraction sequence shared across all equally probable geological realizations while letting second-stage destination routing and deviations adapt to each realization.
*[period CVaR]: Conditional Value-at-Risk of period discounted cash flow: the mean cash flow across the worst alpha fraction of realizations, combined convexly with expected value as `(1 - w) E[.] + w sum_t CVaR_t` to penalize downside tail risk.
*[value of the stochastic solution]: Expected objective gained by scheduling against an ensemble of realizations instead of scheduling on the mean-grade block model and replaying that plan on the realizations.
*[EVPI]: Expected value of perfect information: wait-and-see average optimal value across single-realization schedules minus the two-stage stochastic optimum.
*[transition depth]: The pit bottom elevation where an operation switches from open-pit mining to underground stoping beneath a crown pillar, balancing deeper haulage against decline capital.
*[reblocking]: Aggregating fine selective mining units (SMUs) into coarser scheduling units while retaining each SMU's optimal destination split and metal content.
*[SMU]: Selective Mining Unit: the smallest block volume that mining equipment can practically separate into ore and waste.
*[short-term bucket]: A fine operational time step (such as a week or month) inside a parent long-term period, governed by equipment availability and parent-period reconciliation targets.
