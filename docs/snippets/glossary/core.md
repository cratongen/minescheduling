*[direct block scheduling]: Choosing the extraction period and destination of every mining block in one optimization model under slope precedence and capacity limits.
*[Bienstock-Zuckerberg]: A decomposition algorithm that solves the LP relaxation of precedence-constrained production scheduling by alternating a master LP over merged block groups with a maximum-weight closure pricing subproblem.
*[LP upper bound]: The optimal objective of the continuous linear programming relaxation; no feasible integer schedule can beat it, so it certifies how close a schedule sits to global optimality.
*[optimality gap]: The distance between a feasible schedule's NPV and its LP upper bound, reported as `gap_abs = lp_upper_bound - npv` and `gap_rel = gap_abs / max(1, abs(lp_upper_bound))`.
*[TopoSort]: A topological rounding heuristic that orders blocks by their LP extraction times or fractions and assigns each block to the earliest period whose capacity and precedence allow it.
*[precedence DAG]: A directed acyclic graph of `(successor, predecessor)` arcs requiring every predecessor block, stope, or development segment to be mined before or no later than its successor.
*[discounting]: Scaling period cash flows by `(1 + d)^(-tau_t)` at annual rate `d` and cumulative end-of-period time `tau_t` to reflect the time value of money.
*[NPV]: Net present value: the sum of discounted period cash flows over the scheduling horizon.
*[balance check]: Verification that mined tonnes, contained metal, destination flows, and stockpile inventories reconcile across every period within relative tolerance (typically 1e-9).
*[protocol]: The `__minetypes__` version-1 plain-dict interchange format (`block_model`, `table`, `polylines`) used to pass data across the cratongen libraries without shared imports.
