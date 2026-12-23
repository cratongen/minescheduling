# Case studies

Three complete, worked mine planning studies built on `minescheduling`. Each study starts from
an engineering question, links several schedulers together in sequence, checks every mass,
metal, precedence, and capacity invariant via `verify()` or `verify_balance()`, and translates
the solver outputs into a concrete mine planning decision.

<div class="grid cards" markdown>

-   **1. [Open-pit life-of-mine plan](01-openpit-life-of-mine-plan.md)**

    ---

    Direct block scheduling with TopoSort variants, exact-width pushback phases, LP tightening with probing and Diamond cuts, Lane cut-offs, arsenic-blended stockpile routing, and multi-lift waste dump placement.

-   **2. [Underground mine-to-mill schedule](02-underground-mine-to-mill-schedule.md)**

    ---

    Strategic multi-level opening with capital costs and stockpiling, detailed 20-month development-to-backfill activity Gantt schedules (overhand versus mixed), and quarterly short-term disaggregation across a crusher reline.

-   **3. [Stochastic risk and transition study](03-stochastic-risk-and-transition-study.md)**

    ---

    Two-stage stochastic scheduling with period CVaR and truck-fleet smoothing versus a deterministic mean-grade plan (VSS and P10-P90 risk bands), followed by an open-pit to underground transition depth study across four nested shells.

</div>

!!! seealso "Companion resources"
    - [Learn track](../learn/index.md): conceptual foundations behind every model used here.
    - [Examples](../examples/01-openpit-dbs/README.md): focused single-topic scripts that run in isolation.
    - [Invariant checks](../guide/invariant-checks.md): what `verify()` and `verify_balance()` assert on every result.
