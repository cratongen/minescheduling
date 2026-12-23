# Learn mine production scheduling

Five progressive chapters that build the optimization ideas behind `minescheduling` from
scratch: why scheduling is harder than ultimate pit limits, how Bienstock-Zuckerberg bounds and
pushback phases work, how Lane cut-offs, stockpiles, and blending shape mill feed, how
underground development, stopes, and backfill interlock, and how two-stage stochastic models and
short-term buckets turn a strategic plan into an operational one.

Every chapter pairs an interactive diagram, the core formulation, runnable Python, and a
verification checklist.

<div class="grid cards" markdown>

-   **1. [Scheduling as optimization](01-scheduling-as-optimization.md)**

    ---

    Precedence DAGs, time discounting, NPV versus the LP upper bound, and why scheduling differs from pit optimization.

-   **2. [Open-pit DBS and phases](02-openpit-dbs-and-phases.md)**

    ---

    Bienstock-Zuckerberg LP relaxation, TopoSort rounding, nested pushback phases, mining direction, SMU reblocking, and waste dumps.

-   **3. [Cut-offs, stockpiles and blending](03-cutoffs-stockpiles-and-blending.md)**

    ---

    Lane's three-capacity cut-off policy, grade-binned stockpiles, rehandling economics, and head-grade blending.

-   **4. [Underground scheduling](04-underground-scheduling.md)**

    ---

    Development-to-stope precedence, primary-secondary colouring, backfill cure lags, strategic level opening, and OP-to-UG transition depth.

-   **5. [Uncertainty and short-term](05-uncertainty-and-short-term.md)**

    ---

    Two-stage stochastic scheduling, period CVaR, VSS and EVPI, short-term calendar buckets, and invariant verification.

</div>

!!! seealso "Where to go after Learn"
    - [Case studies](../case-studies/index.md): three end-to-end studies combining these tools on full deposits.
    - [How minescheduling is organized](../guide/organization.md): the five object kinds and calling rules.
    - [Which page do I need?](../guide/finder.md): look up any practical task directly.
