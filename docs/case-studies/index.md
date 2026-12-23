# Case studies

Three complete, worked mine planning studies built on the realistic 3D deposits in
`ms.datasets` (sharing the Cordillera Cu-Au Porphyry and Archean Orogenic Au Vein
archetypes with `mineplanning`). Each study links several schedulers together in sequence,
checks every mass, metal, precedence, and capacity invariant via `verify()` or
`verify_balance()`, and translates solver outputs into a concrete engineering decision.

<div class="grid cards" markdown>

-   **1. [Open-pit life-of-mine plan](01-openpit-life-of-mine-plan.md)**

    ---

    Cordillera Cu-Au porphyry (3D panels beneath terrain, 22 Mt/yr mining, 10 Mt/yr mill):
    direct block scheduling with 14 TopoSort variants, exact-width pushback phases, LP
    tightening with probing and Diamond cuts, Lane cut-offs, arsenic-blended stockpile
    routing, and multi-lift waste dump placement.

-   **2. [Underground mine-to-mill schedule](02-underground-mine-to-mill-schedule.md)**

    ---

    Archean steeply dipping gold vein (5 sublevels, 40 stopes, 45-day paste-fill cure):
    strategic multi-level opening with capital costs and stockpiling, 24-month development
    to backfill activity Gantt schedules (overhand vs mixed), and quarterly short-term
    disaggregation across a planned crusher reline.

-   **3. [Stochastic risk and transition study](03-stochastic-risk-and-transition-study.md)**

    ---

    Two-stage stochastic scheduling on 20 3D Cordillera realisations with period CVaR and
    haulage truck-fleet smoothing vs a deterministic mean-grade plan (VSS +$13.8M),
    followed by a deep gold pipe open-pit to underground transition depth study (90 to 270 m).

</div>

!!! seealso "Companion resources"
    - [Learn track](../learn/index.md): conceptual foundations behind every model used here.
    - [Examples](../examples/01-openpit-dbs/README.md): focused single-topic scripts that run in isolation.
    - [Datasets](../api/datasets.md): realistic 3D synthetic bundles and the MineLib loader.
    - [Invariant checks](../guide/invariant-checks.md): what `verify()` and `verify_balance()` assert on every result.
