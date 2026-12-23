"""Compare a stochastic schedule with a mean-model schedule on the same grade realizations.

Run with `mise run examples`. The asserts are the invariants of the comparison.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

T = 4
S = 10
horizon = ms.Horizon([1.0] * T, discount_rate=0.08, geological_risk_rate=0.15)

# The section of example 05: 5 benches of 10 blocks, a block needs the three blocks above it.
nx, nz = 10, 5
n = nx * nz
arcs = np.array(
    [
        (k * nx + i, (k - 1) * nx + i + di)
        for k in range(1, nz)
        for i in range(nx)
        for di in (-1, 0, 1)
        if 0 <= i + di < nx
    ],
    dtype=np.int64,
)
rng = np.random.default_rng(2026)
depth = np.repeat(np.arange(nz), nx)
cu = (0.25 + 0.12 * depth)[:, None] * rng.lognormal(0.0, 0.5, size=(n, S))
tonnes = np.full(n, 1000.0)

destinations = [
    ms.DestinationRule(
        "mill", "mill", metal_attribute="cu", recovery=0.88, net_price=60.0, processing_cost_per_t=12.0
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=3.0),
]
# Explicit penalties: every schedule below is scored with the same costs.
targets = [
    ms.TargetDeviationRow("mining", "total_tonnes", upper=[14000.0] * T, surplus_penalty=50.0),
    ms.TargetDeviationRow(
        "milling",
        "ore_tonnes:mill",
        lower=[8000.0] * T,
        upper=[10000.0] * T,
        shortfall_penalty=20.0,
        surplus_penalty=20.0,
    ),
]


def schedule(grades):
    """The optimal schedule on the realizations in the columns of `grades`, by branch and bound."""
    res = ms.schedule_stochastic(
        n,
        grades.shape[1],
        arcs,
        horizon,
        destinations,
        targets,
        tonnes=tonnes,
        realizations={"cu": grades},
        seed=42,
    )
    assert res.method == "exact"
    return res


def evaluate(period):
    """The schedule `period` replayed on all S realizations."""
    return ms.evaluate_fixed_schedule(
        period, S, horizon, destinations, targets, tonnes=tonnes, realizations={"cu": cu}
    )


stochastic = schedule(cu)
mean_model = schedule(cu.mean(axis=1, keepdims=True))
sip = evaluate(stochastic.period)
conventional = evaluate(mean_model.period)
reports = [ms.summarize_period_schedule(r, destinations=destinations) for r in (sip, conventional)]

print("risk profiles over", S, "realizations: stochastic | mean-model, minimum / mean / maximum")
for label, column, scale in (
    ("mill tonnes (kt)", "ore_mined_tonnes", 1e3),
    ("mill copper (t)", "ore_cu_metal", 1.0),
    ("cumulative NPV (k$)", "cumulative_npv", 1e3),
):
    print(label)
    for t in range(T):
        cells = [
            " / ".join(f"{rep[f'{column}_{k}'][t] / scale:7.1f}" for k in ("min", "mean", "max"))
            for rep in reports
        ]
        print(f"  period {t}: {cells[0]} | {cells[1]}")

# Both schedules are optimal for their own model, so the difference is the value of the
# stochastic solution and is never negative.
vss = sip.objective - conventional.objective
print(f"expected objective: stochastic {sip.objective:.0f}, mean-model {conventional.objective:.0f}")
print(f"value of the stochastic solution: {vss:.0f}")
assert vss >= 0

# Wait-and-see: the optimal schedule of each realization, replayed on every realization.
perfect = [schedule(cu[:, [s]]) for s in range(S)]
npv = np.array([evaluate(r.period).period_cash_flow_by_scenario.sum(axis=0) for r in perfect])
wait_and_see = float(np.diag(npv).mean())
print("cross-evaluation, k$ (row: schedule of realization m, column: realization s)")
print(np.round(npv / 1e3).astype(int))
print(f"wait-and-see {wait_and_see:.0f}, value of perfect information {wait_and_see - sip.objective:.0f}")
# Each realization's own optimal schedule is the best one on it, so wait-and-see bounds every
# schedule's expected objective.
assert np.all(np.diag(npv) >= npv.max(axis=0) - 1e-6 * np.abs(npv).max())
assert wait_and_see >= max(sip.objective, conventional.objective)

# The replay of the stochastic schedule gives back its own cash flows.
assert np.array_equal(sip.period_cash_flow_by_scenario, stochastic.period_cash_flow_by_scenario)
# No schedule beats the LP bound of the stochastic problem.
bound = stochastic.lp_upper_bound * (1 + 1e-9)
assert conventional.objective <= bound and sip.objective <= bound
# Mass balance per period and realization, and the summaries balance.
for res in (sip, conventional):
    for t in range(T):
        mined = tonnes[res.period == t].sum()
        assert np.allclose(res.mined_tonnes[t], mined)
        assert np.allclose(res.destination_tonnes[:, t].sum(axis=0), mined)
assert all(rep.balance_error <= 1e-9 for rep in reports)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    x = np.arange(T)
    for ax, col, scale, title, ylabel, band in (
        (
            axes[0],
            "ore_mined_tonnes",
            1e3,
            "Mill feed risk profile (min-mean-max)",
            "mill tonnes (kt)",
            (8.0, 10.0),
        ),
        (
            axes[1],
            "cumulative_npv",
            1e3,
            f"Cumulative NPV risk profile (VSS +{vss / 1e3:.1f} k$)",
            "cumulative NPV (k$)",
            None,
        ),
    ):
        for rep, name, color, ls in (
            (reports[0], "stochastic", "#0072b2", "-"),
            (reports[1], "mean-model", "#d55e00", "--"),
        ):
            lo = np.asarray(rep[f"{col}_min"]) / scale
            hi = np.asarray(rep[f"{col}_max"]) / scale
            mn = np.asarray(rep[f"{col}_mean"]) / scale
            ax.fill_between(x, lo, hi, color=color, alpha=0.18)
            ax.plot(x, mn, color=color, ls=ls, marker="o", lw=2, label=name)
        if band is not None:
            ax.axhspan(band[0], band[1], color="#009e73", alpha=0.10, label="mill target [8, 10] kt")
        ax.set_xticks(x, [f"Y{t + 1}" for t in range(T)])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.savefig(HERE / "risk_profiles.png", dpi=150, bbox_inches="tight")

    fig2, ax2 = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
    mat = npv / 1e3
    im = ax2.imshow(mat, cmap="cividis")
    ax2.set_title(
        f"Cross-evaluation matrix (k$): wait-and-see {wait_and_see / 1e3:.0f}, EVPI {(wait_and_see - sip.objective) / 1e3:.0f}"
    )
    ax2.set_xlabel("realization s")
    ax2.set_ylabel("schedule tuned to realization m")
    ax2.set_xticks(range(S))
    ax2.set_yticks(range(S))
    for r in range(S):
        for c in range(S):
            val = mat[r, c]
            txt_col = "white" if val < np.median(mat) else "#111111"
            weight = "bold" if r == c else "normal"
            ax2.text(
                c, r, f"{val:.0f}", ha="center", va="center", color=txt_col, fontsize=7.5, fontweight=weight
            )
    fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="NPV (k$)")
    fig2.savefig(HERE / "cross_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close("all")
except ImportError:
    pass
