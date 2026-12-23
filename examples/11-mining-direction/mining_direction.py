"""Schedule the benches of two phases along a mining direction, parallel and radial.

Run with ``mise run examples``. The asserts are the invariants every schedule must meet.
"""

from pathlib import Path

import minescheduling as ms
import numpy as np

HERE = Path(__file__).parent

T, NX, NY, NZ = 8, 12, 12, 4
MINING, MILLING = 140_000.0, 70_000.0
model = ms.datasets.synthetic_section(NX, NZ, ny=NY, seed=1119)
arcs = ms.datasets.cone_arcs(model["count"])  # each block needs the 3 x 3 blocks above it
horizon = ms.Horizon([1.0] * T, discount_rate=0.10)
destinations = [
    ms.DestinationRule(
        "mill",
        "mill",
        metal_attribute="cu",
        recovery=0.88,
        net_price=40.0,  # $ per % grade per tonne
        processing_cost_per_t=12.0,
        mining_cost_per_t=2.0,
    ),
    ms.DestinationRule("waste", "waste", mining_cost_per_t=2.0),
]
capacities = [
    ms.CapacityLimit("mining", "total_tonnes", upper=[MINING] * T),
    ms.CapacityLimit("milling", "destination_tonnes:mill", upper=[MILLING] * T),
]

# Two nested pits with 45 degree walls around the centre of the model: phase 0 is the
# starter pit, phase 1 the pushback around it.
iz, iy, ix = (a.ravel() for a in np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing="ij"))
x, y = 10.0 * (ix + 0.5), 10.0 * (iy + 0.5)
cx, cy = 10.0 * NX / 2, 10.0 * NY / 2
bench = NZ - 1 - iz  # 0 at the top
ring = np.maximum(np.abs(x - cx), np.abs(y - cy)) / 10.0 + bench
phase = np.where(ring < 4.0, 0, np.where(ring < 6.0, 1, -1)).astype(np.int32)
tonnes = model["columns"]["density"].ravel() * 1000.0
panel_kt = [tonnes[(phase == k) & (bench == b)].sum() / 1e3 for k in (0, 1) for b in range(NZ)]
print("panel kt, phase 0 then phase 1, top bench first:", np.round(panel_kt))

# The place of each block's bin in the mining order of its panel.
# Parallel advance to the east: strips 20 m wide across the advance direction.
azimuth = np.deg2rad(90.0)
along = x * np.sin(azimuth) + y * np.cos(azimuth)
parallel = np.floor((along - along.min()) / 20.0).astype(np.int64)
# Radial advance: square rings 10 m wide, outward from the pit centre.
radial = np.floor(np.maximum(np.abs(x - cx), np.abs(y - cy)) / 10.0).astype(np.int64)


def schedule(bin_sequence):
    return ms.schedule_phase_benches(
        phase,
        arcs,
        horizon,
        destinations,
        capacities,
        block_model=model,
        bin_sequence=bin_sequence,
        seed=1119,
    )


def check_sequence(period, bins):
    """Every panel: whole bins, a prefix of them mined, in one period or two consecutive ones."""
    split = 0
    for k in (0, 1):
        for b in range(NZ):
            inside = (phase == k) & (bench == b)
            order = np.unique(bins[inside])
            t = np.array([period[inside & (bins == v)].max() for v in order])
            assert all(np.ptp(period[inside & (bins == v)]) == 0 for v in order), "a bin is split"
            mined = int(np.sum(t >= 0))
            assert np.all(t[:mined] >= 0) and np.all(t[mined:] < 0), "the mined bins are no prefix"
            if mined == 0:
                continue
            assert np.all(np.diff(t[:mined]) >= 0) and t[mined - 1] - t[0] <= 1
            assert mined == len(order) or t[0] == T - 1, "a panel left unfinished before the last period"
            split += int(t[mined - 1] > t[0])
    return split


whole = schedule(None)
print(f"{'':>10} {'NPV k$':>8} {'LP bound k$':>12} {'mined kt':>9} {'panels split':>13}  method")
print(
    f"{'panels':>10} {whole.npv / 1e3:8.0f} {whole.lp_upper_bound / 1e3:12.0f} "
    f"{tonnes[whole.period >= 0].sum() / 1e3:9.0f} {'':>13}  {whole.method}"
)
results = {}
for name, bins in (("parallel", parallel), ("radial", radial)):
    res = schedule(bins)
    period = res.period
    split = check_sequence(period, bins)
    # Precedence between blocks, the capacities, the balance and the LP bound.
    i, j = arcs[:, 0], arcs[:, 1]
    mined = period[i] >= 0
    assert np.all(period[j][mined] >= 0) and np.all(period[j][mined] <= period[i][mined])
    table = res.period_table()
    assert np.all(table["mined_tonnes"] <= MINING * (1 + 1e-9))
    assert np.all(table["mill_tonnes"] <= MILLING * (1 + 1e-9))
    assert res.verify_balance() <= 1e-9
    assert res.npv <= res.lp_upper_bound * (1 + 1e-9)
    print(
        f"{name:>10} {res.npv / 1e3:8.0f} {res.lp_upper_bound / 1e3:12.0f} "
        f"{tonnes[period >= 0].sum() / 1e3:9.0f} {split:13d}  {res.method}"
    )
    results[name] = res

for name, res in results.items():
    print(f"{name} advance, period of each block on the top bench (north up, . stays):")
    top = res.period.reshape(NZ, NY, NX)[NZ - 1][::-1]
    for row in top:
        print(" ".join("." if t < 0 else str(t) for t in row))

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), constrained_layout=True)
    cmap = ListedColormap(["#e5e5e5", "#0072b2", "#56b4e9", "#009e73", "#e69f00", "#d55e00", "#cc79a7"])
    norm = BoundaryNorm(np.arange(-1.5, 5.6, 1.0), cmap.N)
    for ax, name in zip(axes, ("parallel", "radial"), strict=True):
        res = results[name]
        top = res.period.reshape(NZ, NY, NX)[NZ - 1][::-1]
        im = ax.imshow(top, cmap=cmap, norm=norm)
        ax.set_title(f"{name.capitalize()} advance (NPV {res.npv / 1e3:,.0f} k$)")
        ax.set_xlabel("east block index")
        ax.set_ylabel("north block index")
        for r in range(NY):
            for c in range(NX):
                tval = top[r, c]
                lbl = "." if tval < 0 else str(tval)
                ax.text(
                    c,
                    r,
                    lbl,
                    ha="center",
                    va="center",
                    color="white" if tval in (0, 2, 4) else "#1a1a1a",
                    fontsize=7.5,
                )
    cb = fig.colorbar(im, ax=axes, ticks=range(-1, 6), fraction=0.025, pad=0.03)
    cb.set_label("period (-1 unmined)")
    fig.savefig(HERE / "mining_direction_maps.png", dpi=150, bbox_inches="tight")
    plt.close("all")
except ImportError:
    pass
