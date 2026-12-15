"""Waste dump placement after a fixed pit schedule (Li, Topal and Ramazan, AASMP ch. 39).

Two pits send waste and growth medium (GM) out over six periods. A tailings wall must be built by
the end of period 1. The East dump rises in two lifts and the West dump in three, and the West dump
sits in a restriction zone in period 0. GM waits on a stockpile until the top East lift is full and
can take its cap. The script places the waste under three objectives and prints the haulage work.
"""

import minescheduling as ms
import numpy as np

T = 6
rng = np.random.default_rng(20261214)
# Mm3 loose per period: north waste, south waste, growth medium.
volume = np.vstack([rng.uniform(3.0, 5.0, T), rng.uniform(2.0, 4.0, T), [0.8, 0.6, 0.4, 0.0, 0.0, 0.0]])
names = ["TSF wall", "East L1", "East L2", "West L1", "West L2", "West L3", "GM pile", "GM cap"]
capacity = np.array([6.0, 10.0, 8.0, 10.0, 9.0, 8.0, 3.0, 1.8])
lifts = np.array([[1, 2], [3, 4], [4, 5], [2, 7]])
full_by = np.array([1, -1, -1, -1, -1, -1, -1, -1])
stockpile = np.arange(8) == 6

# Haul distance in km; each lift adds 0.3 km of ramp. The south pit opens a new exit in period 3.
distance = np.full((3, 8, T), np.nan)
north = [2.5, 1.5, 1.8, 3.0, 3.3, 3.6]
south = [2.0, 3.2, 3.5, 1.8, 2.1, 2.4]
distance[0, :6] = np.array(north)[:, None]
distance[1, :6] = np.array(south)[:, None]
distance[1, :6, 3:] -= 0.5
distance[:2, 3:6, 0] = np.nan  # restriction zone
distance[2, 6] = 1.0
rehandle = np.full((8, 8, T), np.nan)
rehandle[6, 7] = 2.2

runs = {}
for objective in ("work", "balance", "weighted"):
    runs[objective] = ms.schedule_waste_dumps(
        volume,
        capacity,
        distance,
        lifts=lifts,
        full_by=full_by,
        stockpile=stockpile,
        rehandle_distance=rehandle,
        objective=objective,
    )

print("objective   total work  total change  peak work  productivity  (Mm3 km, Mm3/km)")
for name, res in runs.items():
    print(
        f"{name:9s} {res.total_work:12.2f} {res.total_deviation:13.2f} "
        f"{res.work.max():10.2f} {res.productivity:13.2f}"
    )
print("haulage work by period:")
for name, res in runs.items():
    print(f"  {name:9s}", " ".join(f"{w:6.2f}" for w in res.work))
res = runs["weighted"]
print("weighted placement, Mm3 at the end of each period:")
for j, name in enumerate(names):
    print(f"  {name:8s} opens {res.open_period[j]}", " ".join(f"{c:z5.2f}" for c in res.content[j]))
print(f"GM rehandled to the cap: {res.rehandle[6, 7].sum():.2f} Mm3")
dumps = ~stockpile
print("all pit volume ends in a dump block:", bool(np.isclose(res.content[dumps, -1].sum(), volume.sum())))
print("every placement checks out:", all(r.verify() <= 1e-9 for r in runs.values()))
