# Restricted MILPs under a head-grade floor, and tighter LP bounds

This example schedules under a head-grade floor at the mill, where rounding the LP can leave
a period without the blocks that make the grade. It has three parts.

**Five clusters.** A, B and C lie on top, E lies under the three, and D lies beside them. The
mine moves 2,500 t a year. The mill wants 1,000 t or more in each of the first two years, at
3% sulphur or more. A, B and C hold 2% sulphur, E holds 6%, and D holds 8% with no copper.
The case has the structure of Fig 6 of Rudge, Hill, Place and Poblete (Strategic Mine
Planning 2026, p. 490) with numbers of our own. The LP mines five eighths of A, B, C and E in
year 1, which blends to 3%, and leaves D in the ground. No integer schedule can do that: E
needs the three clusters above it, and the four weigh 4,000 t.

**A bench model.** A seeded section of 180 blocks is cut into 10 phases of 6 benches, and
each of the 60 panels is one unit at its mean grade. The mill takes half of the rock, wants
0.6% copper or more at the head, and a stockpile of two bins stands beside it.

**Phase benches.** `schedule_phase_benches` schedules the same phases with each block at its
best destination, plain, with `capacity_probing`, and with `diamond_cuts` on top.

`restricted_milp` on `schedule_openpit_stockpiles_blending` takes the joint LP over extraction
and routing, makes the extraction binary, cuts the model down with the LP solution, and
gives it to branch and bound:

- `"time_window"` keeps a block between the first period of its LP share and the period
  that completes it. Destinations stay free.
- `"one_dest"` fixes the split of each block across the destinations to the split the LP
  gave it. Periods stay free.
- `"waste_dest"` and `"stockpile_dest"` are `"one_dest"` where any part of a block may go to
  waste, or to a stockpile, instead.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/13-restricted-milp/restricted_milp.py
```

## Output

```text
five clusters
     thresholds: no schedule
       one_dest: no schedule
     waste_dest: no schedule
 stockpile_dest: no schedule
    time_window: value 130,595 $, LP bound 140,496 $
                 year 1: mines A B D, mills 2,400 t at 3.0% S
                 year 2: mines C E, mills 2,000 t at 4.0% S
60 panels of 8.1 kt, LP bound 2,266 k$
   periods from  value k$  gap %  panels mined  MILP
     thresholds     1,643   27.5            56
       one_dest     1,908   15.8            54  optimal
     waste_dest     2,129    6.0            56  optimal
 stockpile_dest     2,129    6.0            56  optimal
    time_window     2,129    6.0            56  optimal
  phase benches    NPV k$  LP bound k$  gap %  method
          plain     2,109        2,448   13.9  exact
        probing     2,109        2,195    3.9  exact
       and cuts     2,109        2,168    2.7  exact
```

On the five clusters the thresholds find no schedule. They round the extraction first, and D
is in none of their candidates, so year 1 has no feed at grade. The three 1-Dest models fix
D at the destination that pays best for it alone, the waste dump, and fail the same way.
Time windowing leaves D free because the LP never mined it. Its MILP mines A, B and D in
year 1 and mills 400 t of D with the two clusters, which makes 3.0% sulphur. The test
`python/tests/test_l22_restricted_milp.py` routes every assignment of the five clusters to
periods and finds no better plan.

On the bench model every MILP ends `optimal` and beats the thresholds, which leave 24.2%
between the plan and the LP bound. `"one_dest"` leaves 15.8%: it holds each panel to the
split the LP gave it, and the LP splits panels that an integer schedule mines whole. The
three models with a free sink reach 6.0%. The routing LP of a MILP's periods joins the
thresholds as one more candidate, so the value with `restricted_milp` does not fall below
the value without it.

The phase-bench schedule is the proven optimum in the three runs, 2,109 k$. The LP bound
goes from 2,448 k$ to 2,195 k$ with probing and to 2,168 k$ with the Diamond cuts, so the
relaxation alone leaves 2.7% in place of 13.9%. Probing closes to a panel the periods by
which the limits cannot take the panels it needs. A Diamond cut says that a panel mined by
year `t` needs a panel above it mined by an earlier year, when the limits of the years
between cannot take the panels that lie between the two.

The asserts check precedence, the limits, the head-grade floor, the mass and metal balance,
that no value passes its LP bound, and that each option tightens the bound or keeps it.
Time and memory of the MILPs and of the cuts: not measured. The guide pages are
[Stockpiles and blending](../../guide/stockpiles-blending.md#restricted-milps) and
[Open-pit direct block scheduling and phases](../../guide/openpit-dbs.md#capacity-probing-and-diamond-cuts).

![Restricted MILP comparison on the bench model and LP bound tightening on phase benches](restricted_milp_bounds.png)

## The script

[Download restricted_milp.py](restricted_milp.py)

```python
--8<-- "examples/13-restricted-milp/restricted_milp.py"
```
