# Cut-off, stockpiles and blending

This example runs the three tools of the stockpile area. It finds the cut-off policy of a
five-stage reserve under Lane's three capacities, picks stockpile bin edges for 200 parcels, and
routes a seeded pit section through a four-bin low-grade stockpile with an arsenic limit of
200 ppm at the mill, then runs the successive-LP mixing pass. The asserts check the DP against
Lane's fixed point and breakeven, the bin edges against equal-tonnage bins, the value chain
`V_bin <= V_true <= V_bin + dV`, precedence, capacities, the arsenic limit at true mixed
grades, and the balances.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/03-stockpiles-blending/stockpiles_blending.py
```

## Output

```text
LaneCutoffSchedule(200 steps, npv_dp=4377.35, npv_lane_fixed_point=4375.61, npv_breakeven=4166.88)
DP cut-off, first 5 steps: [1.428 1.428 1.428 1.428 1.428]
Lane cut-off, first 5 steps: [0.895 0.893 0.891 0.889 0.888]
mine life 20.31 years over 200 open steps
DP edges [0.111 0.59  1.219 2.524 6.476] proxy 33,816 vs quantile 80,478
StockpileScheduleResult(70 blocks over 5 periods, v_bin=636334, v_true_of_binned_plan=637703, method='lp_toposort')
V_bin 636,334 <= V_true 637,703 <= V_bin + dV 671,245; V_mix 646,235 <= 789,338; LP bound 766,061
                      period: ['P1' 'P2' 'P3' 'P4' 'P5']
                mined_tonnes: [29700. 29700. 24300. 29700. 29700.]
          mill_direct_tonnes: [ 5400. 10800. 12000.  5400. 10800.]
         mill_reclaim_tonnes: [   0.    0.    0. 6600. 1200.]
      mill_arsenic_ppm_grade: [147.51 122.31 151.4  173.62 192.18]
               mill_cu_grade: [0.75 0.69 1.41 1.06 0.89]
         waste_direct_tonnes: [24300. 18900.  4500. 24300. 18900.]
     low_grade_inflow_tonnes: [   0.    0. 7800.    0.    0.]
    low_grade_reclaim_tonnes: [   0.    0.    0. 6600. 1200.]
    low_grade_closing_tonnes: [   0.    0. 7800. 1200.    0.]
                   cash_flow: [ 18697.97  71704.13 400464.51 238203.23 171369.13]
        discounted_cash_flow: [ 16998.16  59259.61 300874.92 162696.01 106406.75]
```

The stockpile takes 7800 t in the third year and the mill reclaims it over the next two. The
mixing pass raises the value from 637 703 to 646 235. The guide pages are
[Cut-off policy](../../guide/cutoff-policy.md) and
[Stockpiles and blending](../../guide/stockpiles-blending.md).

## The script

[Download stockpiles_blending.py](stockpiles_blending.py)

```python
--8<-- "examples/03-stockpiles-blending/stockpiles_blending.py"
```
