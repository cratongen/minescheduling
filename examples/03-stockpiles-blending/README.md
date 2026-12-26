# Cut-off, stockpiles and blending

Run Lane's three-capacity cut-off optimization on the 5-stage Cordillera porphyry reserve
(`ms.datasets.porphyry_cu_au`), compute optimal DP stockpile grade-bin edges, and route the 3D
porphyry pit over 6 years through a 3-bin low-grade stockpile under a `180 ppm` concentrator
arsenic cap.

Run this script from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/03-stockpiles-blending/stockpiles_blending.py
```

## Output

```text
LaneCutoffSchedule(200 steps, npv_dp=2.30342e+09, npv_lane_fixed_point=2.24706e+09, npv_breakeven=1.93939e+09)
DP cut-off (% Cu), first 5 steps: [0.408 0.408 0.408 0.408 0.408]
Lane cut-off (% Cu), first 5 steps: [0.422 0.422 0.422 0.422 0.422]
DP NPV $2,303.4M vs Lane $2,247.1M vs breakeven $1,939.4M; mine life 11.11 yr
DP bin edges (% Cu): [0.182 0.255 0.36  0.45 ] proxy 2.23 vs quantile 2.46
StockpileScheduleResult(600 blocks over 6 periods, v_bin=6.30563e+08, v_true_of_binned_plan=6.30906e+08, method='lp_toposort')
V_bin $630.6M <= V_true $630.9M <= V_bin + dV $633.1M; V_mix $630.9M <= $765.5M; LP bound $875.5M
  period  mined_tonnes  ...  low_grade_closing_tonnes  mill_arsenic_ppm_grade
0     P1    21872160.0  ...                       0.0                   180.0
1     P2    21832200.0  ...                       0.0                   180.0
2     P3    21891600.0  ...                  504179.4                   180.0
3     P4    21749040.0  ...                       0.0                   165.7
4     P5    20637720.0  ...                       0.0                   180.0
5     P6           0.0  ...                       0.0                     NaN

[6 rows x 6 columns]
```

Exact dynamic programming lifts cut-off policy NPV by `+$364.0M` over static breakeven. The
3-bin stockpile holds mill feed within the `180 ppm` arsenic cap and certifies
`V_bin <= V_true <= V_bin + dV` within `0.4%`. Read the
[Cut-off policy, stockpiles and blending guide](../../guide/stockpiles-blending.md) for the
binning bounds and solver formulation.

![Cordillera porphyry Lane cut-off trajectory](lane_cutoffs.png)

![Mill feed routing, stockpile reclaim, and arsenic compliance](stockpile_blend.png)

## The script

[Download stockpiles_blending.py](stockpiles_blending.py)

```python
--8<-- "examples/03-stockpiles-blending/stockpiles_blending.py"
```
