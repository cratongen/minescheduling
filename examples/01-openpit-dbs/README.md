# Open-pit DBS and phases

Schedule the 3D Cordillera Cu-Au porphyry
(`ms.datasets.porphyry_cu_au(scale="compact", n_periods=8)`, 14 x 14 x 8 blocks beneath 3D
terrain) over eight years with a flotation mill, heap leach, and waste dump under an `18 Mt/yr`
mining cap and `8.5 Mt/yr` milling cap. Cut the schedule into width-enforced pushback phases,
tighten the phase-bench LP with capacity probing and Diamond cuts, and benchmark the designed
phases against nested period shells.

Run this script from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/01-openpit-dbs/openpit_dbs.py
```

## Output

```text
OpenPitScheduleResult(1270/1568 blocks mined over 8 periods, npv=1.16149e+09, lp_upper_bound=1.16561e+09, method='heuristic')
LP upper bound $1,165.61M, schedule NPV $1,161.49M, gap 0.35%
                period (Mt/M$): ['P1' 'P2' 'P3' 'P4' 'P5' 'P6' 'P7' 'P8']
          mined_tonnes (Mt/M$): [17.97 17.94 17.95 17.93 17.98 17.99 17.97  8.52]
           mill_tonnes (Mt/M$): [4.96 6.78 6.2  4.91 4.8  3.64 2.86 0.3 ]
          leach_tonnes (Mt/M$): [1.31 1.27 3.56 6.77 4.74 7.69 6.78 5.71]
          waste_tonnes (Mt/M$): [11.7   9.89  8.18  6.24  8.44  6.67  8.33  2.51]
  discounted_cash_flow (Mt/M$): [378.06 256.   178.32 140.77 111.88  64.07  28.08   4.3 ]
PhaseDesignResult(6 phases, width loss 0 t) phase tonnes (Mt) [18.8, 19.2, 30.8, 23.4, 16.9, 25.0]
V_SD undesigned $1,063.6M, at K - 1, K + 1 [1053.4, None]
OpenPitScheduleResult(1099/1568 blocks mined over 8 periods, npv=1.0636e+09, lp_upper_bound=1.0636e+09, method='exact')
PhaseBenchmarkResult(v_sd=1.04033e+09, v_ns=1.16149e+09, v_lp_design=1.07506e+09, design_effect=-9.05465e+07)
V_NS $1,161.5M under V_LP on the shells $1,165.6M
```

The 3D direct block schedule sits within `0.35%` of its global Bienstock-Zuckerberg LP upper
bound (`$1,161.49M` vs `$1,165.61M`). Cutting 6 precedence-closed pushback phases at `48 m`
width incurs zero width loss and solves to exact phase-bench optimality (`$1,063.6M`). Read the
[Open-pit DBS and phases guide](../../guide/openpit-dbs.md) for the model and solver details.

![Vertical E-W section of 3D block extraction periods and pushback phases](pit_section.png)

![Period tonnes by destination and cumulative NPV against the LP upper bound](tonnage_npv.png)

## The script

[Download openpit_dbs.py](openpit_dbs.py)

```python
--8<-- "examples/01-openpit-dbs/openpit_dbs.py"
```
