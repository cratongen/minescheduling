# TopoSort variants and the destination pass

This example rounds one LP relaxation in several ways and compares what each rounding is
worth. The pit is a seeded section of 240 blocks with two barren benches over the ore, a mill
and a waste dump, over eight years. The mining limit lets the horizon move 90% of the rock
and the mill limit lets it treat 80% of the ore.

`schedule_openpit_stockpiles_blending` solves the joint LP over extraction and routing,
rounds its fractions to periods, and lets a routing LP pick the destinations for those
periods. With `toposort_variants` the periods also come from the TopoSort variants of Rudge,
Hill, Place and Poblete (Strategic Mine Planning 2026, pp. 485-488). The script runs:

- the thresholds alone, which is the default;
- each of the 14 rows of the source's Table 3 alone, with `alpha_points=()`;
- the portfolio of thresholds and variants, which keeps the best routing LP;
- one variant written as a mapping, with the Middle weighting and a guide capacity;
- the block schedule `schedule_openpit_dbs` without and with the 14 variants.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/12-toposort-variants/toposort_variants.py
```

## Output

```text
240 blocks, 102 of ore, mining 72.9 kt and mill 27.5 kt a period
LP bound 1,702 k$
  periods from  value k$  gap %  blocks mined
    thresholds     1,165   31.5           210
     variant 1     1,044   38.7           132
     variant 2     1,073   37.0           133
     variant 3     1,194   29.9           188
     variant 4     1,204   29.3           144
     variant 5     1,153   32.3           138
     variant 6     1,194   29.9           188
     variant 7     1,177   30.9           178
     variant 8     1,404   17.5           171
     variant 9     1,340   21.3           166
    variant 10     1,256   26.2           153
    variant 11     1,273   25.2           153
    variant 12     1,173   31.1           138
    variant 13     1,326   22.1           186
    variant 14     1,335   21.5           212
     portfolio     1,404   17.5           171
winner: toposort_variant, variant 8
 middle, guide     1,008   40.7           123
block schedule with  0 variants: NPV 1,408 k$, LP bound 1,615 k$, gap 12.8%
block schedule with 14 variants: NPV 1,430 k$, LP bound 1,615 k$, gap 11.4%
```

The thresholds leave 31.5% between the plan and the LP bound. Variant 1, the regular
TopoSort, leaves 38.7% and mines 132 blocks, because it starts no block before the period the
LP expects it in. Variant 8 wins at 17.5%. It takes the first period
in which the LP mines a block, breaks ties with the Ore First order, and stops a period once
the mill is full. The portfolio returns that plan and names it: `toposort_variant` is the
place of the winner in the list you passed, here 7 for row 8.

Variants 3 and 6 give the same plan. Row 3 sends a block the mill refuses to another
destination, and this library counts such a block against the mining limit alone. Row 3
then places the blocks where the extraction-only row 6 does, on this pit and on any other.

The block schedule works under a different bound, 1,615 k$ against 1,702 k$, because it
fixes every block at its best destination before the LP. Its local search runs after the
rounding. With the 14 variants in the rounding the NPV goes from 1,408 k$ to 1,430 k$ on this
pit; on another pit it can go down, since the search starts from another schedule.

The asserts check precedence, both limits, the mass and metal balance, that no value passes
its LP bound, and that the portfolio is at least as good as the thresholds and as each
variant alone. The guide pages are
[Open-pit direct block scheduling and phases](../../guide/openpit-dbs.md#toposort-variants)
and [Stockpiles and blending](../../guide/stockpiles-blending.md).

![Schedule values across thresholds, all 14 TopoSort variants, and the winning portfolio](toposort_variants.png)

## The script

[Download toposort_variants.py](toposort_variants.py)

```python
--8<-- "examples/12-toposort-variants/toposort_variants.py"
```
