# Mining direction inside the bench panels

This example schedules two nested phases of a seeded 12 x 12 x 4 block model over eight years,
with a mining limit of 140 kt and a mill limit of 70 kt a year. The top panel of each phase
holds more than 140 kt. `schedule_phase_benches` mines a panel in one period, so it leaves
the top panel of phase 0 in the ground, and every other panel waits for that one.

With `bin_sequence` a panel becomes a cluster of bins that the schedule mines in order, in one
period or in two consecutive ones. The script builds two sequences from the block centroids:

- a parallel advance to the east, in strips 20 m wide across the advance direction;
- a radial advance outward from the pit centre, in square rings 10 m wide.

Each is one integer per block: the place of the block's bin in the mining order of its panel.

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/11-mining-direction/mining_direction.py
```

## Output

```text
panel kt, phase 0 then phase 1, top bench first: [173.  97.  43.  11. 216. 173. 130.  86.]
             NPV k$  LP bound k$  mined kt  panels split  method
    panels        0         3292         0                exact
  parallel     2040         3292       859             5  exact
    radial     1617         3292       767             4  exact
parallel advance, period of each block on the top bench (north up, . stays):
3 3 3 3 3 3 3 3 4 4 4 4
3 3 3 3 3 3 3 3 4 4 4 4
3 3 0 0 0 0 0 0 1 1 4 4
3 3 0 0 0 0 0 0 1 1 4 4
3 3 0 0 0 0 0 0 1 1 4 4
3 3 0 0 0 0 0 0 1 1 4 4
3 3 0 0 0 0 0 0 1 1 4 4
3 3 0 0 0 0 0 0 1 1 4 4
3 3 0 0 0 0 0 0 1 1 4 4
3 3 0 0 0 0 0 0 1 1 4 4
3 3 3 3 3 3 3 3 4 4 4 4
3 3 3 3 3 3 3 3 4 4 4 4
radial advance, period of each block on the top bench (north up, . stays):
4 4 4 4 4 4 4 4 4 4 4 4
4 3 3 3 3 3 3 3 3 3 3 4
4 3 1 1 1 1 1 1 1 1 3 4
4 3 1 0 0 0 0 0 0 1 3 4
4 3 1 0 0 0 0 0 0 1 3 4
4 3 1 0 0 0 0 0 0 1 3 4
4 3 1 0 0 0 0 0 0 1 3 4
4 3 1 0 0 0 0 0 0 1 3 4
4 3 1 0 0 0 0 0 0 1 3 4
4 3 1 1 1 1 1 1 1 1 3 4
4 3 3 3 3 3 3 3 3 3 3 4
4 4 4 4 4 4 4 4 4 4 4 4
```

The panel schedule mines nothing. The parallel advance mines 859 kt for an NPV of 2,040 k$ and
splits five panels between two periods; the radial advance mines 767 kt for 1,617 k$ and
splits four. The LP bound is the same 3,292 k$ in the three runs. Most of the value lies in
the deep benches of phase 1, so the relaxation mines 15% of every panel a year, and that plan
is the same with or without a sequence.

The two maps show the top bench. Phase 0 is the inner square. In the parallel run its six
western columns go in period 0 and the two eastern ones in period 1, and the pushback follows
in periods 3 and 4, west before east. In the radial run each panel grows outward from the
centre.

The asserts check that no bin is split, that the mined bins of a panel are a prefix of its
sequence in one period or two consecutive ones, block precedence, both limits, the mass and
metal balance, and that the NPV stays under the LP bound. The guide page is
[Open-pit direct block scheduling and phases](../../guide/openpit-dbs.md).

![Top-bench extraction periods for parallel and radial mining advance](mining_direction_maps.png)

## The script

[Download mining_direction.py](mining_direction.py)

```python
--8<-- "examples/11-mining-direction/mining_direction.py"
```
