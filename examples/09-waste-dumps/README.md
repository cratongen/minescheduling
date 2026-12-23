# Waste dump placement

This example places the waste of a fixed pit schedule in dump blocks over six periods. A north
pit and a south pit send waste, and the north pit also strips growth medium (GM). The blocks are a
tailings (TSF) wall that must be built by the end of period 1, an East dump of two lifts, a West
dump of three lifts, a GM stockpile, and a GM cap on top of the East dump. The West dump sits in a
restriction zone in period 0, and the south pit opens a shorter exit in period 3. Each lift up
adds 0.3 km of ramp.

`schedule_waste_dumps` solves the landform MIP of Li, Topal and Ramazan (AASMP ch. 39) three
times. `"work"` minimizes the total haulage work in Mm3 km, `"balance"` minimizes the change of
work between periods (the change in truck demand), and `"weighted"` adds the two. A lift opens
only after the lift below it is full at the end of the period before, and the GM stockpile must
end empty, so the GM cap opens only once East L2 is full.

The first table compares the objectives. The second lists the work of each period, and the
third the content of every block at the end of each period under `"weighted"`, with the first
period in which its lower lifts let it take material (-1: never).

Run it from a built clone ([Install](../../install.md)):

```sh
mise exec -- uv run --no-sync python examples/09-waste-dumps/waste_dumps.py
```

## Output

```text
objective   total work  total change  peak work  productivity  (Mm3 km, Mm3/km)
work             86.80         17.12      20.75         24.61
balance          93.01          6.30      20.75         23.36
weighted         89.13          7.87      20.75         24.16
haulage work by period:
  work       16.51  12.92  10.07  12.41  14.13  20.75
  balance    14.45  14.45  14.45  14.45  14.45  20.75
  weighted   13.97  13.43  13.43  13.43  14.13  20.75
weighted placement, Mm3 at the end of each period:
  TSF wall opens 0  3.46  6.00  6.00  6.00  6.00  6.00
  East L1  opens 0  4.17  8.32 10.00 10.00 10.00 10.00
  East L2  opens 3  0.00  0.00  0.00  1.70  8.00  8.00
  West L1  opens 0  0.00  0.66  5.01 10.00 10.00 10.00
  West L2  opens 4  0.00  0.00  0.00  0.00  0.11  6.49
  West L3  opens -1  0.00  0.00  0.00  0.00  0.00  0.00
  GM pile  opens 0  0.80  1.40  1.80  1.80  1.80  0.00
  GM cap   opens 5  0.00  0.00  0.00  0.00  0.00  1.80
GM rehandled to the cap: 1.80 Mm3
all pit volume ends in a dump block: True
every placement checks out: True
```

`"balance"` holds the work flat through period 4 at the cost of 6.21 Mm3 km more haulage than
`"work"`, and `"weighted"` gives up part of that flatness for 3.88 Mm3 km less work. Period 5
peaks in all three runs: the GM cap opens only then, and the 1.80 Mm3 rehandle adds 3.96 Mm3 km
to the waste haul. West L3 never opens because West L2 never fills. The guide page is
[Open-pit direct block scheduling and phases](../../guide/openpit-dbs.md).

![Period haulage work across objectives and cumulative dump lift content](waste_dump_work.png)

## The script

[Download waste_dumps.py](waste_dumps.py)

```python
--8<-- "examples/09-waste-dumps/waste_dumps.py"
```
