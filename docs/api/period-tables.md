# Reports and plots

`ms.summarize_period_schedule` builds the period report of any schedule and
`ms.activity_gantt_table` builds its Gantt rows. Read the
[Short-term scheduling and reports guide](../guide/shortterm-reports.md) for the column list.

::: minescheduling.summarize_period_schedule

::: minescheduling.PeriodReport

::: minescheduling.activity_gantt_table

## minescheduling.plot

`minescheduling.plot` is not imported by `import minescheduling`: write
`from minescheduling import plot`. Every function takes `ax=None`, returns `(fig, ax)` and
imports matplotlib only when called (`pip install "minescheduling[plot]"`).

::: minescheduling.plot
    options:
      show_root_heading: false
      heading_level: 3
      members_order: alphabetical
