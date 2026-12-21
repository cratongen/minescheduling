"""Matplotlib plots of period reports and activity schedules; needs ``minescheduling[plot]``."""

from __future__ import annotations

from typing import Any

import numpy as np

from minescheduling.errors import InvalidInput


def _axes(ax: Any) -> tuple[Any, Any]:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("minescheduling.plot needs matplotlib: pip install 'minescheduling[plot]'") from exc
    return plt.subplots() if ax is None else (ax.figure, ax)


def _report(report: Any) -> Any:
    from minescheduling._report import PeriodReport, summarize_period_schedule

    return report if isinstance(report, PeriodReport) else summarize_period_schedule(report)


def _finish(ax: Any, x: np.ndarray, labels: Any, ylabel: str, *, legend: Any = True) -> None:
    ax.set_xticks(x, labels)
    ax.set_xlabel("period")
    ax.set_ylabel(ylabel)
    if legend is True:
        ax.legend()
    elif legend:
        ax.legend(loc=legend)


def plot_period_tonnage_grade(
    report: Any, *, grade_attribute: str | None = None, ax: Any = None
) -> tuple[Any, Any]:
    """Stacked bars of tonnes per destination and stockpile inflow, with a head-grade line.

    Parameters
    ----------
    report
        A :class:`PeriodReport`, or a schedule that :func:`summarize_period_schedule` reads.
    grade_attribute
        The attribute whose head grade (the first ``<dest>_<attr>_grade`` column) goes on a
        second axis. None draws the first grade column, if any.
    ax
        Axes to draw on; None makes a new figure.

    Returns
    -------
    (Figure, Axes)
    """
    rep = _report(report)
    fig, ax = _axes(ax)
    names, labels = list(rep.column_names), rep.labels
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    stacks = [
        c
        for c in names
        if c.endswith("_tonnes")
        and c not in ("mined_tonnes", "ore_mined_tonnes", "waste_mined_tonnes")
        and "_bin" not in c
        and not c.endswith(("_reclaim_tonnes", "_closing_tonnes"))
    ]
    for c in stacks:
        v = np.asarray(rep[c])
        ax.bar(x, v, bottom=bottom, label=c.removesuffix("_tonnes"))
        bottom = bottom + v
    grades = [c for c in names if c.endswith("_grade")]
    if grade_attribute is not None:
        grades = [c for c in grades if c.endswith(f"_{grade_attribute}_grade")]
        if not grades:
            raise InvalidInput(f"the report has no head-grade column for {grade_attribute!r}")
    if grades:
        ax2 = ax.twinx()
        ax2.plot(x, np.asarray(rep[grades[0]]), color="black", marker="o", label=grades[0])
        ax2.set_ylabel(grades[0])
    _finish(ax, x, labels, "tonnes", legend="upper left" if stacks else False)
    return fig, ax


def plot_stockpile_inventory(
    report: Any, *, stockpile_name: str | None = None, by_bin: bool = True, ax: Any = None
) -> tuple[Any, Any]:
    """Closing inventory per stockpile (or per grade bin) by period.

    Parameters
    ----------
    report
        A :class:`PeriodReport` or a schedule with stockpiles.
    stockpile_name
        Draw only this stockpile; None draws them all.
    by_bin
        One line per grade bin; False draws one line per stockpile.
    ax
        Axes to draw on; None makes a new figure.

    Returns
    -------
    (Figure, Axes)
    """
    rep = _report(report)
    fig, ax = _axes(ax)
    cols = [c for c in rep.column_names if c.endswith("_closing_tonnes") and (("_bin" in c) == by_bin)]
    if stockpile_name is not None:
        cols = [c for c in cols if c.startswith(f"{stockpile_name}_")]
        if not cols:
            raise InvalidInput(f"the report has no stockpile named {stockpile_name!r}")
    x = np.arange(len(rep.labels))
    for c in cols:
        ax.plot(x, np.asarray(rep[c]), marker="o", label=c.removesuffix("_closing_tonnes"))
    _finish(ax, x, rep.labels, "closing tonnes", legend=bool(cols))
    return fig, ax


def plot_cumulative_npv(report: Any, *, show_lp_bound: bool = True, ax: Any = None) -> tuple[Any, Any]:
    """Cumulative discounted cash flow by period, the P10 to P90 band when the report has it,
    and the LP upper bound as a dashed line.

    Parameters
    ----------
    report
        A :class:`PeriodReport` or a schedule.
    show_lp_bound
        Draw the LP upper bound when the report has one.
    ax
        Axes to draw on; None makes a new figure.

    Returns
    -------
    (Figure, Axes)
    """
    rep = _report(report)
    fig, ax = _axes(ax)
    x = np.arange(len(rep.labels))
    ax.plot(x, np.asarray(rep["cumulative_npv"]), marker="o", label="cumulative NPV")
    if {"cumulative_npv_p10", "cumulative_npv_p90"} <= set(rep.column_names):
        ax.fill_between(
            x,
            np.asarray(rep["cumulative_npv_p10"]),
            np.asarray(rep["cumulative_npv_p90"]),
            alpha=0.3,
            label="P10 to P90",
        )
    bound = np.asarray(rep["lp_upper_bound"])
    if show_lp_bound and len(bound) and np.isfinite(bound[0]):
        ax.axhline(float(bound[0]), linestyle="--", color="grey", label="LP upper bound")
    _finish(ax, x, rep.labels, "discounted cash flow")
    return fig, ax


def plot_underground_gantt(ug_schedule: Any, *, level_filter: Any = None, ax: Any = None) -> tuple[Any, Any]:
    """One horizontal bar per scheduled activity, coloured by kind, grouped by level.

    Parameters
    ----------
    ug_schedule
        A schedule that :func:`activity_gantt_table` reads, or its table.
    level_filter
        Levels to draw; None draws every level.
    ax
        Axes to draw on; None makes a new figure.

    Returns
    -------
    (Figure, Axes)
    """
    from minescheduling._containers import Table
    from minescheduling._report import activity_gantt_table

    table = ug_schedule if isinstance(ug_schedule, Table) else activity_gantt_table(ug_schedule)
    fig, ax = _axes(ax)
    start, finish, kind, level = (np.asarray(table[c]) for c in ("start", "finish", "kind", "level"))
    colours = {k: f"C{i % 10}" for i, k in enumerate(dict.fromkeys(kind.tolist()))}
    if level_filter is not None:
        keep = np.isin(level, np.asarray(list(level_filter)))
        start, finish, kind, level = start[keep], finish[keep], kind[keep], level[keep]
    seen: set[str] = set()
    for row in range(len(start)):
        k = str(kind[row])
        ax.barh(
            row,
            finish[row] - start[row] + 1,
            left=start[row],
            color=colours[k],
            label=None if k in seen else k,
        )
        seen.add(k)
    ax.set_yticks(np.arange(len(start)), [f"L{lv} {k}" for lv, k in zip(level, kind, strict=True)])
    ax.invert_yaxis()
    ax.set_xlabel("period")
    if seen:
        ax.legend()
    return fig, ax


__all__ = [
    "plot_cumulative_npv",
    "plot_period_tonnage_grade",
    "plot_stockpile_inventory",
    "plot_underground_gantt",
]
