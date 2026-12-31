"""Finite-grid decisions for numerical simulations, not physical robot trials.

Each metric defines its own 95% simultaneous family across all supplied cells
and topologies. Clopper-Pearson assumes independent Bernoulli repetitions
within a cell. Seeds may be shared across cells. Unknown episodes remain in n.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from functools import lru_cache
from html import escape
from numbers import Integral
from pathlib import Path

METRICS = ("cpg", "gait", "joint")
CRITERIA = ("empirical", "cp")
TARGET = 0.95
SCOPE = "simulation_only_no_physical_robot_inference"


def policies(grid, passed):
    """Return (D, C) for the coordinatewise order restricted to this grid.

    D is the smallest downward-closed superset of passed. C is the largest
    downward-closed subset. Neither policy invents untested coordinates.
    """
    grid, passed = set(grid), set(passed)
    if not passed <= grid:
        raise ValueError("passed must be a subset of grid")
    other = grid - passed
    c = {(h, g) for h, g in passed if not any(a <= h and b <= g for a, b in other)}
    d = passed | {(h, g) for h, g in other if any(a >= h and b >= g for a, b in passed)}
    return d, c


@lru_cache(maxsize=4096)
def cp_lower(k: int, n: int, alpha: float) -> float:
    """One-sided exact binomial lower limit, solving P_p(X >= k) = alpha."""
    if not (0 <= k <= n and n > 0 and 0 < alpha < 1):
        raise ValueError("need 0 <= k <= n, n > 0, and 0 < alpha < 1")
    if k == 0:
        return 0.0
    if k == n:
        return alpha ** (1.0 / n)
    # Direct upper tail avoids cancellation near small adjusted alpha.
    indices = range(k, n + 1)
    const = math.lgamma(n + 1)
    terms = [(i, const - math.lgamma(i + 1) - math.lgamma(n - i + 1)) for i in indices]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        if p == lo or p == hi:
            break
        a, b = math.log(p), math.log1p(-p)
        tail = math.fsum(math.exp(c + i * a + (n - i) * b) for i, c in terms)
        if tail < alpha:
            lo = p
        else:
            hi = p
    return (lo + hi) / 2


def _group(rows):
    groups = defaultdict(dict)
    for row in rows:
        name = row["topology"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("expected a nonempty topology name")
        xy = float(row["h_ms"]), float(row["g_ms"])
        if not all(math.isfinite(x) and x > 0 for x in xy):
            raise ValueError(f"{name}: invalid h_ms or g_ms")
        if xy in groups[name]:
            raise ValueError(f"{name}: duplicate cell {xy}")
        n = row["n"]
        for metric in METRICS:
            k, u = row[metric + "_pass"], row[metric + "_unknown"]
            if not all(isinstance(x, Integral) and not isinstance(x, bool) for x in (n, k, u)):
                raise ValueError(f"{name} {xy}: integer counts required for {metric}")
            if n <= 0 or min(k, u) < 0 or k + u > n:
                raise ValueError(f"{name} {xy}: invalid counts for {metric}")
        groups[name][xy] = row
    if not groups:
        raise ValueError("no cells supplied")
    return groups


def _ratio(num, den):
    return num / den if den else ""


def _cell(name, xy, row, metric, criterion, family_size):
    n, k, u = (int(row[key]) for key in ("n", metric + "_pass", metric + "_unknown"))
    alpha = 0.05 / family_size
    low = cp_lower(k, n, alpha)
    # The optimistic bound diagnoses ambiguity only. It never grants acceptance.
    high_if_known = cp_lower(k + u, n, alpha)
    empirical = criterion == "empirical"
    passed = 20 * k >= 19 * n if empirical else low >= TARGET
    could_pass = 20 * (k + u) >= 19 * n if empirical else high_if_known >= TARGET
    if passed:
        status = "accepted"
    elif u == n or (u and could_pass):
        status = "unresolved"
    elif 20 * (k + u) < 19 * n:
        status = "below_target"
    else:
        status = "insufficient_evidence"
    return dict(topology=name, metric=metric, criterion=criterion, h_ms=xy[0], g_ms=xy[1],
                n=n, passed=k, failed=n - k - u, unknown=u, observed=k / n,
                possible_max=(k + u) / n, cp_lower=low, family_cells=family_size, alpha_per_cell=alpha,
                cp_feasible=int(cp_lower(n, n, alpha) >= TARGET), status=status, accepted=int(passed),
                scope=SCOPE)


def _write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def write_maps(rows, directory, *, neural_only=False):
    """Write map_cells.csv, map_summary.csv and maps.svg from the full planned grid.

    Supply a row for every planned cell, even if all its n outcomes are
    unknown. n is the planned number of repetitions, not the available count.
    Empty fractions in the summary denote zero denominators. Extra admissions
    are relative to the selected criterion, not necessarily proven failures.
    """
    metrics = ('cpg',) if neural_only else METRICS
    groups = _group(rows)
    family = sum(map(len, groups.values()))
    cells, summaries, panels = [], [], {}
    for name in sorted(groups):
        grid = groups[name]
        for criterion in CRITERIA:
            for metric in metrics:
                series = {xy: _cell(name, xy, grid[xy], metric, criterion, family) for xy in sorted(grid)}
                passed = {xy for xy, v in series.items() if v["accepted"]}
                d, c = policies(grid, passed)
                extra, lost = d - passed, passed - c
                for xy, cell in series.items():
                    cell.update(in_D=int(xy in d), in_C=int(xy in c), extra=int(xy in extra),
                                lost=int(xy in lost))
                summaries.append(dict(
                    topology=name, metric=metric, criterion=criterion, cells=len(series), family_cells=family,
                    alpha_per_cell=0.05 / family, accepted=len(passed), D=len(d), C=len(c),
                    extra=len(extra), extra_fraction=_ratio(len(extra), len(d)),
                    lost=len(lost), lost_fraction=_ratio(len(lost), len(passed)),
                    unresolved=sum(v["status"] == "unresolved" for v in series.values()),
                    below_target=sum(v["status"] == "below_target" for v in series.values()),
                    insufficient_evidence=sum(v["status"] == "insufficient_evidence" for v in series.values()),
                    extra_unresolved=sum(series[xy]["status"] == "unresolved" for xy in extra),
                    extra_below_target=sum(series[xy]["status"] == "below_target" for xy in extra),
                    extra_insufficient_evidence=sum(series[xy]["status"] == "insufficient_evidence" for xy in extra),
                    unknown_episodes=sum(v["unknown"] for v in series.values()),
                    cp_feasible_cells=sum(v["cp_feasible"] for v in series.values()), scope=SCOPE,
                ))
                cells.extend(series.values())
                panels[name, criterion, metric] = series
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    _write_csv(directory / "map_cells.csv", cells)
    _write_csv(directory / "map_summary.csv", summaries)
    _svg(directory / "maps.svg", groups, panels, family, metrics)


def _svg(path, groups, panels, family, metrics):
    """Draw categorical heatmaps. Uncertainty, policy flags and counts stay separate."""
    palette = {
        "accepted": ("#137361", "Accepted"),
        "below_target": ("#9b3c2b", "Below target even if unknowns pass"),
        "unresolved": ("#4e6378", "Unresolved"),
        "insufficient_evidence": ("#845900", "Insufficient CP evidence"),
    }
    hs = sorted({h for grid in groups.values() for h, _ in grid}, reverse=True)
    gs = sorted({g for grid in groups.values() for _, g in grid})
    dx = max(61, 8 * max(len(f"{g:g}") for g in gs) + 10)
    dy = 36
    pw, ph = max(412, 96 + dx * len(gs)), 107 + dy * len(hs)
    neural_only = len(metrics) == 1
    if neural_only:
        pw = max(626, pw)
    dx = min(142, (pw-96)//len(gs))
    width = (2 if neural_only else 3) * pw + 40
    height = 170 + len(groups) * ((1 if neural_only else 2) * ph + 56)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" font-family="DejaVu Sans, sans-serif" fill="#192d43">',
           '<title>Simulation results only. No inference about a physical robot.</title>',
           '<rect width="100%" height="100%" fill="white"/>']

    def label(x, y, value, size=13, anchor="start", color="#192d43", bold=False):
        weight = "bold" if bold else "normal"
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" '
                   f'font-size="{size}" fill="{color}">{escape(str(value))}</text>')

    label(22, 32, "CPG rhythm preservation   /   neural simulation only" if neural_only
          else "Rhythm and gait preservation   /   simulation only", 22, bold=True)
    label(22, 58, f"No inference about a physical robot. Target 95%. One-sided Clopper–Pearson (CP) "
                  f"with Bonferroni correction across {family} cells per metric.", 14)
    for x, (color, caption) in zip((22, 185, 516, 703), palette.values()):
        out.append(f'<rect x="{x}" y="78" width="17" height="17" fill="{color}"/>')
        label(x + 24, 92, caption)
    label(990, 92, "Blank = outside the supplied grid")
    label(22, 121, "Values show observed or CP percentages as labelled. ? marks unknown episodes included in the denominator. "
                   "+ marks extra admissions in D. − marks losses in C.", 14)
    label(22, 145, "D admits all smaller tested pairs below an accepted pair. C requires all smaller tested pairs to pass. "
                   "Both comparisons use h and g together.", 14)
    y = 172
    for name in sorted(groups):
        label(22, y + 16, name, 19, bold=True)
        y += 38
        for criterion in CRITERIA:
            for col, metric in enumerate(metrics):
                x = 89 + (CRITERIA.index(criterion) if neural_only else col) * pw + (pw-96-len(gs)*dx)//2
                series = panels[name, criterion, metric]
                rule = "Observed" if criterion == "empirical" else "CP lower bound"
                label(x, y + 16, f"{metric.upper()}   ·   {rule}", 15, bold=True)
                label(x - 68, y + 42, "h (ms)", 12)
                for i, h in enumerate(hs):
                    top = y + 49 + dy * i
                    label(x - 8, top + 22, f"{h:g}", 12, "end")
                    for j, g in enumerate(gs):
                        item = series.get((h, g))
                        if item is None:
                            continue
                        left = x + j * dx
                        color = palette[item["status"]][0]
                        tip = (f'h={h:g} g={g:g} ms | pass {item["passed"]} | fail {item["failed"]} | '
                               f'unknown {item["unknown"]} | CP lower {item["cp_lower"]:.5f}')
                        out.append(f'<g><title>{tip}</title><rect x="{left}" y="{top}" width="{dx-2}" '
                                   f'height="{dy-2}" rx="3" fill="{color}"/>')
                        flag = "+" if item["extra"] else "−" if item["lost"] else ""
                        value = f'{100 * item["observed"]:.1f}' if item["passed"] != item["n"] else "100"
                        if criterion == "cp":
                            value = f'{100 * item["cp_lower"]:.2f}'
                        if item["unknown"]:
                            value = "?" if item["unknown"] == item["n"] else value + "?"
                        label(left + (dx-2) / 2, top + 23, value, 12, "middle", "white", True)
                        if flag:
                            label(left + dx - 10, top + 11, flag, 13, "middle", "white", True)
                        out.append("</g>")
                bottom = y + 49 + dy * len(hs)
                for j, g in enumerate(gs):
                    label(x + j * dx + (dx-2) / 2, bottom + 16, f"{g:g}", 12, "middle")
                label(x + len(gs)*dx / 2, bottom + 37, "g (ms)", 12, "middle")
            if not neural_only or criterion == CRITERIA[-1]:
                y += ph
        y += 18
    path.write_text("\n".join(out + ["</svg>"]) + "\n", encoding="utf-8")
