"""Publication-grade Palantir-dark Matplotlib PNG telemetry renderers (Agg, 180 DPI)."""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from elodin_workbench.analysis.physics import _extract_nested_value
from elodin_workbench.analysis.telemetry import (
    ensure_parquet_export,
    extract_spatial_pos,
    load_component_table,
    resolve_column_name,
)

# Palantir-dark design tokens
BG_FIG = "#0b0d10"
BG_AXES = "#12161c"
GRID_COLOR = "#242b35"
SPINE_COLOR = "#242b35"
TEXT_PRIMARY = "#e6edf3"
TEXT_SECONDARY = "#9aa7b8"

TECH_PALETTE = [
    "#22d3ee",  # cyan
    "#f59e0b",  # amber
    "#10b981",  # emerald
    "#fb7185",  # coral
    "#a78bfa",  # violet
    "#60a5fa",  # sky
    "#a3e635",  # lime
    "#fbbf24",  # gold
]

PLOT_DPI = 180

_RC_OVERRIDES: dict[str, Any] = {
    "figure.facecolor": BG_FIG,
    "axes.facecolor": BG_AXES,
    "axes.edgecolor": SPINE_COLOR,
    "axes.labelcolor": TEXT_PRIMARY,
    "axes.titlecolor": TEXT_PRIMARY,
    "axes.grid": True,
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.7,
    "grid.linestyle": "-",
    "grid.alpha": 0.85,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "text.color": TEXT_PRIMARY,
    "font.family": "monospace",
    "font.monospace": ["DejaVu Sans Mono", "Menlo", "Consolas", "monospace"],
    "axes.titlesize": 11,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.facecolor": BG_AXES,
    "legend.edgecolor": SPINE_COLOR,
    "legend.framealpha": 0.92,
    "legend.fontsize": 8.2,
    "savefig.facecolor": BG_FIG,
    "savefig.edgecolor": BG_FIG,
    "savefig.dpi": PLOT_DPI,
}


def _style_axes_2d(ax: Any) -> None:
    """Apply crisp Palantir-dark styling to a 2D Axes."""
    ax.set_facecolor(BG_AXES)
    ax.grid(True, color=GRID_COLOR, linewidth=0.7, alpha=0.85)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_color(SPINE_COLOR)
        ax.spines[side].set_alpha(0.5)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(SPINE_COLOR)
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(colors=TEXT_SECONDARY, which="both", length=3.5, width=0.8)


def _short_col_label(col: str, component: str) -> str:
    """Strip redundant `<component>_` prefix from flattened Parquet column names."""
    prefix = f"{component}_"
    if col.startswith(prefix) and len(col) > len(prefix):
        return col[len(prefix) :]
    if col == component:
        return component.split(".")[-1]
    return col


def _png_dimensions(path: Path) -> tuple[int, int]:
    """Read pixel (width, height) directly from PNG IHDR header."""
    with open(path, "rb") as f:
        header = f.read(24)
    if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", header[16:24])
        return int(w), int(h)
    return 0, 0


def _save_figure(fig: Any, out_path: Path) -> dict[str, Any]:
    """Save a Matplotlib figure as a 180-DPI PNG and return file metadata."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out,
        dpi=PLOT_DPI,
        facecolor=BG_FIG,
        edgecolor=BG_FIG,
        bbox_inches="tight",
        pad_inches=0.22,
    )
    size_bytes = out.stat().st_size
    width_px, height_px = _png_dimensions(out)
    return {
        "path": str(out.resolve()),
        "dpi": PLOT_DPI,
        "width_px": width_px,
        "height_px": height_px,
        "size_bytes": int(size_bytes),
    }


def _select_timeseries_columns(
    table: dict[str, np.ndarray],
    component: str,
) -> list[str]:
    """Select meaningful numeric columns for a component subplot without visual clutter."""
    numeric_cols = [
        c
        for c, arr in table.items()
        if c not in ("time_s", "time_us") and np.issubdtype(arr.dtype, np.number)
    ]
    if not numeric_cols:
        return []

    # For WorldPos, omit constant identity quaternion channels unless attitude actually varies
    if component.lower().endswith("world_pos") and len(numeric_cols) >= 7:
        quat_cols = [c for c in numeric_cols if c.endswith(("_q0", "_q1", "_q2", "_q3"))]
        pos_cols = [c for c in numeric_cols if c.endswith(("_x", "_y", "_z"))]
        if len(quat_cols) == 4 and len(pos_cols) == 3:
            quat_varies = any(
                float(np.ptp(table[c].astype(np.float64, copy=False))) > 1e-6 for c in quat_cols
            )
            if not quat_varies:
                return pos_cols

    return numeric_cols[:8]


def plot_timeseries(
    db_path: Path,
    components: list[str],
    out_path: Path,
    title: str = "",
    export_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Render stacked multi-component time-series PNG in Palantir-dark aesthetic."""
    if not components:
        raise ValueError("components must be a non-empty list.")

    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    n_panels = len(components)
    plotted_series: dict[str, list[str]] = {}

    with plt.rc_context(_RC_OVERRIDES):
        fig_h = max(3.6, 2.7 * n_panels + 0.8)
        fig, axes = plt.subplots(
            n_panels,
            1,
            figsize=(10.5, fig_h),
            sharex=True,
            squeeze=False,
        )
        try:
            axes_flat = [axes[i, 0] for i in range(n_panels)]
            for idx, (ax, comp) in enumerate(zip(axes_flat, components)):
                _style_axes_2d(ax)
                tbl = load_component_table(db_path, comp, export_dir=exp_dir)
                t = tbl["time_s"]
                cols = _select_timeseries_columns(tbl, comp)
                plotted_series[comp] = cols

                for c_i, col in enumerate(cols):
                    color = TECH_PALETTE[c_i % len(TECH_PALETTE)]
                    label = _short_col_label(col, comp)
                    y = tbl[col].astype(np.float64, copy=False)
                    ax.plot(t, y, color=color, linewidth=1.65, label=label, alpha=0.95)

                ax.set_ylabel(comp, color=TEXT_PRIMARY, fontweight="bold", labelpad=8)
                if cols:
                    ax.legend(
                        loc="upper right",
                        ncol=min(len(cols), 4),
                        frameon=True,
                        handlelength=1.6,
                    )
                if idx == n_panels - 1:
                    ax.set_xlabel("Time (s)", color=TEXT_PRIMARY, labelpad=6)

            plot_title = title.strip() or f"TELEMETRY // {', '.join(components)}"
            fig.suptitle(plot_title, color=TEXT_PRIMARY, fontsize=12.5, fontweight="bold", y=0.995)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
            meta = _save_figure(fig, Path(out_path))
        finally:
            plt.close(fig)

    meta.update(
        {
            "plot_type": "timeseries",
            "title": plot_title,
            "components": list(components),
            "series": plotted_series,
        }
    )
    return meta


def plot_trajectory(
    db_path: Path,
    entities: list[str],
    out_path: Path,
    mode: str = "3d",
    title: str = "",
    export_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Render 3D or 2D (`xy`, `xz`, `yz`, `2d`) entity trajectories with start/end markers."""
    if not entities:
        raise ValueError("entities must be a non-empty list.")

    exp_dir = ensure_parquet_export(db_path, export_dir=export_dir)
    mode_norm = mode.lower().strip()
    if mode_norm not in ("3d", "2d", "xy", "xz", "yz"):
        raise ValueError(f"Unsupported trajectory mode '{mode}'. Use '3d', '2d', 'xy', 'xz', or 'yz'.")

    trajectories: dict[str, np.ndarray] = {}
    for ent in entities:
        comp = f"{ent}.world_pos"
        tbl = load_component_table(db_path, comp, export_dir=exp_dir)
        pos, _quat = extract_spatial_pos(tbl, comp)
        trajectories[ent] = pos

    if mode_norm == "2d":
        all_pos = np.vstack(list(trajectories.values()))
        spans = np.ptp(all_pos, axis=0)
        mode_norm = "xz" if spans[2] >= spans[1] else "xy"

    plot_title = title.strip() or f"TRAJECTORY [{mode_norm.upper()}] // {', '.join(entities)}"

    with plt.rc_context(_RC_OVERRIDES):
        fig = plt.figure(figsize=(9.2, 6.8))
        try:
            if mode_norm == "3d":
                ax = fig.add_subplot(111, projection="3d")
                ax.set_facecolor(BG_AXES)
                for axis_obj in (ax.xaxis, ax.yaxis, ax.zaxis):
                    axis_obj.set_pane_color((0.071, 0.086, 0.110, 1.0))
                    axis_obj._axinfo["grid"]["color"] = GRID_COLOR
                    axis_obj._axinfo["grid"]["linewidth"] = 0.65
                ax.tick_params(colors=TEXT_SECONDARY, labelsize=8.0)

                for i, (ent, pos) in enumerate(trajectories.items()):
                    color = TECH_PALETTE[i % len(TECH_PALETTE)]
                    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], color=color, linewidth=1.9, label=ent)
                    ax.scatter(
                        [pos[0, 0]], [pos[0, 1]], [pos[0, 2]],
                        color=BG_AXES, edgecolors=color, linewidths=1.8, s=48, zorder=5,
                        label=f"{ent} start" if i == 0 else None,
                    )
                    ax.scatter(
                        [pos[-1, 0]], [pos[-1, 1]], [pos[-1, 2]],
                        color=color, marker="D", s=46, zorder=6,
                        label=f"{ent} end" if i == 0 else None,
                    )

                ax.set_xlabel("X (m)", color=TEXT_PRIMARY, labelpad=8)
                ax.set_ylabel("Y (m)", color=TEXT_PRIMARY, labelpad=8)
                ax.set_zlabel("Z (m)", color=TEXT_PRIMARY, labelpad=8)
                ax.set_title(plot_title, color=TEXT_PRIMARY, fontsize=12.0, fontweight="bold", pad=12)
                ax.legend(loc="upper right", frameon=True)
            else:
                ax = fig.add_subplot(111)
                _style_axes_2d(ax)
                ax_map = {"xy": (0, 1, "X (m)", "Y (m)"), "xz": (0, 2, "X (m)", "Z (m)"), "yz": (1, 2, "Y (m)", "Z (m)")}
                i0, i1, lbl0, lbl1 = ax_map[mode_norm]

                for i, (ent, pos) in enumerate(trajectories.items()):
                    color = TECH_PALETTE[i % len(TECH_PALETTE)]
                    ax.plot(pos[:, i0], pos[:, i1], color=color, linewidth=1.9, label=ent)
                    ax.scatter(
                        [pos[0, i0]], [pos[0, i1]],
                        facecolor=BG_AXES, edgecolor=color, linewidth=1.8, s=52, zorder=5,
                        label=f"{ent} start" if i == 0 else None,
                    )
                    ax.scatter(
                        [pos[-1, i0]], [pos[-1, i1]],
                        color=color, marker="D", s=48, zorder=6,
                        label=f"{ent} end" if i == 0 else None,
                    )

                ax.set_xlabel(lbl0, color=TEXT_PRIMARY, labelpad=6)
                ax.set_ylabel(lbl1, color=TEXT_PRIMARY, labelpad=6)
                ax.set_title(plot_title, color=TEXT_PRIMARY, fontsize=12.0, fontweight="bold", pad=10)
                ax.legend(loc="best", frameon=True)

            fig.tight_layout()
            meta = _save_figure(fig, Path(out_path))
        finally:
            plt.close(fig)

    meta.update(
        {
            "plot_type": "trajectory",
            "mode": mode_norm,
            "title": plot_title,
            "entities": list(entities),
        }
    )
    return meta


def plot_comparison(
    db_paths: dict[str, Path],
    component: str,
    column: str,
    out_path: Path,
    title: str = "",
) -> dict[str, Any]:
    """Overlay a telemetry channel across multiple simulation runs with a baseline residual panel."""
    if not db_paths:
        raise ValueError("db_paths must contain at least one run.")

    series_by_run: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    resolved_col = column
    for name, db in db_paths.items():
        tbl = load_component_table(Path(db), component)
        resolved_col = resolve_column_name(tbl, column, component)
        series_by_run[name] = (
            tbl["time_s"].astype(np.float64, copy=False),
            tbl[resolved_col].astype(np.float64, copy=False),
        )

    run_names = list(series_by_run.keys())
    show_residual = len(run_names) >= 2
    plot_title = title.strip() or f"COMPARISON // {component} [{_short_col_label(resolved_col, component)}]"

    with plt.rc_context(_RC_OVERRIDES):
        if show_residual:
            fig, (ax_top, ax_bot) = plt.subplots(
                2, 1, figsize=(10.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.0]}
            )
        else:
            fig, ax_top = plt.subplots(1, 1, figsize=(10.5, 4.4))
            ax_bot = None

        try:
            _style_axes_2d(ax_top)
            for idx, name in enumerate(run_names):
                t, y = series_by_run[name]
                color = TECH_PALETTE[idx % len(TECH_PALETTE)]
                ax_top.plot(
                    t,
                    y,
                    color=color,
                    linewidth=1.75,
                    label=f"{name} (final={float(y[-1]):.4g})",
                )
            ax_top.set_ylabel(_short_col_label(resolved_col, component), color=TEXT_PRIMARY, fontweight="bold")
            ax_top.set_title(plot_title, color=TEXT_PRIMARY, fontsize=12.0, fontweight="bold", pad=10)
            ax_top.legend(loc="best", frameon=True)

            if ax_bot is not None:
                _style_axes_2d(ax_bot)
                base_name = run_names[0]
                t_base, y_base = series_by_run[base_name]
                ax_bot.axhline(0.0, color=TEXT_SECONDARY, linewidth=0.9, linestyle="--", alpha=0.6)

                for idx, name in enumerate(run_names[1:], start=1):
                    t_cur, y_cur = series_by_run[name]
                    t0 = max(float(t_base[0]), float(t_cur[0]))
                    t1 = min(float(t_base[-1]), float(t_cur[-1]))
                    if t1 >= t0:
                        n_pts = min(max(len(t_base), len(t_cur), 2), 4000)
                        t_grid = np.linspace(t0, t1, n_pts) if t1 > t0 else np.array([t0])
                        diff = np.interp(t_grid, t_cur, y_cur) - np.interp(t_grid, t_base, y_base)
                        color = TECH_PALETTE[idx % len(TECH_PALETTE)]
                        ax_bot.plot(
                            t_grid,
                            diff,
                            color=color,
                            linewidth=1.4,
                            label=f"{name} - {base_name}",
                        )
                ax_bot.set_ylabel(f"Δ vs {base_name}", color=TEXT_PRIMARY)
                ax_bot.set_xlabel("Time (s)", color=TEXT_PRIMARY, labelpad=6)
                ax_bot.legend(loc="best", frameon=True)
            else:
                ax_top.set_xlabel("Time (s)", color=TEXT_PRIMARY, labelpad=6)

            fig.tight_layout()
            meta = _save_figure(fig, Path(out_path))
        finally:
            plt.close(fig)

    meta.update(
        {
            "plot_type": "comparison",
            "title": plot_title,
            "component": component,
            "column": resolved_col,
            "runs": run_names,
        }
    )
    return meta


def plot_sweep(
    runs: list[dict[str, Any]],
    x_param: str,
    y_metric: str,
    out_path: Path,
    title: str = "",
) -> dict[str, Any]:
    """Render a parameter-sweep scatter + trend PNG with min/max annotations."""
    xs: list[float] = []
    ys: list[float] = []
    ids: list[str] = []

    for i, run in enumerate(runs):
        xv = _extract_nested_value(run, x_param)
        yv = _extract_nested_value(run, y_metric)
        try:
            xf = float(xv)
            yf = float(yv)
        except (TypeError, ValueError):
            continue
        if math.isfinite(xf) and math.isfinite(yf):
            xs.append(xf)
            ys.append(yf)
            ids.append(str(run.get("run_id", f"run_{i}")))

    if not xs:
        raise ValueError(
            f"No valid finite (x_param='{x_param}', y_metric='{y_metric}') pairs found in runs."
        )

    order = np.argsort(xs)
    x_arr = np.asarray(xs, dtype=np.float64)[order]
    y_arr = np.asarray(ys, dtype=np.float64)[order]
    id_sorted = [ids[int(k)] for k in order]

    min_i = int(np.argmin(y_arr))
    max_i = int(np.argmax(y_arr))
    plot_title = title.strip() or f"PARAMETER SWEEP // {y_metric} vs {x_param}"

    with plt.rc_context(_RC_OVERRIDES):
        fig, ax = plt.subplots(1, 1, figsize=(9.6, 5.4))
        try:
            _style_axes_2d(ax)
            # Trend line when x values are distinct (or sorted mean curve)
            if len(x_arr) >= 2:
                ax.plot(
                    x_arr,
                    y_arr,
                    color=TECH_PALETTE[0],
                    linewidth=1.5,
                    alpha=0.75,
                    zorder=2,
                )
            ax.scatter(
                x_arr,
                y_arr,
                color=TECH_PALETTE[0],
                edgecolors=BG_FIG,
                linewidths=0.8,
                s=52,
                zorder=3,
                label=f"Runs (n={len(x_arr)})",
            )
            ax.scatter(
                [x_arr[min_i]],
                [y_arr[min_i]],
                color=TECH_PALETTE[2],
                edgecolors=TEXT_PRIMARY,
                linewidths=1.0,
                s=76,
                marker="D",
                zorder=5,
                label=f"Min: {y_arr[min_i]:.4g} ({id_sorted[min_i]})",
            )
            if max_i != min_i:
                ax.scatter(
                    [x_arr[max_i]],
                    [y_arr[max_i]],
                    color=TECH_PALETTE[1],
                    edgecolors=TEXT_PRIMARY,
                    linewidths=1.0,
                    s=76,
                    marker="^",
                    zorder=5,
                    label=f"Max: {y_arr[max_i]:.4g} ({id_sorted[max_i]})",
                )

            stats_txt = (
                f"n    = {len(x_arr)}\n"
                f"mean = {float(np.mean(y_arr)):.4g}\n"
                f"std  = {float(np.std(y_arr)):.4g}\n"
                f"p50  = {float(np.median(y_arr)):.4g}"
            )
            ax.text(
                0.02,
                0.96,
                stats_txt,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=8.2,
                color=TEXT_PRIMARY,
                bbox={"boxstyle": "round,pad=0.4", "facecolor": BG_FIG, "edgecolor": SPINE_COLOR, "alpha": 0.9},
            )

            ax.set_xlabel(x_param, color=TEXT_PRIMARY, fontweight="bold", labelpad=6)
            ax.set_ylabel(y_metric, color=TEXT_PRIMARY, fontweight="bold", labelpad=6)
            ax.set_title(plot_title, color=TEXT_PRIMARY, fontsize=12.0, fontweight="bold", pad=10)
            ax.legend(loc="best", frameon=True)
            fig.tight_layout()
            meta = _save_figure(fig, Path(out_path))
        finally:
            plt.close(fig)

    meta.update(
        {
            "plot_type": "sweep",
            "title": plot_title,
            "x_param": x_param,
            "y_metric": y_metric,
            "valid_points": int(len(x_arr)),
            "min_run_id": id_sorted[min_i],
            "max_run_id": id_sorted[max_i],
        }
    )
    return meta


def plot_monte_carlo(
    runs: list[dict[str, Any]],
    metric_key: str,
    out_path: Path,
    dispersion: Optional[dict[str, Any]] = None,
    pass_min: Optional[float] = None,
    pass_max: Optional[float] = None,
    target_value: Optional[float] = None,
    title: str = "",
) -> dict[str, Any]:
    """Render a 2-panel Palantir-dark Monte Carlo dispersion histogram + top-sensitivity scatter PNG."""
    ys: list[float] = []
    valid_runs: list[dict[str, Any]] = []
    for run in runs:
        if run.get("success") is False:
            continue
        yv = _extract_nested_value(run, metric_key)
        try:
            yf = float(yv)
        except (TypeError, ValueError):
            continue
        if math.isfinite(yf):
            ys.append(yf)
            valid_runs.append(run)

    if not ys:
        raise ValueError(f"No valid finite values for metric_key='{metric_key}' in Monte Carlo runs.")

    y_arr = np.asarray(ys, dtype=np.float64)
    mean_v = float(np.mean(y_arr))
    std_v = float(np.std(y_arr, ddof=1)) if len(y_arr) >= 2 else 0.0
    p05_v = float(np.percentile(y_arr, 5))
    p50_v = float(np.percentile(y_arr, 50))
    p95_v = float(np.percentile(y_arr, 95))

    # Pick top-sensitivity randomized parameter for the right scatter panel
    top_param: Optional[str] = None
    top_rho: Optional[float] = None
    sens = (dispersion or {}).get("sensitivity") or {}
    if isinstance(sens, dict) and sens:
        top_param = next(iter(sens.keys()))
        top_rho = sens[top_param].get("spearman_rho")

    xs_scatter: list[float] = []
    ys_scatter: list[float] = []
    x_label = "Trial Index"
    if top_param:
        for run, yv in zip(valid_runs, ys):
            xv = _extract_nested_value(run, top_param)
            try:
                xf = float(xv)
            except (TypeError, ValueError):
                continue
            if math.isfinite(xf):
                xs_scatter.append(xf)
                ys_scatter.append(yv)
        if len(xs_scatter) >= 2:
            x_label = f"{top_param} (Spearman ρ={top_rho:+.2f})" if top_rho is not None else top_param
        else:
            top_param = None

    if not top_param:
        xs_scatter = list(range(1, len(ys) + 1))
        ys_scatter = list(ys)

    plot_title = title.strip() or f"MONTE CARLO DISPERSION // {metric_key} (n={len(y_arr)})"

    with plt.rc_context(_RC_OVERRIDES):
        fig, (ax_hist, ax_scat) = plt.subplots(1, 2, figsize=(11.5, 4.8))
        try:
            _style_axes_2d(ax_hist)
            bins = max(5, min(18, int(round(math.sqrt(len(y_arr)) * 2.0))))
            ax_hist.hist(
                y_arr,
                bins=bins,
                color=TECH_PALETTE[0],
                edgecolor=BG_FIG,
                alpha=0.72,
                linewidth=0.8,
            )
            ax_hist.axvline(mean_v, color=TECH_PALETTE[1], linewidth=1.8, linestyle="-", label=f"Mean={mean_v:.4g}")
            ax_hist.axvline(p05_v, color=TECH_PALETTE[4], linewidth=1.3, linestyle="--", label=f"P05={p05_v:.4g}")
            ax_hist.axvline(p95_v, color=TECH_PALETTE[3], linewidth=1.3, linestyle="--", label=f"P95={p95_v:.4g}")
            if target_value is not None:
                ax_hist.axvline(float(target_value), color=TECH_PALETTE[2], linewidth=1.5, linestyle=":", label=f"Target={float(target_value):.4g}")
            if pass_min is not None:
                ax_hist.axvline(float(pass_min), color=TECH_PALETTE[2], linewidth=1.3, linestyle="-.", label=f"Min={float(pass_min):.4g}")
            if pass_max is not None:
                ax_hist.axvline(float(pass_max), color=TECH_PALETTE[2], linewidth=1.3, linestyle="-.", label=f"Max={float(pass_max):.4g}")

            stats_lines = [
                f"n    = {len(y_arr)}",
                f"mean = {mean_v:.4g}",
                f"std  = {std_v:.4g}",
                f"p50  = {p50_v:.4g}",
                f"3σ   = ±{3.0 * std_v:.4g}",
            ]
            pr = (dispersion or {}).get("pass_rate")
            if pr is not None:
                stats_lines.append(f"pass = {pr * 100.0:.1f}%")
            ax_hist.text(
                0.03,
                0.96,
                "\n".join(stats_lines),
                transform=ax_hist.transAxes,
                va="top",
                ha="left",
                fontsize=8.0,
                color=TEXT_PRIMARY,
                bbox={"boxstyle": "round,pad=0.38", "facecolor": BG_FIG, "edgecolor": SPINE_COLOR, "alpha": 0.9},
            )
            ax_hist.set_xlabel(metric_key, color=TEXT_PRIMARY, fontweight="bold")
            ax_hist.set_ylabel("Trial Count", color=TEXT_PRIMARY, fontweight="bold")
            ax_hist.set_title("Distribution", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold")
            ax_hist.legend(loc="upper right", frameon=True, fontsize=7.6)

            _style_axes_2d(ax_scat)
            ax_scat.scatter(
                xs_scatter,
                ys_scatter,
                color=TECH_PALETTE[0],
                edgecolors=BG_FIG,
                linewidths=0.7,
                s=52,
                alpha=0.9,
            )
            ax_scat.axhline(mean_v, color=TECH_PALETTE[1], linewidth=1.3, linestyle="--", alpha=0.85)
            if pass_min is not None:
                ax_scat.axhline(float(pass_min), color=TECH_PALETTE[2], linewidth=1.1, linestyle="-.", alpha=0.8)
            if pass_max is not None:
                ax_scat.axhline(float(pass_max), color=TECH_PALETTE[2], linewidth=1.1, linestyle="-.", alpha=0.8)
            ax_scat.set_xlabel(x_label, color=TEXT_PRIMARY, fontweight="bold")
            ax_scat.set_ylabel(metric_key, color=TEXT_PRIMARY, fontweight="bold")
            ax_scat.set_title(
                f"Top Sensitivity ({top_param})" if top_param else "Trial Dispersion",
                color=TEXT_PRIMARY,
                fontsize=10.5,
                fontweight="bold",
            )

            fig.suptitle(plot_title, color=TEXT_PRIMARY, fontsize=12.0, fontweight="bold", y=0.995)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
            meta = _save_figure(fig, Path(out_path))
        finally:
            plt.close(fig)

    meta.update(
        {
            "plot_type": "monte_carlo",
            "title": plot_title,
            "metric_key": metric_key,
            "valid_points": int(len(y_arr)),
            "top_sensitivity_param": top_param,
        }
    )
    return meta


def plot_optimization_convergence(
    opt_result: dict[str, Any],
    out_path: Path,
    title: str = "",
) -> Path:
    """Render a 2-panel Palantir-dark optimization convergence + sensitivity PNG and return `out_path`."""
    runs = list(opt_result.get("runs") or [])
    metric_key = str(opt_result.get("metric_key") or "metric")
    objective = str(opt_result.get("objective") or "minimize").lower().strip()
    target_value = opt_result.get("target_value")
    target_f = float(target_value) if target_value is not None else None
    param_bounds = dict(opt_result.get("parameter_bounds") or {})
    sensitivity = dict(opt_result.get("parameter_sensitivity") or {})
    best_params = dict(opt_result.get("best_params") or {})
    best_metric = opt_result.get("best_metric")
    best_run_id = opt_result.get("best_run_id")
    gen_history = list(opt_result.get("generation_history") or [])

    def _opt_rank(run: dict[str, Any], idx: int) -> tuple[int, float, float, int]:
        m = run.get("metric")
        ok = bool(run.get("success")) and m is not None and math.isfinite(float(m))
        if not ok:
            return (2, float("inf"), float("inf"), idx)
        mf = float(m)
        feas = bool(run.get("feasible", True))
        viol = 0.0 if feas else float(run.get("violation", 1.0))
        if target_f is not None:
            sc = abs(mf - target_f)
        elif objective == "maximize":
            sc = -mf
        else:
            sc = mf
        return (0 if feas else 1, viol, sc, idx)

    feas_x: list[int] = []
    feas_y: list[float] = []
    infeas_x: list[int] = []
    infeas_y: list[float] = []
    frontier_x: list[int] = []
    frontier_y: list[float] = []

    best_so_far: Optional[tuple[tuple[int, float, float, int], int, float]] = None
    for idx, run in enumerate(runs, start=1):
        m = run.get("metric")
        if run.get("success") and m is not None:
            try:
                mf = float(m)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(mf):
                continue
            if run.get("feasible", True):
                feas_x.append(idx)
                feas_y.append(mf)
            else:
                infeas_x.append(idx)
                infeas_y.append(mf)
            rk = _opt_rank(run, idx)
            if best_so_far is None or rk < best_so_far[0]:
                best_so_far = (rk, idx, mf)
            frontier_x.append(idx)
            frontier_y.append(best_so_far[2])

    if not feas_x and not infeas_x:
        raise ValueError(f"No valid finite evaluations available to plot for metric_key='{metric_key}'.")

    obj_label = f"target={target_f:.4g}" if target_f is not None else objective
    plot_title = title.strip() or f"DESIGN OPTIMIZATION // {metric_key} ({obj_label})"
    out_file = Path(out_path)

    with plt.rc_context(_RC_OVERRIDES):
        fig, (ax_conv, ax_sens) = plt.subplots(1, 2, figsize=(11.8, 4.9))
        try:
            # --- Left panel: Evaluated trials + running-best frontier step curve ---
            _style_axes_2d(ax_conv)

            # Subtle vertical dividers between generations
            if len(gen_history) > 1:
                for gh in gen_history[:-1]:
                    ec = int(gh.get("eval_count", 0))
                    if 0 < ec < len(runs):
                        ax_conv.axvline(ec + 0.5, color=GRID_COLOR, linewidth=0.9, linestyle="--", alpha=0.8)

            if infeas_x:
                ax_conv.scatter(
                    infeas_x,
                    infeas_y,
                    color=TECH_PALETTE[1],
                    marker="x",
                    s=58,
                    linewidths=1.8,
                    zorder=3,
                    label=f"Infeasible (n={len(infeas_x)})",
                )
            if feas_x:
                ax_conv.scatter(
                    feas_x,
                    feas_y,
                    color=TECH_PALETTE[2],
                    edgecolors=BG_FIG,
                    linewidths=0.75,
                    marker="o",
                    s=56,
                    zorder=4,
                    label=f"Feasible (n={len(feas_x)})",
                )
            if frontier_x:
                ax_conv.step(
                    frontier_x,
                    frontier_y,
                    where="post",
                    color=TECH_PALETTE[0],
                    linewidth=2.1,
                    zorder=5,
                    label="Running Best",
                )
            if best_so_far is not None:
                ax_conv.scatter(
                    [best_so_far[1]],
                    [best_so_far[2]],
                    color=TECH_PALETTE[0],
                    edgecolors=TEXT_PRIMARY,
                    linewidths=0.9,
                    marker="*",
                    s=155,
                    zorder=6,
                    label=f"Best={best_so_far[2]:.4g}",
                )
            if target_f is not None:
                ax_conv.axhline(
                    target_f,
                    color=TECH_PALETTE[4],
                    linestyle=":",
                    linewidth=1.6,
                    zorder=2,
                    label=f"Target={target_f:.4g}",
                )

            stats_lines = [
                f"evals    = {int(opt_result.get('total_evaluations', len(runs)))}",
                f"feasible = {int(opt_result.get('feasible_count', len(feas_x)))}",
            ]
            if best_metric is not None and math.isfinite(float(best_metric)):
                stats_lines.append(f"best     = {float(best_metric):.4g}")
            if best_run_id:
                stats_lines.append(f"run      = {best_run_id}")
            ax_conv.text(
                0.03,
                0.96,
                "\n".join(stats_lines),
                transform=ax_conv.transAxes,
                va="top",
                ha="left",
                fontsize=7.9,
                color=TEXT_PRIMARY,
                bbox={"boxstyle": "round,pad=0.38", "facecolor": BG_FIG, "edgecolor": SPINE_COLOR, "alpha": 0.9},
            )
            ax_conv.set_xlabel("Evaluation Index", color=TEXT_PRIMARY, fontweight="bold")
            ax_conv.set_ylabel(metric_key, color=TEXT_PRIMARY, fontweight="bold")
            ax_conv.set_title("Convergence Frontier", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold")
            ax_conv.legend(loc="best", frameon=True, fontsize=7.6)

            # --- Right panel: Spearman parameter sensitivities OR 1D parameter vs metric scatter ---
            _style_axes_2d(ax_sens)
            opt_param_names = list(param_bounds.keys()) or list(sensitivity.keys())

            if len(opt_param_names) == 1:
                p_only = opt_param_names[0]
                f_px: list[float] = []
                f_py: list[float] = []
                i_px: list[float] = []
                i_py: list[float] = []
                for run in runs:
                    m = run.get("metric")
                    pv = (run.get("params") or {}).get(p_only)
                    if not run.get("success") or m is None or pv is None:
                        continue
                    try:
                        xf, yf = float(pv), float(m)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(xf) and math.isfinite(yf):
                        if run.get("feasible", True):
                            f_px.append(xf)
                            f_py.append(yf)
                        else:
                            i_px.append(xf)
                            i_py.append(yf)

                if i_px:
                    ax_sens.scatter(i_px, i_py, color=TECH_PALETTE[1], marker="x", s=58, linewidths=1.8, label="Infeasible")
                if f_px:
                    ax_sens.scatter(
                        f_px,
                        f_py,
                        color=TECH_PALETTE[2],
                        edgecolors=BG_FIG,
                        linewidths=0.75,
                        marker="o",
                        s=56,
                        label="Feasible",
                    )
                if p_only in best_params:
                    bp_v = float(best_params[p_only])
                    ax_sens.axvline(
                        bp_v,
                        color=TECH_PALETTE[0],
                        linestyle="--",
                        linewidth=1.6,
                        label=f"Best {p_only}={bp_v:.4g}",
                    )
                rho_info = sensitivity.get(p_only, {}).get("spearman_rho")
                x_lbl = f"{p_only} (Spearman ρ={rho_info:+.2f})" if rho_info is not None else p_only
                ax_sens.set_xlabel(x_lbl, color=TEXT_PRIMARY, fontweight="bold")
                ax_sens.set_ylabel(metric_key, color=TEXT_PRIMARY, fontweight="bold")
                ax_sens.set_title(f"Design Landscape ({p_only})", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold")
                ax_sens.legend(loc="best", frameon=True, fontsize=7.6)
            else:
                bar_names: list[str] = []
                bar_vals: list[float] = []
                for pname in opt_param_names:
                    rho = sensitivity.get(pname, {}).get("spearman_rho")
                    if rho is not None and math.isfinite(float(rho)):
                        bar_names.append(pname)
                        bar_vals.append(float(rho))

                if bar_names:
                    order = sorted(range(len(bar_names)), key=lambda i: abs(bar_vals[i]))
                    bar_names = [bar_names[i] for i in order]
                    bar_vals = [bar_vals[i] for i in order]
                    colors = [TECH_PALETTE[0] if v >= 0.0 else TECH_PALETTE[3] for v in bar_vals]
                    y_pos = np.arange(len(bar_names))
                    ax_sens.barh(y_pos, bar_vals, color=colors, edgecolor=BG_FIG, height=0.55, alpha=0.9)
                    ax_sens.axvline(0.0, color=TEXT_SECONDARY, linewidth=0.95, linestyle="--", alpha=0.8)
                    ax_sens.set_yticks(y_pos)
                    ax_sens.set_yticklabels(bar_names, color=TEXT_PRIMARY, fontweight="bold")
                    ax_sens.set_xlim(-1.18, 1.18)
                    for idx_b, val_b in enumerate(bar_vals):
                        offset = 0.04 if val_b >= 0.0 else -0.04
                        ha = "left" if val_b >= 0.0 else "right"
                        ax_sens.text(
                            val_b + offset,
                            idx_b,
                            f"{val_b:+.2f}",
                            va="center",
                            ha=ha,
                            fontsize=8.2,
                            color=TEXT_PRIMARY,
                        )
                    ax_sens.set_xlabel("Spearman Rank Correlation (ρ)", color=TEXT_PRIMARY, fontweight="bold")
                    ax_sens.set_title("Parameter Sensitivity", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold")
                else:
                    ax_sens.set_xlabel("Parameter", color=TEXT_PRIMARY, fontweight="bold")
                    ax_sens.set_title("Best Design Summary", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold")

                # Annotate best parameter values cleanly
                best_lines = ["BEST PARAMS"]
                for pname in opt_param_names:
                    if pname in best_params:
                        val_p = best_params[pname]
                        try:
                            best_lines.append(f"{pname} = {float(val_p):.4g}")
                        except (TypeError, ValueError):
                            best_lines.append(f"{pname} = {val_p}")
                if len(best_lines) > 1:
                    ax_sens.text(
                        0.03,
                        0.04,
                        "\n".join(best_lines),
                        transform=ax_sens.transAxes,
                        va="bottom",
                        ha="left",
                        fontsize=7.9,
                        color=TEXT_PRIMARY,
                        bbox={"boxstyle": "round,pad=0.38", "facecolor": BG_FIG, "edgecolor": SPINE_COLOR, "alpha": 0.92},
                    )

            fig.suptitle(plot_title, color=TEXT_PRIMARY, fontsize=12.0, fontweight="bold", y=0.995)
            fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.955))
            _save_figure(fig, out_file)
        finally:
            plt.close(fig)

    return out_file
