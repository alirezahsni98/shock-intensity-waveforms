import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as patches
import seaborn as sns


def redundancy_heatmap(matrices, sizes, threshold, path):
    """Draw one lower-triangle Spearman heatmap per dataset side by side and save it to `path`.

    Convention: the colour scale is fixed from -1 to +1 with a neutral midpoint at 0, so the three panels can be
    compared directly and a correlation of -0.9 reads as the opposite of +0.9 rather than as a similar amount.
    Cells at or above `threshold` in absolute value are outlined. The Agg backend is selected on import so the
    figure is written to a file without needing a display.
    """
    fig, axes = plt.subplots(1, len(matrices), figsize=(6.4 * len(matrices), 6.4))

    for ax, (name, correlations) in zip(axes, matrices.items()):
        lower = correlations.iloc[1:, :-1]
        mask = np.triu(np.ones(lower.shape, dtype=bool), k=1)

        sns.heatmap(
            lower,
            mask=mask,
            cmap="RdBu_r",
            vmin=-1.0,
            vmax=1.0,
            center=0.0,
            square=True,
            linewidths=0.5,
            linecolor="white",
            annot=True,
            fmt=".2f",
            annot_kws={"size": 6},
            cbar=False,
            ax=ax,
        )

        flagged = (lower.abs() >= threshold) & ~mask
        for row, column in zip(*np.where(flagged)):
            ax.add_patch(patches.Rectangle((column, row), 1, 1, fill=False, edgecolor="black", linewidth=1.4))

        ax.set_title(f"{name} (n = {sizes[name]})", fontsize=11)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha="center", fontsize=7)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=7)

    colours = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(vmin=-1.0, vmax=1.0))
    bar = fig.colorbar(colours, ax=axes, orientation="vertical", fraction=0.02, pad=0.02, aspect=30)
    bar.set_label("Spearman rho", fontsize=9)
    bar.ax.tick_params(labelsize=8)

    fig.suptitle(f"Pairwise Spearman rho between features, outlined where |rho| >= {threshold}", fontsize=13)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


CLASS_COLOURS = {0: "#0072B2", 1: "#D55E00"}
CLASS_NAMES = {0: "low", 1: "high"}
CLASS_MEDIAN_STYLE = {0: "--", 1: "-"}


def shock_comparison(panels, png_path, pdf_path):
    """Draw every event's X, Y, Z and magnitude waveform, one column per sensor, and save it as a PNG and a PDF.

    `panels` is a list of dicts, one per sensor, each with "title", "fs", "x", "y", "z" (arrays of shape
    (n_events, n_samples)) and "labels" (0 for low, 1 for high, one per event). Conventions, fixed in
    outputs/notes/stage7_decisions.md before drawing: waveforms are plotted as recorded, with no realignment, filtering
    or gravity removal; time is in milliseconds from each sensor's own sampling rate, so the columns keep separate time
    axes; each row shares one acceleration axis across the sensors; traces are coloured by label, and each class has
    its pointwise median drawn in bold, dashed for low and solid for high so the classes stay distinguishable without
    colour. The median is used rather than the mean because single shocks reach 25 g. High traces are drawn first so the
    smaller low traces stay visible on top, and the PDF carries no creation date, so redrawing it from the same data
    does not change the file.
    """
    rows = [("x", "X (g)"), ("y", "Y (g)"), ("z", "Z (g)"), ("mag", "Magnitude (g)")]
    fig, axes = plt.subplots(len(rows), len(panels), figsize=(5.2 * len(panels), 10.5),
                             sharex="col", sharey="row", squeeze=False)

    for col, panel in enumerate(panels):
        labels = np.asarray(panel["labels"], dtype=int)
        n_samples = panel["x"].shape[1]
        time_ms = np.arange(n_samples) * 1000.0 / panel["fs"]
        signals = {
            "x": panel["x"],
            "y": panel["y"],
            "z": panel["z"],
            "mag": np.sqrt(panel["x"] ** 2 + panel["y"] ** 2 + panel["z"] ** 2),
        }

        for row, (key, ylabel) in enumerate(rows):
            ax = axes[row, col]
            ax.axhline(0.0, color="0.6", linewidth=0.6, zorder=0)
            for cls in (1, 0):
                traces = signals[key][labels == cls]
                ax.plot(time_ms, traces.T, color=CLASS_COLOURS[cls], linewidth=0.7, alpha=0.3)
            for cls in (0, 1):
                traces = signals[key][labels == cls]
                ax.plot(time_ms, np.median(traces, axis=0), color=CLASS_COLOURS[cls],
                        linestyle=CLASS_MEDIAN_STYLE[cls], linewidth=2.2)
            ax.grid(True, color="0.9", linewidth=0.5)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=8)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            if row == len(rows) - 1:
                ax.set_xlabel("Time (ms)", fontsize=9)

        counts = np.bincount(labels, minlength=2)
        axes[0, col].set_title(f"{panel['title']}\nn = {len(labels)} ({counts[0]} low, {counts[1]} high)",
                               fontsize=10)

    handles = []
    for cls in (0, 1):
        handles.append(plt.Line2D([], [], color=CLASS_COLOURS[cls], linewidth=0.9, alpha=0.6,
                                  label=f"{CLASS_NAMES[cls]} severity, single event"))
        handles.append(plt.Line2D([], [], color=CLASS_COLOURS[cls], linewidth=2.2,
                                  linestyle=CLASS_MEDIAN_STYLE[cls], label=f"{CLASS_NAMES[cls]} severity, median"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle("Shock waveforms by axis and magnitude, coloured by each sensor's own median-split label", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


SENSOR_COLOURS = {"top": "#009E73", "bottom": "#8B4FA8"}
SENSOR_NAMES = {"top": "Top (suspended)", "bottom": "Bottom (on rack)"}


def environmental_factors(readings, shock_times, png_path, pdf_path):
    """Draw each sensor's temperature, humidity, pressure and light over the whole export, with a strip marking every
    shock underneath, and save it as a PNG and a PDF.

    `readings` maps a sensor name to a dict of (times, values) pairs, one per quantity, already broken at gaps by
    environment.break_at_gaps; `shock_times` maps a sensor name to that sensor's shock timestamps. Conventions, fixed
    in outputs/notes/stage7_decisions.md before drawing: readings are drawn as recorded at 15-minute resolution with
    Top and Bottom overlaid; the colours differ from the low/high colours of the shock comparison; the pressure axis
    is not forced to start at zero; the shock strip marks times only and joins nothing to the readings.
    """
    quantities = [
        ("temperature_c", "Temperature (°C)"),
        ("humidity_pct", "Relative humidity (%)"),
        ("pressure_mbar", "Pressure (mbar)"),
        ("light_lux", "Light (lux)"),
    ]
    sensors = list(readings)
    fig, axes = plt.subplots(len(quantities) + 1, 1, figsize=(12.0, 11.0), sharex=True,
                             gridspec_kw={"height_ratios": [3] * len(quantities) + [0.35 * len(sensors) + 0.3]})

    for ax, (key, ylabel) in zip(axes, quantities):
        for name in sensors:
            times, values = readings[name][key]
            ax.plot(times, values, color=SENSOR_COLOURS[name], linewidth=0.6, alpha=0.85)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, color="0.9", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8)

    strip = axes[-1]
    for row, name in enumerate(sensors):
        strip.vlines(pd.to_datetime(shock_times[name]), row - 0.35, row + 0.35,
                     color=SENSOR_COLOURS[name], linewidth=0.9)
    strip.set_yticks(range(len(sensors)))
    strip.set_yticklabels([f"{SENSOR_NAMES[n]}, {len(shock_times[n])} shocks" for n in sensors], fontsize=8)
    strip.set_ylim(-0.6, len(sensors) - 0.4)
    strip.invert_yaxis()
    strip.grid(True, axis="x", color="0.9", linewidth=0.5)
    strip.set_axisbelow(True)

    first = min(readings[n]["temperature_c"][0].min() for n in sensors)
    last = max(readings[n]["temperature_c"][0].max() for n in sensors)
    strip.set_xlim(first, last)
    strip.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    strip.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    strip.tick_params(axis="x", labelsize=8, rotation=45)
    strip.set_xlabel("Date (2026, UTC+2)", fontsize=9)

    handles = [plt.Line2D([], [], color=SENSOR_COLOURS[n], linewidth=1.5, label=SENSOR_NAMES[n]) for n in sensors]
    fig.legend(handles=handles, loc="upper right", ncol=len(sensors), fontsize=9, frameon=False,
               bbox_to_anchor=(0.99, 0.985))
    fig.suptitle("Environmental readings over the whole export, with the time of every shock", fontsize=12, x=0.02,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
