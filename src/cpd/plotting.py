"""Plotting utilities for change point detectors.

Use ``store_history=True`` when creating a detector, then call
:func:`plot_detector` after running it to visualise the monitoring state.

For BOCPD, :func:`plot_run_length_posterior` creates the classic
Adams & MacKay (2007) two-panel visualization with predictive mean/std
on top and the run-length posterior heatmap (log color scale) on the bottom.

Example::

    detector = cpd.CUSUM(h=5.0, store_history=True)
    detector.fit(ref)
    detector.detect_all(data)
    cpd.plot_detector(detector)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure

from cpd.base import DetectionResult, OnlineDetector


def plot_detector(
    detector: OnlineDetector,
    ax: matplotlib.axes.Axes | None = None,
    show_threshold: bool = True,
    show_changepoints: bool = True,
    title: str | None = None,
) -> matplotlib.axes.Axes:
    """Plot the monitoring statistic over time.

    For two-sided CUSUM variants (CUSUM, RobustCUSUM, MWCUSUM, DDPlusCUSUM),
    plots both the upper and lower cumulative sums.

    For single-statistic detectors (MCUSUM, SSCUSUM, DDCUSUM, KCD), plots
    the scalar statistic.

    For BOCPD, plots ``p_changepoint`` over time.  Use
    :func:`plot_run_length_posterior` for the full heatmap.

    Args:
        detector: A detector with ``store_history=True`` that has been run.
        ax: Matplotlib axes.  If None, creates a new figure.
        show_threshold: Draw a horizontal line at the detection threshold.
        show_changepoints: Draw vertical lines at detected change points.
        title: Plot title.  Defaults to the detector class name.

    Returns:
        The matplotlib Axes object.
    """
    import matplotlib.pyplot as plt

    history = detector.get_history()
    if not history:
        raise ValueError("History is empty — run the detector first.")

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))

    times = [r.time for r in history]
    cls_name = detector.__class__.__name__

    # Dispatch based on detector type
    if _has_two_sided_cusum(history):
        _plot_two_sided(history, times, ax)
    elif cls_name == "BOCPD":
        _plot_bocpd(history, times, ax)
    else:
        stats = [r.statistic for r in history]
        ax.plot(times, stats, linewidth=0.8, label="statistic")
        ax.set_ylabel("Statistic")

    # Threshold line
    if show_threshold:
        threshold = next((r.threshold for r in history if r.threshold is not None), None)
        if threshold is not None:
            ax.axhline(threshold, color="red", linestyle="--", linewidth=0.8, label="threshold")

    # Change point markers
    if show_changepoints:
        cp_times = [r.time for r in history if r.is_changepoint]
        for t in cp_times:
            ax.axvline(t, color="green", linestyle=":", alpha=0.7, linewidth=0.8)

    ax.set_xlabel("Time")
    ax.set_title(title or cls_name)
    ax.legend(loc="upper left", fontsize=8)

    return ax


def plot_run_length_posterior(
    detector: OnlineDetector,
    raw_data: np.ndarray | None = None,
    max_run_length: int | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (14, 7),
) -> matplotlib.figure.Figure:
    """Plot the BOCPD run-length posterior (Adams & MacKay 2007 style).

    Creates a two-panel figure:
      - **Top**: raw data in light gray with the predictive mean (solid
        black line) and 1-sigma error bars (dotted lines) overlaid.
      - **Bottom**: run-length posterior P(r_t | x_{1:t}) as a heatmap
        on a logarithmic color scale.  Darker pixels indicate higher
        probability.

    Both panels share the same x-axis so that change point markers
    are perfectly aligned.

    Args:
        detector: A BOCPD detector with ``store_history=True``.
        raw_data: The full raw time series (including reference data
            used for fit).  If provided, plotted in light gray on the
            top panel.
        max_run_length: Cap the y-axis of the heatmap.  If None,
            auto-detected from the posterior.
        title: Plot title.
        figsize: Figure size.  Default ``(14, 7)``.

    Returns:
        The matplotlib Figure.
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    history = detector.get_history()
    if not history:
        raise ValueError("History is empty — run the detector first.")

    times = np.array([r.time for r in history])

    # Predictive mean and std
    pred_means = np.array([r.metadata.get("predictive_mean", np.nan) for r in history])
    pred_stds = np.array([r.metadata.get("predictive_std", np.nan) for r in history])

    # Run-length posteriors
    posteriors = []
    for r in history:
        post = r.metadata.get("posterior")
        posteriors.append(np.asarray(post) if post is not None else np.array([0.0]))

    max_rl = max(len(p) for p in posteriors)
    if max_run_length is not None:
        max_rl = min(max_rl, max_run_length)

    heatmap = np.zeros((len(posteriors), max_rl))
    for i, p in enumerate(posteriors):
        length = min(len(p), max_rl)
        heatmap[i, :length] = p[:length]

    # Detected change points
    cp_times = [r.time for r in history if r.is_changepoint]

    # ---- Figure with gridspec: top spans full width, bottom + colorbar ----
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1, 1.2],
        width_ratios=[1, 0.02],
        hspace=0.08, wspace=0.03,
    )

    ax_data = fig.add_subplot(gs[0, 0])
    ax_rl = fig.add_subplot(gs[1, 0], sharex=ax_data)
    ax_cbar = fig.add_subplot(gs[1, 1])

    # ---- Top panel: raw data + predictive mean/std ----
    if raw_data is not None:
        t_all = np.arange(len(raw_data))
        ax_data.plot(t_all, raw_data, color="lightgray", linewidth=0.5, zorder=1)

    has_predictions = not np.all(np.isnan(pred_means))
    if has_predictions:
        ax_data.plot(times, pred_means, color="black", linewidth=1.0, zorder=2,
                     label="Predictive mean")
        ax_data.plot(times, pred_means + pred_stds, color="black", linewidth=0.5,
                     linestyle=":", zorder=2, label="±1σ")
        ax_data.plot(times, pred_means - pred_stds, color="black", linewidth=0.5,
                     linestyle=":", zorder=2)

    for t in cp_times:
        ax_data.axvline(t, color="green", linestyle=":", linewidth=0.8, alpha=0.7)

    ax_data.set_ylabel("Value")
    ax_data.set_title(title or "BOCPD")
    if has_predictions:
        ax_data.legend(loc="upper right", fontsize=7)
    plt.setp(ax_data.get_xticklabels(), visible=False)

    # ---- Bottom panel: run-length posterior heatmap (log scale) ----
    heatmap_clipped = np.clip(heatmap.T, 1e-5, 1.0)
    im = ax_rl.pcolormesh(
        times, np.arange(max_rl), heatmap_clipped,
        shading="auto",
        norm=mcolors.LogNorm(vmin=1e-5, vmax=1.0),
        cmap="gray_r",
    )
    for t in cp_times:
        ax_rl.axvline(t, color="green", linestyle=":", linewidth=0.8, alpha=0.7)

    ax_rl.set_ylabel("Run Length")
    ax_rl.set_xlabel("Time")

    fig.colorbar(im, cax=ax_cbar, label="P(run)")
    ax_cbar.tick_params(labelsize=7)

    return fig


# ------------------------------------------------------------------ #
#  Internal helpers                                                   #
# ------------------------------------------------------------------ #


def _has_two_sided_cusum(history: list[DetectionResult]) -> bool:
    """Check if the history contains two-sided CUSUM metadata (s_pos/s_neg or S_pos/S_neg)."""
    for r in history:
        if "s_pos" in r.metadata or "S_pos" in r.metadata:
            return True
    return False


def _plot_two_sided(
    history: list[DetectionResult],
    times: list[int],
    ax: matplotlib.axes.Axes,
) -> None:
    """Plot upper and lower CUSUM paths."""
    sample = next((r.metadata for r in history if r.metadata), {})
    if "s_pos" in sample:
        pos_key, neg_key = "s_pos", "s_neg"
    else:
        pos_key, neg_key = "S_pos", "S_neg"

    s_pos = [r.metadata.get(pos_key, 0.0) for r in history]
    s_neg = [r.metadata.get(neg_key, 0.0) for r in history]

    ax.plot(times, s_pos, linewidth=0.8, label="S+")
    ax.plot(times, s_neg, linewidth=0.8, label="S−")
    ax.set_ylabel("CUSUM statistic")


def _plot_bocpd(
    history: list[DetectionResult],
    times: list[int],
    ax: matplotlib.axes.Axes,
) -> None:
    """Plot p(changepoint) for BOCPD on a single axes."""
    p_cps = [r.metadata.get("p_changepoint", 0.0) for r in history]
    ax.plot(times, p_cps, linewidth=0.8, label="P(changepoint)")
    ax.set_ylabel("P(changepoint)")
