"""Figures: phase overlay, per-image report and directory summary."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from skimage import io, util

from gasfrac.analysis import Result
from gasfrac.segmentation import Segmentation

GAS = "#eb6834"
SOLID = "#3a3a38"
SERIES = "#2a78d6"
INK = "#0b0b0b"
MUTED = "#898781"
SURFACE = "#fcfcfb"
SEQUENTIAL = "Oranges"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e5e0",
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.size": 9,
    }
)


def _rgb(hex_colour: str) -> np.ndarray:
    return np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)]) / 255


def overlay(seg: Segmentation) -> np.ndarray:
    """The original image with gas tinted orange and solid shaded dark."""
    image = util.img_as_float(seg.image)
    if image.ndim == 2:
        image = np.dstack([image] * 3)
    out = image[..., :3].copy()
    out[seg.gas] = 0.5 * out[seg.gas] + 0.5 * _rgb(GAS)
    out[seg.solid] = 0.6 * out[seg.solid] + 0.4 * _rgb(SOLID)
    out[seg.excluded] = 0.4 * out[seg.excluded] + 0.6
    return out


def save_overlay(seg: Segmentation, path: Path) -> None:
    io.imsave(path, util.img_as_ubyte(np.clip(overlay(seg), 0, 1)), check_contrast=False)


def _profile_axes(ax: plt.Axes, profile: pd.DataFrame, mean: float, title: str) -> None:
    position = profile.columns[0]
    ax.plot(profile[position], profile["gas_fraction"], color=SERIES, lw=2, marker="o", ms=4)
    ax.axhline(mean, color=MUTED, lw=1, ls="--")
    ax.annotate(
        f"image mean {mean:.2f}",
        (1, mean),
        xycoords=("axes fraction", "data"),
        xytext=(-2, 3),
        textcoords="offset points",
        ha="right",
        color=MUTED,
        fontsize=8,
    )
    ax.set(xlabel=position.replace("_", " (") + ")", ylabel="gas fraction", title=title)
    ax.set_ylim(0, max(0.05, np.nanmax(profile["gas_fraction"].to_numpy(), initial=0) * 1.15))


def save_report(seg: Segmentation, result: Result, path: Path) -> None:
    height, width = seg.gas.shape
    extent = (0, width * result.pixel_size, height * result.pixel_size, 0)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.4), constrained_layout=True)
    fig.suptitle(
        f"{result.name}   gas fraction {result.gas_fraction:.3f}   porosity {result.porosity:.3f}",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
    )

    ax = axes[0, 0]
    ax.imshow(overlay(seg), extent=extent)
    ax.set_title("Segmentation")
    ax.legend(
        handles=[Patch(color=GAS, label="gas"), Patch(color=SOLID, label="solid (excluded)")],
        loc="upper right",
        fontsize=8,
        framealpha=0.9,
    )

    ax = axes[0, 1]
    low, high = np.percentile(seg.enhanced[~seg.excluded], [2, 99.5])
    ax.imshow(seg.enhanced, cmap="gray", vmin=low, vmax=high, extent=extent)
    ax.set_title("Illumination-corrected, contrast-stretched")

    ax = axes[0, 2]
    shown = ax.imshow(
        result.map,
        cmap=SEQUENTIAL,
        vmin=0,
        vmax=max(0.05, float(np.nanmax(result.map, initial=0))),
        extent=(
            0,
            result.map.shape[1] * result.tile * result.pixel_size,
            result.map.shape[0] * result.tile * result.pixel_size,
            0,
        ),
    )
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_title(f"Local gas fraction ({result.tile} px tiles)")
    fig.colorbar(shown, ax=ax, shrink=0.8, label="gas fraction")

    for ax in axes[0]:
        ax.grid(False)
        ax.set_xlabel(f"x ({result.unit})")
        ax.set_ylabel(f"y ({result.unit})")

    _profile_axes(axes[1, 0], result.profile_x, result.gas_fraction, "Gas fraction along x")
    _profile_axes(axes[1, 1], result.profile_y, result.gas_fraction, "Gas fraction along y")

    ax = axes[1, 2]
    ax.axis("off")
    total = result.gas_px + result.liquid_px + result.solid_px
    lines = [
        ("gas fraction (gas / pore)", f"{result.gas_fraction:.3f}"),
        ("porosity of pillar field", f"{result.porosity:.3f}"),
        ("gas area", f"{result.gas_px / total:.1%} of frame"),
        ("liquid area", f"{result.liquid_px / total:.1%} of frame"),
        ("solid area", f"{result.solid_px / total:.1%} of frame"),
    ]
    for i, (label, value) in enumerate(lines):
        ax.text(0.02, 0.9 - 0.13 * i, label, color=MUTED, transform=ax.transAxes, fontsize=10)
        ax.text(0.62, 0.9 - 0.13 * i, value, color=INK, transform=ax.transAxes, fontsize=10, fontweight="bold")

    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_scan_summary(summary: pd.DataFrame, profiles: dict[str, pd.DataFrame], path: Path) -> None:
    """Gas fraction per image, plus how the x/y profiles change from image to image."""
    n = len(summary)
    fig, axes = plt.subplots(1, 3, figsize=(17, max(4.5, 0.28 * n + 2)), constrained_layout=True)

    ax = axes[0]
    order = np.arange(n)
    ax.plot(summary["gas_fraction"], order, color=SERIES, lw=2, marker="o", ms=5)
    ax.set_yticks(order, summary["image"], fontsize=7 if n > 25 else 8)
    ax.set_ylim(n - 0.5, -0.5)  # same row positions as the heat maps beside it
    ax.set(xlabel="gas fraction", title="Gas fraction per image")
    ax.set_xlim(0, max(0.05, float(summary["gas_fraction"].max()) * 1.15))

    for ax, axis in zip(axes[1:], ("x", "y")):
        table = profiles[axis]
        data = table.to_numpy(dtype=float)
        shown = ax.imshow(
            data,
            aspect="auto",
            cmap=SEQUENTIAL,
            vmin=0,
            vmax=max(0.05, float(np.nanmax(data, initial=0))),
            interpolation="nearest",
        )
        ax.grid(False)
        ax.set_yticks(order, [""] * n)
        ticks = np.linspace(0, data.shape[1] - 1, min(6, data.shape[1])).round().astype(int)
        ax.set_xticks(ticks, [f"{table.columns[i]:.0f}" for i in ticks])
        ax.set(xlabel=f"{table.columns.name}", title=f"Gas fraction along {axis}, per image")
        fig.colorbar(shown, ax=ax, shrink=0.8, label="gas fraction")

    fig.savefig(path, dpi=130)
    plt.close(fig)
