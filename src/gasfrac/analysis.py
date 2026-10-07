"""Gas fraction and its spatial dependence from a segmented image.

The gas fraction is the gas area divided by the pore area (gas + liquid);
solid pillars and walls are left out of both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gasfrac.segmentation import Segmentation

MIN_PORE_SHARE = 0.02
"""Bins/tiles with less pore space than this share of their area give no value."""


@dataclass
class Result:
    name: str
    gas_fraction: float
    porosity: float
    """Pore area over analysed area (pillars count, walls and excluded pixels do not)."""
    gas_px: int
    liquid_px: int
    solid_px: int
    profile_x: pd.DataFrame
    profile_y: pd.DataFrame
    map: np.ndarray
    """Gas fraction per tile (NaN where a tile is all solid)."""
    tile: int
    pixel_size: float
    unit: str

    def summary(self) -> dict[str, float | int | str]:
        return {
            "image": self.name,
            "gas_fraction": self.gas_fraction,
            "porosity": self.porosity,
            "gas_px": self.gas_px,
            "liquid_px": self.liquid_px,
            "solid_px": self.solid_px,
        }

    def map_frame(self) -> pd.DataFrame:
        """The tile map as a table, labelled by tile-centre position."""
        rows, cols = self.map.shape
        frame = pd.DataFrame(
            self.map,
            index=pd.Index((np.arange(rows) + 0.5) * self.tile * self.pixel_size, name=f"y_{self.unit}"),
            columns=pd.Index((np.arange(cols) + 0.5) * self.tile * self.pixel_size, name=f"x_{self.unit}"),
        )
        return frame


def _fraction(gas: np.ndarray, pore: np.ndarray, area: np.ndarray) -> np.ndarray:
    out = np.full(gas.shape, np.nan)
    ok = pore >= np.maximum(MIN_PORE_SHARE * area, 1)
    out[ok] = gas[ok] / pore[ok]
    return out


def _profile(seg: Segmentation, axis: int, bins: int, pixel_size: float, unit: str) -> pd.DataFrame:
    """Gas fraction in ``bins`` strips along x (axis=1) or y (axis=0)."""
    gas = seg.gas.sum(axis=1 - axis)
    pore = seg.pore.sum(axis=1 - axis)
    analysed = (~seg.excluded).sum(axis=1 - axis)
    edges = np.linspace(0, gas.size, bins + 1).round().astype(int)
    edges = np.unique(edges)
    starts = edges[:-1]
    gas_b, pore_b, area_b = (np.add.reduceat(a, starts) for a in (gas, pore, analysed))
    name = "x" if axis == 1 else "y"
    return pd.DataFrame(
        {
            f"{name}_{unit}": (edges[:-1] + edges[1:]) / 2 * pixel_size,
            f"{name}_start_{unit}": edges[:-1] * pixel_size,
            f"{name}_end_{unit}": edges[1:] * pixel_size,
            "gas_fraction": _fraction(gas_b, pore_b, area_b),
            "gas_px": gas_b,
            "pore_px": pore_b,
        }
    )


def _tiles(mask: np.ndarray, tile: int) -> np.ndarray:
    rows = np.add.reduceat(mask.astype(np.int64), np.arange(0, mask.shape[0], tile), axis=0)
    return np.add.reduceat(rows, np.arange(0, mask.shape[1], tile), axis=1)


def analyze(
    seg: Segmentation,
    name: str = "",
    bins: int = 20,
    tile: int = 100,
    pixel_size: float = 1.0,
    unit: str = "px",
) -> Result:
    gas_px = int(seg.gas.sum())
    liquid_px = int(seg.liquid.sum())
    solid_px = int(seg.solid.sum())
    pore_px = gas_px + liquid_px
    # Walls are solid too, but porosity is only meaningful inside the pillar field.
    wall = seg.debug.get("wall_full")
    field_px = pore_px + solid_px - (int(wall.sum()) if wall is not None else 0)
    return Result(
        name=name,
        gas_fraction=gas_px / pore_px if pore_px else float("nan"),
        porosity=pore_px / field_px if field_px else float("nan"),
        gas_px=gas_px,
        liquid_px=liquid_px,
        solid_px=solid_px,
        profile_x=_profile(seg, 1, bins, pixel_size, unit),
        profile_y=_profile(seg, 0, bins, pixel_size, unit),
        map=_fraction(_tiles(seg.gas, tile), _tiles(seg.pore, tile), _tiles(~seg.excluded, tile)),
        tile=tile,
        pixel_size=pixel_size,
        unit=unit,
    )
