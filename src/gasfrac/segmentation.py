"""Segment a micromodel image into solid, liquid and gas.

The images are bright-field micrographs of a pillar micromodel. The raw grey
levels of the three phases differ by only a few percent, far less than the
illumination gradient across the frame, so the segmentation proceeds in steps
that each raise the contrast:

1. *Flatten* the illumination by dividing out a smooth polynomial background.
   After this the phases sit at three grey levels: solid pillars brightest,
   liquid in between, gas darkest.
2. *Enhance the outlines* with a ridge filter and cut the frame into small
   regions along them (watershed). Each pillar, gas pocket and liquid pore
   ends up as one or more regions that contain a single phase.
3. *Classify* every region from its median grey level (noise averages out over
   the region) together with how dark its outline is: gas is walled in by
   thick dark menisci, whereas pillars in liquid have only a faint outline.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from skimage import color, feature, filters, measure, morphology, segmentation, transform, util

SOLID, LIQUID, GAS = 1, 2, 3


@dataclass
class Params:
    """Tunable parameters. All lengths are in pixels of the original image."""

    scale: float = 0.5
    """Down-scaling applied before segmenting. The filters expect outlines about
    2 px wide at the working resolution; 0.5 suits 1920x1200 micrographs."""
    background_degree: int = 3
    """Degree of the polynomial used to model the illumination."""
    dark_threshold: float | None = None
    """Relative darkness (0-1) above which an outline counts as a gas boundary.
    ``None`` picks it automatically (Otsu on the outline pixels)."""
    gas_boundary_fraction: float = 0.7
    """A region is gas if at least this fraction of its outline is dark."""
    min_pillar_radius: float = 8.0
    """Bright regions smaller than this are not considered pillars."""
    grey_step: float = 0.008
    """Relative grey-level difference to its neighbours beyond which a region
    counts as clearly darker (gas-like) or brighter (solid-like)."""
    pillar_solidity: float = 0.85
    """Minimum convexity (area / convex-hull area) for a region to be a pillar."""
    detect_wall: bool = True
    """Detect straight solid walls along the image edges and exclude them."""
    roi: tuple[int, int, int, int] | None = None
    """Optional (x0, y0, x1, y1) region of interest; everything outside is ignored."""


@dataclass
class Segmentation:
    image: np.ndarray
    solid: np.ndarray
    """Pillars and walls (left out of the gas fraction)."""
    gas: np.ndarray
    liquid: np.ndarray
    excluded: np.ndarray
    """Pixels outside the region of interest (not analysed at all)."""
    enhanced: np.ndarray
    """Illumination-corrected grey image in which the three phases separate."""
    levels: dict[str, float] = field(default_factory=dict)
    """Grey level of solid and gas relative to their surroundings, and the dark threshold."""
    debug: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def pore(self) -> np.ndarray:
        return self.gas | self.liquid


def to_gray(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = image[..., :3]
        return color.rgb2gray(image)
    return util.img_as_float(image)


def content_bounds(gray: np.ndarray) -> tuple[slice, slice]:
    """Slices that trim black frame lines (e.g. from a screenshot) off the edges."""
    level = 0.3 * np.median(gray)
    rows = np.flatnonzero(gray.mean(axis=1) > level)
    cols = np.flatnonzero(gray.mean(axis=0) > level)
    if rows.size == 0 or cols.size == 0:
        return slice(0, gray.shape[0]), slice(0, gray.shape[1])
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)


def _poly_terms(x: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    return np.stack([x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)], axis=-1)


def _unit_coords(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    return xx / max(shape[1] - 1, 1) * 2 - 1, yy / max(shape[0] - 1, 1) * 2 - 1


def flatten(gray: np.ndarray, degree: int = 3) -> np.ndarray:
    """Divide out the illumination, modelled as a robustly fitted 2-D polynomial."""
    x, y = _unit_coords(gray.shape)
    step = max(1, min(gray.shape) // 150)
    sub = (slice(None, None, step), slice(None, None, step))
    terms = _poly_terms(x[sub].ravel(), y[sub].ravel(), degree)
    values = gray[sub].ravel()
    keep = np.ones(values.shape, dtype=bool)
    coef = np.zeros(terms.shape[1])
    for _ in range(6):
        coef, *_ = np.linalg.lstsq(terms[keep], values[keep], rcond=None)
        residual = values - terms @ coef
        centre = np.median(residual[keep])
        spread = 1.4826 * np.median(np.abs(residual[keep] - centre)) + 1e-9
        # Outlines and gas are darker than the bulk: drop them from the fit.
        keep = np.abs(residual - centre) < 2 * spread
    background = (_poly_terms(x.ravel(), y.ravel(), degree) @ coef).reshape(gray.shape)
    return gray / np.maximum(background, 1e-6)


def outline_mask(ridge: np.ndarray) -> np.ndarray:
    noise = np.median(ridge)
    mad = np.median(np.abs(ridge - noise)) + 1e-9
    lines = filters.apply_hysteresis_threshold(ridge, noise + 3 * mad, noise + 6 * mad)
    # Drop specks (dust, noise) but keep small rings: those are tiny bubbles.
    specks = lines & ~morphology.remove_small_objects(lines, max_size=40)
    rings = morphology.reconstruction(ndi.binary_fill_holes(specks) & ~specks, specks | ndi.binary_fill_holes(specks))
    return lines & ~(specks & ~(rings > 0))


def _longest_run(flags: np.ndarray) -> int:
    padded = np.concatenate([[False], flags, [False]]).astype(np.int8)
    changes = np.flatnonzero(np.diff(padded))
    return int((changes[1::2] - changes[::2]).max(initial=0))


def detect_walls(lines: np.ndarray, coverage: float = 0.3) -> np.ndarray:
    """Find straight solid walls parallel to the image edges.

    A wall edge is a row (or column) that is mostly outline, with a
    feature-free band on one side of it. Returns a mask of those bands.
    """
    wall = np.zeros(lines.shape, dtype=bool)
    for axis in (0, 1):
        work = lines if axis == 0 else lines.T
        out = wall if axis == 0 else wall.T
        density = work.mean(axis=1)
        profile = ndi.maximum_filter1d(density, 3)
        n = len(profile)
        for row in np.flatnonzero(profile > coverage):
            if not 8 < row < n - 8:
                continue
            # A wall edge is made of long straight stretches; aligned pillars
            # only touch a row over short arcs.
            if max(_longest_run(r) for r in work[row - 1 : row + 2]) < 0.08 * work.shape[1]:
                continue
            before = density[: row - 3].mean()
            after = density[row + 4 :].mean()
            if before < 0.3 * after:
                out[: row + 1] = True
            elif after < 0.3 * before:
                out[row:] = True
    return wall


def split_regions(ridge: np.ndarray, lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cut the frame into regions along the outlines. Returns (labels, distance to outline)."""
    distance = ndi.distance_transform_edt(~lines)
    peaks = feature.peak_local_max(filters.gaussian(distance, 1), min_distance=3, threshold_abs=1.0)
    markers = np.zeros(lines.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = segmentation.watershed(filters.gaussian(ridge, 1), markers)
    return labels, distance


def _auto_dark_threshold(values: np.ndarray) -> float:
    """Split outline pixels into faint (pillar) and dark (gas) ones."""
    if values.size < 100 or np.ptp(values) < 1e-3:
        return 0.12
    return float(np.clip(filters.threshold_otsu(values), 0.08, 0.5))


def _adjacency(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Touching label pairs (both directions) and the length of their shared outline."""
    pairs = []
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        touching = (a != b) & (a > 0) & (b > 0)
        pairs.append(np.column_stack([a[touching], b[touching]]))
    pairs = np.concatenate(pairs)
    pairs = np.concatenate([pairs, pairs[:, ::-1]])
    unique, counts = np.unique(pairs, axis=0, return_counts=True)
    return unique[:, 0], unique[:, 1], counts.astype(float)


def classify_regions(
    labels: np.ndarray,
    flat: np.ndarray,
    distance: np.ndarray,
    lines: np.ndarray,
    ignore: np.ndarray,
    params: Params,
) -> tuple[np.ndarray, dict[str, float]]:
    """Give every region a phase. Returns (phase per label, grey levels).

    ``labels`` must be 0 wherever ``ignore`` is set. Index 0 of the returned
    array is unused (labels start at 1).
    """
    n = int(labels.max())
    index = np.arange(1, n + 1)
    darkness = np.clip(1 - flat, 0, 1)
    area = np.zeros(n)
    solidity = np.zeros(n)
    for p in measure.regionprops(labels):
        area[p.label - 1] = p.area
        solidity[p.label - 1] = p.solidity
    ignored = area == 0

    # Grey level of each region, measured away from its outline.
    core = (distance > 1.5) & ~ignore
    smooth = filters.median(flat, np.ones((3, 3)))
    grey = ndi.labeled_comprehension(smooth, np.where(core, labels, 0), index, np.median, float, np.nan)
    measured = ~np.isnan(grey) & ~ignored

    # Outline of each region, leaving out the parts along the frame or a wall.
    border = np.ones(labels.shape, dtype=bool)
    border[1:-1, 1:-1] = False
    edge = segmentation.find_boundaries(labels, mode="inner")
    edge &= ~morphology.dilation(ignore | border, morphology.disk(1))
    edge_count = np.maximum(ndi.sum(edge, labels, index), 1)

    # ...how much of it follows a real outline rather than a watershed cut,
    on_line = edge & morphology.dilation(lines, morphology.disk(1))
    line_fraction = ndi.sum(on_line, labels, index) / edge_count

    # ...and how much of it is a dark (gas) line.
    edge_darkness = ndi.maximum_filter(filters.gaussian(darkness, 0.7), size=3)
    threshold = params.dark_threshold
    if threshold is None:
        threshold = _auto_dark_threshold(edge_darkness[on_line])
    dark_edge = ndi.sum(edge & (edge_darkness > threshold), labels, index)
    dark_fraction = dark_edge / edge_count

    # Grey-level step from each region to its neighbours, weighted by shared outline.
    first, second, shared = _adjacency(labels)
    both = measured[first - 1] & measured[second - 1]
    step = np.zeros(n)
    if both.any():
        f, g, w = first[both] - 1, second[both] - 1, shared[both]
        contact = np.maximum(np.bincount(f, weights=w, minlength=n), 1)
        step = np.bincount(f, weights=w * (grey[f] - grey[g]), minlength=n) / contact
    first, second = first - 1, second - 1

    # Pillars are convex and enclosed by a real outline all the way round.
    big = area >= np.pi * (params.min_pillar_radius * params.scale) ** 2
    round_ = ~ignored & big & (solidity >= params.pillar_solidity) & (line_fraction >= 0.75)
    walled = dark_fraction >= params.gas_boundary_fraction
    # A round region inside a dark outline is either a bubble or a pillar
    # surrounded by gas: the bubble is darker than its surroundings.
    darker = measured & (step < -params.grey_step)
    solid = round_ & ~darker & ~(walled & (step < 0))
    # Whatever is clearly brighter than its surroundings cannot be gas.
    bright = measured & (step > params.grey_step)

    # Gas is walled in by dark outlines. Watershed cuts through a gas pocket are
    # not dark, so outline shared with a region already known to be gas counts too.
    gas = ~ignored & ~solid & ~bright & (walled | (darker & (dark_fraction >= 0.4)))
    for _ in range(5):
        to_gas = np.bincount(first, weights=shared * gas[second], minlength=n)
        effective = np.minimum((dark_edge + to_gas) / edge_count, 1.0)
        grown = gas | (~ignored & ~solid & ~bright & (dark_fraction >= 0.4) & (effective >= 0.9))
        if np.array_equal(grown, gas):
            break
        gas = grown

    phase = np.full(n + 1, LIQUID, dtype=np.uint8)
    phase[1:][solid] = SOLID
    phase[1:][gas] = GAS

    def level(mask: np.ndarray) -> float:
        mask = mask & measured
        return float(np.median(step[mask])) if mask.any() else float("nan")

    levels = {"solid": level(solid), "gas": level(gas), "dark_threshold": float(threshold)}
    return phase, levels


def segment(image: np.ndarray, params: Params | None = None) -> Segmentation:
    params = params or Params()
    full_gray = to_gray(image)
    full_shape = full_gray.shape
    rows, cols = content_bounds(full_gray)
    if params.roi is not None:
        # The region of interest is a rectangle: simply work on that crop.
        x0, y0, x1, y1 = params.roi
        rows = slice(max(rows.start, y0), min(rows.stop, y1))
        cols = slice(max(cols.start, x0), min(cols.stop, x1))
        if rows.start >= rows.stop or cols.start >= cols.stop:
            raise ValueError(f"region of interest {params.roi} lies outside the image")
    gray = full_gray[rows, cols]

    flat_full = flatten(gray, params.background_degree)
    flat = transform.rescale(flat_full, params.scale, anti_aliasing=True) if params.scale != 1 else flat_full
    ridge = filters.sato(flat, sigmas=[1.0, 1.5], black_ridges=True)
    lines = outline_mask(ridge)

    wall = detect_walls(lines) if params.detect_wall else np.zeros(flat.shape, dtype=bool)
    labels, distance = split_regions(ridge, lines)
    # Regions must not straddle a wall or the edge of the region of interest.
    labels = measure.label(np.where(wall, 0, labels), background=0, connectivity=1)
    phase, levels = classify_regions(labels, flat, distance, lines, wall, params)
    phases = phase[labels]
    phases[wall] = SOLID

    def upscale(a: np.ndarray, fill: float = 0) -> np.ndarray:
        out = np.full(full_shape, fill, dtype=a.dtype)
        out[rows, cols] = transform.resize(a, gray.shape, order=0, anti_aliasing=False, preserve_range=True)
        return out

    phases_full = upscale(phases)
    enhanced = np.ones(full_shape)
    enhanced[rows, cols] = flat_full
    return Segmentation(
        image=np.asarray(image),
        solid=phases_full == SOLID,
        gas=phases_full == GAS,
        liquid=phases_full == LIQUID,
        excluded=phases_full == 0,
        enhanced=enhanced,
        levels=levels,
        debug={
            "labels": labels,
            "lines": lines,
            "ridge": ridge,
            "wall_full": upscale(wall),
        },
    )
