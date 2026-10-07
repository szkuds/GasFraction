"""Check the pipeline against a drawn image whose gas fraction is known."""

import numpy as np
from scipy import ndimage as ndi
from skimage import draw, filters

from gasfrac import analyze, segment


def synthetic(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pillars on a grid in liquid, with gas filling the pores of the left third."""
    rng = np.random.default_rng(seed)
    shape = (600, 900)
    solid = np.zeros(shape, dtype=bool)
    for cy in range(60, shape[0], 120):
        for cx in range(60, shape[1], 120):
            rr, cc = draw.disk((cy, cx), 42, shape=shape)
            solid[rr, cc] = True
    gas = np.zeros(shape, dtype=bool)
    gas[:, :300] = True
    gas &= ~solid

    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]]
    image = 0.5 + 0.1 * xx / shape[1] - 0.05 * yy / shape[0]  # uneven illumination
    image = image * np.where(solid, 1.015, np.where(gas, 0.975, 1.0))
    # Faint outline around pillars in liquid, thick dark outline around gas.
    pillar_edge = ndi.binary_dilation(solid) & ~ndi.binary_erosion(solid)
    gas_edge = ndi.binary_dilation(gas, iterations=3) & ~ndi.binary_erosion(gas, iterations=2)
    image[pillar_edge] *= 0.93
    image[gas_edge] *= 0.6
    image = filters.gaussian(image, 1.0) + rng.normal(0, 0.004, shape)
    return np.clip(image, 0, 1), gas, solid


def test_gas_fraction_matches_ground_truth():
    image, gas, solid = synthetic()
    truth = gas.sum() / (~solid).sum()
    seg = segment(image)
    result = analyze(seg, bins=3)
    assert abs(result.gas_fraction - truth) < 0.04
    assert abs(seg.solid.mean() - solid.mean()) < 0.04
    # Gas sits in the left third only.
    left, middle, right = result.profile_x["gas_fraction"]
    assert left > 0.9 and middle < 0.1 and right < 0.1
