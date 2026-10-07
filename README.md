Install: `git clone https://github.com/szkuds/GasFraction.git && cd GasFraction && uv sync`

# gasfrac

Gas fraction, and how it varies across the frame, from bright-field images of a
pillar micromodel. Works on a single image or on a whole directory.

```
uv run gasfrac analyze examples/sample.png
uv run gasfrac scan path/to/images --jobs 4
```

Results go to `gasfrac_output/` next to the input (change with `-o`).

## What you get

Per image:

| file | content |
|---|---|
| `<name>_report.png` | segmentation, contrast-enhanced image, local gas-fraction map, x and y profiles |
| `<name>_overlay.png` | original image with gas tinted orange and solid shaded |
| `<name>_profile_x.csv`, `<name>_profile_y.csv` | gas fraction in strips along x and y (`--bins`) |
| `<name>_map.csv` | gas fraction per square tile (`--tile`, in px) |

`scan` adds `summary.csv` (one row per image), `profiles_x.csv` /
`profiles_y.csv` (one row per image, one column per strip) and `summary.png`.

**Gas fraction = gas area / (gas area + liquid area).** Solid pillars and walls
are left out of both.

## How it works

The three phases differ by only 1-3 % in grey level, less than the illumination
gradient, so the contrast is raised in steps (all with scikit-image):

1. **Flatten** the illumination with a robust polynomial background fit. Solid
   is then slightly brighter than liquid, and gas slightly darker.
2. **Enhance outlines** with a Sato ridge filter and split the frame into
   regions along them with a watershed.
3. **Classify regions.** A region is a *pillar* if it is convex and enclosed by
   a real outline; it is *gas* if most of its outline is a thick dark line
   (meniscus or gas/solid contact) or it is clearly darker than its neighbours
   and partly dark-outlined; the rest is *liquid*. Grey levels are compared
   between neighbouring regions only, so illumination drift does not matter.

A straight wall along an image edge (the blank band at the top of the sample) is
detected and excluded; switch off with `--no-wall`.

## Checking and tuning

Always look at `<name>_overlay.png` first. If it is off:

- `--scale`: the filters expect outlines roughly 2 px wide at the working
  resolution. The default 0.5 suits 1920x1200 images like the sample; use a
  smaller value for higher-resolution images.
- `--dark-threshold`: how dark an outline must be to count as a gas boundary
  (default: automatic per image). Set a fixed value, e.g. `0.15`, when scanning
  a series that contains images with no gas at all.
- `--gas-boundary`: share of a region's outline that must be dark (default 0.7).
- `--roi x0,y0,x1,y1`: restrict the analysis to part of the frame.
- `--pixel-size 1.3 --unit um`: report positions in physical units.

Known limits: pillars whose outline is too faint to see (strongly defocused
corners) are counted as liquid, which lowers the gas fraction slightly; two
pillars fused without a line between them are not recognised as solid.

## Development

```
uv run pytest
```

`tests/test_synthetic.py` checks the pipeline against a drawn image with a known
gas fraction.
