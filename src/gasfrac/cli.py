"""Command-line interface: ``gasfrac analyze IMAGE`` and ``gasfrac scan DIRECTORY``."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from skimage import io

from gasfrac.analysis import Result, analyze
from gasfrac.segmentation import Params, segment

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
OUTPUT_TAGS = ("_overlay", "_report")

Output = Annotated[Path | None, typer.Option("--output", "-o", help="Output directory.")]
Bins = Annotated[int, typer.Option(help="Number of strips for the x and y gas-fraction profiles.")]
Tile = Annotated[int, typer.Option(help="Tile size (px) of the local gas-fraction map.")]
PixelSize = Annotated[float, typer.Option(help="Physical size of one pixel; positions are reported in --unit.")]
Unit = Annotated[str, typer.Option(help="Unit of --pixel-size (e.g. um).")]
Roi = Annotated[str | None, typer.Option(help="Region of interest as x0,y0,x1,y1 in pixels.")]
Scale = Annotated[float, typer.Option(help="Down-scaling before segmenting; pick it so outlines are about 2 px wide.")]
DarkThreshold = Annotated[
    float | None,
    typer.Option(help="Darkness (0-1) of an outline that marks a gas boundary. Default: automatic."),
]
GasBoundary = Annotated[float, typer.Option(help="Share of a region's outline that must be dark for it to be gas.")]
MinPillarRadius = Annotated[float, typer.Option(help="Smallest pillar radius (px).")]
Wall = Annotated[bool, typer.Option("--wall/--no-wall", help="Detect and exclude straight solid walls.")]
Plots = Annotated[bool, typer.Option("--plots/--no-plots", help="Write the overlay and report images.")]


@dataclass
class Options:
    params: Params
    bins: int
    tile: int
    pixel_size: float
    unit: str
    plots: bool


def _parse_roi(roi: str | None) -> tuple[int, int, int, int] | None:
    if roi is None:
        return None
    try:
        x0, y0, x1, y1 = (int(v) for v in roi.split(","))
    except ValueError:
        raise typer.BadParameter("expected four integers: x0,y0,x1,y1", param_hint="--roi") from None
    if x1 <= x0 or y1 <= y0:
        raise typer.BadParameter("x1 must exceed x0 and y1 must exceed y0", param_hint="--roi")
    return x0, y0, x1, y1


def process(image_path: Path, out_dir: Path, options: Options) -> Result:
    """Analyse one image and write its outputs next to each other in ``out_dir``."""
    seg = segment(io.imread(image_path), options.params)
    result = analyze(seg, image_path.name, options.bins, options.tile, options.pixel_size, options.unit)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / image_path.stem
    result.profile_x.to_csv(f"{stem}_profile_x.csv", index=False)
    result.profile_y.to_csv(f"{stem}_profile_y.csv", index=False)
    result.map_frame().to_csv(f"{stem}_map.csv")
    if options.plots:
        from gasfrac import plotting

        plotting.save_overlay(seg, Path(f"{stem}_overlay.png"))
        plotting.save_report(seg, result, Path(f"{stem}_report.png"))
    return result


def _process_safely(args: tuple[Path, Path, Options]) -> Result | str:
    try:
        return process(*args)
    except Exception as error:  # keep a directory scan going past one bad file
        return f"{type(error).__name__}: {error}"


@app.command("analyze")
def analyze_command(
    image: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Image to analyse.")],
    output: Output = None,
    bins: Bins = 20,
    tile: Tile = 100,
    pixel_size: PixelSize = 1.0,
    unit: Unit = "px",
    roi: Roi = None,
    scale: Scale = 0.5,
    dark_threshold: DarkThreshold = None,
    gas_boundary: GasBoundary = 0.7,
    min_pillar_radius: MinPillarRadius = 8.0,
    wall: Wall = True,
    plots: Plots = True,
) -> None:
    """Gas fraction and its spatial dependence for a single image."""
    params = Params(
        scale=scale,
        dark_threshold=dark_threshold,
        gas_boundary_fraction=gas_boundary,
        min_pillar_radius=min_pillar_radius,
        detect_wall=wall,
        roi=_parse_roi(roi),
    )
    out_dir = output or image.parent / "gasfrac_output"
    result = process(image, out_dir, Options(params, bins, tile, pixel_size, unit, plots))
    pd.DataFrame([result.summary()]).to_csv(out_dir / f"{image.stem}_summary.csv", index=False)
    typer.echo(f"{image.name}: gas fraction {result.gas_fraction:.3f} (porosity {result.porosity:.3f})")
    typer.echo(f"results in {out_dir}")


@app.command("scan")
def scan_command(
    directory: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Directory with images.")],
    output: Output = None,
    pattern: Annotated[str, typer.Option(help="Glob pattern selecting the images.")] = "*",
    recursive: Annotated[bool, typer.Option(help="Also look in sub-directories.")] = False,
    jobs: Annotated[int, typer.Option("--jobs", "-j", help="Images analysed in parallel.")] = 1,
    bins: Bins = 20,
    tile: Tile = 100,
    pixel_size: PixelSize = 1.0,
    unit: Unit = "px",
    roi: Roi = None,
    scale: Scale = 0.5,
    dark_threshold: DarkThreshold = None,
    gas_boundary: GasBoundary = 0.7,
    min_pillar_radius: MinPillarRadius = 8.0,
    wall: Wall = True,
    plots: Plots = True,
) -> None:
    """Analyse every image in a directory and summarise them together."""
    out_dir = output or directory / "gasfrac_output"
    found = directory.rglob(pattern) if recursive else directory.glob(pattern)
    images = sorted(
        p
        for p in found
        if p.is_file()
        and p.suffix.lower() in IMAGE_SUFFIXES
        and out_dir.resolve() not in p.resolve().parents
        and not p.stem.endswith(OUTPUT_TAGS)
    )
    if not images:
        typer.echo(f"no images matching '{pattern}' in {directory}", err=True)
        raise typer.Exit(1)

    params = Params(
        scale=scale,
        dark_threshold=dark_threshold,
        gas_boundary_fraction=gas_boundary,
        min_pillar_radius=min_pillar_radius,
        detect_wall=wall,
        roi=_parse_roi(roi),
    )
    options = Options(params, bins, tile, pixel_size, unit, plots)
    # Mirror sub-directories so equally named images do not overwrite each other.
    tasks = [(p, out_dir / p.parent.relative_to(directory), options) for p in images]

    results: list[Result] = []
    failed: list[tuple[Path, str]] = []
    with ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else _Serial() as pool:
        for path, outcome in zip(images, pool.map(_process_safely, tasks)):
            shown = path.relative_to(directory)
            if isinstance(outcome, str):
                failed.append((path, outcome))
                typer.echo(f"{shown}: FAILED ({outcome})", err=True)
                continue
            outcome.name = str(shown)
            results.append(outcome)
            typer.echo(f"{shown}: gas fraction {outcome.gas_fraction:.3f}")

    if results:
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = pd.DataFrame([r.summary() for r in results])
        summary.to_csv(out_dir / "summary.csv", index=False)
        profiles = {}
        for axis in ("x", "y"):
            rows = {r.name: getattr(r, f"profile_{axis}") for r in results}
            # One row per image, one column per strip; position is the strip centre
            # as a percentage of the image extent so differently sized images line up.
            table = pd.DataFrame({name: p["gas_fraction"].to_numpy() for name, p in rows.items() if len(p) == bins}).T
            table.columns = pd.Index(((table.columns + 0.5) / bins * 100).round(2), name=f"{axis} (% of image)")
            table.index.name = "image"
            table.to_csv(out_dir / f"profiles_{axis}.csv")
            profiles[axis] = table
        if plots and all(len(t) == len(results) for t in profiles.values()):
            from gasfrac import plotting

            plotting.save_scan_summary(summary, profiles, out_dir / "summary.png")
        mean = summary["gas_fraction"].mean()
        typer.echo(f"{len(results)} images, mean gas fraction {mean:.3f}; results in {out_dir}")
    if failed:
        typer.echo(f"{len(failed)} of {len(images)} images failed", err=True)
        raise typer.Exit(1)


class _Serial:
    """Stand-in for a process pool that runs the work in this process."""

    def __enter__(self) -> _Serial:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    map = staticmethod(map)


def main() -> None:
    app()
