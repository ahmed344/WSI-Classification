"""Shared CLI and calibration preflight for tile creation and feature extraction."""

import argparse
from collections import Counter
from pathlib import Path

from .calibration import Calibration, CalibrationResolver


PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "HE-MYO"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse common paths and options for each of the four entry points."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DATA / "Processed")
    parser.add_argument("--output-root", type=Path, default=DATA / "Processed_v2")
    parser.add_argument("--raw-root", type=Path, default=PROJECT / "data/HDD/Data/HE-MYO/Raw")
    parser.add_argument("--qc-root", type=Path, default=DATA / "Quality_controls/create_tiles_v2")
    parser.add_argument("--crop", action="append", type=Path,
                        help="Exact Class/Slide/name.ome.tiff relative to input root. Repeatable.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check all selected calibrations without loading models or writing files.")
    parser.add_argument("--refresh-calibration", action="store_true",
                        help="Re-read scan headers instead of using verified cached entries.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Use a positive batch size and a nonnegative worker count")
    for name in ("input_root", "output_root", "raw_root", "qc_root"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    for dest in (args.output_root, args.qc_root):
        for source in (args.input_root, args.raw_root):
            if dest.is_relative_to(source) or source.is_relative_to(dest):
                parser.error(f"Keep inputs and outputs separate: {source}, {dest}")
    if args.output_root.is_relative_to(args.qc_root) or args.qc_root.is_relative_to(args.output_root):
        parser.error("Keep QC outside the class/slide output tree")
    return args


def preflight(args: argparse.Namespace) -> dict[Path, Calibration]:
    """Verify every selected crop before publishing any dataset artifacts."""
    paths = sorted(args.input_root.glob("*/*/*.ome.tiff"))
    if args.crop:
        wanted = set(args.crop)
        paths = [p for p in paths if p.relative_to(args.input_root) in wanted]
        missing = wanted.difference(p.relative_to(args.input_root) for p in paths)
        if missing:
            raise FileNotFoundError(f"Unknown crop(s): {sorted(missing)}")
    if not paths:
        raise FileNotFoundError(f"No tissue crops under {args.input_root}")
    output = args.output_root
    marker = output / ".extraction_v2"
    if output.exists() and not marker.is_file() and any(output.iterdir()):
        raise ValueError(f"Refusing nonempty, unmarked output root: {output}")
    resolver = CalibrationResolver(
        args.raw_root, output / ".calibration.json",
        refresh=args.refresh_calibration, dry_run=args.dry_run,
    )
    verified = {}
    failures = []
    for path in paths:
        try:
            verified[path] = resolver.resolve(path)
        except (ValueError, OSError) as exc:
            failures.append(f"{path}: {exc}")
    if failures:
        raise ValueError("Calibration failed:\n" + "\n".join(failures))
    slides = {p.parent: c.magnification for p, c in verified.items()}
    print(f"Verified {len(slides)} slides, {len(verified)} crops. "
          f"Slides by objective: {dict(sorted(Counter(slides.values()).items()))}. "
          f"Crops by objective: {dict(sorted(Counter(c.magnification for c in verified.values()).items()))}. "
          f"NDPI fallback: {sum(c.source == 'ndpi' for c in verified.values())}", flush=True)
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
        marker.touch(exist_ok=True)
        resolver.save()
    return verified


def main(model: str | None = None, argv: list[str] | None = None) -> None:
    """Create shared tiles and optionally run a single encoder on every selected crop."""
    args = parse_args(argv)
    verified = preflight(args)
    if args.dry_run:
        return

    from tqdm import tqdm
    from .artifacts import prepare_crop

    encoder = None
    recorded = 0
    for path, calibration in tqdm(verified.items(), desc=model or "Tiles"):
        relative = path.relative_to(args.input_root)
        crop = prepare_crop(path, relative, args.output_root, args.qc_root, calibration)
        if model and not crop.has_features(model):
            if encoder is None:
                from .encoders import Encoder
                encoder = Encoder(model, PROJECT / "models", args.batch_size, args.num_workers)
            crop.save_features(model, encoder.extract(crop))
            recorded += 1
    print(f"Validated {len(verified)} grids. Wrote {recorded} new feature tensors.")
