"""Extract a single magnification alongside each crop and original tile selection."""

import argparse
import shutil
from collections import Counter
from pathlib import Path

from .calibration import Calibration, CalibrationResolver
from .scales import TARGETS, normalize_magnification, scale_tag


PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "HE-MYO"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the same scale, data and calibration options for every extractor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--magnification", choices=list(map(str, TARGETS)), default="20",
                        help="Effective magnification (default 20). Never upscale.")
    parser.add_argument("--processed-root", "--input-root", type=Path, default=DATA / "Processed",
                        help="Working dataset. New files go next to the original crops.")
    parser.add_argument("--raw-root", type=Path, default=PROJECT / "data/HDD/Data/HE-MYO/Raw")
    parser.add_argument("--qc-root", type=Path, help="Defaults to sibling Quality_controls/create_tiles")
    parser.add_argument("--crop", action="append", type=Path,
                        help="Exact Class/Slide/name.ome.tiff relative to Processed. Repeatable.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check calibration and selections and estimate storage without writes.")
    parser.add_argument("--refresh-calibration", action="store_true",
                        help="Re-read scan headers instead of using verified cached entries.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args(argv)
    args.magnification = normalize_magnification(args.magnification)
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("Use a positive batch size and a nonnegative worker count")
    args.processed_root = args.processed_root.expanduser().resolve()
    args.raw_root = args.raw_root.expanduser().resolve()
    default_qc = args.processed_root.parent / "Quality_controls/create_tiles"
    args.qc_root = (args.qc_root or default_qc).expanduser().resolve()
    for dest in (args.processed_root, args.qc_root):
        if dest.is_relative_to(args.raw_root) or args.raw_root.is_relative_to(dest):
            parser.error("Keep working files separate from the original scans")
    if args.qc_root.is_relative_to(args.processed_root) or args.processed_root.is_relative_to(args.qc_root):
        parser.error("Keep QC outside the class/slide tree")
    return args


def preflight(args: argparse.Namespace) -> dict[Path, Calibration]:
    """Cross-check the source headers and report each incompatible slide once."""
    root = args.processed_root
    paths = sorted(root.glob("*/*/*.ome.tiff"))
    if args.crop:
        wanted = set(args.crop)
        paths = [p for p in paths if p.relative_to(root) in wanted]
        missing = wanted.difference(p.relative_to(root) for p in paths)
        if missing:
            raise FileNotFoundError(f"Unknown crop(s): {sorted(missing)}")
    if not paths:
        raise FileNotFoundError(f"No tissue crops under {root}")
    resolver = CalibrationResolver(
        args.raw_root, root / ".calibration.json",
        refresh=args.refresh_calibration, dry_run=args.dry_run,
    )
    verified = {}
    failures = []
    skipped = set()
    for path in paths:
        try:
            if path.parent.resolve() != path.parent:
                raise ValueError("Slide output directory must be inside the working dataset")
            calibration = resolver.resolve(path)
            native = calibration.magnification
            if args.magnification != "native" and args.magnification > native:
                if path.parent not in skipped:
                    print(f"Skipped {path.parent.relative_to(root)}: "
                          f"native {native}x cannot supply {args.magnification}x")
                    skipped.add(path.parent)
                continue
            selection = path.with_name(path.name.removesuffix(".ome.tiff") + "_tiles.csv")
            if not selection.is_file():
                raise FileNotFoundError(f"Missing original tile selection: {selection}")
            verified[path] = calibration
        except (ValueError, OSError) as exc:
            failures.append(f"{path}: {exc}")
    if failures:
        raise ValueError("Preflight failed:\n" + "\n".join(failures))
    slides = {p.parent: c.magnification for p, c in verified.items()}
    print(f"Target {scale_tag(args.magnification)}. Eligible: {len(slides)} slides, "
          f"{len(verified)} crops. Skipped: {len(skipped)} slides, {len(paths)-len(verified)} crops. "
          f"Slides by objective: {dict(sorted(Counter(slides.values()).items()))}. "
          f"NDPI fallback: {sum(c.source == 'ndpi' for c in verified.values())}", flush=True)
    if not args.dry_run:
        resolver.save()
    return verified


def main(model: str | None = None, argv: list[str] | None = None) -> None:
    """Build the shared scale grid and optionally run a single encoder."""
    from tqdm import tqdm
    from .artifacts import FEATURE_DIMS, GridSpec, prepare_crop

    args = parse_args(argv)
    verified = preflight(args)
    encoder = None
    recorded = empty = total_tiles = 0
    models = [model] if model else list(FEATURE_DIMS)
    pending = Counter()
    upper_bound = False
    for path, calibration in tqdm(verified.items(), desc=model or "Tiles", disable=args.dry_run):
        spec = GridSpec(path, calibration, args.magnification)
        crop = prepare_crop(spec, args.qc_root, dry_run=args.dry_run)
        if crop.tiles.empty:
            tqdm.write(f"Empty crop at {scale_tag(spec.target)}: {path.relative_to(args.processed_root)}")
            empty += 1
            continue
        total_tiles += len(crop.tiles)
        if args.dry_run:
            upper_bound |= spec.side == 224 and not spec.grid.exists()
            for name in models:
                if not crop.feature_path(name).exists():
                    pending[name] += len(crop.tiles) * FEATURE_DIMS[name] * 4
        elif model and not crop.has_features(model):
            if encoder is None:
                from .encoders import Encoder
                encoder = Encoder(model, PROJECT / "models", args.batch_size, args.num_workers)
            crop.save_features(model, encoder.extract(crop))
            recorded += 1
    print(f"Nonempty grids: {len(verified)-empty}. Empty crops: {empty}. Tiles: {total_tiles}.")
    if args.dry_run:
        if upper_bound:
            print("Upper bound before applying the tissue mask to new 224-pixel children.")
        print("Estimated additional float32 feature payload, excluding headers, grids and QC:")
        for name in models:
            print(f"  {name}: {pending[name] / 2**30:.3f} GiB ({pending[name]:,} bytes)")
        free = shutil.disk_usage(args.processed_root).free
        total = sum(pending.values())
        print(f"Total {total / 2**30:.3f} GiB. Free {free / 2**30:.2f} GiB.")
        if total > free:
            print("Warning: the estimated payload exceeds free space.")
    else:
        print(f"Wrote {recorded} new feature tensors.")
