"""Extract hoptimus embeddings with calibrated, centered tiles."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feature_extraction.pipeline import main


if __name__ == "__main__":
    main("hoptimus")
