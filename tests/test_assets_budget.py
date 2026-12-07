from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
MAX_BYTES = 1024 * 1024


def test_every_asset_is_at_most_one_megabyte():
    oversized = [str(p.relative_to(ASSETS)) for p in ASSETS.rglob("*") if p.is_file() and p.stat().st_size > MAX_BYTES]
    assert oversized == []
