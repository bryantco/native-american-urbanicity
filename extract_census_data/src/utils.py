import io
import logging
import zipfile
from pathlib import Path

import polars as pl
import requests

def build_url(year: int, filename_template: str, BASE_URL: str) -> str:
    """Build the full download URL for a gazetteer file."""
    filename = filename_template.format(year=year)
    return f"{BASE_URL}/{year}_Gazetteer/{filename}"


def download_gazetteer(
    geo_type: str,
    year: int = 2025,
    output_dir: Path | None = None,
    NATIONAL_FILES: dict[str, str] = {
        "cbsa": "2025_Gaz_cbsa_national.zip",
    },
    BASE_URL: str = "https://www2.census.gov/geo/docs/maps-data/data/gazetteer"
) -> pl.DataFrame:
    """Download and parse a Census gazetteer file.

    Args:
        geo_type: Geography type key from NATIONAL_FILES ('cbsa' or 'american_indian').
        year: Gazetteer vintage year.
        output_dir: If provided, save the raw .zip here.
        NATIONAL_FILES: Dictionary mapping geo_type to filename template.
        BASE_URL: Base URL for downloading gazetteer files.

    Returns:
        Polars DataFrame of the parsed pipe-delimited file.

    Raises:
        KeyError: If geo_type is not in NATIONAL_FILES.
        requests.HTTPError: If the download fails.
    """
    if geo_type not in NATIONAL_FILES:
        raise KeyError(f"Unknown geo_type '{geo_type}'. Choose from: {list(NATIONAL_FILES)}")

    url = build_url(year, NATIONAL_FILES[geo_type])
    logger = logging.getLogger(__name__)
    logger.info("Downloading %s", url)

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        zip_path = output_dir / Path(url).name
        zip_path.write_bytes(response.content)
        logger.info("Saved to %s", zip_path)

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        txt_name = next(n for n in zf.namelist() if n.endswith(".txt"))
        with zf.open(txt_name) as f:
            return pl.read_csv(f, separator="|", infer_schema_length=0)