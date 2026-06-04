"""
Data utilities for the radar forest-disturbance prototype.

Provides:
- AOI definitions (Sumava National Park focus area).
- Google Earth Engine helpers for Sentinel-1 GRD time-series extraction.
- ALOS PALSAR / PALSAR-2 yearly global mosaic helpers (L-band).
- Hansen Global Forest Change reference helpers (validation).

GEE is the primary backend (see README) so most heavy lifting happens
server-side; only summarised arrays / CSVs are pulled to the local machine.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import ee
import pandas as pd


HANSEN_GFC_VERSION = "UMD/hansen/global_forest_change_2025_v1_13"


# ---------------------------------------------------------------------------
# AOI definitions
# ---------------------------------------------------------------------------

# Sumava NP / Bavarian Forest border. Bark beetle outbreaks (Ips typographus)
# have produced very large, well-documented spruce mortality here, especially
# during the 2018-2020 hot-drought period. Hansen forest-loss is dense.
SUMAVA_BBOX = (13.45, 48.90, 13.95, 49.20)  # (minLon, minLat, maxLon, maxLat)


@dataclass(frozen=True)
class AOI:
    name: str
    bbox: tuple[float, float, float, float]

    def to_ee(self) -> "ee.Geometry":
        minlon, minlat, maxlon, maxlat = self.bbox
        return ee.Geometry.Rectangle([minlon, minlat, maxlon, maxlat])


SUMAVA = AOI(name="sumava", bbox=SUMAVA_BBOX)


# ---------------------------------------------------------------------------
# GEE init
# ---------------------------------------------------------------------------

def init_ee(project: str | None = None) -> None:
    """Initialise Earth Engine. Assumes the user is already authenticated.

    Run ``earthengine authenticate`` once on the machine before using this.
    """
    try:
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
    except Exception:
        ee.Authenticate()
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()


# ---------------------------------------------------------------------------
# Sentinel-1 (C-band)
# ---------------------------------------------------------------------------

def get_s1_collection(
    aoi: AOI,
    start: str,
    end: str,
    orbit: str = "ASCENDING",
    polarisations: Iterable[str] = ("VV", "VH"),
) -> "ee.ImageCollection":
    """Sentinel-1 GRD IW collection, filtered to a single orbit pass for
    consistent backscatter time series.

    The COPERNICUS/S1_GRD product is already terrain-corrected (sigma0,
    log scale dB) and works well as a baseline for change detection.
    """
    pols = list(polarisations)
    coll = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi.to_ee())
        .filterDate(start, end)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", orbit))
        .filter(ee.Filter.eq("resolution_meters", 10))
    )
    for pol in pols:
        coll = coll.filter(ee.Filter.listContains("transmitterReceiverPolarisation", pol))
    return coll.select(pols)


def temporal_speckle_filter(
    coll: "ee.ImageCollection", n: int = 5
) -> "ee.ImageCollection":
    """Lightweight multi-temporal speckle reduction: replace each image with
    the mean of its ``n`` nearest-in-time neighbours (excluding itself).

    Crude but server-side cheap and good enough for time-series demos.
    """
    images = coll.sort("system:time_start").toList(coll.size())
    size = coll.size()

    def smooth(i):
        i = ee.Number(i)
        center = ee.Image(images.get(i))
        start = ee.Number(i.subtract(n // 2)).max(0)
        end = ee.Number(i.add(n // 2)).min(size.subtract(1))
        window = ee.ImageCollection.fromImages(images.slice(start, end.add(1)))
        return ee.Image(window.mean().copyProperties(center, ["system:time_start"]))

    indices = ee.List.sequence(0, size.subtract(1))
    return ee.ImageCollection(indices.map(smooth))


def extract_s1_timeseries(
    aoi: AOI,
    start: str,
    end: str,
    scale: int = 30,
    orbit: str = "ASCENDING",
) -> pd.DataFrame:
    """Pull a spatially-averaged S1 VV/VH time series for the AOI.

    Returns a tidy DataFrame: date, VV_db, VH_db, n_pixels.
    Uses ``reduceRegion`` server-side; the only thing returned to Python
    is the small list of dicts.
    """
    coll = get_s1_collection(aoi, start, end, orbit=orbit)
    geom = aoi.to_ee()

    def reduce_one(img):
        stats = img.reduceRegion(
            reducer=ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True),
            geometry=geom,
            scale=scale,
            maxPixels=1e9,
            bestEffort=True,
        )
        return ee.Feature(
            None,
            {
                "date": img.date().format("YYYY-MM-dd"),
                "VV_db": stats.get("VV_mean"),
                "VH_db": stats.get("VH_mean"),
                "n_pixels": stats.get("VV_count"),
            },
        )

    fc = ee.FeatureCollection(coll.map(reduce_one))
    feats = fc.getInfo()["features"]
    rows = [f["properties"] for f in feats]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["VV_db", "VH_db"]).sort_values("date").reset_index(drop=True)
    return df


def _assemble_chunk_matrix(
    band_names: list,
    feats: list,
    n_pts: int,
):
    """Pure-Python helper: build a (T, N) matrix from a list of GEE features.

    Each feature has ``properties`` with one entry per band name plus a
    ``pid`` (0..n_pts-1) used to slot the values into the right column.
    Missing values (None) are left as NaN. Tested without GEE.
    """
    import numpy as np

    n_t = len(band_names)
    mat = np.full((n_t, n_pts), np.nan, dtype=float)
    for f in feats:
        props = f["properties"]
        j = int(props["pid"])
        for i, name in enumerate(band_names):
            v = props.get(name)
            if v is not None:
                mat[i, j] = float(v)
    return mat


def extract_s1_pixel_stack(
    aoi: AOI,
    start: str,
    end: str,
    scale: int = 30,
    orbit: str = "ASCENDING",
    band: str = "VV",
    max_pixels: int = 300,
    forest_only: bool = True,
    treecover_threshold: int = 30,
    hansen_version: str = HANSEN_GFC_VERSION,
):
    """Return a (T, N) numpy stack and matching dates / coordinates for the AOI.

    Strategy (kept under GEE's user-memory cap):

    1. Pick ``max_pixels`` random sample points server-side, optionally
       restricted to forested pixels (Hansen treecover2000 >= threshold).
    2. Iterate over the date range **one year at a time**: for each year,
       stack the S1 collection into a multi-band image and ``sampleRegions``
       at the *fixed* point set. Each yearly chunk is small (~50 acquisitions
       x N points), so it fits easily.
    3. Concatenate chunks vertically into a (T, N) stack.

    Implementation note: ``ImageCollection.toBands()`` names output bands as
    ``<system:index>_<band>`` (e.g. ``S1A_IW_GRDH_..._VV``). We do **not**
    try to parse integer ids out of those; instead we ask GEE for the
    band-name list (which is in collection order) and align positionally
    with the date list (also in collection order).
    """
    import numpy as np

    geom = aoi.to_ee()

    # 1. Choose sample points on Hansen-forested pixels.
    hansen_tc = (
        ee.Image(hansen_version)
        .select("treecover2000")
    )
    base = hansen_tc.gte(treecover_threshold) if forest_only else hansen_tc.gte(0)
    pts_fc = base.selfMask().sample(
        region=geom,
        scale=scale,
        numPixels=max_pixels,
        geometries=True,
        seed=42,
    )
    pts_info = pts_fc.getInfo()["features"]
    if not pts_info:
        raise RuntimeError(
            "No sample points found -- AOI / forest threshold may be empty."
        )
    coords_arr = np.array([f["geometry"]["coordinates"] for f in pts_info])
    n_pts = len(coords_arr)

    # Rebuild as a FeatureCollection with a stable client-side ``pid`` so we
    # can re-align rows after sampleRegions (which may reorder features).
    pts_with_id = ee.FeatureCollection(
        [
            ee.Feature(ee.Geometry.Point(coords_arr[j].tolist()), {"pid": int(j)})
            for j in range(n_pts)
        ]
    )

    # 2. Iterate years.
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    chunks_mat: list = []
    chunks_dates: list = []

    year = start_dt.year
    while year <= end_dt.year:
        c_start = max(start_dt, pd.Timestamp(f"{year}-01-01"))
        c_end = min(end_dt + pd.Timedelta(days=1), pd.Timestamp(f"{year + 1}-01-01"))
        coll = (
            get_s1_collection(
                aoi,
                c_start.strftime("%Y-%m-%d"),
                c_end.strftime("%Y-%m-%d"),
                orbit=orbit,
            )
            .select([band])
            .sort("system:time_start")
        )
        n = coll.size().getInfo()
        if n == 0:
            year += 1
            continue

        # Dates and band names in the SAME collection order.
        times = coll.aggregate_array("system:time_start").getInfo()
        chunk_dates_full = pd.to_datetime(times, unit="ms")

        stacked = coll.toBands()
        band_names = stacked.bandNames().getInfo()  # length == n, in coll order

        sampled = stacked.sampleRegions(
            collection=pts_with_id, scale=scale, geometries=False
        )
        feats = sampled.getInfo()["features"]

        mat = _assemble_chunk_matrix(band_names, feats, n_pts)

        chunks_mat.append(mat)
        chunks_dates.append(chunk_dates_full)
        year += 1

    if not chunks_mat:
        raise RuntimeError("No Sentinel-1 data found in any yearly chunk.")

    matrix = np.vstack(chunks_mat)
    dates = pd.DatetimeIndex(np.concatenate([d.values for d in chunks_dates]))
    return matrix, dates, coords_arr


# ---------------------------------------------------------------------------
# ALOS PALSAR / PALSAR-2 yearly mosaics (L-band)
# ---------------------------------------------------------------------------

def get_palsar_mosaic(year: int) -> "ee.Image":
    """JAXA ALOS/ALOS-2 PALSAR yearly global mosaic.

    Bands: HH, HV (digital number; convert to gamma0 dB with
    ``10 * log10(DN^2) - 83.0``).
    Available 2007-2010 (ALOS) and 2015-onwards (ALOS-2).
    """
    coll = ee.ImageCollection("JAXA/ALOS/PALSAR/YEARLY/SAR")
    img = coll.filter(ee.Filter.calendarRange(year, year, "year")).first()
    return ee.Image(img)


def palsar_to_db(img: "ee.Image", bands: Iterable[str] = ("HH", "HV")) -> "ee.Image":
    """Convert PALSAR yearly mosaic DN to gamma0 dB."""
    bands = list(bands)
    dn = img.select(bands).toFloat()
    db = dn.pow(2).log10().multiply(10).subtract(83.0).rename(bands)
    return ee.Image(db.copyProperties(img, ["system:time_start"]))


# ---------------------------------------------------------------------------
# Generic point-sampling helper
# ---------------------------------------------------------------------------

def sample_image_at_coords(
    img: "ee.Image",
    coords: "np.ndarray",
    scale: int = 30,
    band: str | None = None,
):
    """Sample an Earth Engine image at a list of (lon, lat) coordinates and
    return values in the *exact same order* as ``coords``.

    Robust to:
    - features dropped by ``sampleRegions`` at masked pixels (we unmask 0 first),
    - server-side feature reordering (we tag every point with a client-side ``pid``).

    Returns a 1-D numpy array of length ``len(coords)``. Missing values stay
    as ``np.nan``.
    """
    import numpy as np

    n_pts = len(coords)
    pts = ee.FeatureCollection(
        [
            ee.Feature(ee.Geometry.Point(float(x), float(y)), {"pid": int(i)})
            for i, (x, y) in enumerate(coords)
        ]
    )
    safe = img.unmask(0)
    if band is not None:
        safe = safe.select([band])
    sampled = safe.sampleRegions(collection=pts, scale=scale, geometries=False)
    feats = sampled.getInfo()["features"]

    if not feats:
        return np.full(n_pts, np.nan, dtype=float)

    target_band = band or [k for k in feats[0]["properties"] if k != "pid"][0]

    out = np.full(n_pts, np.nan, dtype=float)
    for f in feats:
        props = f["properties"]
        j = int(props["pid"])
        v = props.get(target_band)
        if v is not None:
            out[j] = float(v)
    return out


# ---------------------------------------------------------------------------
# Hansen reference (validation)
# ---------------------------------------------------------------------------

def get_hansen_loss(aoi: AOI, version: str = HANSEN_GFC_VERSION):
    """Hansen Global Forest Change loss-year band (1=2001, 2=2002, ...).

    Returned image has bands: ``lossyear`` (uint8) and ``treecover2000``.
    """
    img = ee.Image(version).clip(aoi.to_ee())
    return img.select(["lossyear", "treecover2000"])


def hansen_loss_mask(
    aoi: AOI,
    year_start: int,
    year_end: int,
    treecover_threshold: int = 30,
) -> "ee.Image":
    """Binary loss mask: forest pixels (>=threshold tc2000) that lost cover
    between ``year_start`` and ``year_end`` inclusive.
    """
    h = get_hansen_loss(aoi)
    ly = h.select("lossyear")
    tc = h.select("treecover2000")

    y0 = year_start - 2000
    y1 = year_end - 2000
    return (
        ly.gte(y0)
        .And(ly.lte(y1))
        .And(tc.gte(treecover_threshold))
        .rename("loss")
    )


__all__ = [
    "AOI",
    "HANSEN_GFC_VERSION",
    "SUMAVA",
    "init_ee",
    "get_s1_collection",
    "temporal_speckle_filter",
    "extract_s1_timeseries",
    "extract_s1_pixel_stack",
    "_assemble_chunk_matrix",
    "sample_image_at_coords",
    "get_palsar_mosaic",
    "palsar_to_db",
    "get_hansen_loss",
    "hansen_loss_mask",
]
