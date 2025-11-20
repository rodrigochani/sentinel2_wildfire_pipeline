#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utilities to download Sentinel-2 data from the Copernicus Data Space Ecosystem
using the `cdsetool` library.

The main entry point is the function `download_S2(...)`, which receives the
username, password, date, tile ID and an output folder, and returns the
local path(s) of the downloaded product(s).
"""

import os
import datetime

# -------------------------------------------------------------------------
# Import cdsetool (installed via pip)
# -------------------------------------------------------------------------
try:
    from cdsetool.query import query_features
    from cdsetool.credentials import Credentials
    from cdsetool.download import download_features
    from cdsetool.monitor import StatusMonitor
    from cdsetool.credentials import InvalidCredentialsException
except ImportError as e:
    raise ImportError(
        "Could not import 'cdsetool'.\n"
        "Install it in your environment with:\n\n"
        "    pip install cdsetool\n"
    ) from e


def download_S2(
    user_mail: str,
    user_password: str,
    startDate: str,
    tileId: str,
    path_output: str,
    processingLevel: str = "S2MSI1C",
    processingBaseline=None,
    force_download: bool = False,
    check_available_processingBaselines: bool = False,
):
    """
    Download Sentinel-2 data from the Copernicus Data Space Ecosystem (CDSE)
    into a local directory.

    Parameters
    ----------
    user_mail : str
        User email for CDSE (https://dataspace.copernicus.eu/).
    user_password : str
        Password for CDSE.
    startDate : str
        Start date of the search in the format "YYYY-MM-DD".
        The search window is [startDate, startDate + 1 day).
    tileId : str
        Sentinel-2 tile identifier (e.g. "20JLM").
    path_output : str
        Output folder where products will be stored (e.g. "data/raw").
    processingLevel : str, optional
        Processing level of the data. Typical values are:
        - "S2MSI1C"  (Level-1C)
        - "S2MSI2A"  (Level-2A)
        Default is "S2MSI1C".
    processingBaseline : str or number or None, optional
        Processing baseline of the product, e.g. "3.01" or  "5.09".
        If None, all available processing baselines are allowed.
    force_download : bool, optional
        If False (default), products that already exist on disk will
        not be downloaded again.
    check_available_processingBaselines : bool, optional
        If True, the function only prints the list of available
        processing baselines for the query and raises a ValueError.

    Returns
    -------
    list[str]
        List of local filepaths of the downloaded (or already existing)
        products.

    Raises
    ------
    ValueError
        If no products are found or if download fails.
    InvalidCredentialsException
        If the CDSE credentials are not valid.
    """
    # ------------------------------------------------------------------
    # 1) Build endDate = startDate + 1 day
    # ------------------------------------------------------------------
    start_dt = datetime.datetime.strptime(startDate, "%Y-%m-%d")
    end_dt = start_dt + datetime.timedelta(days=1)
    endDate = end_dt.strftime("%Y-%m-%d")

    # Ensure output folder exists
    os.makedirs(path_output, exist_ok=True)

    # Common query parameters
    base_query = {
        "startDate": startDate,
        "completionDate": endDate,
        "processingLevel": processingLevel,
        "tileId": tileId,
    }

    # Add processingBaseline if requested
    if processingBaseline is not None:
        base_query["processingBaseline"] = processingBaseline

    # ------------------------------------------------------------------
    # 2) Optionally check available baselines and exit
    # ------------------------------------------------------------------
    if check_available_processingBaselines:
        features = query_features("Sentinel2", base_query)
        baselines = sorted(
            set(feat["properties"].get("processingBaseline") for feat in features)
        )

        print("-" * 80)
        print("Available processing baselines for this query:")
        for i, b in enumerate(baselines, start=1):
            print(f"{i:02d} -> {b} (type: {type(b)})")
        print("-" * 80)
        raise ValueError("Only listing available processing baselines (no download).")

    # ------------------------------------------------------------------
    # 3) Query products
    # ------------------------------------------------------------------
    features = query_features("Sentinel2", base_query)

    if not features:
        print("The query did not return any product for that combination.")
        print(f"Parameters: {base_query}")
        raise ValueError("No Sentinel-2 products found for the given query.")

    # Get product titles
    filenames = [feat["properties"]["title"] for feat in features]
    filepaths = [os.path.join(path_output, fn) for fn in filenames]

    # ------------------------------------------------------------------
    # 4) If force_download=False, skip already existing products
    # ------------------------------------------------------------------
    if not force_download:
        existing = [fp for fp in filepaths if os.path.exists(fp)]
        if len(existing) == len(filepaths):
            print("All requested products are already present on disk.")
            return existing

    # ------------------------------------------------------------------
    # 5) Download
    # ------------------------------------------------------------------
    print(f"Found {len(features)} product(s). Starting download...")
    try:
        downloaded_names = list(
            download_features(
                features,
                path_output,
                {
                    "monitor": StatusMonitor(),
                    "credentials": Credentials(user_mail, user_password),
                },
            )
        )
    except InvalidCredentialsException:
        # Re-raise with a clear message
        raise InvalidCredentialsException(
            "Invalid CDSE credentials. Please check your username/password."
        )
    except Exception as e:
        print("An error occurred during download:")
        raise e

    if not downloaded_names:
        print("Download returned an empty list. Nothing was downloaded.")
        return []

    downloaded_paths = [os.path.join(path_output, fn) for fn in downloaded_names]
    return downloaded_paths


# if __name__ == "__main__":
#     # Example usage for quick local test.
#     # In normal workflows you will import `download_S2` from the notebook and
#     # pass your credentials explicitly, e.g.:
#     #
#     #   from function_downloadS2 import download_S2
#     #   from creds import COPERNICUS_USER_MAIL, COPERNICUS_USER_PASSWORD
#     #
#     #   paths = download_S2(COPERNICUS_USER_MAIL, COPERNICUS_USER_PASSWORD, ...)
#     #
#     try:
#         # Local, non-versioned credentials (creds.py is in .gitignore)
#         from creds import COPERNICUS_USER_MAIL, COPERNICUS_USER_PASSWORD
#     except ImportError:
#         raise RuntimeError(
#             "For running function_downloadS2.py as a script, create `src/creds.py` "
#             "with COPERNICUS_USER_MAIL and COPERNICUS_USER_PASSWORD, or import\n"
#             "`download_S2` from this module and pass the credentials explicitly "
#             "from your notebook."
#         )

#     OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

#     paths = download_S2(
#         COPERNICUS_USER_MAIL,
#         COPERNICUS_USER_PASSWORD,
#         startDate="2021-10-19",
#         tileId="20JLM",
#         path_output=OUTPUT_DIR,
#         processingLevel="S2MSI1C",
#         processingBaseline=None,
#         force_download=False,
#     )
#     print("Downloaded products:")
#     for p in paths:
#         print("  ", p)
