#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#----------------------------------------------------------------------------
# Created By  : RJC
# Created Date: 05/08/2024

import os
from os import listdir
from os.path import isfile, join
from datetime import datetime
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
from shapely.geometry import shape
from termcolor import colored
from osgeo import gdal
import rasterio
from rasterio.mask import mask
from rasterio.features import shapes
import geopandas as gpd
from zipfile import ZipFile
import re
import scipy.ndimage
import glob
from ipywidgets import interact, FloatSlider
from skimage.segmentation import slic, mark_boundaries
from sklearn import mixture
import sys
import matplotlib.pyplot as plt
import rasterio

import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="FixedFormatter should only be used together with FixedLocator")


def scale(array, p=0, nodata=None):
    """
    This function stretches the image to a given percentage of the histogram (it works with percentiles).
    If p = 0 (default value), it uses the minimum and maximum of the image.
    Returns a new array, scaled from 0 to 1.
    """
    a = array.copy()
    a_min, a_max = np.percentile(a[a != nodata], p), np.percentile(a[a != nodata], 100 - p)
    a[a < a_min] = a_min
    a[a > a_max] = a_max
    return (a - a_min) / (a_max - a_min)


def get_rgb(a, band_list, p=0, nodata=None):
    band_list = [b - 1 for b in band_list]
    r = scale(a[band_list[0]], p, nodata)
    g = scale(a[band_list[1]], p, nodata)
    b = scale(a[band_list[2]], p, nodata)

    a_scaled = np.dstack((r, g, b))
    return a_scaled


def nequalize(array, p=2, nodata=None):
    """
    This function is similar to scale, but works for both 2D and 3D arrays.
    For 3D arrays, it returns an array with shape (band, row, column)
    so it can be used with Rasterio's show().
    """
    if len(array.shape) == 2:
        vmin, vmax = np.percentile(array[array != nodata], (p, 100 - p))
        eq_array = (array - vmin) / (vmax - vmin)
        eq_array = np.clip(eq_array, 0, 1)
    elif len(array.shape) == 3:
        eq_array = np.empty_like(array, dtype=float)
        for i in range(array.shape[0]):
            eq_array[i] = nequalize(array[i], p=p, nodata=nodata)
    return eq_array


def save_GTiff(fn, crs, transform, a, nodata=0, dtype=np.float32, bandnames=None):
    if len(a.shape) == 2:
        count = 1
    else:
        count = a.shape[0]
    with rasterio.open(
        fn,
        "w",
        driver="GTiff",
        height=a.shape[-2],
        width=a.shape[-1],
        count=count,
        dtype=dtype,
        nodata=nodata,
        crs=crs,
        transform=transform,
    ) as dst:
        if len(a.shape) == 2:
            dst.write(a.astype(dtype), 1)
            if bandnames is not None:
                dst.set_band_description(1, bandnames[0])
        else:
            for b in range(0, count):
                dst.write(a[b].astype(dtype), b + 1)
                if bandnames is not None:
                    dst.set_band_description(b + 1, bandnames[b])


def raster_to_vector(tif_path, value_field="value", output_path=None):
    with rasterio.open(tif_path) as src:
        dtype = src.dtypes[0]
        print(f"The data type of the raster is: {dtype}")
        metadata = src.meta
        features = list(shapes(src.read(), transform=metadata["transform"]))
    geom = [shape(feat[0]) for feat in features]
    vals = [feat[1] for feat in features]
    gdf = gpd.GeoDataFrame(vals, columns=[value_field], geometry=geom, dtype=dtype)
    if output_path is not None:
        gdf.set_crs(metadata["crs"], inplace=True)
        gdf.to_file(output_path, index=False)
    return gdf


def stack_dir(dir_in, fn_out=None, ext="", verbose=True):
    """
    Creates a stack with all single-band images in a directory.
    Files are sorted alphabetically by filename.
    If fn_out is provided, the stack is saved there.
    """
    files = [f for f in listdir(dir_in) if isfile(join(dir_in, f))]
    files_with_ext = [f for f in files if f.lower().endswith(ext.lower())]
    files_with_ext.sort()
    list_of_arrays = []
    for fn in files_with_ext:
        if verbose:
            print(fn)
        with rasterio.open(join(dir_in, fn)) as src:
            transform = src.transform
            crs = src.crs
            ndata = src.meta["nodata"]
            array = src.read()
            datat = array.dtype
        list_of_arrays.append(array)
    stack = np.vstack(list_of_arrays)
    if verbose:
        print(f"Collected {len(list_of_arrays)} rasters.")
    if fn_out:
        if verbose:
            print(f"Saving stack to {fn_out}.")
        save_GTiff(fn_out, crs, transform, stack, nodata=ndata, dtype=datat)

    return stack


def get_fechas(dir_in, ext="tif", verbose=True):
    """
    Extracts the sorted list of dates for MODIS files
    in a folder given by dir_in.
    The result is a list of datetime objects.
    """
    files = os.listdir(dir_in)
    files_with_ext = [f for f in files if f.lower().endswith(ext.lower())]
    files_with_ext.sort()
    sfechas = [f.split("doy")[1].split("_")[0] for f in files_with_ext]
    fechas = [datetime.strptime(f, "%Y%j") for f in sfechas]

    if verbose:
        print(f"Collected {len(fechas)} dates between {fechas[0]} and {fechas[-1]}.")

    return fechas


def resample_bands(src_bands, ref_bands):
    """
    Auxiliary function for extract_bands_Sentinel2_L1C.
    Performs resampling according to the chosen resolution.
    """
    b = src_bands.shape[0]
    r = ref_bands.shape[1]
    c = ref_bands.shape[2]
    zf_fila = float(r / src_bands.shape[1])
    zf_columna = float(c / src_bands.shape[2])
    src_resample = np.zeros((b, r, c))
    for i, band in enumerate(src_bands):
        src_resample[i] = scipy.ndimage.zoom(src_bands[i], [zf_fila, zf_columna])
    return src_resample


def get_bands(zipfilename, img_data_dir, mbb=None, verbose=True):
    """
    Auxiliary function for extract_bands_Sentinel2_L1C.
    Performs the actual extraction of bands.
    """
    os.environ["CPL_ZIP_ENCODING"] = "UTF-8"

    tileREXP = re.compile(r".*IMG_DATA/.*_B(02|03|04|08|8A|09|11|12).jp2$")
    if verbose:
        print(f"Reading ZIP {zipfilename}")

    bands_10m, bands_20m, bands_60m = [], [], []

    with ZipFile(zipfilename, "r") as zfile:
        bandfns = [x for x in zfile.namelist() if re.match(tileREXP, x)]
        bandfns.sort()
        band_names_10 = []
        band_names_20 = []
        band_names_60 = []
        for bandfn in bandfns:
            fn = f"/vsizip/{zipfilename}/{bandfn}"
            banda = bandfn.split("_B")[-1].replace(".jp2", "")
            if verbose:
                print(f"Reading {os.path.basename(fn)}.")
            with rasterio.open(fn) as src:
                crs = src.crs
                if mbb:
                    array, out_transform = mask(src, [mbb], crop=True)
                else:
                    array = src.read()
                    out_transform = src.transform
            if any(x in bandfn for x in ["B02", "B03", "B04", "B08"]):
                bands_10m.append(np.true_divide(array[0], 10000, dtype=np.float32))
                stack_10m = np.stack(bands_10m)
                band_names_10.append(banda)
            elif any(x in bandfn for x in ["B8A", "B11", "B12"]):
                bands_20m.append(np.true_divide(array[0], 10000, dtype=np.float32))
                stack_20m = np.stack(bands_20m)
                band_names_20.append(banda)
            elif any(x in bandfn for x in ["B09"]):
                bands_60m.append(np.true_divide(array[0], 10000, dtype=np.float32))
                stack_60m = np.stack(bands_60m)
                band_names_60.append(banda)

        band_names = band_names_10 + band_names_20 + band_names_60
        print(f"Band order is: {band_names}")
    return stack_10m, stack_20m, stack_60m, crs, out_transform, band_names


def extract_bands_Sentinel2_L1C_Zip(
    zipfilename,
    img_data_dir,
    mbb=None,
    verbose=True,
    resolution=None,
    compute_nbr=True,
    output_dir=None,
    sufijo=None,
):
    """Main wrapper to extract bands from a Sentinel-2 L1C ZIP."""
    bands_10m, bands_20m, bands_60m, crs, transform, band_names = get_bands(
        zipfilename, img_data_dir, mbb, verbose
    )

    out_transform = transform

    if resolution == 10:
        print(colored("Resampling to 10 m.", "cyan", attrs=["bold"]))
        bands_20m = resample_bands(bands_20m, bands_10m)
        bands_60m = resample_bands(bands_60m, bands_10m)
    elif resolution == 20:
        print(colored("Resampling to 20 m.", "cyan", attrs=["bold"]))
        bands_10m = resample_bands(bands_10m, bands_20m)
        bands_60m = resample_bands(bands_60m, bands_20m)
    else:
        print(colored("Resampling to 60 m.", "cyan", attrs=["bold"]))
        bands_10m = resample_bands(bands_10m, bands_60m)
        bands_20m = resample_bands(bands_20m, bands_60m)

    bands_comb = []
    bands_comb.extend(bands_10m)
    bands_comb.extend(bands_20m)
    bands_comb.extend(bands_60m)

    stack_total_dict = {band_names[i]: bands_comb[i] for i in range(len(band_names))}

    if compute_nbr:
        if verbose:
            print(colored("Computing NBR...", "cyan", attrs=["bold"]))
        nbr = (
            stack_total_dict["08"] - stack_total_dict["12"]
        ) / (stack_total_dict["08"] + stack_total_dict["12"])

    stack_total = np.stack(bands_comb)

    output = os.path.join(output_dir, f"NBR_{sufijo}.tif")

    if os.path.exists(output):
        os.remove(output)
    save_GTiff(output, crs, out_transform, nbr, nodata=0, dtype=np.float32)
    print(colored(f"File saved to: {output}", "yellow"))

    dict_bands = {
        "02": "02 - Blue",
        "03": "03 - Green",
        "04": "04 - Red",
        "08": "08 - NIR",
        "8A": "8A - NIR",
        "09": "09 - Water Vapour",
        "11": "11 - SWIR1",
        "12": "12 - SWIR2",
    }
    band_names_str = [dict_bands[band] for band in band_names]

    colors = ["red", "green", "yellow", "blue", "magenta", "cyan", "white"]
    colored_bands = [colored(band, colors[i % len(colors)]) for i, band in enumerate(band_names_str)]
    colored_bands_str = ", ".join(colored_bands)

    print(f"Band order is: {colored_bands_str}")

    output = os.path.join(output_dir, f"Stack_{sufijo}.tif")
    if os.path.exists(output):
        os.remove(output)
    save_GTiff(
        output,
        crs,
        out_transform,
        stack_total,
        nodata=0,
        dtype=np.float32,
        bandnames=band_names_str,
    )
    print(colored(f"File saved to: {output}", "yellow"))
    print(colored("Process completed successfully!", "green", attrs=["bold"]))

    return stack_total, crs, out_transform, nbr


def compute_mbb(fn, snap_to_grid=True, grid_step=10):
    """
    Given a vector file (shp, geojson, etc.),
    it computes the minimum bounding rectangle containing
    its first geometry, using vertices snapped
    to a grid of a given step.
    """
    gdf = gpd.read_file(fn)
    first_geom = gdf.iloc[0]["geometry"]

    x_min, y_min, x_max, y_max = first_geom.bounds
    if snap_to_grid:
        x_min = grid_step * np.floor(x_min / grid_step)
        x_max = grid_step * np.ceil(x_max / grid_step)
        y_min = grid_step * np.floor(y_min / grid_step)
        y_max = grid_step * np.ceil(y_max / grid_step)

    mbb = shape(
        {
            "type": "Polygon",
            "coordinates": [
                (
                    (x_min, y_max),
                    (x_max, y_max),
                    (x_max, y_min),
                    (x_min, y_min),
                    (x_min, y_max),
                )
            ],
        }
    )
    return mbb


def path_to_arr(path):
    """
    Read a TIF file from the path and return it as a numpy array.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"The file {path} does not exist.")

    ds = gdal.Open(path)
    arr = ds.ReadAsArray()
    return arr


def generate_dNBR(path_before, path_after, img_data_dir, proc_dir, filename):
    """
    Generates dNBR from two Sentinel-2 images.

    Parameters
    ----------
    path_before : str
        Path to the pre-event Sentinel-2 ZIP.
    path_after : str
        Path to the post-event Sentinel-2 ZIP.
    img_data_dir : str
        Directory where Sentinel-2 images are located.
    proc_dir : str
        Directory where processed files will be stored.
    filename : str
        Name of the vector file with the area of interest.

    Returns
    -------
    dNBR : numpy.ndarray
        dNBR array.
    NBR_before : numpy.ndarray
    NBR_after : numpy.ndarray
    stack_before : numpy.ndarray
    stack_after : numpy.ndarray
    """
    zipfilename_list = [path_before, path_after]
    for i, zipfilename in enumerate(zipfilename_list):
        print(colored("Running generate_dNBR...", "cyan", attrs=["bold"]))
        if i == 0:
            suffix = "before"
        else:
            suffix = "after"

        mbb = compute_mbb(filename)

        _, crs, out_transform, _ = extract_bands_Sentinel2_L1C_Zip(
            zipfilename,
            img_data_dir,
            mbb,
            verbose=True,
            resolution=20,
            compute_nbr=True,
            output_dir=proc_dir,
            sufijo=suffix,
        )

    print(colored("Generating dNBR...", "cyan", attrs=["bold"]))
    stack_before_path = os.path.join(proc_dir, "Stack_before.tif")
    stack_after_path = os.path.join(proc_dir, "Stack_after.tif")
    NBR_before_path = os.path.join(proc_dir, "NBR_before.tif")
    NBR_after_path = os.path.join(proc_dir, "NBR_after.tif")

    stack_before = path_to_arr(stack_before_path)
    stack_after = path_to_arr(stack_after_path)
    NBR_before = path_to_arr(NBR_before_path)
    NBR_after = path_to_arr(NBR_after_path)

    dNBR = NBR_before - NBR_after

    output = os.path.join(proc_dir, "dNBR.tif")

    save_GTiff(output, crs, out_transform, dNBR, nodata=0, dtype=np.float32)
    print(colored(f"File saved to: {output}", "yellow"))
    print(colored("Process completed successfully!", "green", attrs=["bold"]))

    return dNBR, NBR_before, NBR_after, stack_before, stack_after


def src_S2_from_zip(zipfilename, verbose=True):
    """
    Extracts a specific band (in this case, B02) from a Sentinel-2 ZIP file,
    using a regular expression to find the band file in the ZIP.
    """
    os.environ["CPL_ZIP_ENCODING"] = "UTF-8"

    tileREXP = re.compile(r".*_B(02).jp2$")

    if verbose:
        print(f"Reading ZIP {zipfilename}")

    array, crs, out_transform = None, None, None

    with ZipFile(zipfilename, "r") as zfile:
        bandfns = [x for x in zfile.namelist() if re.match(tileREXP, x)]

        if not bandfns:
            raise FileNotFoundError("No B02 band file was found in the ZIP.")

        for bandfn in bandfns:
            fn = f"/vsizip/{zipfilename}/{bandfn}"
            if verbose:
                print(f"Reading {os.path.basename(fn)}.")
            with rasterio.open(fn) as src:
                crs = src.crs
                array = src.read()
                out_transform = src.transform
                break

    if array is None or crs is None or out_transform is None:
        raise ValueError("The B02 band could not be correctly read from the ZIP.")

    return array, crs, out_transform


def def_proy_vec(file1_path, file2_crs, output_file=None, save_file=True):
    """
    Reprojects a vector layer to the CRS of a raster and optionally saves it
    as a new GeoPackage.
    """
    file1 = gpd.read_file(file1_path)

    crs1 = file1.crs
    print(f"CRS of initial layer (Vector): {str(crs1).upper()}")
    print(f"CRS of initial layer (Raster): {str(file2_crs).upper()}")

    if crs1 != file2_crs:
        print(
            colored(
                "CRS are different. Reprojecting GeoPackage to the raster CRS...",
                "yellow",
            )
        )

        file1_reprojected = file1.to_crs(file2_crs)

        if save_file:
            if output_file is None:
                EPSG = file2_crs.to_epsg()
                output_folder = os.path.dirname(file1_path)
                output_file = f"{output_folder}/extent_{EPSG}.gpkg"

            file1_reprojected.to_file(output_file, driver="GPKG")
            print(colored(f"Reprojected file saved to: {output_file}", "green"))
        else:
            print(
                colored(
                    "File reprojected successfully, but not saved to disk.",
                    "yellow",
                )
            )
    else:
        print(colored("CRS are equal. No reprojection needed.", "green"))
        file1_reprojected = file1.copy()

    return file1_reprojected, output_file


def open_zip_with_shp(zip_path, path_proc):
    """
    Unzips a ZIP containing a Shapefile and returns the .shp path.
    """
    folder_in_proc = os.path.join(path_proc, os.path.basename(zip_path).replace(".zip", ""))

    os.system(f"unzip -o {zip_path} -d {folder_in_proc}")

    folder_name = os.path.basename(zip_path).replace(".zip", "")
    folder_path = os.path.join(path_proc, folder_name)

    shp_path = os.path.join(folder_path, f"{folder_name}.shp")
    return shp_path


def calculo_interseccion(dNBR_vector, radio_reproyectado):
    """
    Computes the spatial intersection between burned area polygons
    and reprojected census polygons.
    """
    interseccion = gpd.overlay(dNBR_vector, radio_reproyectado, how="intersection")
    return interseccion


def porc_area_afectada(interseccion, output_path):
    """
    Computes the affected area percentage by census unit and saves the result.
    """
    interseccion["affected_area"] = interseccion[interseccion.DN == 1].area
    dissolve = interseccion.dissolve(by="link", aggfunc="sum", as_index=False)
    dissolve["percent_affected"] = (dissolve["affected_area"] / dissolve.area) * 100
    total_affected_hectares = dissolve["affected_area"].sum() / 10000

    dissolve.plot(
        column="percent_affected",
        figsize=(8, 8),
        edgecolor="black",
        cmap="OrRd",
        legend=True,
    )
    txt = f"Total affected area: {total_affected_hectares:.2f} hectares"
    txt += "\nPercentage of area affected by fires, by census tract"
    plt.title(txt)
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.tight_layout()
    plt.show()

    dissolve2 = dissolve.drop(
        columns=[
            "DN",
            "toponimo_i",
            "varon",
            "mujer",
            "totalpobl",
            "hogares",
            "viviendasp",
            "viv_part_h",
        ]
    )
    dissolve2.to_file(output_path)

    return dissolve2


def plot_map_with_slider(dissolve, dNBR_vector, radio_reproyectado):
    """
    Interactive map with a slider to filter affected percentage.
    """
    max_percentage = dissolve["percent_affected"].max()

    def plot_map(percent_affected_value):
        fig_size = 6.5
        fig, axs = plt.subplots(1, 2, figsize=(2 * fig_size, fig_size))

        # ---------------------------------------------------------------------
        # Plot 1
        ax = axs[0]
        ax.set_title(f"Map with affected percentage ≤ {percent_affected_value:.2f}%")
        filtered_data = dissolve[dissolve["percent_affected"] <= percent_affected_value]

        dissolve.plot(
            ax=ax,
            figsize=(fig_size, fig_size),
            color="indigo",
            edgecolor="gray",
            linewidth=1.5,
            zorder=1,
        )

        filtered_data.plot(
            ax=ax,
            figsize=(fig_size, fig_size),
            column="percent_affected",
            cmap="OrRd",
            edgecolor="gray",
            linewidth=1.5,
            zorder=2,
        )

        ax.set_xticklabels(
            [f"{x:,.0f}".replace(",", " ") for x in ax.get_xticks()],
            rotation=90,
            fontsize="small",
        )
        ax.set_yticklabels(
            [f"{y:,.0f}".replace(",", " ") for y in ax.get_yticks()],
            fontsize="small",
        )
        ax.set_xlabel("Longitude", fontsize="medium")
        ax.set_ylabel("Latitude", fontsize="medium")

        for i, geom in enumerate(dissolve.geometry):
            perc = dissolve["percent_affected"].iloc[i]
            label = dissolve["link"].iloc[i]
            txt = f"{perc:.2f}%\n{label}"
            x, y = geom.centroid.xy
            ax.text(
                x[0],
                y[0],
                txt,
                fontsize=7,
                ha="center",
                color="black",
                fontweight="bold",
                zorder=3,
            )

        # ---------------------------------------------------------------------
        # Plot 2
        ax = axs[1]
        ax.set_title("Affected area and census tracts")

        dNBR_vector[dNBR_vector.DN == 1].plot(
            ax=ax,
            figsize=(fig_size, fig_size),
            color="red",
            edgecolor="black",
            zorder=2,
        )

        radio_reproyectado.boundary.plot(
            ax=ax,
            color="goldenrod",
            edgecolor="black",
            zorder=3,
        )
        minx, miny, maxx, maxy = dNBR_vector.total_bounds
        ax.set_xlim(minx, maxx)
        ax.set_ylim(miny, maxy)

        ax.set_xticklabels(
            [f"{x:,.0f}".replace(",", " ") for x in ax.get_xticks()],
            rotation=90,
            fontsize="small",
        )
        ax.set_yticklabels(
            [f"{y:,.0f}".replace(",", " ") for y in ax.get_yticks()],
            fontsize="small",
        )
        ax.set_xlabel("Longitude", fontsize="medium")
        ax.set_ylabel("Latitude", fontsize="medium")
        plt.tight_layout()
        plt.show()

    max_slide_value = max(100, int(max_percentage) + 1)
    interact(
        plot_map,
        percent_affected_value=FloatSlider(
            min=0,
            max=max_slide_value,
            step=1,
            value=max_slide_value,
        ),
    )


def mean_color(image, labels):
    out = np.zeros_like(image)
    for label in np.unique(labels):
        indices = np.nonzero(labels == label)
        out[indices] = np.mean(image[indices], axis=0)
    return out


def compute_mean_data(data, labels, compute_std=False):
    data_dim = data.shape[2]
    if compute_std:
        data_dim *= 2
    nlabels = labels.max() + 1
    out = np.zeros([nlabels, data_dim])
    for label in np.unique(labels):
        datal = data[labels == label]
        if compute_std:
            label_summary = np.hstack((datal.mean(axis=0), datal.std(axis=0)))
        else:
            label_summary = datal.mean(axis=0)
        out[label] = label_summary
    return out


def create_segments_SLIC(stack_after, PATH_PROC):
    """
    Create SLIC segments on a false-color RGB composite
    (bands 12, 8A, 4 of the post-event stack).
    """
    band_list = [6, 7, 3]

    datapath = os.path.join(PATH_PROC, "NBR_after.tif")

    FcolorImg = get_rgb(stack_after, band_list, p=2, nodata=None)

    numSegments = 3000

    segments = slic(
        nequalize(FcolorImg),
        n_segments=numSegments,
        sigma=5,
        compactness=15,
    )

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.imshow(mark_boundaries(FcolorImg, segments))

    with rasterio.open(datapath) as src:
        extent = rasterio.plot.plotting_extent(src)
    ax.imshow(mark_boundaries(FcolorImg, segments), interpolation="none", extent=extent)

    ax.set_xticklabels(
        [f"{x:,.0f}".replace(",", " ") for x in ax.get_xticks()],
        rotation=90,
    )
    ax.set_yticklabels(
        [f"{y:,.0f}".replace(",", " ") for y in ax.get_yticks()]
    )
    ax.set_xlabel("Longitude", fontsize="large")
    ax.set_ylabel("Latitude", fontsize="large")
    ax.set_title("Now we classify with SLIC on false-color RGB", fontsize="xx-large")

    plt.axis("off")
    plt.tight_layout()
    plt.show()

    return segments, FcolorImg


def classify_segments(segments, FcolorImg, quemado_binario_path):
    """
    Classify SLIC segments with a GMM and compare areas per class.
    """
    mean_data = compute_mean_data(FcolorImg, segments)

    gmm = mixture.GaussianMixture(n_components=3, covariance_type="full")
    segment_labels = gmm.fit_predict(mean_data)
    l = map(lambda s: segment_labels[s], segments.flatten())
    segments_clasificados = np.array(list(l)).reshape(segments.shape)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    with rasterio.open(quemado_binario_path) as src:
        extent = rasterio.plot.plotting_extent(src)
        transform = src.transform
    ax1.imshow(segments_clasificados, interpolation="none", extent=extent)

    ax1.set_xticklabels(
        [f"{x:,.0f}".replace(",", " ") for x in ax1.get_xticks()],
        rotation=90,
    )
    ax1.set_yticklabels(
        [f"{y:,.0f}".replace(",", " ") for y in ax1.get_yticks()]
    )
    ax1.set_xlabel("Longitude", fontsize="large")
    ax1.set_ylabel("Latitude", fontsize="large")

    pixel_area = transform[0] * (-transform[4]) / 10000
    unique, counts = np.unique(segments_clasificados, return_counts=True)
    counts_dict = dict(zip(unique, counts))
    area_dict = {k: v * pixel_area for k, v in counts_dict.items()}

    ax1.set_title("Classification", fontsize="large")

    area_str = {k: f"{v:,.2f}".replace(",", " ") for k, v in area_dict.items()}
    fig.suptitle(
        f"Areas:    0->{area_str[0]} ha --- 1->{area_str[1]} ha --- 2->{area_str[2]} ha",
        fontsize="xx-large",
    )

    ax2.imshow(FcolorImg, extent=extent)
    ax2.set_xticklabels(
        [f"{x:,.0f}".replace(",", " ") for x in ax2.get_xticks()],
        rotation=90,
    )
    ax2.set_yticklabels(
        [f"{y:,.0f}".replace(",", " ") for y in ax2.get_yticks()]
    )
    ax2.set_xlabel("Longitude", fontsize="large")
    ax2.set_ylabel("Latitude", fontsize="large")
    ax2.set_title("False-color RGB")

    plt.tight_layout()
    plt.show()

    return segments_clasificados


def index_coincidence(segments_clasificados, mask_dilate):
    """
    Computes IoU between each classified segment class and the burned mask,
    and prints a qualitative table describing IoU ranges.
    """
    values = np.unique(segments_clasificados)
    segments_clasificados_list = [
        np.where(segments_clasificados == value, 1, 0) for value in values
    ]

    iou_list = []
    for i, segments_clasificados_binario in enumerate(segments_clasificados_list):
        union = np.where(mask_dilate + segments_clasificados_binario > 0, 1, 0)
        intersec = np.where(mask_dilate * segments_clasificados_binario > 0, 1, 0)
        iou = np.sum(intersec) / np.sum(union)
        print(f"Value: {values[i]} - IoU: {iou:.2f}")
        iou_list.append(iou)

    data = {
        "IoU Value": ["0.0 - 0.1", "0.1 - 0.3", "0.3 - 0.5", "0.5 - 0.7", "0.7 - 0.9", "0.9 - 1.0"],
        "Description": [
            "Very Low IoU",
            "Low IoU",
            "Moderate IoU",
            "High IoU",
            "Very High IoU",
            "Excellent IoU",
        ],
        "Explanation": [
            "Minimal overlap with ground truth; poor prediction.",
            "Some overlap, but still far from ground truth; low accuracy.",
            "Moderate overlap; some accuracy but room for improvement.",
            "Closely matches ground truth; good accuracy with most overlap.",
            "Almost complete overlap; very accurate with minor differences.",
            "Nearly complete match; highly accurate with minimal to no errors.",
        ],
    }

    df = pd.DataFrame(data)
    max_col_width = int(np.max(df["Explanation"].apply(len)))
    df["Explanation"] = df["Explanation"].apply(lambda x: str(x).ljust(max_col_width))

    print("")
    print(df.to_string(index=False, max_colwidth=max_col_width, justify="center", col_space=20))

    return iou_list


def get_crs_transfrom(path):
    """
    Returns (crs, transform) of a raster.
    """
    with rasterio.open(path) as src:
        crs = src.crs
        transform = src.transform
    return crs, transform


def plot_histogram_and_select_threshold(dNBR):
    """
    Plots the dNBR histogram and allows selecting a threshold
    by clicking on the histogram. Returns the threshold value.
    """
    vmin = np.nanpercentile(dNBR, 1)
    vmax = np.nanpercentile(dNBR, 99)
    dNBR_flatten = dNBR.flatten()
    dNBR_flatten = dNBR_flatten[(dNBR_flatten > vmin) & (dNBR_flatten < vmax)]

    selected = {"value": None}

    def onclick(event):
        """
        Callback called when clicking on the figure.
        Stores the x coordinate as the threshold in selected["value"].
        """
        x = event.xdata
        if x is None:
            message = "\rDo not click outside the histogram.          "
        else:
            selected["value"] = x
            message = f"\rSelected threshold: {x:.5f}"
        sys.stdout.write(message)
        sys.stdout.flush()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(dNBR_flatten, bins=100, color="blue", alpha=0.7)
    ax.set_title("dNBR histogram")
    ax.set_xlabel("dNBR")
    ax.set_ylabel("Frequency")
    ax.grid(True)

    fig.canvas.mpl_connect("button_press_event", onclick)

    plt.tight_layout()
    plt.show()

    return selected["value"]


def plot_threshold_and_segmentation(mask, mask_erode, mask_dilate, dNBR, threshold, burned_binary_path):
    """
    Generates a figure with:
    - binary mask,
    - histogram with threshold,
    - eroded mask,
    - dilated mask.
    """
    fig, axs = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle("User-selected threshold and generated mask", fontsize="xx-large")

    with rasterio.open(burned_binary_path) as src:
        extent = rasterio.plot.plotting_extent(src)

    # Original mask
    axs[0, 0].imshow(mask, cmap="viridis", vmin=0, vmax=1, interpolation="none", extent=extent)
    axs[0, 0].set_xticklabels(
        [f"{x:,.0f}".replace(",", " ") for x in axs[0, 0].get_xticks()],
        rotation=90,
    )
    axs[0, 0].set_yticklabels(
        [f"{y:,.0f}".replace(",", " ") for y in axs[0, 0].get_yticks()]
    )
    axs[0, 0].set_title("Burned mask", fontsize="x-large")
    axs[0, 0].set_xlabel("Longitude", fontsize="large")
    axs[0, 0].set_ylabel("Latitude", fontsize="large")
    axs[0, 0].grid()

    # Histogram with threshold
    axs[0, 1].hist(dNBR.flatten(), bins=100, color="blue", alpha=0.7, label="dNBR histogram")
    axs[0, 1].axvline(threshold, color="red", linestyle="--", linewidth=2, label=f"Threshold: {threshold:.5f}")
    axs[0, 1].set_title("dNBR histogram", fontsize="x-large")
    axs[0, 1].set_xlabel("dNBR", fontsize="large")
    axs[0, 1].set_ylabel("Frequency", fontsize="large")
    axs[0, 1].legend(fontsize="large")
    axs[0, 1].grid()

    # Eroded mask
    axs[1, 0].imshow(mask_erode, cmap="viridis", vmin=0, vmax=1, interpolation="none", extent=extent)
    axs[1, 0].set_xticklabels(
        [f"{x:,.0f}".replace(",", " ") for x in axs[1, 0].get_xticks()],
        rotation=90,
    )
    axs[1, 0].set_yticklabels(
        [f"{y:,.0f}".replace(",", " ") for y in axs[1, 0].get_yticks()]
    )
    axs[1, 0].set_title("Burned mask (erosion)", fontsize="x-large")
    axs[1, 0].set_xlabel("Longitude", fontsize="large")
    axs[1, 0].set_ylabel("Latitude", fontsize="large")
    axs[1, 0].grid()

    # Dilated mask
    axs[1, 1].imshow(mask_dilate, cmap="viridis", vmin=0, vmax=1, interpolation="none", extent=extent)
    axs[1, 1].set_xticklabels(
        [f"{x:,.0f}".replace(",", " ") for x in axs[1, 1].get_xticks()],
        rotation=90,
    )
    axs[1, 1].set_yticklabels(
        [f"{y:,.0f}".replace(",", " ") for y in axs[1, 1].get_yticks()]
    )
    axs[1, 1].set_title("Burned mask (dilation)", fontsize="x-large")
    axs[1, 1].set_xlabel("Longitude", fontsize="large")
    axs[1, 1].set_ylabel("Latitude", fontsize="large")
    axs[1, 1].grid()

    plt.tight_layout()
    plt.show()
