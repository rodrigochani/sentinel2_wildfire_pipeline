# 1) Create and activate a fresh environment
conda create -n s2wildfire python=3.9
conda activate s2wildfire

# 2) Install the main geospatial stack via conda (example)
conda install -c conda-forge gdal rasterio geopandas pyproj

# 3) Install the remaining Python packages via pip
pip install -r requirements.txt
