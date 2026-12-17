# coding='utf-8'
from __Global__ import *
import warnings


class UA_SWE_processing():
    ## UA SWE (University of Arizona daily 4 km SWE over CONUS, NSIDC-0719; Broxton / Zeng) for the MODIS
    ##   2000-2024 analysis (2026-12-15)
    ## per water year (Oct 1 of the year before - Sep 30): April 1 SWE and peak SWE (maximum daily SWE, Dec-May),
    ##   aggregated (area mean) from 4 km to the template grid (0.05 deg, 449 x 468), mm
    ## download: earthaccess (pip install earthaccess), needs a NASA Earthdata login (asked once, or ~/.netrc);
    ##   one netCDF per water year, deleted after processing unless self.keep_raw = True
    ## output: Data\UA_SWE\nc\ (raw), Data\UA_SWE\april1\WY{year}.tif, Data\UA_SWE\peak\WY{year}.tif
    ## check after download: the printed list of granules (which water years exist) and the variable name
    def __init__(self):
        self.short_name = 'NSIDC-0719'
        self.wy_list = list(range(2000, 2025))   ## water years 2000-2024
        self.root = data_root + rf'UA_SWE\\'
        self.nc_dir = self.root + rf'nc\\'
        self.april1_dir = self.root + rf'april1\\'
        self.peak_dir = self.root + rf'peak\\'
        for d in [self.nc_dir, self.april1_dir, self.peak_dir]:
            T.mk_dir(d, force=True)
        self.tif_template = data_root + rf'basedata\200902.tif'
        self.keep_raw = False
        self.url_pattern = 'https://daacdata.apps.nsidc.org/pub/DATASETS/nsidc0719_SWE_Snow_Depth_v1/4km_SWE_Depth_WY{wy}_v01.nc'   ## fallback, unverified path
        pass

    def run(self):
        self.download_and_process()
        pass

    def find_collection(self):
        ## 2026-12-16: search_data(short_name='NSIDC-0719') found 0 granules -> list the matching collections
        import earthaccess
        for kw in ['NSIDC-0719', 'Daily 4 km Gridded SWE and Snow Depth', 'University of Arizona SWE']:
            for c in earthaccess.search_datasets(keyword=kw):
                print(kw, '|', c.summary().get('short-name'), c.summary().get('version'), '|',
                      c['umm'].get('EntryTitle', ''))

    def download_and_process(self):
        import earthaccess
        earthaccess.login()
        self.find_collection()
        results = earthaccess.search_data(short_name=self.short_name)
        print(len(results), 'granules found by CMR search')
        for r in results:
            print(r.data_links()[0].split('/')[-1])
        for wy in self.wy_list:
            out_a, out_p = self.april1_dir + f'WY{wy}.tif', self.peak_dir + f'WY{wy}.tif'
            if os.path.isfile(out_a) and os.path.isfile(out_p):
                print('exists', wy)
                continue
            gran = [r for r in results if f'WY{wy}' in r.data_links()[0]]
            if len(gran) == 0:   ## fallback: direct NSIDC HTTPS path (Earthdata login session)
                gran = [self.url_pattern.format(wy=wy)]
            try:
                files = earthaccess.download(gran, self.nc_dir)
            except Exception as e:
                print('download failed WY', wy, e)
                continue
            if len(files) == 0 or not os.path.isfile(files[0]):
                print('no file for WY', wy, gran)
                continue
            self.process_one(files[0], wy, out_a, out_p)
            if not self.keep_raw:
                os.remove(files[0])

    def process_one(self, fpath, wy, out_a, out_p):
        ## April 1 and Dec-May peak SWE of one water year, regridded to the template (area mean)
        import xarray as xr
        ds = xr.open_dataset(fpath)
        var = 'SWE' if 'SWE' in ds else [v for v in ds.data_vars if 'swe' in v.lower()][0]
        swe = ds[var]
        time = pd.to_datetime(swe['time'].values)
        lat_name = [c for c in swe.dims if 'lat' in c.lower()][0]
        lon_name = [c for c in swe.dims if 'lon' in c.lower()][0]
        a1 = swe.sel(time=pd.Timestamp(f'{wy}-04-01')).values.astype(np.float32)
        m = (time >= pd.Timestamp(f'{wy - 1}-12-01')) & (time <= pd.Timestamp(f'{wy}-05-31'))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pk = np.nanmax(swe.isel(time=np.where(m)[0]).values.astype(np.float32), axis=0)
        lat = swe[lat_name].values
        lon = swe[lon_name].values
        for arr, outf in [(a1, out_a), (pk, out_p)]:
            self.to_template(arr, lat, lon, outf)
        ds.close()
        print('done WY', wy, var)

    def to_template(self, arr, lat, lon, outf):
        ## 4 km lat/lon grid -> template grid by area mean (rasterio reproject, average resampling)
        import rasterio
        from rasterio.warp import reproject, Resampling
        from rasterio.transform import from_origin
        if lat[0] < lat[-1]:   ## north-up
            arr = arr[::-1]
            lat = lat[::-1]
        res_x, res_y = abs(lon[1] - lon[0]), abs(lat[1] - lat[0])
        src_tr = from_origin(lon[0] - res_x / 2, lat[0] + res_y / 2, res_x, res_y)   ## cell centre -> upper-left corner
        with rasterio.open(self.tif_template) as t:
            dst = np.full((t.height, t.width), np.nan, dtype=np.float32)
            reproject(arr, dst, src_transform=src_tr, src_crs='EPSG:4326', src_nodata=np.nan,
                      dst_transform=t.transform, dst_crs=t.crs, dst_nodata=np.nan, resampling=Resampling.average)
            prof = t.profile.copy()
        prof.update(dtype='float32', nodata=np.nan, count=1, compress='lzw')
        with rasterio.open(outf, 'w', **prof) as f:
            f.write(dst, 1)


def main():
    UA_SWE_processing().run()
    pass


if __name__ == '__main__':
    main()
