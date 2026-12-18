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
    ## 2026-12-17: + monthly maximum of daily SWE (mm) for every month, for the pre-season peak SWE of each pixel
    ##   (max over the months between the end of the pixel's previous MODIS growing season and the start of the
    ##   next one); WY1999-2024 (WY1999 = Oct 1998 - Sep 1999, so a pre-season starting in Aug 1999 is covered);
    ##   Data\UA_SWE\monthly_max\YYYYMM.tif -> UA_SWE_tif_to_dic -> Data\UA_SWE\dic\ (Jan 1999 - Dec 2024, 312
    ##   months, NaN where the water year is not released); raw nc now kept (keep_raw = True)
    def __init__(self):
        self.short_name = 'NSIDC-0719'
        self.wy_list = list(range(1999, 2025))   ## water years 1999-2024 (2026-12-17: + WY1999 for the pre-season)
        self.root = data_root + rf'UA_SWE\\'
        self.nc_dir = self.root + rf'nc\\'
        self.april1_dir = self.root + rf'april1\\'
        self.peak_dir = self.root + rf'peak\\'
        self.monthly_dir = self.root + rf'monthly_max\\'   ## 2026-12-17
        for d in [self.nc_dir, self.april1_dir, self.peak_dir, self.monthly_dir]:
            T.mk_dir(d, force=True)
        self.tif_template = data_root + rf'basedata\200902.tif'
        self.keep_raw = True   ## 2026-12-17: keep the nc, so a new window needs no new download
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
            out_m = [self.monthly_dir + f'{y}{m:02d}.tif' for y, m in self.wy_months(wy)]
            if os.path.isfile(out_a) and os.path.isfile(out_p) and all(os.path.isfile(f) for f in out_m):
                print('exists', wy)
                continue
            nc_old = [self.nc_dir + f for f in os.listdir(self.nc_dir) if f'WY{wy}' in f and f.endswith('.nc')]
            if nc_old:   ## 2026-12-17: raw file already here (keep_raw) -> no download
                self.process_one(nc_old[0], wy, out_a, out_p)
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
            if not os.path.isfile(outf):
                self.to_template(arr, lat, lon, outf)
        ## 2026-12-17: monthly maximum of daily SWE, Oct (wy-1) ... Sep (wy)
        for y, mo in self.wy_months(wy):
            outf = self.monthly_dir + f'{y}{mo:02d}.tif'
            if os.path.isfile(outf):
                continue
            sel = np.where((time.year == y) & (time.month == mo))[0]
            if len(sel) == 0:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                mx = np.nanmax(swe.isel(time=sel).values.astype(np.float32), axis=0)
            self.to_template(mx, lat, lon, outf)
        ds.close()
        print('done WY', wy, var)

    def wy_months(self, wy):
        ## (year, month) of one water year: Oct wy-1 ... Sep wy
        return [(wy - 1, m) for m in (10, 11, 12)] + [(wy, m) for m in range(1, 10)]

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


class UA_SWE_tif_to_dic:
    ## 2026-12-17: monthly_max\YYYYMM.tif -> dic\per_pix_dic_*.npy, one value per month Jan 1999 ... Dec 2024 (312),
    ##   key (r, c) of the template grid (468 x 449, same as the MODIS pixels); a month without a tif (water year not
    ##   released) is NaN, so every pixel has the full length
    def __init__(self):
        self.root = data_root + rf'UA_SWE\\'
        self.monthly_dir = self.root + rf'monthly_max\\'
        self.outdir = self.root + rf'dic\\'
        T.mk_dir(self.outdir, force=True)
        self.year_list = list(range(1999, 2025))

    def run(self):
        months = [f'{y}{m:02d}' for y in self.year_list for m in range(1, 13)]
        shape = None
        arrs = []
        missing = []
        for mm in months:
            f = self.monthly_dir + f'{mm}.tif'
            if not os.path.isfile(f):
                missing.append(mm)
                arrs.append(None)
                continue
            a = np.array(ToRaster().raster2array(f)[0], dtype=np.float32)
            a[a < 0] = np.nan
            shape = a.shape
            arrs.append(a)
        print('months:', len(months), '| missing (NaN):', missing)
        cube = np.stack([a if a is not None else np.full(shape, np.nan, dtype=np.float32) for a in arrs], axis=-1)
        row, col = shape
        temp_dic = {}
        flag = 0
        for r in tqdm(range(row), desc='output...'):
            for c in range(col):
                flag += 1
                temp_dic[(r, c)] = cube[r, c]
                if flag % 10000 == 0:
                    np.save(self.outdir + rf'per_pix_dic_%03d' % (flag / 10000), temp_dic)
                    temp_dic = {}
        np.save(self.outdir + rf'per_pix_dic_%03d' % 0, temp_dic)


def main():
    UA_SWE_processing().run()     ## 1: download WY1999-2024 (nc kept), April 1 / peak / monthly max tifs
    UA_SWE_tif_to_dic().run()     ## 2: monthly max -> dic, Jan 1999 - Dec 2024 (2026-12-17)
    pass


if __name__ == '__main__':
    main()
