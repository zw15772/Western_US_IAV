# coding='utf-8'
## LHSIF, batch 1: download, clip to the western US, first look (2026-12-14)
## why  : a second, photosynthesis-side vegetation signal next to SNU LAI: did SIF also hold up after 2000 while SPEI fell?
## data : LHSIF (Zou et al. 2026, ESSD 18, 55-75, doi:10.5194/essd-18-55-2026), Zenodo 16394372, CC-BY-4.0
##        far-red SIF harmonized from GOME (1995-2003), SCIAMACHY (2003-2012), GOME-2A (benchmark, 2007-2021), OCO-2,
##        LUE-downscaled to 0.05 deg, global, monthly GeoTIFF (LHSIF_YYYYMM.tif), one zip per year, 30 zips, ~6.1 GB
##        NOTE: record starts 1995, so only 5 pre-2000 years; sensor changes at ~2003 and ~2007 fall inside our window
## steps: 1 download the 30 zips (resumable, md5 checked)
##        2 clip every monthly tif straight from the zip (no unzip) to the western US box, keep the 0.05 deg grid
##        3 first look: print tif metadata, study-box mean monthly series, summer (Jul-Oct) series + trend, summer mean map
## output: Data\LHSIF\zip\, Data\LHSIF\clip_tif\, Result\Dataframe\LHSIF\inspect\
from __Global__ import *
import hashlib
from osgeo import gdal


class LHSIF_base:
    def __init__(self):
        self.datadir = data_root + rf'LHSIF\\'
        self.zipdir = self.datadir + rf'zip\\'
        self.clipdir = self.datadir + rf'clip_tif\\'
        self.outdir = result_root + rf'\Dataframe\LHSIF\inspect\\'
        T.mk_dir(self.zipdir, force=True)
        T.mk_dir(self.clipdir, force=True)
        T.mk_dir(self.outdir, force=True)
        self.year_list = list(range(1995, 2025))
        self.dic_year_list = list(range(1996, 2025))   ## 2026-12-14: dic and growing-season analyses start 1996 (1995 incomplete)
        ## clip box on the global 0.05 deg grid (edges are multiples of 0.05, so no resampling): ulx, uly, lrx, lry
        self.projwin = [-125., 49., -102., 25.]
        self.study_box = [-125, -105, 30, 45]   ## lon0, lon1, lat0, lat1 (black box on the maps)
        self.summer = [7, 8, 9, 10]


class LHSIF_download(LHSIF_base):
    def __init__(self):
        super().__init__()
        self.base = 'https://zenodo.org/records/16394372/files/'
        self.files = {
            'LHSIF_1995.zip': '22ad4a78b6b05b167eb6db2f90eb3e0c',
            'LHSIF_1996.zip': '5f3c734c9e5ec186873f8c4112e6b3d7',
            'LHSIF_1997.zip': 'fe63509bfcbea301c662361a0706d21a',
            'LHSIF_1998.zip': '06f0feff43ac3a4212f8dc2a3577d0b4',
            'LHSIF_1999.zip': '77ca3a9f874f8d5e61a534fd1c2687ed',
            'LHSIF_2000.zip': '23db8a831a14bc7507bbdd6771a0f853',
            'LHSIF_2001.zip': '389ca2df7f8be085e9dd7e659840c756',
            'LHSIF_2002.zip': '7eb520c88aa605066774f13ba5e3dc55',
            'LHSIF_2003.zip': 'f10c8429aa43f69f66d45dbc4733d9ad',
            'LHSIF_2004.zip': '0a0ba6de8c9bcf2c4ad5dee9eebaf44b',
            'LHSIF_2005.zip': '73618b44e33663e657679bc50477de03',
            'LHSIF_2006.zip': '46a8ddd4ae74ed632a015a427794c258',
            'LHSIF_2007.zip': '52d022d97dbb61d082c057bf468a715a',
            'LHSIF_2008.zip': 'e246047f4981723253af3dbc2f458c06',
            'LHSIF_2009.zip': '35d76caef2602b9a6e69a85955bc5fbc',
            'LHSIF_2010.zip': '01aec66ace7f2f60380e8fae68ffc566',
            'LHSIF_2011.zip': '04edaa3ab800ce4b929196f6690c1010',
            'LHSIF_2012.zip': '572659f051877719ae844e04f6977b8e',
            'LHSIF_2013.zip': '1ba82ebe9dcb827cdb706469491f4d6f',
            'LHSIF_2014.zip': '7c6cd827bd51cc6457aa93a309b62557',
            'LHSIF_2015.zip': '7ba7f9548e1cd77d9450eeaaa96fce6a',
            'LHSIF_2016.zip': '17986e1b70285326452f0e8641af52de',
            'LHSIF_2017.zip': 'afa7bf3b4b2b51fd181c44ca68c9477f',
            'LHSIF_2018.zip': 'c80acf979d4827f0230de9c1ea4a5eec',
            'LHSIF_2019.zip': '5e3f11a6b62f79f8dd150c81befe91df',
            'LHSIF_2020.zip': '8a4700539f05f3c05fbbd0f10bda2d72',
            'LHSIF_2021.zip': '3a65ca0c1835e0d4c4310dcc12636351',
            'LHSIF_2022.zip': 'a0175aa772bc6eb67a1bd6e50c7936bc',
            'LHSIF_2023.zip': '42c45d82013f4fbfac059c4ca15b4e3a',
            'LHSIF_2024.zip': '0848d94ffa7bf9e72e524d94893ccc67',
        }

    def run(self):
        for f, md5 in self.files.items():
            fpath = self.zipdir + f
            if os.path.isfile(fpath) and self.md5(fpath) == md5:
                print(f, 'done')
                continue
            for attempt in range(5):
                try:
                    self.get(f, fpath)
                    break
                except Exception as e:
                    print(f, 'retry', attempt + 1, e)
            ok = self.md5(fpath) == md5
            print(f, 'md5 ok' if ok else 'md5 FAILED, delete it and rerun')

    def get(self, f, fpath):
        ## resume from a partial file
        done = os.path.getsize(fpath) if os.path.isfile(fpath) else 0
        headers = {'Range': f'bytes={done}-'} if done else {}
        with requests.get(self.base + f + '?download=1', headers=headers, stream=True, timeout=60) as r:
            if r.status_code == 416:   ## already complete
                return
            r.raise_for_status()
            mode = 'ab' if (done and r.status_code == 206) else 'wb'
            if mode == 'wb':
                done = 0
            total = done + int(r.headers.get('content-length', 0))
            with open(fpath, mode) as fw:
                for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                    fw.write(chunk)
                    done += len(chunk)
                    print(f'\r{f}: {done / 1e6:.0f} / {total / 1e6:.0f} MB', end='')
            print()

    def md5(self, fpath):
        h = hashlib.md5()
        with open(fpath, 'rb') as fr:
            for chunk in iter(lambda: fr.read(8 * 1024 * 1024), b''):
                h.update(chunk)
        return h.hexdigest()


class LHSIF_clip(LHSIF_base):
    def run(self):
        for y in tqdm(self.year_list, desc='clip'):
            zf = self.zipdir + f'LHSIF_{y}.zip'
            if not os.path.isfile(zf):
                print('missing', zf)
                continue
            names = [x for x in gdal.ReadDir(f'/vsizip/{zf}') or [] if x.endswith('.tif')]
            if not names:   ## tifs may sit in a sub-folder inside the zip
                sub = gdal.ReadDir(f'/vsizip/{zf}')
                print(zf, 'no tif at the top level, content:', sub)
                continue
            for name in names:
                out = self.clipdir + name
                if os.path.isfile(out):
                    continue
                gdal.Translate(out, f'/vsizip/{zf}/{name}', projWin=self.projwin,
                               creationOptions=['COMPRESS=LZW'])


class LHSIF_inspect(LHSIF_base):
    def run(self):
        self.metadata()
        df = self.box_series()
        self.plot_series(df)
        self.plot_summer_map()

    def read(self, fpath):
        arr, originX, originY, pixelWidth, pixelHeight = ToRaster().raster2array(fpath)
        arr = np.array(arr, dtype=float)
        ds = gdal.Open(fpath)   ## keep the dataset alive, else the band is freed before GetNoDataValue
        nodata = ds.GetRasterBand(1).GetNoDataValue()
        ds = None
        if nodata is not None:
            arr[arr == nodata] = np.nan
        arr[arr < -100] = np.nan   ## catch fill values like -9999 if nodata is not set
        return arr, originX, originY, pixelWidth, pixelHeight

    def metadata(self):
        fs = sorted([x for x in os.listdir(self.clipdir) if x.endswith('.tif')])
        print('clipped tifs:', len(fs), fs[0], '...', fs[-1])
        txt = ''
        for f in [fs[0], fs[len(fs) // 2], fs[-1]]:
            ds = gdal.Open(self.clipdir + f)
            b = ds.GetRasterBand(1)
            arr, *_ = self.read(self.clipdir + f)
            txt += (f'{f}: size {ds.RasterXSize} x {ds.RasterYSize}, geotransform {ds.GetGeoTransform()}, '
                    f'dtype {gdal.GetDataTypeName(b.DataType)}, nodata {b.GetNoDataValue()}, '
                    f'scale {b.GetScale()}, offset {b.GetOffset()}, metadata {ds.GetMetadata()}, '
                    f'band metadata {b.GetMetadata()}, '
                    f'min {np.nanmin(arr):.4f}, max {np.nanmax(arr):.4f}, mean {np.nanmean(arr):.4f}\n')
        print(txt)
        open(self.outdir + 'LHSIF_metadata.txt', 'w').write(txt)

    def box_index(self, originX, originY, pixelWidth, pixelHeight, shape):
        lon0, lon1, lat0, lat1 = self.study_box
        c0 = int(round((lon0 - originX) / pixelWidth))
        c1 = int(round((lon1 - originX) / pixelWidth))
        r0 = int(round((lat1 - originY) / pixelHeight))
        r1 = int(round((lat0 - originY) / pixelHeight))
        return max(r0, 0), min(r1, shape[0]), max(c0, 0), min(c1, shape[1])

    def box_series(self):
        outf = self.outdir + 'LHSIF_study_box_monthly_mean.df'
        if os.path.isfile(outf):
            return T.load_df(outf)
        result = []
        for y in tqdm(self.year_list, desc='box mean'):
            for m in range(1, 13):
                f = self.clipdir + f'LHSIF_{y}{m:02d}.tif'
                if not os.path.isfile(f):
                    continue
                arr, originX, originY, pixelWidth, pixelHeight = self.read(f)
                r0, r1, c0, c1 = self.box_index(originX, originY, pixelWidth, pixelHeight, arr.shape)
                result.append({'year': y, 'month': m, 'SIF': np.nanmean(arr[r0:r1, c0:c1])})
        df = pd.DataFrame(result)
        T.save_df(df, outf)
        T.df_to_excel(df, outf)
        return df

    def plot_series(self, df):
        print('months per year:', df.groupby('year').size().to_dict())
        df['date'] = pd.to_datetime(dict(year=df['year'], month=df['month'], day=15))
        summer = df[df['month'].isin(self.summer)].groupby('year')['SIF'].mean()
        x = summer.index.values
        y = summer.values
        slope, intercept, r, p, se = stats.linregress(x, y)
        x2 = x[x >= 2000]
        y2 = summer.loc[x2].values
        slope2, intercept2, r2, p2, se2 = stats.linregress(x2, y2)
        with plt.rc_context({'font.size': 22}):
            fig, axs = plt.subplots(2, 1, figsize=(16, 12))
            ax = axs[0]
            ax.plot(df['date'], df['SIF'], color='k', lw=1.5)
            for xv in [2003, 2007, 2012]:   ## sensor changes (GOME->SCIAMACHY, GOME-2A start, SCIAMACHY end)
                ax.axvline(pd.Timestamp(f'{xv}-01-01'), color='grey', ls='--', lw=1.5)
            ax.set_ylabel('SIF, monthly')
            ax.set_title('LHSIF, study-box mean (-125 to -105, 30 to 45)')
            ax = axs[1]
            ax.plot(x, y, 'o-', color='tab:green', lw=2, ms=8)
            ax.plot(x, intercept + slope * x, color='k', lw=2,
                    label=f'1995-2024: {slope:.4f} /yr, p = {p:.3f}')
            ax.plot(x2, intercept2 + slope2 * x2, color='tab:red', lw=2,
                    label=f'2000-2024: {slope2:.4f} /yr, p = {p2:.3f}')
            for xv in [2003, 2007, 2012]:
                ax.axvline(xv, color='grey', ls='--', lw=1.5)
            ax.set_ylabel('SIF, summer (Jul-Oct)')
            ax.legend(fontsize=20, frameon=False)
            plt.tight_layout()
            plt.savefig(self.outdir + 'LHSIF_study_box_time_series.png', dpi=150, bbox_inches='tight')
            plt.close()

    def plot_summer_map(self):
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        stack = []
        for y in range(2000, 2025):
            for m in self.summer:
                f = self.clipdir + f'LHSIF_{y}{m:02d}.tif'
                if os.path.isfile(f):
                    arr, originX, originY, pixelWidth, pixelHeight = self.read(f)
                    stack.append(arr)
        mean = np.nanmean(np.array(stack), axis=0)
        ToRaster().array2raster(self.outdir + 'LHSIF_summer_mean_2000_2024.tif', originX, originY,
                                pixelWidth, pixelHeight, mean)
        nr, nc = mean.shape
        lons = originX + pixelWidth * (np.arange(nc) + 0.5)
        lats = originY + pixelHeight * (np.arange(nr) + 0.5)
        vmax = np.nanpercentile(mean, 98)
        levels = np.linspace(0, vmax, 11)
        with plt.rc_context({'font.size': 22}):
            fig = plt.figure(figsize=(12, 11))
            ax = plt.axes(projection=ccrs.PlateCarree())
            im = ax.pcolormesh(lons, lats, mean, cmap=plt.get_cmap('YlGn', len(levels) - 1),
                               vmin=0, vmax=vmax, transform=ccrs.PlateCarree(), shading='auto')
            ax.add_feature(cfeature.STATES, linewidth=0.8, edgecolor='k')
            ax.add_feature(cfeature.COASTLINE, linewidth=1)
            lon0, lon1, lat0, lat1 = self.study_box
            ax.plot([lon0, lon1, lon1, lon0, lon0], [lat0, lat0, lat1, lat1, lat0], color='k', lw=2.5,
                    transform=ccrs.PlateCarree())
            ax.set_extent([-125, -102, 25, 49], crs=ccrs.PlateCarree())
            gl = ax.gridlines(draw_labels=True, linewidth=0)
            gl.top_labels = False
            gl.right_labels = False
            cb = plt.colorbar(im, ax=ax, shrink=0.8, ticks=levels[::2])
            cb.set_label('SIF, summer (Jul-Oct) mean 2000-2024')
            plt.savefig(self.outdir + 'LHSIF_summer_mean_2000_2024_map.png', dpi=150, bbox_inches='tight')
            plt.close()


class LHSIF_resample(LHSIF_base):
    ## 2026-12-14: clip_tif -> exactly the 0.05 deg grid of GIMMS4g\MVC (same origin and size as GLOBMAP\MVC_005),
    ##   so the (r, c) keys of the dic are the pixels of growing_season.df; nearest neighbour, as the GLOBMAP resample
    ##   (LHSIF is already 0.05 deg, the grids differ only by a sub-pixel shift)
    def run(self):
        outdir = self.datadir + rf'resample\\'
        T.mk_dir(outdir, force=True)
        ref = gdal.Open(data_root + rf'\GIMMS4g\MVC\\198201.tif')
        gt = ref.GetGeoTransform()
        bounds = (gt[0], gt[3] + gt[5] * ref.RasterYSize, gt[0] + gt[1] * ref.RasterXSize, gt[3])
        print('reference grid:', ref.RasterYSize, 'x', ref.RasterXSize, '| bounds', bounds)
        ref = None
        for f in tqdm(T.listdir(self.clipdir), desc='resample'):
            if not f.endswith('.tif'):
                continue
            outf = outdir + f
            if os.path.isfile(outf):
                continue
            gdal.Warp(outf, self.clipdir + f, outputBounds=bounds, xRes=gt[1], yRes=abs(gt[5]),
                      dstSRS='EPSG:4326', resampleAlg='near', dstNodata=-999999)


class LHSIF_tif_to_dic(LHSIF_base):
    ## 2026-12-14: resample\LHSIF_YYYYMM.tif -> dic\per_pix_dic_*.npy, one value per month Jan 1996 ... Dec 2024 (348);
    ##   a missing month is a NaN map, so every pixel has the full length GS_LAI_long_term expects;
    ##   fill values (nodata, < -100) -> NaN; small negative SIF is kept
    def run(self):
        fdir = self.datadir + rf'resample\\'
        outdir = self.datadir + rf'dic\\'
        T.mk_dir(outdir, force=True)
        all_array = []
        shape = None
        missing = []
        for y in self.dic_year_list:
            for m in range(1, 13):
                f = fdir + f'LHSIF_{y}{m:02d}.tif'
                if not os.path.isfile(f):
                    missing.append(f'{y}{m:02d}')
                    all_array.append(None)
                    continue
                array, originX, originY, pixelWidth, pixelHeight = ToRaster().raster2array(f)
                array = np.array(array, dtype=float)
                array[array < -100] = np.nan
                shape = array.shape
                all_array.append(array)
        print('months:', len(all_array), '| missing (NaN):', missing)
        all_array = np.stack([a if a is not None else np.full(shape, np.nan) for a in all_array], axis=-1)
        row, col = shape
        temp_dic = {}
        flag = 0
        for r in tqdm(range(row), desc='output...'):
            for c in range(col):
                flag += 1
                temp_dic[(r, c)] = all_array[r, c]
                if flag % 10000 == 0:
                    np.save(outdir + rf'per_pix_dic_%03d' % (flag / 10000), temp_dic)
                    temp_dic = {}
        np.save(outdir + rf'per_pix_dic_%03d' % 0, temp_dic)


class LHSIF_GS_time_series(LHSIF_base):
    ## 2026-12-14: growing-season SIF time series, 1996-2024, area-weighted mean over the pixels of GS_LHSIF{WIN}.df
    ##   (growing_season_extraction.GS_SIF_LHSIF; SNU growing-season window per pixel, same pixels as GS_SNU{WIN}.df)
    ##   only pixels with all 29 years, so the mean is not changed by pixels dropping in and out
    ##   trend 2000-2024 with exact p; grey dashed line at 2000
    def run(self):
        from window_config import WIN, R2
        outdir = this_root + rf'{R2}\02_vegetation\LHSIF\\'
        T.mk_dir(outdir, force=True)
        df = T.load_df(result_root + rf'\Dataframe\growing_season\GS_LHSIF{WIN}.df')
        n_year = df.groupby('pix')['GS_SIF'].count()
        full = n_year[n_year == len(self.dic_year_list)].index
        print('pixels:', df['pix'].nunique(), '| with all years:', len(full))
        df = df[df['pix'].isin(full)]
        ts = df.groupby('year').apply(lambda d: np.average(d['GS_SIF'], weights=d['area_weight']))
        ts.to_csv(outdir + f'LHSIF_GS_time_series{WIN}.csv')
        x = ts.index.values
        y = ts.values
        x2 = x[x >= 2000]
        res2 = stats.linregress(x2, ts.loc[x2].values)
        with plt.rc_context({'font.size': 24}):
            fig, ax = plt.subplots(figsize=(16, 8))
            ax.plot(x, y, 'o-', color='tab:green', lw=2.5, ms=9)
            ## 2026-12-15: only the 2000-2024 trend; one dashed line at 2000 (sensor-change lines removed)
            ax.plot(x2, res2.intercept + res2.slope * x2, color='tab:red', lw=2.5,
                    label=f'2000-2024: {res2.slope:.4f} /yr, p = {res2.pvalue:.3f}')
            ax.axvline(2000, color='grey', ls='--', lw=1.5)
            ax.set_xlabel('Year')
            ax.set_ylabel('Growing-season SIF (LHSIF)')
            ax.legend(frameon=False, fontsize=22, loc='lower center')   ## 2026-12-15: upper right covered 2011, upper left covered 2008 and the 2000 line
            plt.savefig(outdir + f'LHSIF_GS_time_series{WIN}.png', dpi=300, bbox_inches='tight')
            plt.savefig(outdir + f'LHSIF_GS_time_series{WIN}.pdf', bbox_inches='tight')
            plt.close()


class GOME2B_SIF(LHSIF_base):
    ## 2026-12-20: GOME-2 SIF, KNMI SIFTER v3 monthly means (TEMIS), direct retrieval (independent of MODIS, and not
    ##   GOME-2A, the LHSIF benchmark), to check whether the post-2019 LHSIF decline is real
    ## data : Data\GOME2_SIF\tif\GOME2B_SIF{YYYY}.zip (Wen, downloaded by hand), one nc per month inside
    ##        (GOME2B_SIF{YYYY}_{MM}.nc): global 0.5 deg (lat -89.75..89.75 ascending, lon -179.75..179.75),
    ##        variable SIF (W/m2/sr/nm; stored here x 1000 = mW/m2/sr/nm); already filtered by KNMI (cloud fraction
    ##        < 0.3, SZA and VZA < 80, autocorrelation of fit residual < 0.2); GOME-2B 2012-11 ... 2023, GOME-2C 2019-2024
    ## steps: 1 clip: every monthly nc straight from the zip -> clip_tif\{sat}\SIF_YYYYMM.tif (western US box,
    ##          0.5 deg grid kept)
    ##        2 resample: -> GIMMS4g 0.05 deg grid (nearest: each 0.05 deg pixel takes the value of its 0.5 deg cell)
    ##        3 tif_to_dic: -> dic\{sat}\ (one value per month, Jan first year ... Dec last year, missing = NaN)
    ##        4 box_series: study-box monthly mean -> Result\Dataframe\GOME2_SIF\inspect\ (first look vs LHSIF)
    def __init__(self):
        super().__init__()
        self.sat = 'GOME2B'
        self.dic_year_list = list(range(2013, 2024))   ## 2012 has only Nov-Dec
        self.set_dirs()

    def set_dirs(self):
        self.datadir = data_root + rf'GOME2_SIF\\'
        self.zipdir = self.datadir + rf'tif\\'   ## the zips sit in tif\
        self.clipdir = self.datadir + rf'clip_tif\{self.sat}\\'
        self.resdir = self.datadir + rf'resample\{self.sat}\\'
        self.dicdir = self.datadir + rf'dic\{self.sat}\\'
        self.tmpdir = self.datadir + rf'nc\\'
        self.outdir = result_root + rf'\Dataframe\GOME2_SIF\inspect\\'
        for dd in [self.clipdir, self.resdir, self.dicdir, self.tmpdir, self.outdir]:
            T.mk_dir(dd, force=True)

    def run(self):
        self.clip()
        self.resample()
        self.tif_to_dic()
        self.box_series()

    def clip(self):
        import zipfile
        import xarray as xr
        lon0, lat1, lon1, lat0 = self.projwin
        zips = sorted([x for x in os.listdir(self.zipdir) if x.startswith(self.sat) and x.endswith('.zip')])
        for zf in tqdm(zips, desc=f'clip {self.sat}'):
            with zipfile.ZipFile(self.zipdir + zf) as z:
                for name in z.namelist():
                    if not name.endswith('.nc'):
                        continue
                    ym = name.replace('.nc', '').split('SIF')[-1].replace('_', '')   ## GOME2B_SIF2013_01.nc -> 201301
                    out = self.clipdir + f'SIF_{ym}.tif'
                    if os.path.isfile(out):
                        continue
                    tmp = z.extract(name, self.tmpdir)
                    ds = xr.open_dataset(tmp)
                    da = ds['SIF'].sortby('lat', ascending=False).sortby('lon')
                    da = da.sel(lat=slice(lat1, lat0), lon=slice(lon0, lon1))
                    arr = np.array(da.values, dtype=float) * 1000.   ## mW/m2/sr/nm
                    arr[~np.isfinite(arr) | (np.abs(arr) > 1e3)] = np.nan
                    lats = da['lat'].values
                    lons = da['lon'].values
                    dx = float(np.median(np.diff(lons)))
                    dy = float(np.median(np.diff(lats)))   ## negative (north to south)
                    ds.close()
                    os.remove(tmp)
                    ToRaster().array2raster(out, float(lons[0]) - dx / 2, float(lats[0]) - dy / 2, dx, dy, arr)

    def resample(self):
        ref = gdal.Open(data_root + rf'\GIMMS4g\MVC\\198201.tif')
        gt = ref.GetGeoTransform()
        bounds = (gt[0], gt[3] + gt[5] * ref.RasterYSize, gt[0] + gt[1] * ref.RasterXSize, gt[3])
        ref = None
        for f in tqdm(T.listdir(self.clipdir), desc=f'resample {self.sat}'):
            if not f.endswith('.tif') or os.path.isfile(self.resdir + f):
                continue
            gdal.Warp(self.resdir + f, self.clipdir + f, outputBounds=bounds, xRes=gt[1], yRes=abs(gt[5]),
                      dstSRS='EPSG:4326', resampleAlg='near', dstNodata=-999999)

    def tif_to_dic(self):
        ## as LHSIF_tif_to_dic: one value per month Jan(first year) ... Dec(last year), missing month = NaN map
        all_array, shape, missing = [], None, []
        for y in self.dic_year_list:
            for m in range(1, 13):
                f = self.resdir + f'SIF_{y}{m:02d}.tif'
                if not os.path.isfile(f):
                    missing.append(f'{y}{m:02d}')
                    all_array.append(None)
                    continue
                array, originX, originY, pixelWidth, pixelHeight = ToRaster().raster2array(f)
                array = np.array(array, dtype=float)
                array[array < -100] = np.nan
                shape = array.shape
                all_array.append(array)
        print(self.sat, 'months:', len(all_array), '| missing (NaN):', missing)
        all_array = np.stack([a if a is not None else np.full(shape, np.nan) for a in all_array], axis=-1)
        row, col = shape
        temp_dic = {}
        flag = 0
        for r in tqdm(range(row), desc='output...'):
            for c in range(col):
                flag += 1
                temp_dic[(r, c)] = all_array[r, c]
                if flag % 10000 == 0:
                    np.save(self.dicdir + rf'per_pix_dic_%03d' % (flag / 10000), temp_dic)
                    temp_dic = {}
        np.save(self.dicdir + rf'per_pix_dic_%03d' % 0, temp_dic)

    def regional(self):
        ## 2026-12-20: growing-season SIF over the megadrought region, as Figure 1 / VOD_processing.LPDR_regional:
        ##   megadrought pixels (mean SPEI24 2000-2024 < -0.5), GS mean over each pixel's MODIS main-season months
        ##   (half rule) from dic\{sat}\; only pixels with every year of the record (no change in composition);
        ##   relative change = area-weighted regional mean of year t / its mean over the record - 1 (%) (ratio of
        ##   means, as the 0.5 deg SIF is noisy and can be near zero in single pixels)
        ## output: {R2}\04_water_carbon\LPDR\{sat}_GS_regional_megadrought.csv (SIF in mW/m2/sr/nm, rel in %)
        from MODIS_Terra_GS_extraction import MODIS_Terra_GS_extraction
        outdir = this_root + rf'Result2\04_water_carbon\LPDR\\'
        T.mk_dir(outdir, force=True)
        outf = outdir + f'{self.sat}_GS_regional_megadrought.csv'
        md_dir = this_root + rf'Result2\01_drought\MODIS_Terra_megadrought\\'
        gs_dir = this_root + rf'Result2\02_vegetation\MODIS_Terra_GS\\'
        d = T.load_df(md_dir + 'megadrought_SPEI24.df')
        d = d[d['megadrought']]
        years = np.arange(1982, 2025)
        y0, y1 = self.dic_year_list[0], self.dic_year_list[-1]
        E = MODIS_Terra_GS_extraction()
        E.year_list = list(years)
        gs = T.load_df(gs_dir + 'growing_season_MODIS_Terra.df').loc[d.index]
        window_dic = E.monthly_window(gs)
        spatial_dic = T.load_npy_dir(self.dicdir)
        n = len(self.dic_year_list) * 12
        arr = np.full((len(d), n), np.nan, dtype=np.float32)
        for i, pix in enumerate(d.index):
            v = spatial_dic.get(pix)
            if v is not None and len(v) == n:
                arr[i] = np.array(v, dtype=float)
        del spatial_dic
        v = E.window_mean(arr, window_dic, d.index, y0)
        rec = (years >= y0) & (years <= y1)
        v[:, ~rec] = np.nan
        full = np.all(np.isfinite(v[:, rec]), axis=1)
        w = d['area_weight'].values
        print(self.sat, '| megadrought pixels:', len(d), '| with every year', y0, '-', y1, ':', int(full.sum()))
        sif = np.full(len(years), np.nan)
        sif[rec] = np.sum(v[full][:, rec] * w[full, None], axis=0) / np.sum(w[full])
        out = pd.DataFrame({'SIF': sif, 'rel': (sif / np.nanmean(sif) - 1) * 100}, index=years)
        out.index.name = 'year'
        out.to_csv(outf)
        print(out.loc[y0:y1].round(4).to_string())
        return out

    def box_series(self):
        ## study-box monthly mean of the clipped 0.5 deg tifs and the summer (Jul-Oct) mean per year (first look)
        lon0, lon1, lat0, lat1 = self.study_box
        result = []
        for f in sorted(T.listdir(self.clipdir)):
            if not f.endswith('.tif'):
                continue
            arr, originX, originY, pixelWidth, pixelHeight = ToRaster().raster2array(self.clipdir + f)
            arr = np.array(arr, dtype=float)
            arr[arr < -100] = np.nan
            c0 = int(round((lon0 - originX) / pixelWidth))
            c1 = int(round((lon1 - originX) / pixelWidth))
            r0 = int(round((lat1 - originY) / pixelHeight))
            r1 = int(round((lat0 - originY) / pixelHeight))
            ym = f[4:10]
            result.append({'year': int(ym[:4]), 'month': int(ym[4:]),
                           'SIF': np.nanmean(arr[max(r0, 0):r1, max(c0, 0):c1])})
        df = pd.DataFrame(result)
        outf = self.outdir + f'{self.sat}_study_box_monthly_mean.df'
        T.save_df(df, outf)
        T.df_to_excel(df, outf)
        print(self.sat, 'summer (Jul-Oct) mean, mW/m2/sr/nm')
        print(df[df['month'].isin(self.summer)].groupby('year')['SIF'].mean().round(4).to_string())


class GOME2C_SIF(GOME2B_SIF):
    ## 2026-12-20: as GOME2B_SIF, for GOME-2C (2019-2024), same SIFTER v3 product; zips GOME2C_SIF{YYYY}.zip
    def __init__(self):
        LHSIF_base.__init__(self)
        self.sat = 'GOME2C'
        self.dic_year_list = list(range(2019, 2025))
        self.set_dirs()


def main():
    # LHSIF_download().run()    ## 1: download the 30 zips (~6.1 GB) to Data\LHSIF\zip\
    # LHSIF_clip().run()      ## 2: clip every monthly tif to the western US box -> Data\LHSIF\clip_tif\
    # LHSIF_inspect().run()   ## 3: metadata (nodata, value range), study-box time series, summer mean map
    # LHSIF_resample().run()  ## 4: -> GIMMS4g 0.05 deg grid, Data\LHSIF\resample\
    # LHSIF_tif_to_dic().run()   ## 5: -> Data\LHSIF\dic\ (348 months, 1996-2024)
    ## 6: growing_season_extraction.py, GS_SIF_LHSIF().run() -> GS_LHSIF{WIN}.df
    # LHSIF_GS_time_series().run()   ## 7: growing-season SIF time series -> {R2}\02_vegetation\LHSIF\
    ## 2026-12-20: independent SIF checks of the post-2019 LHSIF decline (download -> inspect first)
    # GOME2B_SIF().run()   ## (done) SIFTER v3 monthly, from Wen's zips in Data\GOME2_SIF\tif\
    # GOME2C_SIF().run()   ## (done)
    GOME2B_SIF().regional()   ## 2026-12-20: GS SIF over the megadrought region (SI check of the LHSIF drop)
    GOME2C_SIF().regional()


if __name__ == '__main__':
    main()
