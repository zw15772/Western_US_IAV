# coding='utf-8'
## 2026-12-16: attribution of the MODIS Terra GS LAI trend 2000-2024 in the megadrought area (SPEI24 < -0.5)
##   two separate models: Forest and Grass perennial (group5 of megadrought_SPEI24.df)
## target : LAI_GS_trend_rel = relative Sen's slope of the main-season GS LAI (% / yr), MODIS_Terra_GS_extraction.py
## model  : XGBoost regression (area-weighted), 1 x 1 deg block CV and random CV (5 folds), SHAP (pred_contribs)
## classes:
##   Elevation_download     GMTED2010 mean elevation on the template grid from GEE (once)
##                          -> Data\DEM\elevation_GMTED2010_005deg.tif
##   MODIS_Terra_drivers    per pixel driver table (cache, delete to rebuild; SWE / beetle added when available)
##                          -> Result2\04_attribution\MODIS_Terra\drivers_MODIS_Terra.df
##   MODIS_Terra_attribution  XGBoost + SHAP per group
##                          -> Result2\04_attribution\MODIS_Terra\
##                             attribution_skill.csv              per group: n, R2 block CV / random CV / train
##                             attribution_importance_{group}.csv per driver: mean |SHAP| (%), direction (Spearman
##                                                                driver vs SHAP), driver median
##                             attribution_SHAP_{group}.df        per pixel SHAP values
##                             Fig_attribution_{group}.png / .pdf a importance, b observed vs predicted (block CV),
##                                                                c-f dependence of the top 4 drivers
## drivers (2000-2024 unless noted; GS = each pixel's main-season months, gs_start_month - gs_end_month):
##   drought   SPEI24_mean        mean SPEI24 2000-2024 (all months)                      megadrought_SPEI24.df
##             SPEI48_trend       Sen's slope of GS SPEI48 (/ decade)                     GS_MODIS_Terra.df
##             SPEI_best_trend    2026-12-16: Sen's slope of the GS SPEI at each pixel's best scale (/ decade)
##                                bestscale_SPEI_trend.df (MODIS_Terra_slides.bivariate_bestscale_SPEI_LAI)
##             MYD_n_events       number of multi-year droughts: runs >= 2 years of GS SPEI12 <= -1
##             MYD_max_duration   longest run of drought years (GS SPEI12 <= -1), years
##   atmosphere VPD_trend         Sen's slope of GS mean VPD (/ decade)                   TerraClimate vpd
##             Tmax_trend         Sen's slope of GS mean Tmax (degC / decade)             TerraClimate tmax (tmin from 2003 only)
##   water     P_trend            Sen's slope of water-year P (Oct-Sep), % of mean / decade   TerraClimate ppt
##             monsoon_frac       Jul-Sep share of annual P
##             SWE_trend          Sen's slope of UA peak SWE (Dec-May max) (mm / decade)  Data\UA_SWE\peak (WY2000-2023, >= 20 WY)
##   disturbance burn_frac        MTBS burned fraction 2000-2024 (union)                  Result\Dataframe\MTBS
##             fire_freq          number of years 2000-2024 with burned fraction >= 0.1
##             years_since_fire   2024 - last year (1984-2024) with burned fraction >= 0.1; never burned = 41
##             beetle_frac        IDS bark beetle, max damaged fraction 2000-2024 (forest; only if IDS_beetle.df exists)
##   ecosystem TRE_init / PFG_init / AFG_init   RAP cover, mean 2000-2004
##             LAI_init           mean GS LAI 2000-2004
##             elevation          GMTED2010 mean elevation (m)
##             AI                 2026-12-16: P / PET 2000-2024 (replaces AI_base, P / PET 1982-1999)
from __Global__ import *
import warnings


def min_font(fig, width_mm=183, min_pt=6.0, letter_pt=8.0):
    ## 2026-12-23 (Wen, paper figure standard): every text at least min_pt once the figure is printed width_mm wide
    ##   (183 mm = full page width); only raises sizes; call just before the first savefig
    import matplotlib.text as mtext
    fig.canvas.draw()
    w_in = fig.get_tightbbox(fig.canvas.get_renderer()).width
    floor = min_pt * w_in / (width_mm / 25.4)
    ## 2026-12-23 (Wen): panel letters (single bold a-z) at letter_pt once printed, larger and smaller ones
    ##   both set to it (they were too large)
    scale = w_in / (width_mm / 25.4)
    for t in fig.findobj(mtext.Text):
        s_ = t.get_text().strip()
        if len(s_) == 1 and 'a' <= s_ <= 'z' and t.get_fontweight() in ('bold', 700):
            t.set_fontsize(letter_pt * scale)
        elif s_ and t.get_fontsize() < floor:
            t.set_fontsize(floor)
    return floor


class Elevation_download():
    ## 2026-12-16: GMTED2010 (7.5 arc-second) mean elevation, area mean to the template grid, from GEE
    def __init__(self):
        self.ee_project = 'starproject-487101'
        self.outdir = data_root + rf'DEM\\'
        T.mk_dir(self.outdir, force=True)
        self.outf = self.outdir + 'elevation_GMTED2010_005deg.tif'
        self.x0, self.y0, self.res, self.nrow, self.ncol = -124.52916666666665, 48.97916666666667, 0.05, 468, 449
        self.nodata = -999999
        pass

    def run(self):
        if os.path.isfile(self.outf):
            print('exists', self.outf)
            return
        import ee
        try:
            ee.Initialize(project=self.ee_project)
        except Exception:
            ee.Authenticate()
            ee.Initialize(project=self.ee_project)
        dem = ee.Image('USGS/GMTED2010_FULL').select('mea')
        img = (dem.setDefaultProjection(dem.projection())
               .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=4096)
               .reproject(crs='EPSG:4326', crsTransform=[self.res, 0, self.x0, 0, -self.res, self.y0])
               .unmask(self.nodata).toFloat())
        request = {
            'expression': img,
            'fileFormat': 'GEO_TIFF',
            'grid': {
                'dimensions': {'width': self.ncol, 'height': self.nrow},
                'affineTransform': {'scaleX': self.res, 'shearX': 0, 'translateX': self.x0,
                                    'shearY': 0, 'scaleY': -self.res, 'translateY': self.y0},
                'crsCode': 'EPSG:4326',
            },
        }
        data = ee.data.computePixels(request)
        with open(self.outf, 'wb') as f:
            f.write(data)
        arr = np.array(ToRaster().raster2array(self.outf)[0], dtype=float)
        arr[arr <= self.nodata + 1] = np.nan
        print('saved', self.outf, '| shape', arr.shape, '| range', np.nanmin(arr), np.nanmax(arr))


class MTBS_severity_download(Elevation_download):
    ## 2026-12-17: MTBS annual burn severity mosaics (GEE USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1, 30 m,
    ##   band Severity: 1 unburned-low, 2 low, 3 moderate, 4 high, 5 increased greenness, 6 non-mapping)
    ##   high-severity burned fraction = share of each 0.05 deg cell burned at high severity (class 4) at least once
    ##   2000-last mosaic year -> Data\MTBS_severity\high_severity_frac_2000_2024.tif
    def __init__(self):
        super().__init__()
        self.outdir = data_root + rf'MTBS_severity\\'
        T.mk_dir(self.outdir, force=True)
        self.outf = self.outdir + 'high_severity_frac_2000_2024.tif'
        pass

    def run(self):
        if os.path.isfile(self.outf):
            print('exists', self.outf)
            return
        import ee
        try:
            ee.Initialize(project=self.ee_project)
        except Exception:
            ee.Authenticate()
            ee.Initialize(project=self.ee_project)
        region = ee.Geometry.Rectangle([self.x0, self.y0 - self.nrow * self.res, self.x0 + self.ncol * self.res, self.y0])
        col = ee.ImageCollection('USFS/GTAC/MTBS/annual_burn_severity_mosaics/v1') \
            .filterDate('2000-01-01', '2025-01-01').filterBounds(region)   ## 2026-12-17: CONUS mosaics only
        years = col.aggregate_array('system:time_start').map(lambda t: ee.Date(t).get('year')).distinct().sort()
        print('MTBS severity mosaic years:', years.getInfo(), '| images:', col.size().getInfo())
        hi = col.map(lambda im: im.select('Severity').eq(4)).max().unmask(0)
        img = (hi.setDefaultProjection(col.first().projection())
               .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=65536)
               .reproject(crs='EPSG:4326', crsTransform=[self.res, 0, self.x0, 0, -self.res, self.y0])
               .unmask(self.nodata).toFloat().rename('frac'))
        ## 2026-12-17: request in tiles of 20 x 20 cells (1 x 1 deg): GEE counts every 30 m pixel of every yearly
        ##   mosaic (~25 x ~30000 per 0.05 deg cell, limit 2^31) and limits the size of the 30 m reprojection, so
        ##   long row bands fail -> ~550 small requests, progress printed per tile row
        tile = 20
        arr = np.full((self.nrow, self.ncol), np.nan)
        for r0 in range(0, self.nrow, tile):
            nr = min(tile, self.nrow - r0)
            for c0 in range(0, self.ncol, tile):
                nc = min(tile, self.ncol - c0)
                request = {
                    'expression': img,
                    'fileFormat': 'NUMPY_NDARRAY',
                    'grid': {
                        'dimensions': {'width': nc, 'height': nr},
                        'affineTransform': {'scaleX': self.res, 'shearX': 0, 'translateX': self.x0 + c0 * self.res,
                                            'shearY': 0, 'scaleY': -self.res, 'translateY': self.y0 - r0 * self.res},
                        'crsCode': 'EPSG:4326',
                    },
                }
                for attempt in range(3):
                    try:
                        data = ee.data.computePixels(request)
                        break
                    except Exception as e:
                        print('retry', r0, c0, e)
                        if attempt == 2:
                            raise
                arr[r0:r0 + nr, c0:c0 + nc] = np.array(data['frac'], dtype=float)
            print(f'rows {r0}-{r0 + nr - 1} of {self.nrow}')
        arr[arr <= self.nodata + 1] = np.nan
        D = DIC_and_TIF(tif_template=data_root + rf'basedata\template_align.tif')
        D.arr_to_tif(arr.copy(), self.outf)
        print('saved', self.outf, '| cells > 0:', int(np.nansum(arr > 0)), '| max', np.nanmax(arr))


class MODIS_Terra_drivers():
    def __init__(self):
        self.mega_dff = this_root + rf'Result2\01_drought\MODIS_Terra_megadrought\megadrought_SPEI24.df'
        self.gs_dff = this_root + rf'Result2\02_vegetation\MODIS_Terra_GS\GS_MODIS_Terra.df'
        self.pheno_dff = this_root + rf'Result2\02_vegetation\MODIS_Terra_GS\growing_season_MODIS_Terra.df'
        self.fire_dir = result_root + rf'Dataframe\MTBS\\'
        self.rap_dff = result_root + rf'Dataframe\RAP\RAP_cover.df'
        self.beetle_dff = result_root + rf'Dataframe\IDS\IDS_beetle.df'
        self.bestscale_dff = this_root + rf'Result2\01_drought\MODIS_Terra_megadrought\bestscale_SPEI_trend.df'
        self.dem_f = data_root + rf'DEM\elevation_GMTED2010_005deg.tif'
        self.swe_dir = data_root + rf'UA_SWE\peak\\'
        self.swe_dic_dir = data_root + rf'UA_SWE\dic\\'   ## 2026-12-18: monthly max SWE, Jan 1999 - Dec 2024 (312)
        self.burn_sev_f = data_root + rf'MTBS_severity\high_severity_frac_2000_2024.tif'   ## 2026-12-17
        self.outdir = this_root + rf'Result2\04_attribution\MODIS_Terra\\'
        T.mk_dir(self.outdir, force=True)
        self.drivers_dff = self.outdir + 'drivers_MODIS_Terra.df'
        self.groups = ['Forest', 'Grass perennial']
        self.years = np.arange(2000, 2025)
        self.init_years = (2000, 2004)
        self.ai_years = (2000, 2024)   ## 2026-12-16: was 1982-1999
        self.drought_thr = -1
        self.min_frac = 0.1   ## burned fraction counted as a fire year (as MTBS_processing.py)
        self.min_years = 20   ## valid years needed for a trend
        pass

    def run(self):
        if not os.path.isfile(self.drivers_dff):
            self.build()
        df = T.load_df(self.drivers_dff)
        df = self.add_optional(df)
        print(df.groupby('group5').size().to_string())
        print(df.describe().T.round(3).to_string())
        pass

    def backup_drivers(self):
        ## 2026-12-20: the pixel set of the five vegetation types changed (MCD12C1 2001-2005 land cover): keep the old
        ##   driver cache as *_before_lc2001_2005.df and let run() rebuild it for the new pixels
        if os.path.isfile(self.drivers_dff):
            dst = self.drivers_dff.replace('.df', '_before_lc2001_2005.df')
            if os.path.isfile(dst):
                os.remove(dst)
            os.rename(self.drivers_dff, dst)
            print('driver cache moved to', dst)

    def refresh_group5(self):
        ## 2026-12-20: the vegetation types changed (annual / perennial split from the RAP 1986-1999 mean in
        ##   MODIS_Terra_megadrought.py); the drivers do not depend on the type, so only the group5 column of the cached
        ##   drivers table is replaced by the new one of megadrought_SPEI24.df (no rebuild of the drivers)
        df = T.load_df(self.drivers_dff)
        mega = T.load_df(self.mega_dff)
        old = df['group5'].copy()
        df['group5'] = mega['group5'].reindex(df.index).fillna('')
        print('group5 refreshed | pixels changed:', int((old != df['group5']).sum()), 'of', len(df))
        print(pd.crosstab(old, df['group5']).to_string())
        T.save_df(df, self.drivers_dff)

    def build(self):
        mega = T.load_df(self.mega_dff)
        d = mega[mega['megadrought'] & mega['group5'].isin(self.groups)]
        d = d[['lon', 'lat', 'area_weight', 'group5', 'tier', 'LAI_GS_trend_rel', 'LAI_GS_p_MK', 'LAI_class',
               'SPEI24_mean_2000_2024']].rename(columns={'SPEI24_mean_2000_2024': 'SPEI24_mean'})
        pix_list = list(d.index)
        print('pixels:', len(pix_list))
        ## SPEI and initial LAI from the pixel-year GS table
        gs = T.load_df(self.gs_dff)
        gs = gs[gs['pix'].isin(set(pix_list)) & gs['year'].between(self.years[0], self.years[-1])]
        lai = gs.pivot_table(index='pix', columns='year', values='GS_LAI').reindex(index=pix_list, columns=self.years)
        iy = (self.years >= self.init_years[0]) & (self.years <= self.init_years[1])
        d['LAI_init'] = np.nanmean(lai.values[:, iy], axis=1)
        s48 = gs.pivot_table(index='pix', columns='year', values='GS_SPEI48').reindex(index=pix_list, columns=self.years)
        d['SPEI48_trend'] = self.sen(s48.values) * 10
        s12 = gs.pivot_table(index='pix', columns='year', values='GS_SPEI12').reindex(index=pix_list, columns=self.years)
        d['MYD_n_events'], d['MYD_max_duration'] = self.drought_runs(s12.values)
        del gs
        ## TerraClimate: GS VPD and Tmax, water-year P, monsoon share, baseline aridity
        ph = T.load_df(self.pheno_dff)[['gs_start_month', 'gs_end_month']].reindex(pix_list)
        mon = np.arange(1, 13)[None, :]
        s, e = ph['gs_start_month'].values[:, None], ph['gs_end_month'].values[:, None]
        in_win = np.where(s <= e, (mon >= s) & (mon <= e), (mon >= s) | (mon <= e))   ## wrap: calendar-year months
        vpd = self.monthly('vpd', pix_list, 2000, 2024)
        d['VPD_trend'] = self.sen(self.gs_mean(vpd, in_win)) * 10
        del vpd
        tmax = self.monthly('tmax', pix_list, 2000, 2024)
        d['Tmax_trend'] = self.sen(self.gs_mean(tmax, in_win)) * 10
        del tmax
        ppt = self.monthly('ppt', pix_list, 1999, 2024)   ## year x month, 1999 for Oct-Dec of WY2000
        flat = ppt.reshape(len(pix_list), -1)
        wy = np.stack([flat[:, 9 + 12 * k: 21 + 12 * k].sum(axis=1) for k in range(len(self.years))], axis=1)
        wy[~np.isfinite(wy)] = np.nan
        d['P_trend'] = self.sen(wy) * 10 / np.nanmean(wy, axis=1) * 100
        cal = ppt[:, 1:]   ## 2000-2024
        d['monsoon_frac'] = cal[:, :, 6:9].sum(axis=(1, 2)) / cal.sum(axis=(1, 2))
        del ppt, flat, cal
        p_b = self.monthly('ppt', pix_list, *self.ai_years).sum(axis=2)
        pet_b = self.monthly('pet', pix_list, *self.ai_years).sum(axis=2)
        d['AI'] = np.nanmean(p_b, axis=1) / np.nanmean(pet_b, axis=1)
        del p_b, pet_b
        ## fire (no MTBS record = not burned)
        fire = T.load_df(self.fire_dir + 'MTBS_fire.df')
        d['burn_frac'] = fire['burn_frac_2000_2024'].reindex(pix_list).fillna(0).values
        frac = np.load(self.fire_dir + 'burn_frac_1984_2024.npy')   ## year x row x col
        fy = np.arange(1984, 2025)
        rr = np.array([p[0] for p in pix_list])
        cc = np.array([p[1] for p in pix_list])
        b = frac[:, rr, cc] >= self.min_frac
        del frac
        d['fire_freq'] = b[fy >= 2000].sum(axis=0)
        last = np.where(b.any(axis=0), fy[len(fy) - 1 - np.argmax(b[::-1], axis=0)], np.nan)
        d['years_since_fire'] = np.where(np.isfinite(last), 2024 - last, 2024 - 1983)
        ## RAP cover 2000-2004
        rap = T.load_df(self.rap_dff)
        rap = rap[rap['pix'].isin(set(pix_list)) & rap['year'].between(*self.init_years)]
        for c in ['TRE', 'SHR', 'PFG', 'AFG']:   ## 2026-12-16: + SHR for the pooled model
            g = rap.groupby('pix')[f'RAP_{c}']
            m = g.mean().where(g.count() >= 3)
            d[f'{c}_init'] = m.reindex(pix_list).values
        del rap
        ## elevation
        if os.path.isfile(self.dem_f):
            dem = np.array(ToRaster().raster2array(self.dem_f)[0], dtype=float)
            dem[dem < -1000] = np.nan
            d['elevation'] = dem[rr, cc]
        else:
            print('no DEM yet: run Elevation_download first; elevation = NaN')
            d['elevation'] = np.nan
        T.save_df(d, self.drivers_dff)
        T.df_to_excel(d.head(2000), self.drivers_dff.replace('.df', '_head'))
        print('drivers saved:', len(d))

    def add_optional(self, d):
        ## SWE trend (when all 25 water years of UA peak SWE exist), beetle (when IDS_beetle.df exists), elevation
        changed = False
        pix_list = list(d.index)
        rr = np.array([p[0] for p in pix_list])
        cc = np.array([p[1] for p in pix_list])
        if 'SWE_trend' not in d.columns:
            fs = [self.swe_dir + f'WY{y}.tif' for y in self.years]
            n_ok = sum(os.path.isfile(f) for f in fs)
            if n_ok >= self.min_years:   ## 2026-12-16: UA SWE ends WY2023 -> missing water years = NaN
                Y = np.stack([np.array(ToRaster().raster2array(f)[0], dtype=float)[rr, cc] if os.path.isfile(f)
                              else np.full(len(rr), np.nan) for f in fs], axis=1)
                Y[Y < 0] = np.nan
                trend = self.sen(Y) * 10
                d['SWE_trend'] = np.where(np.nanmax(Y, axis=1) > 0, trend, 0)   ## no snow = no SWE change
                changed = True
            else:
                print(f'UA SWE peak: {n_ok} of {len(fs)} water years -> SWE_trend left out (rerun UA_SWE_processing.py)')
        if 'SWE_pre_trend' not in d.columns and os.path.isdir(self.swe_dic_dir):
            ## 2026-12-18: pre-season peak SWE = max of the monthly max SWE over the 12 months before the pixel's GS
            ##   start month of year y, GS months excluded (e.g. GS May-Oct -> Nov y-1 ... Apr y); Sen's slope 2000-2024
            ##   (mm / decade); WY2024 not released -> 2024 NaN; no snow at all -> 0
            ph = T.load_df(self.pheno_dff)[['gs_start_month', 'gs_end_month']].reindex(pix_list)
            s_ = ph['gs_start_month'].values
            e_ = ph['gs_end_month'].values
            swe_dic = T.load_npy_dir(self.swe_dic_dir)
            Y = np.full((len(pix_list), len(self.years)), np.nan, dtype=np.float32)
            for i, pix in enumerate(pix_list):
                v = swe_dic.get(pix)
                if v is None or not np.isfinite(s_[i]):
                    continue
                v = np.array(v, dtype=float)
                si, ei = int(s_[i]), int(e_[i])
                for j, y in enumerate(self.years):
                    k_end = (y - 1999) * 12 + si - 2   ## month before the GS start
                    ks = np.arange(k_end - 11, k_end + 1)
                    mon = ks % 12 + 1
                    in_gs = (mon >= si) & (mon <= ei) if si <= ei else (mon >= si) | (mon <= ei)
                    ks = ks[~in_gs & (ks >= 0) & (ks < len(v))]
                    x = v[ks]
                    if len(x) and np.isfinite(x).all():
                        Y[i, j] = np.max(x)
            del swe_dic
            Y[Y < 0] = np.nan
            trend = self.sen(Y) * 10
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                d['SWE_pre_trend'] = np.where(np.nanmax(Y, axis=1) > 0, trend, 0)
            print('pre-season peak SWE: pixels with a trend', int(np.isfinite(d['SWE_pre_trend']).sum()), 'of', len(d))
            changed = True
        if 'SPEI_best_trend' not in d.columns:   ## 2026-12-16
            d['SPEI_best_trend'] = T.load_df(self.bestscale_dff)['spei_trend'].reindex(pix_list).values
            changed = True
        if 'AI' not in d.columns:   ## 2026-12-16: P / PET 2000-2024
            p_b = self.monthly('ppt', pix_list, *self.ai_years).sum(axis=2)
            pet_b = self.monthly('pet', pix_list, *self.ai_years).sum(axis=2)
            d['AI'] = np.nanmean(p_b, axis=1) / np.nanmean(pet_b, axis=1)
            changed = True
        if 'SM_trend' not in d.columns:   ## 2026-12-17: TerraClimate soil moisture, GS mean, Sen % of mean / decade
            ph = T.load_df(self.pheno_dff)[['gs_start_month', 'gs_end_month']].reindex(pix_list)
            mon = np.arange(1, 13)[None, :]
            s_, e_ = ph['gs_start_month'].values[:, None], ph['gs_end_month'].values[:, None]
            in_win = np.where(s_ <= e_, (mon >= s_) & (mon <= e_), (mon >= s_) | (mon <= e_))
            try:   ## 2026-12-18: SM_trend is not in the models; skip it when the soil dic does not cover 2000-2024
                sm = self.gs_mean(self.monthly('soil', pix_list, 2000, 2024), in_win)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', category=RuntimeWarning)
                    d['SM_trend'] = self.sen(sm) * 10 / np.nanmean(sm, axis=1) * 100
                changed = True
            except ValueError as e:
                print('SM_trend left out:', e)
        if 'burn_sev_high' not in d.columns and os.path.isfile(self.burn_sev_f):   ## 2026-12-17
            arr = np.array(ToRaster().raster2array(self.burn_sev_f)[0], dtype=float)
            arr[arr < 0] = np.nan
            d['burn_sev_high'] = np.nan_to_num(arr[rr, cc])
            changed = True
        if 'beetle_frac' not in d.columns and os.path.isfile(self.beetle_dff):
            d['beetle_frac'] = T.load_df(self.beetle_dff)['beetle_frac_max_2000_2024'].reindex(pix_list).fillna(0).values
            changed = True
        if d['elevation'].isna().all() and os.path.isfile(self.dem_f):
            dem = np.array(ToRaster().raster2array(self.dem_f)[0], dtype=float)
            dem[dem < -1000] = np.nan
            d['elevation'] = dem[rr, cc]
            changed = True
        if changed:
            T.save_df(d, self.drivers_dff)
            print('driver cache updated')
        return d

    def monthly(self, var, pix_list, y0, y1):
        ## pixel x year x month from the TerraClimate dic (first year = 2025 - months / 12, as decoupling_drivers)
        spatial_dic = T.load_npy_dir(data_root + rf'TerraClimate\{var}\dic\\')
        n = max(len(v) for v in list(spatial_dic.values())[:1000])
        first_year = 2025 - n // 12
        k0, nm = (y0 - first_year) * 12, (y1 - y0 + 1) * 12
        if k0 < 0:
            raise ValueError(f'{var}: dic starts {first_year}, {y0} needed')
        out = np.full((len(pix_list), nm), np.nan, dtype=np.float32)
        for i, pix in enumerate(pix_list):
            if pix in spatial_dic and len(spatial_dic[pix]) == n:
                out[i] = np.array(spatial_dic[pix], dtype=float)[k0:k0 + nm]
        del spatial_dic
        out[out < (-100 if var in ['tmax', 'tmin'] else 0)] = np.nan
        print(var, y0, '-', y1, '| first year', first_year, '| pixels with data:',
              int(np.isfinite(out).all(axis=1).sum()), 'of', len(pix_list))
        return out.reshape(len(pix_list), y1 - y0 + 1, 12)

    def gs_mean(self, arr, in_win):
        v = np.where(in_win[:, None, :], arr, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            return np.nanmean(v, axis=2)

    def sen(self, Y):
        ## Sen's slope per row (pixel x year), NaN if fewer than min_years valid years
        Y = np.asarray(Y, dtype=np.float32)
        i, j = np.triu_indices(Y.shape[1], 1)
        out = np.full(len(Y), np.nan)
        ok = np.isfinite(Y).sum(axis=1) >= self.min_years
        for k in np.array_split(np.where(ok)[0], max(1, ok.sum() // 5000)):
            S = (Y[k][:, j] - Y[k][:, i]) / (j - i)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                out[k] = np.nanmedian(S, axis=1)
        return out

    def drought_runs(self, S):
        ## per pixel: number of runs >= 2 drought years, longest run (drought year = GS SPEI12 <= drought_thr)
        n_ev = np.zeros(len(S), dtype=int)
        max_d = np.zeros(len(S), dtype=int)
        dry = S <= self.drought_thr
        for k in range(len(S)):
            run = 0
            for x in list(dry[k]) + [False]:
                if x:
                    run += 1
                else:
                    if run >= 2:
                        n_ev[k] += 1
                    max_d[k] = max(max_d[k], run)
                    run = 0
        return n_ev, max_d


class MODIS_Terra_attribution(MODIS_Terra_drivers):
    def __init__(self):
        super().__init__()
        self.target = 'LAI_GS_trend_rel'
        common = ['SPEI24_mean', 'SPEI48_trend', 'SPEI_best_trend', 'MYD_n_events', 'MYD_max_duration', 'VPD_trend', 'Tmax_trend',
                  'P_trend', 'monsoon_frac', 'SWE_trend', 'burn_frac', 'fire_freq', 'years_since_fire',
                  'LAI_init', 'elevation', 'AI']   ## 2026-12-16: + SPEI_best_trend, AI 2000-2024
        self.feat_dic = {
            'Forest': common + ['TRE_init', 'beetle_frac'],
            'Grass perennial': common + ['PFG_init', 'AFG_init'],
        }
        self.labels = {
            'SPEI24_mean': 'Mean SPEI24', 'SPEI48_trend': 'SPEI48 trend', 'SPEI_best_trend': 'Best-scale SPEI trend', 'MYD_n_events': 'Multi-year droughts (n)',
            'MYD_max_duration': 'Max drought duration (yr)', 'VPD_trend': 'VPD trend', 'Tmax_trend': 'Tmax trend',
            'P_trend': 'P trend', 'monsoon_frac': 'Monsoon P fraction', 'SWE_trend': 'Peak SWE trend',
            'burn_frac': 'Burned fraction', 'fire_freq': 'Fire frequency', 'years_since_fire': 'Years since fire',
            'beetle_frac': 'Beetle damage', 'TRE_init': 'Tree cover (2000-2004)', 'PFG_init': 'Perennial grass cover (2000-2004)',
            'AFG_init': 'Annual grass cover (2000-2004)', 'LAI_init': 'LAI (2000-2004)', 'elevation': 'Elevation',
            'AI': 'Aridity index (2000-2024)',
        }
        self.xgb_params = {
            'Forest': dict(n_estimators=400, max_depth=3, learning_rate=0.03, min_child_weight=10),
            'Grass perennial': dict(n_estimators=600, max_depth=5, learning_rate=0.05, min_child_weight=10),
        }
        self.n_fold = 5
        self.seed = 0
        self.colors = {'+': '#35978F', '-': '#8C510A'}
        self.fs = 14
        pass

    def run(self):
        MODIS_Terra_drivers.run(self)
        df = T.load_df(self.drivers_dff)
        rows = []
        for g in self.groups:
            rows.append(self.fit_group(df[df['group5'] == g], g))
        skill = pd.DataFrame(rows)
        skill.to_csv(self.outdir + 'attribution_skill.csv', index=False)
        print(skill.round(3).to_string())
        pass

    def make_model(self, g):
        import xgboost as xgb
        return xgb.XGBRegressor(subsample=0.8, colsample_bytree=0.8, random_state=self.seed, n_jobs=-1,
                                **self.xgb_params[g])

    def wr2(self, y, yhat, w):
        ybar = np.sum(w * y) / np.sum(w)
        return 1 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - ybar) ** 2)

    def oof(self, g, X, y, w, splits):
        pred = np.full(len(y), np.nan)
        for tr, te in splits:
            m = self.make_model(g)
            m.fit(X[tr], y[tr], sample_weight=w[tr])
            pred[te] = m.predict(X[te])
        return pred

    def fit_group(self, d, g):
        from sklearn.model_selection import GroupKFold, KFold
        import xgboost as xgb
        feats = [f for f in self.feat_dic[g] if f in d.columns and d[f].notna().any()]
        missing = [f for f in self.feat_dic[g] if f not in feats]
        if missing:
            print(g, '| drivers left out (not available yet):', missing)
        d = d[np.isfinite(d[self.target])]
        X = d[feats].values.astype(float)
        y = d[self.target].values.astype(float)
        w = d['area_weight'].values.astype(float)
        blocks = (np.floor(d['lon'].values).astype(int) * 1000 + np.floor(d['lat'].values).astype(int))
        print(f'[{g}] pixels {len(d)} | drivers {len(feats)} | 1-deg blocks {len(np.unique(blocks))}')
        pred_b = self.oof(g, X, y, w, GroupKFold(n_splits=self.n_fold).split(X, y, blocks))
        pred_r = self.oof(g, X, y, w, KFold(n_splits=self.n_fold, shuffle=True, random_state=self.seed).split(X))
        model = self.make_model(g)
        model.fit(X, y, sample_weight=w)
        r2_train = self.wr2(y, model.predict(X), w)
        sv = model.get_booster().predict(xgb.DMatrix(X, missing=np.nan), pred_contribs=True)[:, :-1]
        S = pd.DataFrame(sv, index=d.index, columns=feats)
        T.save_df(S, self.outdir + f'attribution_SHAP_{self.tag(g)}.df')
        imp = np.average(np.abs(sv), axis=0, weights=w)
        rows = []
        for k, f in enumerate(feats):
            ok = np.isfinite(X[:, k])
            r = pd.Series(X[ok, k]).corr(pd.Series(sv[ok, k]), method='spearman')
            rows.append({'driver': f, 'label': self.labels[f], 'mean_abs_SHAP_%': imp[k] / imp.sum() * 100,
                         'direction': '+' if r >= 0 else '-', 'spearman_driver_SHAP': r,
                         'driver_median': np.nanmedian(X[:, k]), 'n_valid': int(ok.sum())})
        tab = pd.DataFrame(rows).sort_values('mean_abs_SHAP_%', ascending=False)
        tab.to_csv(self.outdir + f'attribution_importance_{self.tag(g)}.csv', index=False)
        print(tab.round(3).to_string())
        r2_b, r2_r = self.wr2(y, pred_b, w), self.wr2(y, pred_r, w)
        self.figure(g, tab, X, sv, feats, y, pred_b, w, r2_b, r2_r)
        return {'group': g, 'n_pix': len(d), 'n_drivers': len(feats), 'R2_block_CV': r2_b, 'R2_random_CV': r2_r,
                'R2_train': r2_train, 'drivers_missing': ';'.join(missing)}

    def tag(self, g):
        return g.replace(' ', '_')

    def figure(self, g, tab, X, sv, feats, y, pred, w, r2_b, r2_r):
        fs = self.fs
        fig = plt.figure(figsize=(18, 10))
        gsp = fig.add_gridspec(2, 4, width_ratios=[1.5, 1, 1, 1], wspace=0.45, hspace=0.45)
        ## a importance
        ax = fig.add_subplot(gsp[:, 0])
        t = tab.iloc[::-1]
        ax.barh(range(len(t)), t['mean_abs_SHAP_%'], color=[self.colors[s] for s in t['direction']])
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels(t['label'], fontsize=fs)
        ax.set_xlabel('Mean |SHAP| (%)', fontsize=fs)
        ax.tick_params(axis='x', labelsize=fs)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        from matplotlib.patches import Patch
        ax.legend([Patch(color=self.colors['+']), Patch(color=self.colors['-'])],
                  ['higher value → higher LAI trend', 'higher value → lower LAI trend'],
                  fontsize=fs - 2, frameon=False, loc='lower right')
        ax.text(-0.75, 1.01, 'a', transform=ax.transAxes, fontsize=fs + 8, fontweight='bold')
        ## b observed vs predicted (block CV)
        ax = fig.add_subplot(gsp[0, 1])
        lim = np.nanpercentile(np.r_[y, pred], [1, 99])
        ax.scatter(pred, y, s=4, alpha=0.3, color='k', lw=0)
        ax.plot(lim, lim, color='#8C510A', lw=1.5)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel('Predicted (%/yr)', fontsize=fs)
        ax.set_ylabel('Observed (%/yr)', fontsize=fs)
        ax.tick_params(labelsize=fs - 2)
        ax.text(0.04, 0.96, f'block CV R² = {r2_b:.2f}\nrandom CV R² = {r2_r:.2f}\nn = {len(y)}',
                transform=ax.transAxes, fontsize=fs - 2, va='top')
        ax.text(-0.3, 1.04, 'b', transform=ax.transAxes, fontsize=fs + 8, fontweight='bold')
        ## c-f dependence of the top 4
        cells = [gsp[0, 2], gsp[0, 3], gsp[1, 1], gsp[1, 2]]
        for k, (cell, f) in enumerate(zip(cells, tab['driver'].values[:4])):
            ax = fig.add_subplot(cell)
            j = feats.index(f)
            x = X[:, j]
            ok = np.isfinite(x)
            lo, hi = np.nanpercentile(x[ok], [1, 99])
            ax.scatter(x[ok], sv[ok, j], s=4, alpha=0.3, lw=0, color=self.colors[tab['direction'].values[k]])
            ax.axhline(0, color='0.4', lw=0.8, ls='--')
            if hi > lo:
                ax.set_xlim(lo, hi)
            ax.set_xlabel(self.labels[f], fontsize=fs)
            ax.set_ylabel('SHAP (%/yr)', fontsize=fs)
            ax.tick_params(labelsize=fs - 2)
            ax.text(-0.3, 1.04, 'cdef'[k], transform=ax.transAxes, fontsize=fs + 8, fontweight='bold')
        fig.suptitle(f'{g}, megadrought area: drivers of the GS LAI trend 2000-2024 (XGBoost)', fontsize=fs + 2)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + f'Fig_attribution_{self.tag(g)}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_attribution_{self.tag(g)}.pdf', bbox_inches='tight')
        plt.close()
        print('saved', f'Fig_attribution_{self.tag(g)}')


class MODIS_Terra_attribution_all(MODIS_Terra_attribution):
    ## 2026-12-16: what explains the spatial divergence in vegetation responses to the megadrought?
    ##   one pooled model over all megadrought pixels of the five vegetation groups (Forest, Shrub, Grass annual,
    ##   Grass perennial, Savanna; pixels without a group left out), no initial LAI, no vegetation-type variable
    ##   (vegetation structure = RAP cover 2000-2004 instead); own driver cache drivers_MODIS_Terra_all.df
    ## predictor groups (2026-12-17, 8 groups; SPEI48 trend replaced by the best-scale SPEI trend):
    ##   Drought characteristics    SPEI24_mean, SPEI_best_trend
    ##   Drought persistence        MYD_n_events, MYD_max_duration
    ##   Atmospheric demand         VPD_trend (Tmax_trend removed, collinear)
    ##   Snow                       SWE_pre_trend (2026-12-18: pre-season peak SWE, per-pixel window, mm / decade;
    ##                              P_trend removed, overlaps the best-scale SPEI trend); SM_trend (TerraClimate
    ##                              soil moisture, GS mean, % of mean / decade) still added to the cache, not used for now
    ##   Precipitation seasonality  monsoon_frac (Jul-Sep share of annual P)
    ##   Disturbance                burn_frac, burn_sev_high (MTBS high-severity burned fraction; fire_freq removed,
    ##                              collinear); burn_sev_high replaced by burn_sev_share (high-severity share of the
    ##                              burned area) when |Spearman| with burn_frac > 0.7 among burned pixels
    ## collinearity: VIF and Spearman of the drivers used -> attribution_VIF_All_vegetation.csv,
    ##   attribution_corr_All_vegetation.csv
    ##   Vegetation structure       TRE_init, SHR_init, AFG_init, PFG_init
    ##   Background environment     AI (2000-2024), elevation
    ## output (besides the files of fit_group with group 'All vegetation'):
    ##   attribution_category_All_vegetation.csv   mean |SHAP| share (%) per predictor group, all pixels and per
    ##                                            vegetation group (area-weighted, pixels of that group)
    ##   Fig_attribution_category_All_vegetation.png / .pdf   a all pixels, b per vegetation group (100% bars)
    def __init__(self):
        super().__init__()
        self.groups = ['Forest', 'Shrub', 'Grass annual', 'Grass perennial', 'Savanna']
        self.drivers_dff = self.outdir + 'drivers_MODIS_Terra_all.df'
        self.name = 'All vegetation'
        self.cat_dic = {   ## 2026-12-18: Wen's 5 predictor groups (15 predictors)
            'Vegetation structure': ['TRE_init', 'SHR_init', 'AFG_init', 'PFG_init'],   ## initial structure / composition
            'Background environment': ['AI', 'monsoon_frac', 'elevation'],   ## long-term hydroclimate and terrain
            'Hydroclimatic change': ['VPD_trend', 'SPEI_best_trend', 'SWE_pre_trend'],   ## long-term change of water supply / demand
            'Drought exposure': ['SPEI24_mean', 'MYD_max_duration', 'MYD_n_events'],   ## drought severity and persistence
            'Fire disturbance': ['burn_frac', 'burn_sev_high'],
        }
        ## 2026-12-20 (Wen): muted, lighter Morandi colours for the bars; was #2E7D32 / #6A4C9C / #C0392B / #8C510A / #3A3A3A
        self.cat_colors = {'Vegetation structure': '#9DB89A', 'Background environment': '#ADA3C4',
                           'Hydroclimatic change': '#D4A39B', 'Drought exposure': '#D2B98F',
                           'Fire disturbance': '#9C9894'}
        self.dark_cats = []   ## 2026-12-20: light bar colours, dark numbers on every bar segment
        ## darker versions of the same muted hues, for predictor labels and legend text (2026-12-20)
        self.cat_text_colors = {'Vegetation structure': '#5E7D5B', 'Background environment': '#6E6489',
                                'Hydroclimatic change': '#A0635A', 'Drought exposure': '#937446',
                                'Fire disturbance': '#5C5855'}
        self.cat_label_colors = dict(self.cat_text_colors)   ## 2026-12-24 (Wen): Fig. 3b predictor names coloured by group (dark hues)
        self.cat_text_colors = {c: 'black' for c in self.cat_text_colors}   ## 2026-12-23 (Wen): all text black
        self.feat_dic[self.name] = sum(self.cat_dic.values(), [])
        self.labels.update({'SHR_init': 'Shrub cover (2000-2004)', 'monsoon_frac': 'Monsoon dependence',   ## 2026-12-24 (Wen)
                            'SM_trend': 'Soil moisture trend', 'burn_sev_high': 'High-severity burned fraction',
                            'burn_sev_share': 'High-severity share of burned area',
                            'SWE_pre_trend': 'Pre-season peak SWE trend'})
        self.xgb_params[self.name] = dict(n_estimators=600, max_depth=6, learning_rate=0.05, min_child_weight=10)
        pass

    def run(self):
        MODIS_Terra_drivers.run(self)
        df = T.load_df(self.drivers_dff)
        self.check_severity(df)
        self.collinearity(df)
        res = self.fit_group(df, self.name)
        pd.DataFrame([res]).to_csv(self.outdir + f'attribution_skill_{self.tag(self.name)}.csv', index=False)
        print(pd.DataFrame([res]).round(3).to_string())
        self.category(df)
        pass

    def check_severity(self, df):
        ## 2026-12-17: if the high-severity fraction mostly repeats the burned fraction, use the high-severity share of
        ##   the burned area instead (0 where nothing burned)
        if 'burn_sev_high' not in df.columns:
            return
        b = df['burn_frac'] > 0   ## burned pixels only: zeros everywhere else would inflate the rank correlation
        r = df.loc[b, 'burn_sev_high'].corr(df.loc[b, 'burn_frac'], method='spearman')
        print(f'Spearman burn_sev_high vs burn_frac (burned pixels, n = {int(b.sum())}): {r:.2f}')
        if abs(r) > 0.7:
            df['burn_sev_share'] = np.where(df['burn_frac'] > 0,
                                            np.clip(df['burn_sev_high'] / df['burn_frac'].where(df['burn_frac'] > 0), 0, 1), 0)
            fs = self.cat_dic['Fire disturbance']
            self.cat_dic['Fire disturbance'] = ['burn_sev_share' if x == 'burn_sev_high' else x for x in fs]
            self.feat_dic[self.name] = sum(self.cat_dic.values(), [])
            print('-> burn_sev_high replaced by burn_sev_share; Spearman with burn_frac (burned pixels):',
                  round(df.loc[b, 'burn_sev_share'].corr(df.loc[b, 'burn_frac'], method='spearman'), 2))

    def collinearity(self, df):
        ## 2026-12-17: VIF (inverse of the correlation matrix of the standardised drivers) and Spearman matrix
        feats = [f for f in self.feat_dic[self.name] if f in df.columns]
        X = df[feats].dropna()
        C = np.corrcoef(((X - X.mean()) / X.std()).values.T)
        vif = pd.Series(np.diag(np.linalg.inv(C)), index=feats).sort_values(ascending=False)
        vif.rename('VIF').to_csv(self.outdir + f'attribution_VIF_{self.tag(self.name)}.csv')
        X.corr(method='spearman').to_csv(self.outdir + f'attribution_corr_{self.tag(self.name)}.csv')
        print('VIF (n = %d):' % len(X))
        print(vif.round(2).to_string())

    def category(self, df):
        S = T.load_df(self.outdir + f'attribution_SHAP_{self.tag(self.name)}.df')
        d = df.reindex(S.index)
        A = S.abs()
        rows = []
        for name, m in [('All', np.ones(len(d), bool))] + [(g, (d['group5'] == g).values) for g in self.groups]:
            w = d['area_weight'].values[m]
            imp = {c: np.average(A[[f for f in fs if f in A.columns]].values[m].sum(axis=1), weights=w)
                   for c, fs in self.cat_dic.items()}
            tot = sum(imp.values())
            rows.append({'set': name, 'n_pix': int(m.sum()), **{c: v / tot * 100 for c, v in imp.items()}})
        tab = pd.DataFrame(rows)
        tab.to_csv(self.outdir + f'attribution_category_{self.tag(self.name)}.csv', index=False)
        print(tab.round(1).to_string())
        fs = self.fs + 4
        cats = list(self.cat_dic)
        fig, axs = plt.subplots(1, 2, figsize=(18, 6.5), gridspec_kw={'width_ratios': [1, 1.6], 'wspace': 0.6})
        ax = axs[0]
        v = tab.iloc[0][cats].values.astype(float)
        o = np.argsort(v)
        ax.barh(range(len(cats)), v[o], color=[self.cat_colors[cats[k]] for k in o])
        ax.set_yticks(range(len(cats)))
        ax.set_yticklabels([cats[k] for k in o], fontsize=fs)
        for i, k in enumerate(o):
            ax.text(v[k] + 0.5, i, f'{v[k]:.0f}', va='center', fontsize=fs - 2)
        ax.set_xlabel('Relative importance (%)', fontsize=fs)
        ax.tick_params(axis='x', labelsize=fs - 2)
        ax.text(-0.75, 1.02, 'a', transform=ax.transAxes, fontsize=fs + 6, fontweight='bold')
        ax = axs[1]
        sub = tab.iloc[1:].reset_index(drop=True)
        left = np.zeros(len(sub))
        for c in cats:
            x = sub[c].values
            ax.barh(range(len(sub)), x, left=left, color=self.cat_colors[c], label=c, edgecolor='white', lw=0.8)
            for i in range(len(sub)):
                if x[i] >= 8:
                    ax.text(left[i] + x[i] / 2, i, f'{x[i]:.0f}', ha='center', va='center', fontsize=fs - 4,
                            color='white' if c in self.dark_cats else 'k')
            left += x
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels(sub['set'], fontsize=fs)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel('Relative importance (%)', fontsize=fs)
        ax.tick_params(axis='x', labelsize=fs - 2)
        ax.legend(fontsize=fs - 4, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.45, -0.18))
        ax.text(-0.42, 1.02, 'b', transform=ax.transAxes, fontsize=fs + 6, fontweight='bold')
        for a in axs:
            for sp in ['top', 'right']:
                a.spines[sp].set_visible(False)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + f'Fig_attribution_category_{self.tag(self.name)}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_attribution_category_{self.tag(self.name)}.pdf', bbox_inches='tight')
        plt.close()
        print('saved', f'Fig_attribution_category_{self.tag(self.name)}')


class MODIS_Terra_attribution_by_group(MODIS_Terra_attribution_all):
    ## 2026-12-18: one model per vegetation group (Forest, Shrub, Grass annual, Grass perennial, Savanna), the same 16
    ##   predictors and 8 predictor groups as the pooled model (MODIS_Terra_attribution_all), same target, area
    ##   weights, 1 deg block CV + random CV, SHAP (pred_contribs)
    ## relative importance (%) = a predictor's area-weighted mean |SHAP| / sum over all predictors x 100, within each
    ##   group's model (each column sums to 100); sign = Spearman of
    ##   driver vs its SHAP (+: higher driver, stronger greening)
    ## output (files of fit_group carry the prefix by_group_): attribution_skill_by_group.csv,
    ##   attribution_importance_by_group.csv (long table), Fig_attribution_heatmap_by_group.png / .pdf
    ##   (rows: predictors ordered by predictor group, columns: vegetation groups with n and block-CV R2; cell = share
    ##   with its sign; left strip = predictor group colour)
    def __init__(self):
        super().__init__()
        for g in self.groups:
            self.feat_dic[g] = self.feat_dic[self.name]
            small = g == 'Forest'   ## ~3000 pixels: shallower trees
            self.xgb_params[g] = dict(n_estimators=400, max_depth=3, learning_rate=0.03, min_child_weight=10) if small \
                else dict(n_estimators=600, max_depth=5, learning_rate=0.05, min_child_weight=10)
        pass

    def tag(self, g):
        return g.replace(' ', '_') if g == self.name else 'by_group_' + g.replace(' ', '_')

    def run(self):
        MODIS_Terra_drivers.run(self)
        df = T.load_df(self.drivers_dff)
        self.check_severity(df)   ## same predictor set as the pooled model
        rows, imps = [], []
        for g in self.groups:
            rows.append(self.fit_group(df[df['group5'] == g], g))
            t = pd.read_csv(self.outdir + f'attribution_importance_{self.tag(g)}.csv')
            t.insert(0, 'group', g)
            imps.append(t)
        skill = pd.DataFrame(rows)
        skill.to_csv(self.outdir + 'attribution_skill_by_group.csv', index=False)
        imp = pd.concat(imps)
        imp['relative_importance_%'] = imp['mean_abs_SHAP_%']   ## 2026-12-18: same number, named as in the paper
        imp.to_csv(self.outdir + 'attribution_importance_by_group.csv', index=False)
        print(skill.round(3).to_string())
        self.heatmap(imp, skill)   ## full 15-predictor heatmap (SI)
        self.top5_table(imp, skill)   ## 2026-12-18: top-5 table-style heatmap (main)
        pass

    def redraw(self):
        ## 2026-12-18: figures only, from the saved tables / SHAP (no model fitting)
        imp = pd.read_csv(self.outdir + 'attribution_importance_by_group.csv')
        skill = pd.read_csv(self.outdir + 'attribution_skill_by_group.csv')
        self.heatmap(imp, skill)
        self.top5_table(imp, skill)
        self.top5_table(imp, skill, combined=True)   ## 2026-12-18: main figure, a category shares + b heatmap
        self.category(T.load_df(self.drivers_dff))   ## pooled model: category figure from its saved SHAP

    def top5_table(self, imp, skill, combined=False):
        ## 2026-12-18 (main figure): heatmap of all predictors, the top 5 of each vegetation group highlighted; rows
        ##   ordered by the number of groups where they are top 5, then by their largest share; predictor names outside on the left, vegetation groups on top, block-CV R2 below
        ## top-5 cells coloured by signed relative importance (teal = +, higher driver, stronger greening; brown = -),
        ##   bold number; other cells light grey with a grey number; periods (cover 2000-2004, AI 2000-2024) in the caption
        ## output: Fig_attribution_top5_by_group.png / .pdf (+ coworkplayground\figures\Fig_attribution_top5.pdf)
        from matplotlib.patches import Rectangle
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        from matplotlib.cm import ScalarMappable
        cols = ['Forest', 'Savanna', 'Shrub', 'Grass annual', 'Grass perennial']
        col_lab = ['Forest', 'Savanna', 'Shrubland', 'Annual grassland', 'Perennial grassland']
        V = imp.pivot(index='driver', columns='group', values='relative_importance_%').reindex(columns=cols)
        D = imp.pivot(index='driver', columns='group', values='direction').reindex(columns=cols)
        top = V.rank(ascending=False, method='first') <= 5
        n_top = top.sum(axis=1)
        ## 2026-12-18: all predictors of the model are rows (top-5 cells coloured, the rest grey), ordered by predictor
        ##   group (Wen's order: vegetation structure, background environment, hydroclimatic change, drought exposure,
        ##   fire disturbance) and within a group as listed in cat_dic; a wider white gap between groups
        rows = [f for fs_ in self.cat_dic.values() for f in fs_ if f in V.index]
        lab = {'TRE_init': 'Initial tree cover', 'SHR_init': 'Initial shrub cover', 'AFG_init': 'Initial annual grass cover',
               'PFG_init': 'Initial perennial grass cover', 'AI': 'Aridity index', 'elevation': 'Elevation',   ## periods in the caption
               'monsoon_frac': 'Monsoon dependence', 'burn_frac': 'Burned fraction',   ## 2026-12-24 (Wen): names as in the text
               'burn_sev_high': 'High-severity burned fraction', 'SPEI_best_trend': 'SPEI trend',
               'VPD_trend': 'VPD trend', 'SPEI24_mean': 'Mean SPEI24', 'SWE_pre_trend': 'Pre-season peak SWE trend',
               'MYD_n_events': 'Multi-year drought frequency', 'MYD_max_duration': 'Maximum drought duration'}
        vmax = 25.
        cmap = LinearSegmentedColormap.from_list('div', ['#A0461F', '#D9A88C', '#F7F2EE', '#8CC5BF', '#2F8C84'])
        norm = Normalize(-vmax, vmax)
        ## 2026-12-18: transposed (landscape): vegetation groups = rows, predictors = columns grouped by predictor group
        nr, nc = len(cols), len(rows)
        fs = self.fs + 2
        if combined:   ## 2026-12-18: a = predictor-group shares per vegetation group (per-group models), b = heatmap
            fig = plt.figure(figsize=(0.62 * nc + 4.5, 0.62 * nr + 9.0))
            gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.55], hspace=1.0)
            ax_a = fig.add_subplot(gs[0])
            ax = fig.add_subplot(gs[1])
            self.category_bars(ax_a, imp, cols, col_lab, fs)
        else:
            fig, ax = plt.subplots(figsize=(0.62 * nc + 4.5, 0.62 * nr + 4.2))
        for i, g in enumerate(cols):
            for j, f in enumerate(rows):
                v = V.loc[f, g]
                pos = D.loc[f, g] == '+'
                txt = ('+' if pos else '\u2212') + f'{v:.0f}' if np.isfinite(v) else ''
                if top.loc[f, g]:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=cmap(norm(v if pos else -v)), ec='white', lw=2.5))
                    ax.text(j, i, txt, ha='center', va='center', fontsize=fs - 1, fontweight='bold',
                            color='white' if v >= 15 else '#1F2933')
                else:   ## outside the top 5: grey number, no colour
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc='#F4F5F7', ec='white', lw=2.5))
                    ax.text(j, i, txt, ha='center', va='center', fontsize=fs - 2, color='black')
        cat_of = {f: c for c, fs_ in self.cat_dic.items() for f in fs_}
        for j in range(1, nc):   ## wider white gap between predictor groups
            if cat_of[rows[j]] != cat_of[rows[j - 1]]:
                ax.plot([j - 0.5, j - 0.5], [-0.5, nr - 0.5], color='white', lw=7, zorder=4, solid_capstyle='butt')
        ax.set_xlim(-0.5, nc - 0.5)
        ax.set_ylim(nr - 0.5, -0.5)
        ax.set_aspect('equal')
        ax.set_xticks(range(nc))
        ax.set_xticklabels([lab.get(f, self.labels.get(f, f)) for f in rows], fontsize=fs - 1, rotation=45,
                           ha='left', rotation_mode='anchor')
        ax.xaxis.tick_top()
        for t, f in zip(ax.get_xticklabels(), rows):   ## label colour = predictor group
            t.set_color(self.cat_label_colors.get(cat_of.get(f), 'black'))   ## 2026-12-24 (Wen): by group, other text black
        ax.set_yticks(range(nr))
        ## 2026-12-23 (Wen): 'Annual grassland' / 'Perennial grassland' on two lines, as in Figs 2 and 4
        ax.set_yticklabels([c.replace(' grassland', '\ngrassland') for c in col_lab], fontsize=fs, linespacing=0.95)
        ax.tick_params(length=0)
        sk = skill.set_index('group')
        ax.text(nc - 0.35, -0.75, 'Block-CV R$^2$', ha='left', va='bottom', fontsize=fs - 3, color='black')
        for i, g in enumerate(cols):
            ax.text(nc - 0.35, i, f'{sk.loc[g, "R2_block_CV"]:.2f}', ha='left', va='center', fontsize=fs - 2,
                    color='black')
        for sp in ax.spines.values():
            sp.set_visible(False)
        cax = ax.inset_axes([0.62, -0.13 if combined else -0.2, 0.38, 0.06])   ## horizontal colour bar below the right part
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal',
                          ticks=[-vmax, -15, -5, 5, 15, vmax])
        cb.ax.set_xticklabels([f'\u2212{vmax:.0f}', '\u221215', '\u22125', '+5', '+15', f'+{vmax:.0f}'])
        cb.set_label('Relative importance (%)', fontsize=fs - 3)
        cb.ax.tick_params(labelsize=fs - 4, length=2)
        cb.outline.set_visible(False)
        if not combined:   ## combined: the group legend sits above panel a
            from matplotlib.lines import Line2D
            hs = [Line2D([], [], ls='none', marker='s', ms=11, color=self.cat_colors[c]) for c in self.cat_dic]
            leg = ax.legend(hs, list(self.cat_dic), fontsize=fs - 3, frameon=False, ncol=2, loc='upper left',
                            bbox_to_anchor=(0.0, -0.05), handletextpad=0.3, columnspacing=1.2)
            for t, c in zip(leg.get_texts(), self.cat_dic):
                t.set_color(self.cat_text_colors[c])
        if combined:
            ax.text(-0.02, 1.0, 'b', transform=ax.transAxes, fontsize=fs + 8, fontweight='bold', ha='right', va='bottom')
            name, paper = 'Fig_attribution_by_group', 'Fig_attribution.pdf'
        else:
            name, paper = 'Fig_attribution_top5_by_group', 'Fig_attribution_top5.pdf'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + name + '.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + name + '.pdf', bbox_inches='tight')
            plt.savefig(this_root + rf'coworkplayground\figures\{paper}', bbox_inches='tight')
        plt.close()
        print('saved', name)

    def category_bars(self, ax, imp, cols, col_lab, fs):
        ## 2026-12-18 (panel a): share (%) of each predictor group in each vegetation group's own model (sum of the
        ##   relative importance of its predictors), 100% stacked bars, same rows / order as the heatmap
        cats = list(self.cat_dic)
        cat_of = {f: c for c, fs_ in self.cat_dic.items() for f in fs_}
        t = imp.assign(cat=imp['driver'].map(cat_of)).groupby(['group', 'cat'])['relative_importance_%'].sum()
        t = t.unstack().reindex(index=cols, columns=cats).fillna(0)
        t = t.div(t.sum(axis=1), axis=0) * 100
        t.to_csv(self.outdir + 'attribution_category_by_group.csv')
        left = np.zeros(len(cols))
        for c in cats:
            x = t[c].values
            ax.barh(range(len(cols)), x, left=left, color=self.cat_colors[c], edgecolor='white', lw=1.2, height=0.72)
            for i in range(len(cols)):
                if x[i] >= 7:
                    ax.text(left[i] + x[i] / 2, i, f'{x[i]:.0f}', ha='center', va='center', fontsize=fs - 2,
                            color='black')   ## 2026-12-20: dark numbers on the light Morandi bars
            left += x
        ax.set_yticks(range(len(cols)))
        ## 2026-12-23 (Wen): 'Annual grassland' / 'Perennial grassland' on two lines, as in Figs 2 and 4
        ax.set_yticklabels([c.replace(' grassland', '\ngrassland') for c in col_lab], fontsize=fs, linespacing=0.95)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel('Relative importance (%)', fontsize=fs - 1)
        ax.tick_params(axis='x', labelsize=fs - 3)
        ax.tick_params(axis='y', length=0)
        for sp in ['top', 'right', 'left']:
            ax.spines[sp].set_visible(False)
        from matplotlib.patches import Patch
        leg = ax.legend([Patch(color=self.cat_colors[c]) for c in cats], cats, fontsize=fs - 3, frameon=False,
                        ncol=len(cats), loc='lower left', bbox_to_anchor=(0, 1.02), handlelength=1.2, columnspacing=1.4)
        for tx, c in zip(leg.get_texts(), cats):
            tx.set_color(self.cat_text_colors[c])
        ax.text(-0.02, 1.0, 'a', transform=ax.transAxes, fontsize=fs + 8, fontweight='bold', ha='right', va='bottom')

    def heatmap(self, imp, skill):
        from matplotlib.colors import BoundaryNorm
        from matplotlib.patches import Rectangle
        feats = [f for f in self.feat_dic[self.name] if f in set(imp['driver'])]
        cat_of = {f: c for c, fs in self.cat_dic.items() for f in fs}
        V = imp.pivot(index='driver', columns='group', values='mean_abs_SHAP_%').reindex(index=feats, columns=self.groups)
        D = imp.pivot(index='driver', columns='group', values='direction').reindex(index=feats, columns=self.groups)
        sk = skill.set_index('group')
        fs = self.fs + 2
        levels = [0, 2, 4, 6, 8, 10, 15, 20, 30]
        cmap = plt.get_cmap('YlOrBr', len(levels) - 1)
        norm = BoundaryNorm(levels, cmap.N)
        fig, ax = plt.subplots(figsize=(11, 11))
        im = ax.imshow(V.values, cmap=cmap, norm=norm, aspect='auto')
        for i in range(len(feats)):
            for j in range(len(self.groups)):
                v = V.values[i, j]
                if not np.isfinite(v):
                    continue
                sgn = '+' if D.values[i, j] == '+' else '\u2212'
                ax.text(j, i, f'{sgn}{v:.0f}', ha='center', va='center', fontsize=fs - 3,
                        color='white' if v >= 15 else 'k')
        ## predictor-group colour strip and separators
        for i, f in enumerate(feats):
            ax.add_patch(Rectangle((-0.95, i - 0.5), 0.35, 1, color=self.cat_colors[cat_of[f]], clip_on=False))
            if i > 0 and cat_of[f] != cat_of[feats[i - 1]]:
                ax.axhline(i - 0.5, color='white', lw=3)
        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels([self.labels.get(f, f) for f in feats], fontsize=fs - 2)
        ax.tick_params(axis='y', pad=28, length=0)
        ax.set_xticks(range(len(self.groups)))
        ax.set_xticklabels([f'{g}\nn = {int(sk.loc[g, "n_pix"])}\nR$^2$ = {sk.loc[g, "R2_block_CV"]:.2f}'
                            for g in self.groups], fontsize=fs - 3)
        ax.xaxis.tick_top()
        ax.tick_params(axis='x', length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, ticks=levels)
        cb.set_label('Relative importance (%)', fontsize=fs - 2)
        cb.ax.tick_params(labelsize=fs - 4)
        hs = [Rectangle((0, 0), 1, 1, color=self.cat_colors[c]) for c in self.cat_dic]
        ax.legend(hs, list(self.cat_dic), fontsize=fs - 4, frameon=False, ncol=3, loc='upper center',
                  bbox_to_anchor=(0.45, -0.02))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + 'Fig_attribution_heatmap_by_group.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Fig_attribution_heatmap_by_group.pdf', bbox_inches='tight')
        plt.close()
        print('saved Fig_attribution_heatmap_by_group')


def main():
    # Elevation_download().run()
    # MTBS_severity_download().run()   ## 2026-12-17
    # MODIS_Terra_attribution().run()   ## (done) 2026-12-16: Forest and Grass perennial models
    # MODIS_Terra_attribution_all().run()   ## (done) 2026-12-16: pooled model, all vegetation groups (2026-12-18: rerun, 15 drivers)
    # MODIS_Terra_attribution_by_group().run()   ## (done) 2026-12-18: one model per vegetation group, importance heatmap
    # MODIS_Terra_attribution_by_group().redraw()   ## 2026-12-18: figures only (label colours by predictor group)
    ## 2026-12-20: new vegetation types (RAP 1986-1999 split) -> refresh group5, refit the pooled and per-group
    ##   models, redraw the figures
    # MODIS_Terra_attribution_all().refresh_group5()   ## (done) 2026-12-20: RAP 1986-1999 split
    # MODIS_Terra_attribution_all().backup_drivers()   ## (done) 2026-12-20: MCD12C1 2001-2005 land cover -> rebuild the drivers
    # MODIS_Terra_attribution_all().run()   ## (done) 2026-12-20
    # MODIS_Terra_attribution_by_group().run()   ## (done) 2026-12-20
    MODIS_Terra_attribution_by_group().redraw()   ## 2026-12-23: figures only (Arial, black text, >= 6 pt at 183 mm)
    pass


if __name__ == '__main__':
    main()
