# coding='utf-8'
from __Global__ import *
import warnings
from scipy import stats


class MODIS_Terra_fig5():
    ## Fig. 5 (2026-12-18): how did grasslands and shrublands maintain leaf area during the megadrought?
    ## pixels: megadrought (mean SPEI24 2000-2024 < -0.5), group5 in Shrub / Grass annual / Grass perennial, a best
    ##   SPEI scale (detrended LAI-SPEI r > 0, MODIS 2000-2024); main set = greening pixels (MODIS GS LAI relative
    ##   trend > +0.5 %/yr, as Fig. 2c); the same numbers for all pixels of these types are saved as well ('all')
    ## growing season (GS): each pixel's MODIS main season, months by the half rule, same months every year (also pre-2000)
    ## a  method 1 (2026-12-18): interannual sensitivity 2000-2024 (MODIS only): beta = OLS slope of detrended
    ##    MODIS GS LAI (% of mean) on detrended best-scale GS SPEI; expected trend = beta x Sen trend of SPEI 2000-2024
    ##    (%/yr), vs observed MODIS trend; expected shift = beta x (mean SPEI 2000-2024 - mean SPEI 1982-1999) (%)
    ##    (2026-12-18: the 1982-1999 SNU counterfactual removed; MODIS LAI only, SPEI from 1982 for the baseline)
    ## e  attribution (2026-12-18): per pixel, detrended MODIS LAI (% of mean) ~ detrended best-scale SPEI + detrended GS
    ##    VPD (TerraClimate), 2000-2024; contribution = beta x Sen trend of the driver (%/yr); residual = observed LAI
    ##    trend - SPEI - VPD contributions (CO2, structural change, recovery, land use ... not separable)
    ## f  fcover change by component (2026-12-18): Sen trends 2000-2024 of RAP tree, shrub, perennial grass, annual
    ##    grass, bare ground and total cover (percentage points / yr)
    ## b  cover expansion vs within-cover greening: LAI = F x (LAI / F), F = RAP total cover (tree + shrub + perennial
    ##    grass + annual grass, capped at 100%) / 100; Sen slopes 2000-2024 of ln(LAI), ln(F), ln(LAI / F) x 100 (%/yr);
    ##    ln(LAI) trend ~ ln(F) trend + ln(LAI / F) trend
    ## c  canopy water use: GLEAM v4.3a transpiration (Et, mm / month, 0.1 deg; each 0.05 deg pixel takes its cell),
    ##    GS mean; T_leaf = T / LAI (MODIS); relative Sen trends 2000-2024 of T, LAI and T_leaf (% of mean per yr)
    ## d  wet-year gains vs dry-year losses: year-to-year change of MODIS GS LAI, LAI(t) - LAI(t-1), t = 2001-2024, as %
    ##    of the pixel's 2000-2024 mean LAI; year t is dry / normal / wet from the pixel's best-scale GS SPEI of year t
    ##    (main: < -1 / -1..1 / > 1; sensitivity: +-0.5); summed per class -> sum over the three classes = LAI(2024) -
    ##    LAI(2000); number of years per class saved
    ## regional numbers: area-weighted means per vegetation type (and all three together)
    ## output: Result2\03_response\MODIS_Terra_fig5\ fig5_pixels.df (per pixel), fig5_summary.csv (per type x set),
    ##   fig5_d_by_threshold.csv; figure: MODIS_Terra_slides.fig5
    def __init__(self):
        self.outdir = this_root + rf'Result2\03_response\MODIS_Terra_fig5\\'
        T.mk_dir(self.outdir, force=True)
        self.md_dff = this_root + rf'Result2\01_drought\MODIS_Terra_megadrought\megadrought_SPEI24.df'
        self.gs_dir = this_root + rf'Result2\02_vegetation\MODIS_Terra_GS\\'
        self.bs_dff = this_root + rf'Result2\03_response\MODIS_Terra_best_scale\best_scale_MODIS_Terra_16scales.df'
        self.gleam_dir = data_root + rf'GLEAM\dic\\'   ## Et, Jan 1982 - Dec 2024, 0.1 deg grid, origin -124.5 / 49.0
        self.gleam_origin = (-124.5, 49.0, 0.1)
        ## 2026-12-19: ERA5-Land volumetric soil water (m3/m3 x 1000), monthly 1982-2024, 0.05 deg dic (same keys as
        ##   TerraClimate); root zone 0-100 cm = thickness-weighted layers 1-3 (0-7, 7-28, 28-100 cm)
        self.sm_dir = data_root + rf'SM\\'
        self.sm_layers = [('L1', 7), ('L2', 21), ('L3', 72)]
        ## 2026-12-19: TerraClimate monthly precipitation (mm), Jan 1958 - Dec 2024, 0.05 deg dic
        self.ppt_dir = data_root + rf'TerraClimate\ppt\dic\\'
        ## 2026-12-19: MTBS burned fraction per year (year x row x col, 1984-2024, 0.05 deg), from MTBS_processing.py
        ## 2026-12-20: trajectory classes, delta = k x SD of the 1986-1999 annual cover (k = 0.5 main, 0.25 / 1 SI)
        self.traj_k = [0.25, 0.5, 1.0]
        ## 2026-12-20: six classes (Wen), 2 x 3: initial decline or not x net below / at / above the 1986-1999 level
        self.traj_classes = ['Incomplete recovery', 'Recovery', 'Recovery with net gain',
                             'Late loss', 'Stable', 'Gain without initial loss']
        self.mtbs_npy = result_root + rf'\Dataframe\MTBS\burn_frac_1984_2024.npy'
        self.rap_dff = result_root + rf'Dataframe\RAP\RAP_cover.df'
        self.groups = ['Shrub', 'Grass annual', 'Grass perennial']
        self.greening_thr = 0.5
        self.years = np.arange(1982, 2025)
        self.pre = (1982, 1999)
        self.post = (2000, 2024)
        self.thr_list = [1.0, 0.5]   ## dry / wet thresholds for d (main first)
        self.pix_dff = self.outdir + 'fig5_pixels.df'
        pass

    def run(self):
        d = self.pixels()
        self.check_caches(d)   ## 2026-12-20: pixel set changed (new vegetation types) -> delete the pixel caches
        arr = self.arrays(d)   ## 2026-12-18: raw pixel x year arrays cached (fig5_arrays.npz), metrics recomputed each run
        P = self.metrics(d, *arr)
        P = P.join(self.attribution(d, arr[0], arr[1], self.vpd_array(d)))   ## 2026-12-18: SPEI + VPD + residual
        P = P.join(self.rap_components(d))   ## 2026-12-18: fcover change by RAP component
        P = P.join(self.decomposition(d, arr[0], arr[1], self.vpd_array(d), arr[2]))   ## 2026-12-18: additive accounting
        ## 2026-12-19: closed decomposition, drivers = root-zone soil moisture (water supply) + VPD (atmospheric demand)
        P = P.join(self.greening_attribution(d, arr[1], arr[3], [('sm', self.sm_array(d)), ('vpd', self.vpd_array(d))]))
        ## 2026-12-19: model 2, what drove the cover expansion: ln(F) trend = winter P + monsoon P + VPD + residual
        pw, pm = self.season_precip(d)
        P = P.join(self.cover_attribution(d, arr[3], [('pw', pw), ('pm', pm), ('vpd', self.vpd_array(d))]))
        T.save_df(P, self.pix_dff)
        self.summary(P)
        self.attribution_summary(P)
        self.attribution_summary(P, terms=['k_obs', 'k_pw', 'k_pm', 'k_vpd', 'k_res'],
                                 extras=['k_beta_pw', 'k_beta_pm', 'k_beta_vpd', 'k_pw_trend', 'k_pm_trend',
                                         'k_vpd_trend', 'k_r_pw_pm', 'k_r_pw_vpd', 'k_r_pm_vpd', 'k_r2'],
                                 obs='k_obs', res='k_res', fname='fig5_cover_attribution.csv')
        self.expansion_tests(d)   ## 2026-12-19: H1 recovery from the 2000-2004 drought / fire, H2 annual grass invasion
        ## 2026-12-19: model 3, pooled first-difference panel of the cover trend (hydroclimate, antecedent water, fire,
        ##   post-fire recovery, residual), per vegetation type, greening and weak-change pixels
        self.cover_panel(d, arr[3], pw, pm, self.vpd_array(d), self.precip_wy(d), self.sm_array(d))
        pass

    def vpd_array(self, d):
        ## GS mean TerraClimate VPD (kPa) 1982-2024, cached (fig5_vpd.npy)
        return self.clim_array(d, 'vpd')

    def temp_array(self, d):
        ## 2026-12-19: GS mean air temperature = (tmax + tmin) / 2 (TerraClimate, deg C), cached (fig5_tmax / fig5_tmin)
        return (self.clim_array(d, 'tmax') + self.clim_array(d, 'tmin')) / 2

    def sm_array(self, d):
        ## 2026-12-19: GS mean root-zone (0-100 cm) soil moisture, m3/m3, 1982-2024 (ERA5-Land layers 1-3 weighted by
        ##   thickness), cached (fig5_smrz.npy)
        f = self.outdir + 'fig5_smrz.npy'
        if os.path.isfile(f):
            return np.load(f)
        from MODIS_Terra_GS_extraction import MODIS_Terra_GS_extraction
        E = MODIS_Terra_GS_extraction()
        E.year_list = list(self.years)
        gs = T.load_df(self.gs_dir + 'growing_season_MODIS_Terra.df').loc[d.index]
        window_dic = E.monthly_window(gs)
        n = len(self.years) * 12
        arr = np.zeros((len(d), n), dtype=np.float32)
        wsum = sum(w for _, w in self.sm_layers)
        for layer, w in self.sm_layers:
            spatial_dic = T.load_npy_dir(self.sm_dir + rf'{layer}\dic\\')
            a = np.full((len(d), n), np.nan, dtype=np.float32)
            for i, k in enumerate(d.index):
                v = spatial_dic.get(k)
                if v is not None and len(v) == n:
                    a[i] = np.array(v, dtype=float)
            del spatial_dic
            a[a <= 0] = np.nan
            arr += a / 1000 * w / wsum   ## m3/m3; NaN in any layer -> NaN
            del a
            print('soil moisture layer', layer, 'done')
        out = E.window_mean(arr, window_dic, d.index, int(self.years[0]))
        print('root-zone SM | pixels with GS SM 2000-2024:',
              int((np.isfinite(out[:, self.years >= 2000]).sum(axis=1) >= 15).sum()), 'of', len(d))
        np.save(f, out)
        return out

    def clim_array(self, d, var):
        ## GS mean of a monthly TerraClimate variable 1982-2024, cached (fig5_<var>.npy); dic first year from its length
        ##   (ends Dec 2024); negative values kept for temperature
        f = self.outdir + f'fig5_{var}.npy'
        if os.path.isfile(f):
            return np.load(f)
        from MODIS_Terra_GS_extraction import MODIS_Terra_GS_extraction
        E = MODIS_Terra_GS_extraction()
        E.year_list = list(self.years)
        gs = T.load_df(self.gs_dir + 'growing_season_MODIS_Terra.df').loc[d.index]
        window_dic = E.monthly_window(gs)
        spatial_dic = T.load_npy_dir(data_root + rf'TerraClimate\{var}\dic\\')
        n = max(len(v) for v in list(spatial_dic.values())[:1000])
        y_first = 2025 - n // 12
        arr = np.full((len(d), n), np.nan, dtype=np.float32)
        for i, k in enumerate(d.index):
            v = spatial_dic.get(k)
            if v is not None and len(v) == n:
                arr[i] = np.array(v, dtype=float)
        del spatial_dic
        if var not in ('tmax', 'tmin'):
            arr[arr < 0] = np.nan
        out = E.window_mean(arr, window_dic, d.index, y_first)
        print(var, 'dic first year', y_first, '| pixels with GS VPD 2000-2024:',
              int((np.isfinite(out[:, self.years >= 2000]).sum(axis=1) >= 15).sum()), 'of', len(d))
        np.save(f, out)
        return out

    def attribution(self, d, spei, modis, vpd):
        ## per pixel, 2000-2024: detrended MODIS GS LAI (% of mean) ~ detrended best-scale SPEI + detrended GS VPD (OLS);
        ##   contribution of X = beta_X x Sen trend of X (%/yr); residual = observed LAI trend - (SPEI + VPD contributions)
        post = self.years >= 2000
        xp = self.years[post].astype(float)
        rows = []
        for i in range(len(d)):
            lai, sp, vp = modis[i, post], spei[i, post], vpd[i, post]
            ok = np.isfinite(lai) & np.isfinite(sp) & np.isfinite(vp)
            r = {}
            mlai = np.nanmean(lai)
            if ok.sum() >= 15 and mlai > 0:
                tt = xp[ok]
                y = lai[ok] / mlai * 100
                det = lambda v: v - np.polyval(np.polyfit(tt, v, 1), tt)
                X = np.column_stack([det(sp[ok]), det(vp[ok])])
                if np.all(X.std(axis=0) > 0):
                    b = np.linalg.lstsq(np.column_stack([X, np.ones(len(tt))]), det(y), rcond=None)[0]
                    obs = self.sen(lai, xp) / mlai * 100
                    r['e_beta_spei'], r['e_beta_vpd'] = b[0], b[1]
                    r['e_spei'] = b[0] * self.sen(sp, xp)
                    r['e_vpd'] = b[1] * self.sen(vp, xp)
                    r['e_obs'] = obs
                    r['e_residual'] = obs - r['e_spei'] - r['e_vpd']
                    r['e_r_spei_vpd'] = np.corrcoef(X[:, 0], X[:, 1])[0, 1]
            rows.append(r)
        return pd.DataFrame(rows, index=d.index)

    def decomposition(self, d, spei, modis, vpd, tr=None):
        ## 2026-12-18: additive accounting of the LAI trend, 2000-2024, OLS slopes x 100 (%/yr), exact:
        ##   ln LAI = ln F + ln L (F = RAP total cover, L = LAI / F), so slope(ln LAI) = slope(ln F) + slope(ln L)
        ##   cover part: component k (tree, shrub, perennial grass, annual grass) = slope(cover_k) / mean(F) (first order);
        ##     the small rest (nonlinearity, cap at 100 %) -> 'g_cover_rest'
        ##   within-cover part: detrended ln L ~ detrended best-scale SPEI + detrended GS VPD; climate contribution =
        ##     beta x slope(driver); 'g_residual' = slope(ln L) - SPEI - VPD contributions
        ##   g_obs = slope(ln LAI) = sum of all g_ terms
        ##   also: g_lnF + g_lnL = g_obs (structural split) and w_T + w_LAIperT = g_obs (water split: transpiration
        ##   trend + trend of leaf area per unit transpiration, = - trend of T / LAI)
        rap = T.load_df(self.rap_dff)
        rap = rap[rap['pix'].isin(set(d.index)) & rap['year'].between(2000, 2024)]
        comps = ['TRE', 'SHR', 'PFG', 'AFG']
        C = {c: rap.pivot_table(index='pix', columns='year', values=f'RAP_{c}').reindex(index=d.index,
                                                                                        columns=range(2000, 2025)).values
             for c in comps}
        del rap
        post = self.years >= 2000
        tt = self.years[post].astype(float)
        Ftot = np.clip(sum(C[c] for c in comps), 0, 100)
        rows = []
        for i in range(len(d)):
            lai, sp, vp, f = modis[i, post], spei[i, post], vpd[i, post], Ftot[i]
            ok = np.isfinite(lai) & (lai > 0) & np.isfinite(f) & (f > 0) & np.isfinite(sp) & np.isfinite(vp)
            for c in comps:
                ok &= np.isfinite(C[c][i])
            r = {}
            if ok.sum() >= 15:
                x = tt[ok]
                slope = lambda v: np.polyfit(x, v, 1)[0]
                det = lambda v: v - np.polyval(np.polyfit(x, v, 1), x)
                lnlai, lnf = np.log(lai[ok]), np.log(f[ok] / 100)
                lnl = lnlai - lnf
                r['g_obs'] = slope(lnlai) * 100
                s_lnf = slope(lnf) * 100
                fbar = np.mean(f[ok])
                for c in comps:
                    r[f'g_{c}'] = slope(C[c][i][ok]) / fbar * 100
                r['g_cover_rest'] = s_lnf - sum(r[f'g_{c}'] for c in comps)
                X = np.column_stack([det(sp[ok]), det(vp[ok]), np.ones(ok.sum())])
                b = np.linalg.lstsq(X, det(lnl), rcond=None)[0]
                r['g_SPEI'] = b[0] * slope(sp[ok]) * 100
                r['g_VPD'] = b[1] * slope(vp[ok]) * 100
                r['g_residual'] = slope(lnl) * 100 - r['g_SPEI'] - r['g_VPD']
                r['g_lnF'] = s_lnf                       ## structural split: g_lnF + g_lnL = g_obs
                r['g_lnL'] = slope(lnl) * 100
                if tr is not None:                      ## water split: ln LAI = ln T + ln(LAI / T)
                    t_ = tr[i, post][ok]
                    if np.all(np.isfinite(t_)) and np.all(t_ > 0):
                        r['w_T'] = slope(np.log(t_)) * 100
                        r['w_LAIperT'] = slope(lnlai - np.log(t_)) * 100   ## = - trend of ln(T / LAI)
            rows.append(r)
        return pd.DataFrame(rows, index=d.index)

    def greening_attribution(self, d, modis, F, drivers):
        ## 2026-12-19: closed decomposition of the LAI trend 2000-2024 (% per decade, OLS slopes of ln x 1000), per pixel:
        ##   observed = slope(ln LAI) = vegetation structure (cover expansion) + LAI per unit cover (exact: LAI = F x L)
        ##   cover expansion = slope(ln F) (F = RAP total cover, fractional vegetation cover)
        ##   LAI per unit cover L = LAI / F: detrended ln L ~ detrended GS drivers (OLS, together); contribution of a
        ##     driver = beta x slope(driver): sm = root-zone soil moisture (water availability), vpd = VPD
        ##     (atmospheric demand)
        ##   other factors (residual) = slope(ln L) - driver contributions (CO2 fertilization, management, ...);
        ##   all terms add up to observed
        ## beta saved as % of L per 0.01 m3/m3 (sm) / per kPa (vpd); driver trends per decade; r between the drivers
        post = self.years >= 2000
        tt = self.years[post].astype(float)
        names = [n for n, _ in drivers]
        unit = {'sm': 0.01, 'vpd': 1.0}
        rows = []
        for i in range(len(d)):
            lai, f = modis[i, post], F[i, post]
            xs = [a[i, post] for _, a in drivers]
            ok = np.isfinite(lai) & (lai > 0) & np.isfinite(f) & (f > 0)
            for v in xs:
                ok &= np.isfinite(v)
            r = {}
            if ok.sum() >= 15:
                x = tt[ok]
                slope = lambda v: np.polyfit(x, v, 1)[0]
                det = lambda v: v - np.polyval(np.polyfit(x, v, 1), x)
                lnlai, lnf = np.log(lai[ok]), np.log(f[ok])
                lnl = lnlai - lnf
                r['h_obs'] = slope(lnlai) * 1000
                r['h_cover'] = slope(lnf) * 1000
                r['h_within'] = slope(lnl) * 1000
                D = np.column_stack([det(v[ok]) for v in xs])
                if np.all(D.std(axis=0) > 0):
                    b = np.linalg.lstsq(np.column_stack([D, np.ones(ok.sum())]), det(lnl), rcond=None)[0]
                    rest = r['h_within']
                    for j, n in enumerate(names):
                        r[f'h_beta_{n}'] = b[j] * 100 * unit.get(n, 1.0)
                        r[f'h_{n}'] = b[j] * slope(xs[j][ok]) * 1000
                        r[f'h_{n}_trend'] = slope(xs[j][ok]) * 10
                        rest -= r[f'h_{n}']
                    if len(names) == 2:
                        r[f'h_r_{names[0]}_{names[1]}'] = np.corrcoef(D[:, 0], D[:, 1])[0, 1]
                    r['h_unexplained'] = rest
            rows.append(r)
        return pd.DataFrame(rows, index=d.index)

    def expansion_tests(self, d):
        ## 2026-12-19: tests of two non-climatic explanations of the cover expansion (residual of model 2), greening and
        ##   weak-change pixels, per vegetation type, area-weighted; RAP 1986-2024
        ## H1 recovery from the 2000-2004 drought: F_pre = mean cover 1986-1999 (before the megadrought), F_early =
        ##   2000-2004, F_late = 2020-2024 (F = tree + shrub + perennial + annual cover, %); deficit = F_early - F_pre,
        ##   gain = F_late - F_early, net = F_late - F_pre (percentage points); recovery part of the gain = min(gain,
        ##   -deficit) where deficit < 0 and gain > 0; share of pixels above the pre-drought baseline (net > 0); OLS slope
        ##   of gain on deficit across pixels (-1 = pure refilling of the deficit); ln F trend 2000-2024 vs 2005-2024
        ## H1b fire: pixel burned if >= 10 % of it inside MTBS perimeters in any year 1984-2024 (or 2000-2024); ln F
        ##   trend 2000-2024 of burned vs unburned pixels
        ## H2 annual grass invasion: change late - early (pp) of each RAP component; annual grass share of the total
        ##   cover change; annual share of the herbaceous cover AFG / (AFG + PFG), early vs late; across pixels r(dAFG,
        ##   dPFG) and r(dAFG, dSHR) (< 0 = replacement); annual grass change in burned vs unburned pixels
        ## output: fig5_tests_summary.csv (per set x group), fig5_tests_annual.csv (mean cover per year, group, set)
        rap = T.load_df(self.rap_dff)
        rap = rap[rap['pix'].isin(set(d.index))].copy()
        comps = ['RAP_TRE', 'RAP_SHR', 'RAP_PFG', 'RAP_AFG']
        rap['F'] = rap[comps].sum(axis=1).clip(upper=100)
        y0, y1 = int(rap['year'].min()), int(rap['year'].max())
        print('RAP years', y0, '-', y1)
        yrs = np.arange(y0, y1 + 1)
        cube = {c: rap.pivot_table(index='pix', columns='year', values=c).reindex(index=d.index, columns=yrs).values
                for c in comps + ['F'] + (['RAP_BGR'] if 'RAP_BGR' in rap.columns else [])}
        del rap
        per = lambda a, b: (yrs >= a) & (yrs <= b)
        pre, early, late = per(1986, 1999), per(2000, 2004), per(2020, 2024)
        Fm = cube['F']
        X = pd.DataFrame(index=d.index)
        X['F_pre'] = np.nanmean(Fm[:, pre], axis=1) if pre.any() else np.nan
        X['F_early'] = np.nanmean(Fm[:, early], axis=1)
        X['F_late'] = np.nanmean(Fm[:, late], axis=1)
        X['deficit'] = X['F_early'] - X['F_pre']
        X['gain'] = X['F_late'] - X['F_early']
        X['net'] = X['F_late'] - X['F_pre']
        X['recovery'] = np.where((X['deficit'] < 0) & (X['gain'] > 0), np.minimum(X['gain'], -X['deficit']), 0.0)
        X['above_pre'] = (X['net'] > 0).astype(float)
        for a, b, name in [(2000, 2024, 'lnF_trend_2000'), (2005, 2024, 'lnF_trend_2005')]:
            m = per(a, b)
            xx = yrs[m].astype(float)
            out = []
            for i in range(len(d)):
                v = Fm[i, m]
                ok = np.isfinite(v) & (v > 0)
                out.append(np.polyfit(xx[ok], np.log(v[ok]), 1)[0] * 1000 if ok.sum() >= 15 else np.nan)
            X[name] = out
        for c in comps:
            k = c.replace('RAP_', '')
            X[f'd{k}'] = np.nanmean(cube[c][:, late], axis=1) - np.nanmean(cube[c][:, early], axis=1)
        ## 2026-12-20: cover trajectory classes (recovery vs expansion beyond the pre-megadrought level), per pixel,
        ##   for total cover F and each plant group; initial = mean 2000-2004 - mean 1986-1999, net = mean 2020-2024 -
        ##   mean 1986-1999 (pp); delta = k x SD of the pixel's annual cover 1986-1999 (k = 0.25, 0.5 (main), 1):
        ##   (2026-12-20, six classes, see traj_class)
        ##   Incomplete recovery              initial < -delta,  net < -delta
        ##   Recovery                         initial < -delta,  |net| <= delta
        ##   Recovery with net gain           initial < -delta,  net > delta
        ##   Late loss                        initial >= -delta, net < -delta
        ##   Stable                           initial >= -delta, |net| <= delta
        ##   Gain without initial loss        initial >= -delta, net > delta
        ##   (recovery only where an initial decline happened)
        for c in comps + ['F']:
            k_ = c.replace('RAP_', '')
            v_pre = cube[c][:, pre]
            ini = np.nanmean(cube[c][:, early], axis=1) - np.nanmean(v_pre, axis=1)
            net = np.nanmean(cube[c][:, late], axis=1) - np.nanmean(v_pre, axis=1)
            sd = np.nanstd(v_pre, axis=1, ddof=1)
            X[f'ini_{k_}'] = ini
            X[f'net_{k_}'] = net
            X[f'sdpre_{k_}'] = sd
            for kk in self.traj_k:
                X[f'traj_{k_}_{kk}'] = self.traj_class(ini, net, sd, kk)
        ## 2026-12-20: the same trajectory classes for GS LAI of the long records (own 1986-1999 SD as delta):
        ##   LAI_SNU (main, late 2020-2024); SI: LAI_GLOBMAP (late 2019-2023), LAI_GIMMS (late 2016-2020), and
        ##   LAI_SNU_1620 / F_1620 (late 2016-2020, the window common to all products)
        traj_vars = [c.replace('RAP_', '') for c in comps + ['F']]
        L = self.lai_long_gs(d)
        yL = np.arange(1982, 2025)
        perL = lambda a, b: (yL >= a) & (yL <= b)
        lai_sets = [('LAI_SNU', 'SNU', (2020, 2024)), ('LAI_GLOBMAP', 'GLOBMAP', (2019, 2023)),
                    ('LAI_GIMMS', 'GIMMS', (2016, 2020)), ('LAI_SNU_1620', 'SNU', (2016, 2020)),
                    ('LAI_GLOBMAP_1620', 'GLOBMAP', (2016, 2020))]   ## 2026-12-20: common window of the 3 records (SI)
        series = [(name, L[src], perL(1986, 1999), perL(2000, 2004), perL(*late_))
                  for name, src, late_ in lai_sets if src in L]
        series.append(('F_1620', cube['F'], pre, early, per(2016, 2020)))
        for name, A, p0, p1, p2 in series:
            ini = np.nanmean(A[:, p1], axis=1) - np.nanmean(A[:, p0], axis=1)
            net = np.nanmean(A[:, p2], axis=1) - np.nanmean(A[:, p0], axis=1)
            sd = np.nanstd(A[:, p0], axis=1, ddof=1)
            X[f'ini_{name}'] = ini
            X[f'net_{name}'] = net
            X[f'sdpre_{name}'] = sd
            X[f'pre_{name}'] = np.nanmean(A[:, p0], axis=1)   ## 2026-12-20: baseline mean, for the relative change (Fig. 5d)
            for kk in self.traj_k:
                X[f'traj_{name}_{kk}'] = self.traj_class(ini, net, sd, kk)
            traj_vars.append(name)
        if 'RAP_BGR' in cube:   ## 2026-12-20: initial / net change of bare ground too (no trajectory classes)
            v_pre = cube['RAP_BGR'][:, pre]
            X['ini_BGR'] = np.nanmean(cube['RAP_BGR'][:, early], axis=1) - np.nanmean(v_pre, axis=1)
            X['net_BGR'] = np.nanmean(cube['RAP_BGR'][:, late], axis=1) - np.nanmean(v_pre, axis=1)
        herb_e = np.nanmean(cube['RAP_AFG'][:, early], axis=1) + np.nanmean(cube['RAP_PFG'][:, early], axis=1)
        herb_l = np.nanmean(cube['RAP_AFG'][:, late], axis=1) + np.nanmean(cube['RAP_PFG'][:, late], axis=1)
        X['afg_share_early'] = np.nanmean(cube['RAP_AFG'][:, early], axis=1) / herb_e * 100
        X['afg_share_late'] = np.nanmean(cube['RAP_AFG'][:, late], axis=1) / herb_l * 100
        ## fire
        bf = np.load(self.mtbs_npy, mmap_mode='r')
        rr = np.array([p[0] for p in d.index])
        cc = np.array([p[1] for p in d.index])
        B = np.asarray(bf[:, rr, cc]) >= 0.1   ## year x pixel
        fy = np.arange(1984, 1984 + B.shape[0])
        X['burned_1984'] = B.any(axis=0).astype(float)
        X['burned_2000'] = B[fy >= 2000].any(axis=0).astype(float)
        X = X.join(d[['group5', 'greening', 'area_weight', 'LAI_GS_trend_rel', 'lat', 'lon']])
        T.save_df(X, self.outdir + 'fig5_tests_pixels.df')
        ## summaries
        rows, ann = [], []
        wm = lambda v, w: np.average(v[np.isfinite(v)], weights=w[np.isfinite(v)]) if np.isfinite(v).any() else np.nan
        for sset in ['greening', 'weak']:
            Q = X[X['greening']] if sset == 'greening' else X[X['LAI_GS_trend_rel'].abs() <= self.greening_thr]
            for g in self.groups:
                S = Q[Q['group5'] == g]
                w = S['area_weight'].values
                r = {'set': sset, 'group': g, 'n_pix': len(S)}
                for c in ['F_pre', 'F_early', 'F_late', 'deficit', 'gain', 'net', 'recovery', 'above_pre',
                          'lnF_trend_2000', 'lnF_trend_2005', 'dTRE', 'dSHR', 'dPFG', 'dAFG', 'afg_share_early',
                          'afg_share_late', 'burned_1984', 'burned_2000']:
                    r[c] = wm(S[c].values.astype(float), w)
                r['recovery_share_of_gain_%'] = r['recovery'] / r['gain'] * 100 if r['gain'] > 0 else np.nan
                dsum = sum(r[f'd{k}'] for k in ['TRE', 'SHR', 'PFG', 'AFG'])
                r['afg_share_of_dF_%'] = r['dAFG'] / dsum * 100 if dsum > 0 else np.nan
                ok = S[['deficit', 'gain']].notna().all(axis=1)
                r['slope_gain_on_deficit'] = np.polyfit(S.loc[ok, 'deficit'], S.loc[ok, 'gain'], 1)[0] \
                    if ok.sum() > 10 else np.nan
                for a_, b_ in [('dAFG', 'dPFG'), ('dAFG', 'dSHR')]:
                    ok = S[[a_, b_]].notna().all(axis=1)
                    r[f'r_{a_}_{b_}'] = np.corrcoef(S.loc[ok, a_], S.loc[ok, b_])[0, 1] if ok.sum() > 10 else np.nan
                for lab, m in [('burned', S['burned_1984'] == 1), ('unburned', S['burned_1984'] == 0)]:
                    Sb = S[m]
                    r[f'lnF_trend_{lab}'] = wm(Sb['lnF_trend_2000'].values, Sb['area_weight'].values) if len(Sb) else np.nan
                    r[f'dAFG_{lab}'] = wm(Sb['dAFG'].values, Sb['area_weight'].values) if len(Sb) else np.nan
                    r[f'n_{lab}'] = len(Sb)
                rows.append(r)
                idx = (Q['group5'] == g).values
                ii = np.where(X.index.isin(S.index))[0]
                for j, y in enumerate(yrs):
                    a = {'set': sset, 'group': g, 'year': int(y)}
                    for c in comps + ['F'] + (['RAP_BGR'] if 'RAP_BGR' in cube else []):   ## 2026-12-19: + bare ground
                        a[c] = wm(cube[c][ii, j], X['area_weight'].values[ii])
                    ann.append(a)
        tab = pd.DataFrame(rows)
        tab.to_csv(self.outdir + 'fig5_tests_summary.csv', index=False)
        ## 2026-12-20: area % of each trajectory class (set x group x variable x k) -> fig5_trajectory.csv
        trows = []
        for sset in ['greening', 'weak', 'all']:   ## 2026-12-20: + all shrub / grass pixels (SI, no selection on LAI)
            Q = X[X['greening']] if sset == 'greening' else (X if sset == 'all' else X[X['LAI_GS_trend_rel'].abs() <= self.greening_thr])
            for g in self.groups:
                S = Q[Q['group5'] == g]
                for k_ in traj_vars:   ## 2026-12-20: RAP groups, F, and the LAI records
                    for kk in self.traj_k:
                        col = S[f'traj_{k_}_{kk}']
                        ok = col != ''
                        w = S['area_weight'][ok]
                        for cl in self.traj_classes:
                            trows.append({'set': sset, 'group': g, 'variable': k_, 'k': kk, 'class': cl,
                                          'area_%': w[col[ok] == cl].sum() / w.sum() * 100 if w.sum() > 0 else np.nan,
                                          'n_pix': int(ok.sum())})
        tt = pd.DataFrame(trows)
        tt.to_csv(self.outdir + 'fig5_trajectory.csv', index=False)
        self.period_change_summary(X)   ## 2026-12-20: Fig. 5c bars
        print(tt[(tt['set'] == 'greening') & (tt['k'] == 0.5)].pivot_table(index=['variable', 'group'],
                                                                           columns='class', values='area_%')
              .round(1).to_string())
        pd.DataFrame(ann).to_csv(self.outdir + 'fig5_tests_annual.csv', index=False)
        print(tab.round(2).T.to_string())

    @staticmethod
    def traj_class(ini, net, sd, kk):
        ## 2026-12-20: trajectory class per pixel (see expansion_tests), delta = kk x SD of the 1986-1999 values
        ##   (2026-12-20: six classes, 'Other' split into Late loss / Stable)
        dl = kk * sd
        cls = np.where(ini < -dl,
                       np.where(net < -dl, 'Incomplete recovery',
                                np.where(net > dl, 'Recovery with net gain', 'Recovery')),
                       np.where(net < -dl, 'Late loss',
                                np.where(net > dl, 'Gain without initial loss', 'Stable')))
        return np.where(np.isfinite(ini) & np.isfinite(net) & np.isfinite(sd), cls, '')

    def lai_long_gs(self, d):
        ## 2026-12-20: GS mean LAI 1982-2024 per pixel (pixel x year) of the long records SNU (1982-2024), GIMMS LAI4g
        ##   (1982-2020), GLOBMAP (1982-2023), from their 0.05 deg monthly dics (same keys and GS windows as
        ##   MODIS_Terra_slides.long_lai_series), cached in fig5_lai_long.npz
        f = self.outdir + 'fig5_lai_long.npz'
        if os.path.isfile(f):
            z = np.load(f, allow_pickle=True)
            if [tuple(p) for p in z['pix']] == list(d.index):
                return {k: z[k] for k in z.files if k != 'pix'}
        from MODIS_Terra_GS_extraction import MODIS_Terra_GS_extraction
        E = MODIS_Terra_GS_extraction()
        years = np.arange(1982, 2025)
        E.year_list = list(years)
        gs = T.load_df(self.gs_dir + 'growing_season_MODIS_Terra.df').loc[d.index]
        window_dic = E.monthly_window(gs)
        src = {'SNU': (data_root + rf'SNU_LAI\dic\\', 1982, 2024),
               'GIMMS': (data_root + rf'GIMMS4g\dic\\', 1982, 2020),
               'GLOBMAP': (data_root + rf'GLOBMAP\dic\\', 1982, 2023)}
        out = {}
        for name, (fdir, y_first, y_last) in src.items():
            spatial_dic = T.load_npy_dir(fdir)
            n = (y_last - y_first + 1) * 12
            arr = np.full((len(d), n), np.nan, dtype=np.float32)
            for i, pix in enumerate(d.index):
                v = spatial_dic.get(pix)
                if v is not None and len(v) == n:
                    arr[i] = np.array(v, dtype=float)
            del spatial_dic
            arr[arr < 0] = np.nan
            v = E.window_mean(arr, window_dic, d.index, y_first)   ## pixel x 1982-2024
            v[:, years > y_last] = np.nan
            out[name] = v.astype(np.float32)
            print(name, 'GS LAI | pixels with values:', int(np.isfinite(v).any(axis=1).sum()), 'of', len(d))
            del arr
        np.savez(f, pix=np.array(list(d.index), dtype=object), **out)
        return out

    def period_change_summary(self, X, n_boot=1000):
        ## 2026-12-20: Fig. 5c, area-weighted mean initial change (2000-2004 - 1986-1999) and net change (2020-2024 -
        ##   1986-1999) of total cover F and each plant group (% cover), per pixel set and vegetation type; 95 % CI from
        ##   a 1 deg x 1 deg block bootstrap
        ##   (2026-12-20) + GS LAI of SNU / GLOBMAP / GIMMS (Fig. 5d, SI) as relative change, % of the 1986-1999 mean:
        ##   100 x area-weighted mean change / area-weighted mean 1986-1999 LAI (ratio of means, so pixels with a very
        ##   low baseline do not dominate); late windows as in expansion_tests (GLOBMAP 2019-2023, GIMMS 2016-2020)
        ## output: fig5_period_change.csv (set, group, variable, metric, mean, lo95, hi95, n_pix, unit)
        rng = np.random.default_rng(0)
        vars_ = [v for v in ['F', 'TRE', 'SHR', 'AFG', 'PFG', 'BGR'] if f'ini_{v}' in X.columns]
        vars_ += [v for v in ['LAI_SNU', 'LAI_GLOBMAP', 'LAI_GIMMS', 'LAI_SNU_1620', 'LAI_GLOBMAP_1620', 'F_1620']
                  if f'pre_{v}' in X.columns]   ## 2026-12-20: + common window 2016-2020 (SI; F_1620 in % cover)
        rows = []
        for sset in ['greening', 'weak', 'all']:   ## 2026-12-20: + all shrub / grass pixels (SI, no selection on LAI)
            Q = X[X['greening']] if sset == 'greening' else (X if sset == 'all' else X[X['LAI_GS_trend_rel'].abs() <= self.greening_thr])
            for g in self.groups:
                S = Q[Q['group5'] == g]
                if len(S) < 10:
                    continue
                blk = (np.floor(S['lat']).astype(int).astype(str) + '_' +
                       np.floor(S['lon']).astype(int).astype(str)).values
                ub, inv = np.unique(blk, return_inverse=True)
                members = [np.where(inv == u)[0] for u in range(len(ub))]
                w = S['area_weight'].values
                for v in vars_:
                    rel = v.startswith('LAI_')
                    b = S[f'pre_{v}'].values.astype(float) if rel else None
                    for metric in ['ini', 'net']:
                        a = S[f'{metric}_{v}'].values.astype(float)
                        ok = np.isfinite(a) & (np.isfinite(b) if rel else True)
                        if rel:
                            stat = lambda ii: np.sum(w[ii] * a[ii]) / np.sum(w[ii] * b[ii]) * 100
                        else:
                            stat = lambda ii: np.average(a[ii], weights=w[ii])
                        mean0 = stat(np.where(ok)[0])
                        bs = []
                        for _ in range(n_boot):
                            sel = np.concatenate([members[k] for k in rng.integers(0, len(ub), len(ub))])
                            sel = sel[ok[sel]]
                            bs.append(stat(sel))
                        rows.append({'set': sset, 'group': g, 'variable': v, 'metric': metric, 'mean': mean0,
                                     'lo95': np.percentile(bs, 2.5), 'hi95': np.percentile(bs, 97.5),
                                     'n_pix': int(ok.sum()), 'unit': '% of 1986-1999' if rel else '% cover'})
        tab = pd.DataFrame(rows)
        tab.to_csv(self.outdir + 'fig5_period_change.csv', index=False)
        print(tab[tab['set'] == 'greening'].pivot_table(index=['group', 'variable'], columns='metric',
                                                        values='mean').round(2).to_string())

    def cover_trends(self, n_boot=1000, tag=''):
        ## 2026-12-23 (Wen): main Fig. 4 analysis on 2000-2024 (as Figs. 2, 3 and the greening definition), RAP cover
        ##   trend of each plant group per pixel; the comparisons with 1986-1999 / 2000-2004 go to the SI
        ## per pixel: OLS slope (% cover per yr) and two-sided t-test p of the annual RAP cover 2000-2024 of tree
        ##   (TRE), shrub (SHR), annual grass (AFG), perennial grass (PFG), bare ground (BGR), litter (LTR) and total
        ##   cover F = TRE + SHR + PFG + AFG (clipped at 100); pixels with < 20 of the 25 years left NaN for that band
        ## regional: area-weighted mean slope per set (greening / all) x vegetation type, 95 % CI of a 1 deg block
        ##   bootstrap (blocks resampled n_boot times), per decade (x 10)
        ## output: fig5_cover_trends.df (pix: group5, greening, lat, lon, area_weight, tr_X, p_X),
        ##   fig5_cover_trends_regional.csv (set, group, variable, mean, lo95, hi95, n_pix, unit)
        ## 2026-12-24: tag = suffix of the output files; with a tag the set 'browning' (MODIS GS LAI relative trend
        ##   < -0.5 %/yr, as Fig. 2c) is added; called by cover_trends_browning(), the default output is unchanged
        from scipy import stats
        rng = np.random.default_rng(0)
        d = self.pixels()
        yrs = np.arange(2000, 2025)
        rap = T.load_df(self.rap_dff)
        rap = rap[rap['pix'].isin(set(d.index)) & rap['year'].between(2000, 2024)].copy()
        comps = ['RAP_TRE', 'RAP_SHR', 'RAP_PFG', 'RAP_AFG']
        rap['RAP_F'] = rap[comps].sum(axis=1).clip(upper=100)
        bands = [b for b in ['F', 'TRE', 'SHR', 'AFG', 'PFG', 'BGR', 'LTR'] if f'RAP_{b}' in rap.columns]
        out = d[['group5', 'greening', 'lat', 'lon', 'area_weight']].copy()
        out['browning'] = d['LAI_GS_trend_rel'] < -self.greening_thr   ## 2026-12-24
        x = yrs - yrs.mean()
        for b in bands:
            M = rap.pivot_table(index='pix', columns='year', values=f'RAP_{b}').reindex(index=d.index, columns=yrs)
            M = M.values.astype(float)
            fin = np.isfinite(M)
            n = fin.sum(axis=1)
            xm = np.where(fin, x, np.nan)
            xc = xm - np.nanmean(xm, axis=1, keepdims=True)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                yc = M - np.nanmean(M, axis=1, keepdims=True)
                sxx = np.nansum(xc ** 2, axis=1)
                slope = np.nansum(xc * yc, axis=1) / sxx
                res = yc - slope[:, None] * xc
                se = np.sqrt(np.nansum(res ** 2, axis=1) / (n - 2) / sxx)
                p = 2 * stats.t.sf(np.abs(slope / se), n - 2)
            ok = n >= 20
            out[f'tr_{b}'] = np.where(ok, slope, np.nan)
            out[f'p_{b}'] = np.where(ok, p, np.nan)
        del rap
        T.save_df(out, self.outdir + f'fig5_cover_trends{tag}.df')
        rows = []
        for sset in ['greening', 'all'] + (['browning'] if tag else []):   ## 2026-12-24: + browning
            S0 = out if sset == 'all' else out[out[sset]]
            for g in self.groups:
                S = S0[S0['group5'] == g]
                if len(S) < 10:
                    continue
                blk = (np.floor(S['lat']).astype(int).astype(str) + '_' + np.floor(S['lon']).astype(int).astype(str))
                ub, inv = np.unique(blk.values, return_inverse=True)
                Cn = np.vstack([np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub))
                                for _ in range(n_boot)])
                for b in bands:
                    v = S[f'tr_{b}'].values * 10
                    w = S['area_weight'].values * np.isfinite(v)
                    num = np.bincount(inv, weights=w * np.nan_to_num(v), minlength=len(ub))
                    den = np.bincount(inv, weights=w, minlength=len(ub))
                    with np.errstate(invalid='ignore', divide='ignore'):
                        bs = (Cn @ num) / (Cn @ den)
                    rows.append({'set': sset, 'group': g, 'variable': b, 'mean': num.sum() / den.sum(),
                                 'lo95': np.nanpercentile(bs, 2.5), 'hi95': np.nanpercentile(bs, 97.5),
                                 'n_pix': int(np.isfinite(v).sum()), 'unit': '% cover per decade'})
        tab = pd.DataFrame(rows)
        tab.to_csv(self.outdir + f'fig5_cover_trends_regional{tag}.csv', index=False)
        print(tab.round(2).to_string())

    def cover_vs_within(self, n_boot=1000):
        ## 2026-12-24 (Wen): new Fig. 3, changes in vegetation cover underlying greening and browning, five vegetation types
        ## per pixel, 2000-2024, OLS: ln LAI = ln F + ln(LAI / F) (F = RAP total cover, as Fig. 4a), slopes x 1000 (% per
        ##   decade): h_obs = h_cover + h_within (>= 15 years); tr_F, tr_BGR (% cover per decade) from
        ##   fig5_cover_trends_5types.df; run cover_trends_browning() first
        ## LAI response as Fig. 2c: Greening > +0.5, Browning < -0.5 %/yr, else Weak change
        ## regional: area-weighted mean, 95 % CI of a 1 deg block bootstrap, all types together and each type
        ## output: fig3_cover_change.df, fig3_cover_change_regional.csv
        rng = np.random.default_rng(0)
        X = T.load_df(self.outdir + 'fig5_cover_trends_5types.df')
        yrs = np.arange(2000, 2025)
        pix = set(X.index)
        gs = T.load_df(self.gs_dir + 'GS_MODIS_Terra.df')
        lai = gs[gs['pix'].isin(pix)].pivot_table(index='pix', columns='year', values='GS_LAI')
        lai = lai.reindex(index=X.index, columns=yrs).values.astype(float)
        del gs
        rap = T.load_df(self.rap_dff)
        rap = rap[rap['pix'].isin(pix) & rap['year'].between(2000, 2024)].copy()
        rap['F'] = rap[['RAP_TRE', 'RAP_SHR', 'RAP_PFG', 'RAP_AFG']].sum(axis=1).clip(upper=100) / 100
        F = rap.pivot_table(index='pix', columns='year', values='F').reindex(index=X.index, columns=yrs)
        F = F.values.astype(float)
        del rap
        ok = np.isfinite(lai) & (lai > 0) & np.isfinite(F) & (F > 0)
        with warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore', RuntimeWarning)
            x = np.where(ok, yrs, np.nan)
            x = x - np.nanmean(x, axis=1, keepdims=True)
            slope = lambda v: np.nansum(x * np.where(ok, v, np.nan), axis=1) / np.nansum(x ** 2, axis=1) * 1000
            X['h_obs'], X['h_cover'] = slope(np.log(lai)), slope(np.log(F))
        X['h_within'] = X['h_obs'] - X['h_cover']
        X.loc[ok.sum(axis=1) < 15, ['h_obs', 'h_cover', 'h_within']] = np.nan
        X['response'] = np.where(X['greening'], 'Greening', np.where(X['browning'], 'Browning', 'Weak change'))
        X['cov'], X['bare'] = X['tr_F'] * 10, X['tr_BGR'] * 10
        T.save_df(X, self.outdir + 'fig3_cover_change.df')
        rows = []
        for g in ['All', 'Forest', 'Savanna', 'Shrub', 'Grass annual', 'Grass perennial']:
            for r in ['Greening', 'Weak change', 'Browning']:
                S = X[(X['response'] == r) & ((X['group5'] == g) | (g == 'All'))]
                blk = np.floor(S['lat'].values).astype(int) * 1000 + np.floor(S['lon'].values).astype(int)
                ub, inv = np.unique(blk, return_inverse=True)
                Cn = np.vstack([np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub))
                                for _ in range(n_boot)])
                for v in ['h_obs', 'h_cover', 'h_within', 'cov', 'bare']:
                    y = S[v].values
                    w = S['area_weight'].values * np.isfinite(y)
                    num = np.bincount(inv, weights=w * np.nan_to_num(y), minlength=len(ub))
                    den = np.bincount(inv, weights=w, minlength=len(ub))
                    with np.errstate(invalid='ignore', divide='ignore'):
                        bs = (Cn @ num) / (Cn @ den)
                    rows.append({'group': g, 'response': r, 'variable': v, 'mean': num.sum() / den.sum(),
                                 'lo95': np.nanpercentile(bs, 2.5), 'hi95': np.nanpercentile(bs, 97.5),
                                 'n_pix': int((w > 0).sum())})
        tab = pd.DataFrame(rows)
        tab.to_csv(self.outdir + 'fig3_cover_change_regional.csv', index=False)
        print(tab.pivot(index=['group', 'response', 'n_pix'], columns='variable', values='mean').round(2).to_string())

    def cover_trends_browning(self):
        ## 2026-12-24 (Wen): the same RAP cover trends for the browning pixels, all five vegetation types (Forest and
        ##   Savanna: Fig. 4b; Shrub, Grass annual, Grass perennial: SI)
        ## output: fig5_cover_trends_5types.df, fig5_cover_trends_regional_5types.csv (sets greening / all / browning)
        groups = self.groups
        self.groups = ['Forest', 'Savanna', 'Shrub', 'Grass annual', 'Grass perennial']
        self.cover_trends(tag='_5types')
        self.groups = groups

    def pace(self, n_boot=1000):
        ## 2026-12-22 (Wen): two questions for the cover / LAI figure, megadrought years only (no 1982-1999 trends):
        ##   (1) recovery to, or gain beyond, the pre-megadrought level: five 5-year window means (2000-2004 ... 2020-2024)
        ##       relative to the 1986-1999 mean (LAI: % of the 1986-1999 mean, ratio of area-weighted means; cover: pp)
        ##   (2) did greening slow down, stay the same or speed up: Sen slope of the regional series 2005-2014 vs
        ##       2015-2024 (2000-2004 left out: the rebound after the initial decline would look like a fast early
        ##       pace), dslope = late - early; the same without 2023 (wet year); slope 2000-2024 for reference
        ## regional series = area-weighted mean per year over the pixels of a set x vegetation type (pixels without a
        ##   value in a year left out of that year); 95 % CI and p from a 1 deg x 1 deg block bootstrap (blocks resampled,
        ##   the whole series rebuilt each time); p = 2 x the smaller share of bootstrap values on one side of 0
        ## variables: GS LAI of SNU (main), GLOBMAP (to 2023), GIMMS (to 2020, no late slope), MODIS (2000-2024 only:
        ##   % of its 2000-2024 mean, slopes and window steps only); RAP total cover F and plant groups (pp)
        ## sets: greening (as Fig. 5), weak, all (no selection on the LAI trend; checks that the result is not made by
        ##   the selection)
        ## output: fig5_pace.csv (set, group, variable, metric, mean, lo95, hi95, p_boot, unit),
        ##   fig5_pace_series.csv (set, group, variable, year, value: the transformed regional series)
        rng = np.random.default_rng(0)
        d = self.pixels()
        yrs = self.years
        modis = self.arrays(d)[1]
        L = self.lai_long_gs(d)
        rap = T.load_df(self.rap_dff)
        rap = rap[rap['pix'].isin(set(d.index))].copy()
        comps = ['RAP_TRE', 'RAP_SHR', 'RAP_PFG', 'RAP_AFG']
        rap['RAP_F'] = rap[comps].sum(axis=1).clip(upper=100)
        cube = {c.replace('RAP_', ''): rap.pivot_table(index='pix', columns='year', values=c)
                .reindex(index=d.index, columns=yrs).values.astype(float) for c in comps + ['RAP_F']}
        del rap
        V = [('LAI_SNU', L.get('SNU'), 'rel_pre'), ('LAI_GLOBMAP', L.get('GLOBMAP'), 'rel_pre'),
             ('LAI_GIMMS', L.get('GIMMS'), 'rel_pre'), ('LAI_MODIS', modis, 'rel_mean')]
        V += [(k, cube[k], 'pp') for k in ['F', 'TRE', 'SHR', 'AFG', 'PFG']]
        V = [v for v in V if v[1] is not None]
        unit = {'rel_pre': '% of 1986-1999', 'rel_mean': '% of 2000-2024', 'pp': '% cover'}
        per = lambda a, b: (yrs >= a) & (yrs <= b)
        windows = [(2000, 2004), (2005, 2009), (2010, 2014), (2015, 2019), (2020, 2024)]
        segs = [('2000_2024', (2000, 2024)), ('2005_2014', (2005, 2014)), ('2015_2024', (2015, 2024))]
        sets = {'greening': d['greening'].values,
                'weak': (d['LAI_GS_trend_rel'].abs() <= self.greening_thr).values,
                'all': np.ones(len(d), bool)}
        rows, ser = [], []
        for sset, msk in sets.items():
            for g in self.groups:
                idx = np.where(msk & (d['group5'] == g).values)[0]
                if len(idx) < 10:
                    continue
                S = d.iloc[idx]
                blk = (np.floor(S['lat']).astype(int).astype(str) + '_' + np.floor(S['lon']).astype(int).astype(str)).values
                ub, inv = np.unique(blk, return_inverse=True)
                nb = len(ub)
                C = np.vstack([np.ones(nb)] + [np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(n_boot)])
                w = S['area_weight'].values.astype(float)
                for name, A, mode in V:
                    Y = self.pace_series(A[idx], w, inv, nb, C)   ## (1 + n_boot) x year, row 0 = all blocks once
                    Y = self.pace_transform(Y, mode, per)
                    for j, y in enumerate(yrs):
                        if np.isfinite(Y[0, j]):
                            ser.append({'set': sset, 'group': g, 'variable': name, 'year': int(y), 'value': Y[0, j]})
                    M = {}
                    st = []
                    for a, b in windows:
                        m = per(a, b)
                        ok = np.isfinite(Y[:, m]).sum(axis=1) >= 3
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore', RuntimeWarning)
                            v = np.where(ok, np.nanmean(Y[:, m], axis=1), np.nan)
                        M[f'step_{a}_{b}'] = v
                        st.append((f'{a}_{b}', v))
                    for (k0, v0), (k1, v1) in zip(st[:-1], st[1:]):
                        M[f'inc_{k0}_to_{k1}'] = v1 - v0
                    for tag, drop in [('', None), ('_no2023', 2023)]:
                        Yd = Y.copy()
                        if drop is not None:
                            Yd[:, yrs == drop] = np.nan
                        for sn, (a, b) in segs:
                            m = per(a, b)
                            M[f'slope_{sn}{tag}'] = self.sen_rows(Yd[:, m], yrs[m].astype(float),
                                                                  min_n=8 if b - a < 15 else 15)
                        M[f'dslope{tag}'] = M[f'slope_2015_2024{tag}'] - M[f'slope_2005_2014{tag}']
                    for met, v in M.items():
                        bs = v[1:][np.isfinite(v[1:])]
                        p = 2 * min((bs > 0).mean(), (bs < 0).mean()) if len(bs) else np.nan
                        u = unit[mode] + (' per yr' if 'slope' in met else '')
                        rows.append({'set': sset, 'group': g, 'variable': name, 'metric': met, 'mean': v[0],
                                     'lo95': np.percentile(bs, 2.5) if len(bs) else np.nan,
                                     'hi95': np.percentile(bs, 97.5) if len(bs) else np.nan,
                                     'p_boot': min(p, 1.0), 'n_pix': len(idx), 'unit': u})
        tab = pd.DataFrame(rows)
        tab.to_csv(self.outdir + 'fig5_pace.csv', index=False)
        pd.DataFrame(ser).to_csv(self.outdir + 'fig5_pace_series.csv', index=False)
        show = tab[tab['variable'].isin(['LAI_SNU', 'LAI_MODIS', 'F']) & tab['set'].isin(['greening', 'all'])]
        show = show[show['metric'].str.startswith('step') | show['metric'].str.contains('slope')]
        print(show.pivot_table(index=['set', 'variable', 'group'], columns='metric', values='mean').round(2).T.to_string())
        print(tab[tab['metric'].str.startswith('dslope')][['set', 'group', 'variable', 'metric', 'mean', 'lo95', 'hi95',
                                                           'p_boot']].round(3).to_string())

    @staticmethod
    def pace_series(A, w, inv, nb, C):
        ## 2026-12-22: area-weighted regional series for many block resamples at once: block sums of w x A and of w
        ##   (only where A is finite), then series = (C @ sum wA) / (C @ sum w), C = block counts per resample
        fin = np.isfinite(A)
        num = np.zeros((nb, A.shape[1]))
        den = np.zeros((nb, A.shape[1]))
        np.add.at(num, inv, np.where(fin, w[:, None] * np.nan_to_num(A), 0.0))
        np.add.at(den, inv, np.where(fin, w[:, None], 0.0))
        with np.errstate(invalid='ignore', divide='ignore'):
            Y = (C @ num) / (C @ den)
        Y[~np.isfinite(Y)] = np.nan
        return Y

    @staticmethod
    def pace_transform(Y, mode, per):
        ## 2026-12-22: rel_pre = % change from the 1986-1999 mean of the series; rel_mean = % of the 2000-2024 mean
        ##   (MODIS); pp = difference from the 1986-1999 mean (cover, percentage points)
        m = per(1986, 1999) if mode in ('rel_pre', 'pp') else per(2000, 2024)
        ok = np.isfinite(Y[:, m]).sum(axis=1) >= (10 if mode != 'rel_mean' else 20)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            base = np.where(ok, np.nanmean(Y[:, m], axis=1), np.nan)[:, None]
        if mode == 'pp':
            return Y - base
        return (Y / base - 1) * 100

    @staticmethod
    def sen_rows(Y, x, min_n=8):
        ## 2026-12-22: Sen slope of each row (median of all pairwise slopes, NaN pairs left out); NaN if < min_n values
        i, j = np.triu_indices(len(x), 1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            s = np.nanmedian((Y[:, j] - Y[:, i]) / (x[j] - x[i]), axis=1)
        return np.where(np.isfinite(Y).sum(axis=1) >= min_n, s, np.nan)

    def precip_wy(self, d):
        ## 2026-12-19: water-year precipitation (mm) of year t = Oct (t-1) - Sep (t), 1982-2024, cached (fig5_pwy.npy)
        f = self.outdir + 'fig5_pwy.npy'
        if os.path.isfile(f):
            return np.load(f)
        spatial_dic = T.load_npy_dir(self.ppt_dir)
        n = max(len(v) for v in list(spatial_dic.values())[:1000])
        y_first = 2025 - n // 12
        arr = np.full((len(d), n), np.nan, dtype=np.float32)
        for i, k in enumerate(d.index):
            v = spatial_dic.get(k)
            if v is not None and len(v) == n:
                arr[i] = np.array(v, dtype=float)
        del spatial_dic
        arr[arr < 0] = np.nan
        M = arr.reshape(len(d), n // 12, 12)
        yrs = np.arange(y_first, 2025)
        pwy = np.full((len(d), len(self.years)), np.nan, dtype=np.float32)
        for j, y in enumerate(self.years):
            k = int(np.where(yrs == y)[0][0])
            if k >= 1:
                pwy[:, j] = M[:, k - 1, 9:12].sum(axis=1) + M[:, k, 0:9].sum(axis=1)
        np.save(f, pwy)
        return pwy

    def cover_panel(self, d, F, pw, pm, vpd, pwy, sm, n_boot=200):
        ## 2026-12-19: model 3, attribution of the vegetation cover trend 2000-2024 with a pooled first-difference panel
        ##   regression per vegetation type and pixel set (greening, weak change):
        ##   d ln F(i, t) = sum_k beta_k d X_k(i, t) + c + e, t = 2001-2024 (first differences remove pixel levels and
        ##   avoid spurious trend matches, as the detrending of model 2, but keep post-fire recovery steps)
        ##   predictors X: hydroclimate = winter P (Oct-Mar), monsoon P (Jul-Sep), GS VPD; antecedent water = previous
        ##   water-year P (Oct t-2 - Sep t-1, no overlap with winter P), previous-year GS root-zone soil moisture
        ##   (ERA5-Land 0-100 cm); fire disturbance = burned fraction of the year (MTBS); post-fire recovery = years
        ##   since the last fire (>= 10 % of the pixel burned, fires since 1984) in bins 1-5, 6-10, > 10 (dummies; never
        ##   burned / fire year = 0)
        ##   contribution of X_k for pixel i = beta_k x OLS slope of X_k(i) 2000-2024; grouped per category; observed =
        ##   OLS slope of ln F(i) (% per decade, x 1000); residual = observed - all contributions (other factors)
        ##   uncertainty: 1 deg block bootstrap, betas re-estimated in every sample (n_boot)
        ## output: fig5_cover_panel.csv (set, group, term: mean, lo95, hi95, lo99, hi99), fig5_cover_panel_beta.csv
        ##   (betas with CI and the correlation matrix of the differenced predictors)
        post = self.years >= 2000
        yy = self.years[post]
        lag = lambda a: np.concatenate([np.full((a.shape[0], 1), np.nan), a[:, :-1]], axis=1)
        sm_prev = lag(sm)[:, post]
        pwy_prev = lag(pwy)[:, post]
        ## fire
        bf_all = np.load(self.mtbs_npy, mmap_mode='r')
        rr = np.array([p[0] for p in d.index])
        cc = np.array([p[1] for p in d.index])
        Bf = np.asarray(bf_all[:, rr, cc], dtype=np.float32).T   ## pixel x year (1984-2024)
        fy = np.arange(1984, 1984 + Bf.shape[1])
        burn = Bf >= 0.1
        last = np.full(len(d), -9999)
        ysf = np.full((len(d), len(yy)), -1, dtype=int)   ## -1 = never burned before
        for j, y in enumerate(fy):
            last = np.where(burn[:, j], y, last)
            if y in yy:
                k = int(np.where(yy == y)[0][0])
                ysf[:, k] = np.where(last > 0, y - last, -1)
        bf = np.zeros((len(d), len(yy)), dtype=np.float32)
        for k, y in enumerate(yy):
            if y in fy:
                bf[:, k] = Bf[:, int(np.where(fy == y)[0][0])]
        X = {'pw': pw[:, post], 'pm': pm[:, post], 'vpd': vpd[:, post], 'pwy_prev': pwy_prev, 'sm_prev': sm_prev,
             'bf': bf, 'ysf1_5': ((ysf >= 1) & (ysf <= 5)).astype(float),
             'ysf6_10': ((ysf >= 6) & (ysf <= 10)).astype(float), 'ysf11': (ysf >= 11).astype(float)}
        names = list(X)
        cat = {'pw': 'Hydroclimate', 'pm': 'Hydroclimate', 'vpd': 'Hydroclimate', 'pwy_prev': 'Antecedent water',
               'sm_prev': 'Antecedent water', 'bf': 'Fire disturbance', 'ysf1_5': 'Post-fire recovery',
               'ysf6_10': 'Post-fire recovery', 'ysf11': 'Post-fire recovery'}
        lnF = np.where(F[:, post] > 0, np.log(np.where(F[:, post] > 0, F[:, post], 1)), np.nan)
        ## per-pixel OLS slopes 2000-2024 (x 1000 -> % per decade for ln F; per decade x 1000 for X)
        t_ = yy.astype(float)
        tc = t_ - t_.mean()

        def slopes(A):
            ok = np.isfinite(A)
            A0 = np.where(ok, A, 0.0)
            n_ = ok.sum(axis=1)
            tm = (ok * t_).sum(axis=1) / np.maximum(n_, 1)
            am = A0.sum(axis=1) / np.maximum(n_, 1)
            dt = np.where(ok, t_ - tm[:, None], 0.0)
            sl = (dt * (A0 - am[:, None])).sum(axis=1) / np.maximum((dt ** 2).sum(axis=1), 1e-12)
            return np.where(n_ >= 15, sl, np.nan)
        obs = slopes(lnF) * 1000
        Sx = {k: slopes(v.astype(float)) for k, v in X.items()}
        dY = np.diff(lnF, axis=1)
        dX = np.stack([np.diff(X[k].astype(float), axis=1) for k in names], axis=2)   ## pixel x 24 x k
        blocks_all = (np.floor(d['lat']).astype(int).astype(str) + '_' + np.floor(d['lon']).astype(int).astype(str)).values
        sets = {'greening': d['greening'].values, 'weak': (d['LAI_GS_trend_rel'].abs() <= self.greening_thr).values}
        rng = np.random.default_rng(0)
        rows, brows = [], []
        for sset, msk in sets.items():
            for g in self.groups:
                idx = np.where(msk & (d['group5'] == g).values & np.isfinite(obs))[0]
                if len(idx) < 30:
                    continue
                w = d['area_weight'].values[idx]
                blk = blocks_all[idx]
                ub, inv = np.unique(blk, return_inverse=True)

                def fit(pix_sel):
                    Yb = dY[pix_sel].ravel()
                    Xb = dX[pix_sel].reshape(-1, len(names))
                    ok = np.isfinite(Yb) & np.isfinite(Xb).all(axis=1)
                    Xb, Yb = Xb[ok], Yb[ok]
                    keep = Xb.std(axis=0) > 0   ## e.g. no fire in this group -> fire betas 0
                    b = np.zeros(len(names))
                    if keep.any():
                        A = np.column_stack([Xb[:, keep], np.ones(len(Yb))])
                        b[keep] = np.linalg.lstsq(A, Yb, rcond=None)[0][:-1]
                    return b, Xb

                def contrib(b, sel):
                    C = {k: b[j] * Sx[k][sel] * 1000 for j, k in enumerate(names)}
                    out = {'Observed': obs[sel]}
                    for c_ in ['Hydroclimate', 'Antecedent water', 'Fire disturbance', 'Post-fire recovery']:
                        out[c_] = np.nansum([np.nan_to_num(C[k]) for k in names if cat[k] == c_], axis=0)
                    for k in names:
                        out[k] = np.nan_to_num(C[k])
                    out['Fire'] = out['Fire disturbance'] + out['Post-fire recovery']   ## 2026-12-19: combined for Fig. 5c
                    out['Residual'] = out['Observed'] - sum(out[c_] for c_ in ['Hydroclimate', 'Antecedent water',
                                                                               'Fire disturbance',
                                                                               'Post-fire recovery'])
                    return out
                b0, Xfit = fit(idx)
                C0 = contrib(b0, idx)
                terms = list(C0)
                mean0 = {k: np.average(C0[k], weights=w) for k in terms}
                boot = {k: [] for k in terms}
                bb = []
                for _ in range(n_boot):
                    pick = rng.integers(0, len(ub), len(ub))
                    sel = np.concatenate([idx[inv == u] for u in pick])
                    b, _ = fit(sel)
                    bb.append(b)
                    Cb = contrib(b, sel)
                    wb = d['area_weight'].values[sel]
                    for k in terms:
                        boot[k].append(np.average(Cb[k], weights=wb))
                for k in terms:
                    v = np.array(boot[k])
                    rows.append({'set': sset, 'group': g, 'term': k, 'mean': mean0[k],
                                 'lo95': np.percentile(v, 2.5), 'hi95': np.percentile(v, 97.5),
                                 'lo99': np.percentile(v, 0.5), 'hi99': np.percentile(v, 99.5),
                                 'n_pix': len(idx), 'n_blocks': len(ub),
                                 'n_burned': int((X['bf'][idx] >= 0.1).any(axis=1).sum())})
                bb = np.array(bb)
                Rm = np.corrcoef(Xfit.T) if len(Xfit) > 10 else None
                for j, k in enumerate(names):
                    r_ = {'set': sset, 'group': g, 'predictor': k, 'category': cat[k], 'beta': b0[j],
                          'lo95': np.percentile(bb[:, j], 2.5), 'hi95': np.percentile(bb[:, j], 97.5),
                          'mean_trend_per_decade': np.nanmean(Sx[k][idx]) * 10}
                    if Rm is not None:
                        for j2, k2 in enumerate(names):
                            r_[f'r_{k2}'] = Rm[j, j2]
                    brows.append(r_)
        tab = pd.DataFrame(rows)
        obs_m = tab[tab['term'] == 'Observed'].set_index(['set', 'group'])['mean']
        res_m = tab[tab['term'] == 'Residual'].set_index(['set', 'group'])['mean']
        ex = (1 - res_m / obs_m) * 100
        tab['explained_%'] = [ex.get((a, b), np.nan) for a, b in zip(tab['set'], tab['group'])]
        tab.to_csv(self.outdir + 'fig5_cover_panel.csv', index=False)
        pd.DataFrame(brows).to_csv(self.outdir + 'fig5_cover_panel_beta.csv', index=False)
        show = tab[tab['term'].isin(['Observed', 'Hydroclimate', 'Antecedent water', 'Fire disturbance',
                                     'Post-fire recovery', 'Residual'])]
        print(show.pivot_table(index=['set', 'group'], columns='term', values='mean').round(2).to_string())

    def season_precip(self, d):
        ## 2026-12-19: seasonal precipitation totals (mm) per pixel and year 1982-2024 (TerraClimate), cached
        ##   (fig5_pwinter.npy, fig5_pmonsoon.npy):
        ##   winter P of year t = Oct (t-1) - Mar (t) (cool season before the growing season, the water year start)
        ##   monsoon P of year t = Jul - Sep (t)
        f1, f2 = self.outdir + 'fig5_pwinter.npy', self.outdir + 'fig5_pmonsoon.npy'
        if os.path.isfile(f1) and os.path.isfile(f2):
            return np.load(f1), np.load(f2)
        spatial_dic = T.load_npy_dir(self.ppt_dir)
        n = max(len(v) for v in list(spatial_dic.values())[:1000])
        y_first = 2025 - n // 12
        arr = np.full((len(d), n), np.nan, dtype=np.float32)
        for i, k in enumerate(d.index):
            v = spatial_dic.get(k)
            if v is not None and len(v) == n:
                arr[i] = np.array(v, dtype=float)
        del spatial_dic
        arr[arr < 0] = np.nan
        M = arr.reshape(len(d), n // 12, 12)   ## pixel x year x month
        yrs = np.arange(y_first, 2025)
        pw = np.full((len(d), len(self.years)), np.nan, dtype=np.float32)
        pm = np.full((len(d), len(self.years)), np.nan, dtype=np.float32)
        for j, y in enumerate(self.years):
            k = int(np.where(yrs == y)[0][0])
            if k >= 1:
                pw[:, j] = M[:, k - 1, 9:12].sum(axis=1) + M[:, k, 0:3].sum(axis=1)
            pm[:, j] = M[:, k, 6:9].sum(axis=1)
        print('ppt dic first year', y_first, '| mean winter P', np.nanmean(pw).round(1), 'mm | mean monsoon P',
              np.nanmean(pm).round(1), 'mm')
        np.save(f1, pw)
        np.save(f2, pm)
        return pw, pm

    def cover_attribution(self, d, F, drivers):
        ## 2026-12-19: model 2, closed decomposition of the vegetation cover trend 2000-2024 (% per decade, OLS slope
        ##   of ln F x 1000, F = RAP total cover): detrended ln F ~ detrended drivers (OLS, together); contribution of a
        ##   driver = beta x slope(driver) (% per decade); residual = slope(ln F) - contributions
        ##   drivers: pw winter P (Oct-Mar), pm monsoon P (Jul-Sep), vpd GS VPD
        ## saved: k_obs, k_<driver>, k_res; beta as % of F per 100 mm (P) / per kPa (VPD); driver trends per decade;
        ##   pairwise r of the detrended drivers; k_r2 = R2 of the interannual model
        post = self.years >= 2000
        tt = self.years[post].astype(float)
        names = [n for n, _ in drivers]
        unit = {'pw': 100.0, 'pm': 100.0, 'vpd': 1.0}
        rows = []
        for i in range(len(d)):
            f = F[i, post]
            xs = [a[i, post] for _, a in drivers]
            ok = np.isfinite(f) & (f > 0)
            for v in xs:
                ok &= np.isfinite(v)
            r = {}
            if ok.sum() >= 15:
                x = tt[ok]
                slope = lambda v: np.polyfit(x, v, 1)[0]
                det = lambda v: v - np.polyval(np.polyfit(x, v, 1), x)
                lnf = np.log(f[ok])
                D = np.column_stack([det(v[ok]) for v in xs])
                if np.all(D.std(axis=0) > 0):
                    yd = det(lnf)
                    X = np.column_stack([D, np.ones(ok.sum())])
                    b = np.linalg.lstsq(X, yd, rcond=None)[0]
                    r['k_obs'] = slope(lnf) * 1000
                    rest = r['k_obs']
                    for j, n in enumerate(names):
                        r[f'k_beta_{n}'] = b[j] * 100 * unit.get(n, 1.0)
                        r[f'k_{n}'] = b[j] * slope(xs[j][ok]) * 1000
                        r[f'k_{n}_trend'] = slope(xs[j][ok]) * 10
                        rest -= r[f'k_{n}']
                    r['k_res'] = rest
                    for a_ in range(len(names)):
                        for b_ in range(a_ + 1, len(names)):
                            r[f'k_r_{names[a_]}_{names[b_]}'] = np.corrcoef(D[:, a_], D[:, b_])[0, 1]
                    sst = np.sum(yd ** 2)
                    r['k_r2'] = 1 - np.sum((yd - X @ b) ** 2) / sst if sst > 0 else np.nan
            rows.append(r)
        return pd.DataFrame(rows, index=d.index)

    def attribution_summary(self, P, n_boot=1000, terms=None, extras=None, obs='h_obs', res='h_unexplained',
                            fname='fig5_greening_attribution.csv'):
        ## area-weighted means per vegetation type (greening pixels), 95 / 99 % CI from a 1 deg x 1 deg block
        ##   bootstrap (blocks resampled, spatial autocorrelation); % explained = 1 - residual / observed
        ## output: fig5_greening_attribution.csv (LAI, default) or fname (2026-12-19: also the cover model 2)
        terms = terms or ['h_obs', 'h_cover', 'h_within', 'h_sm', 'h_vpd', 'h_unexplained']
        extras = extras if extras is not None else ['h_beta_sm', 'h_beta_vpd', 'h_sm_trend', 'h_vpd_trend',
                                                    'h_r_sm_vpd']
        rng = np.random.default_rng(0)
        rows = []
        Q = P[P['greening']].dropna(subset=terms)
        Q = Q.assign(block=(np.floor(Q['lat']).astype(int).astype(str) + '_' + np.floor(Q['lon']).astype(int).astype(str)))
        for g in self.groups:
            S = Q[Q['group5'] == g]
            w = S['area_weight'].values
            blocks = S['block'].values
            ub, inv = np.unique(blocks, return_inverse=True)
            W = np.bincount(inv, weights=w)
            boot_idx = rng.integers(0, len(ub), size=(n_boot, len(ub)))
            Wb = W[boot_idx].sum(axis=1)
            for term in terms:
                v = S[term].values
                V = np.bincount(inv, weights=w * v)
                mean = np.sum(w * v) / np.sum(w)
                bm = V[boot_idx].sum(axis=1) / Wb
                rows.append({'group': g, 'term': term, 'mean': mean, 'lo95': np.percentile(bm, 2.5),
                             'hi95': np.percentile(bm, 97.5), 'lo99': np.percentile(bm, 0.5),
                             'hi99': np.percentile(bm, 99.5), 'n_pix': len(S), 'n_blocks': len(ub)})
            for c in extras:
                v = S[c].values
                okb = np.isfinite(v)
                rows.append({'group': g, 'term': c, 'mean': np.average(v[okb], weights=w[okb]) if okb.any() else np.nan,
                             'n_pix': int(okb.sum())})
        tab = pd.DataFrame(rows)
        o_ = tab[tab['term'] == obs].set_index('group')['mean']
        un = tab[tab['term'] == res].set_index('group')['mean']
        tab['explained_%'] = tab['group'].map((1 - un / o_) * 100)
        tab.to_csv(self.outdir + fname, index=False)
        print(tab.round(3).to_string())

    def rap_components(self, d):
        ## Sen trends 2000-2024 of RAP cover components (percentage points / yr): tree, shrub, perennial grass, annual
        ##   grass, bare ground (if present), and total cover F (capped at 100)
        rap = T.load_df(self.rap_dff)
        rap = rap[rap['pix'].isin(set(d.index)) & rap['year'].between(2000, 2024)].copy()
        comps = [c for c in ['TRE', 'SHR', 'PFG', 'AFG', 'BGR'] if f'RAP_{c}' in rap.columns]
        rap['RAP_TOT'] = rap[['RAP_TRE', 'RAP_SHR', 'RAP_PFG', 'RAP_AFG']].sum(axis=1).clip(upper=100)
        out = pd.DataFrame(index=d.index)
        xp = np.arange(2000, 2025).astype(float)
        for c in comps + ['TOT']:
            M = rap.pivot_table(index='pix', columns='year', values=f'RAP_{c}').reindex(index=d.index,
                                                                                       columns=range(2000, 2025)).values
            out[f'f_{c}'] = [self.sen(M[i], xp) for i in range(len(M))]
            out[f'f_{c}_mean'] = np.nanmean(M, axis=1)
        del rap
        print('RAP components:', comps)
        return out

    def arrays(self, d):
        f = self.outdir + 'fig5_arrays.npz'
        if os.path.isfile(f):
            z = np.load(f, allow_pickle=True)
            keep = [tuple(x) for x in z['pix']]
            assert keep == list(d.index), 'pixel set changed: delete fig5_arrays.npz'
            return z['spei'], z['modis'], z['tr'], z['F']
        out = self.per_pixel(d)
        np.savez(f, pix=np.array(list(d.index)), spei=out[0], modis=out[1], tr=out[2], F=out[3])
        return out

    def check_caches(self, d):
        ## 2026-12-20: all fig5_*.npy / fig5_arrays.npz caches are pixel x year arrays in the order of d; if the pixel
        ##   set or order differs from the one stored in fig5_arrays.npz (e.g. after the new annual / perennial split),
        ##   delete them all so that they are rebuilt
        f = self.outdir + 'fig5_arrays.npz'
        if not os.path.isfile(f):
            return
        keep = [tuple(p) for p in np.load(f, allow_pickle=True)['pix']]
        if keep == list(d.index):
            return
        for fn in os.listdir(self.outdir):
            if fn.startswith('fig5_') and (fn.endswith('.npy') or fn.endswith('.npz')):
                os.remove(self.outdir + fn)
                print('removed cache', fn)

    def pixels(self):
        d = T.load_df(self.md_dff)
        d = d[d['megadrought'] & d['group5'].isin(self.groups)].copy()
        bs = T.load_df(self.bs_dff)['best_scale'].reindex(d.index)
        d['best_scale'] = bs
        d = d[d['best_scale'].notna() & (d['best_scale'] != 'no positive r')]
        d['greening'] = d['LAI_GS_trend_rel'] > self.greening_thr
        print('pixels:', len(d), '| greening:', int(d['greening'].sum()))
        print(d.groupby('group5')['greening'].agg(['size', 'sum']).to_string())
        return d

    def per_pixel(self, d):
        from MODIS_Terra_GS_extraction import MODIS_Terra_GS_extraction
        E = MODIS_Terra_GS_extraction()
        E.year_list = list(self.years)
        pix = d.index
        gs = T.load_df(self.gs_dir + 'growing_season_MODIS_Terra.df').loc[pix]
        window_dic = E.monthly_window(gs)
        ny = len(self.years)
        ## best-scale GS SPEI 1982-2024
        spei = np.full((len(pix), ny), np.nan)
        for sc in sorted(set(d['best_scale'])):
            m = (d['best_scale'] == sc).values
            k = int(str(sc).replace('SPEI', '').replace('GS_', ''))
            arr = E.monthly_SPEI(pix[m], k)
            spei[m] = E.window_mean(arr, window_dic, pix[m], E.spei_first_year)
            del arr
        ## MODIS GS LAI 2000-2024
        df = T.load_df(self.gs_dir + 'GS_MODIS_Terra.df')
        modis = df.pivot_table(index='pix', columns='year', values='GS_LAI').reindex(index=pix, columns=self.years).values
        del df
        ## GLEAM transpiration (0.1 deg cell of each pixel)
        x0, y0, res = self.gleam_origin
        cells = [(int(a), int(b)) for a, b in zip(np.floor((y0 - d['lat'].values) / res),
                                                  np.floor((d['lon'].values - x0) / res))]
        tr = self.dic_window(self.gleam_dir, cells, 1982, 2024, E, window_dic, keys_win=pix)
        ## RAP total cover 2000-2024
        rap = T.load_df(self.rap_dff)
        rap = rap[rap['pix'].isin(set(pix)) & rap['year'].between(2000, 2024)]
        rap['F'] = rap[['RAP_TRE', 'RAP_SHR', 'RAP_PFG', 'RAP_AFG']].sum(axis=1).clip(upper=100) / 100
        F = rap.pivot_table(index='pix', columns='year', values='F').reindex(index=pix, columns=self.years).values
        del rap
        print('valid pixels | SPEI pre:', int(np.isfinite(spei[:, :18]).sum(axis=1).__ge__(15).sum()),
              '| MODIS:', int(np.isfinite(modis).any(axis=1).sum()),
              '| T:', int(np.isfinite(tr).any(axis=1).sum()), '| F:', int(np.isfinite(F).any(axis=1).sum()))
        return spei, modis, tr, F

    def dic_window(self, fdir, keys, y_first, y_last, E, window_dic, keys_win=None):
        ## GS mean of a monthly dic (Jan y_first - Dec y_last) for each key; window of keys_win (default = keys)
        spatial_dic = T.load_npy_dir(fdir)
        n = (y_last - y_first + 1) * 12
        arr = np.full((len(keys), n), np.nan, dtype=np.float32)
        for i, k in enumerate(keys):
            v = spatial_dic.get(k)
            if v is not None and len(v) == n:
                arr[i] = np.array(v, dtype=float)
        del spatial_dic
        arr[arr < 0] = np.nan
        kw = keys if keys_win is None else keys_win
        return E.window_mean(arr, window_dic, kw, y_first)

    def sen(self, y, x):
        ok = np.isfinite(y)
        if ok.sum() < 15:
            return np.nan
        return stats.theilslopes(y[ok], x[ok])[0]

    def metrics(self, d, spei, modis, tr, F):
        yrs = self.years
        pre = (yrs >= self.pre[0]) & (yrs <= self.pre[1])
        post = (yrs >= self.post[0]) & (yrs <= self.post[1])
        xp = yrs[post].astype(float)
        rows = []
        for i, pix in enumerate(tqdm(d.index, desc='Fig. 5 metrics')):
            r = {'pix': pix}
            lai = modis[i, post]
            mlai = np.nanmean(lai)
            if np.isfinite(mlai) and mlai > 0:
                r['a_obs_trend_modis'] = self.sen(lai, xp) / mlai * 100
                ## a (method 1, 2026-12-18): interannual sensitivity 2000-2024; beta = slope of detrended MODIS LAI
                ##   (% of mean) on detrended best-scale SPEI; expected trend = beta x Sen trend of SPEI 2000-2024;
                ##   expected shift = beta x (mean SPEI 2000-2024 - mean SPEI 1982-1999)
                sp_post, sp_pre = spei[i, post], spei[i, pre]
                ok2 = np.isfinite(sp_post) & np.isfinite(lai)
                if ok2.sum() >= 15 and np.isfinite(sp_pre).sum() >= 15:
                    yl = lai[ok2] / mlai * 100
                    xs = sp_post[ok2]
                    tt = xp[ok2]
                    yl_d = yl - np.polyval(np.polyfit(tt, yl, 1), tt)
                    xs_d = xs - np.polyval(np.polyfit(tt, xs, 1), tt)
                    if np.std(xs_d) > 0:
                        beta = np.polyfit(xs_d, yl_d, 1)[0]
                        r['m1_beta'] = beta
                        r['m1_r'] = np.corrcoef(xs_d, yl_d)[0, 1]
                        r['m1_spei_trend'] = self.sen(sp_post, xp)
                        r['m1_exp_trend'] = beta * r['m1_spei_trend']
                        r['m1_dspei'] = np.nanmean(sp_post) - np.nanmean(sp_pre)
                        r['m1_exp_shift'] = beta * r['m1_dspei']
                ## b: ln decomposition
                f = F[i, post]
                with np.errstate(divide='ignore', invalid='ignore'):
                    r['b_lnLAI'] = self.sen(np.log(lai), xp) * 100
                    r['b_lnF'] = self.sen(np.log(np.where(f > 0, f, np.nan)), xp) * 100
                    r['b_lnLAIperF'] = self.sen(np.log(lai / np.where(f > 0, f, np.nan)), xp) * 100
                r['b_F_mean'] = np.nanmean(f)
                ## c: transpiration per leaf area
                t = tr[i, post]
                mt = np.nanmean(t)
                if np.isfinite(mt) and mt > 0:
                    tl = t / lai
                    r['c_T'] = self.sen(t, xp) / mt * 100
                    r['c_LAI'] = r['a_obs_trend_modis']
                    r['c_Tleaf'] = self.sen(tl, xp) / np.nanmean(tl) * 100
                ## d: year-to-year changes by dry / normal / wet year
                dl = np.diff(lai) / mlai * 100          ## t = 2001 ... 2024
                sp = spei[i, post][1:]
                for thr in self.thr_list:
                    tag = f'{thr:g}'
                    for name, m in [('dry', sp < -thr), ('normal', (sp >= -thr) & (sp <= thr)), ('wet', sp > thr)]:
                        m = m & np.isfinite(dl)
                        r[f'd{tag}_{name}'] = np.sum(dl[m])
                        r[f'd{tag}_n_{name}'] = int(m.sum())
                    r[f'd{tag}_net'] = np.nansum(dl[np.isfinite(sp)])
            rows.append(r)
        P = pd.DataFrame(rows).set_index('pix')
        return d[['group5', 'greening', 'area_weight', 'lon', 'lat', 'best_scale', 'LAI_GS_trend_rel']].join(P)

    def summary(self, P):
        cols = [c for c in P.columns if c[:2] in ('a_', 'b_', 'c_', 'e_', 'f_', 'g_', 'w_') or c[:3] == 'm1_' or c[:1] == 'd' and c[1].isdigit()]
        rows = []
        for sset in ['greening', 'weak', 'all']:   ## 2026-12-18: + weak change (|LAI trend| <= 0.5 %/yr)
            if sset == 'greening':
                Q = P[P['greening']]
            elif sset == 'weak':
                Q = P[P['LAI_GS_trend_rel'].abs() <= self.greening_thr]
            else:
                Q = P
            for g in self.groups + ['All three']:
                S = Q if g == 'All three' else Q[Q['group5'] == g]
                r = {'set': sset, 'group': g, 'n_pix': len(S)}
                for c in cols:
                    v = S[c].values.astype(float)
                    w = S['area_weight'].values
                    ok = np.isfinite(v)
                    r[c] = np.average(v[ok], weights=w[ok]) if ok.any() else np.nan
                r['n_pix_a'] = int(S['m1_beta'].notna().sum()) if 'm1_beta' in S else 0
                r['n_pix_c'] = int(S['c_Tleaf'].notna().sum()) if 'c_Tleaf' in S else 0
                rows.append(r)
        tab = pd.DataFrame(rows)
        tab.to_csv(self.outdir + 'fig5_summary.csv', index=False)
        show = ['set', 'group', 'n_pix', 'm1_beta', 'm1_r', 'm1_spei_trend', 'm1_exp_trend', 'm1_dspei', 'm1_exp_shift',
                'a_obs_trend_modis', 'e_spei', 'e_vpd', 'e_residual', 'e_obs', 'e_r_spei_vpd',
                'f_TRE', 'f_SHR', 'f_PFG', 'f_AFG', 'f_BGR', 'f_TOT', 'g_TRE', 'g_SHR', 'g_PFG', 'g_AFG', 'g_cover_rest',
                'g_SPEI', 'g_VPD', 'g_residual', 'g_obs', 'b_lnLAI', 'b_lnF', 'b_lnLAIperF', 'c_T', 'c_LAI', 'c_Tleaf',
                'd1_wet', 'd1_normal', 'd1_dry', 'd1_net', 'd1_n_wet', 'd1_n_dry', 'd0.5_n_wet', 'd0.5_n_dry']
        print(tab[[c for c in show if c in tab]].round(2).to_string())
        ## median number of wet / dry years per pixel, per threshold (is +-1 too strict?)
        rows = []
        for thr in self.thr_list:
            tag = f'{thr:g}'
            for g in self.groups:
                S = P[P['greening'] & (P['group5'] == g)]
                rows.append({'thr': thr, 'group': g, 'median_n_wet': S[f'd{tag}_n_wet'].median(),
                             'median_n_dry': S[f'd{tag}_n_dry'].median(),
                             'share_pix_no_wet_year_%': (S[f'd{tag}_n_wet'] == 0).mean() * 100})
        t2 = pd.DataFrame(rows)
        t2.to_csv(self.outdir + 'fig5_d_by_threshold.csv', index=False)
        print(t2.round(1).to_string())


def main():
    ## MODIS_Terra_fig5().run()   ## full Fig. 5 analysis
    ## MODIS_Terra_fig5().pace()   ## (done) 2026-12-22: recovery vs gain (5-year steps) and pace of greening (2005-14 vs 2015-24)
    # MODIS_Terra_fig5().cover_trends()   ## (done) 2026-12-23: RAP cover trends 2000-2024 per plant group (main Fig. 4)
    MODIS_Terra_fig5().cover_trends_browning()   ## 2026-12-24: + browning pixels, five vegetation types (Fig. 4b, SI)
    MODIS_Terra_fig5().cover_vs_within()   ## 2026-12-24: new Fig. 3, cover vs within-cover change of LAI
    pass


if __name__ == '__main__':
    main()
