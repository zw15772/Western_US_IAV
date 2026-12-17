# coding='utf-8'
from __Global__ import *
import warnings
from scipy import stats
from growing_season_extraction import Map_plotter, Growing_season_extraction


class MODIS_Terra_phenology():
    ## Growing season from MODIS Terra LAI (MOD15A2H 8-day, 2000-2024), fixed per pixel, and growing-season LAI of
    ##   each year; run once per amplitude threshold (20 / 30 / 40 / 50%) to compare them (2026-12-15)
    ## input: Data\MODIS_Terra_LAI_8day\tif\YYYYMMDD.tif (MODIS_Terra_download.py)
    ## pixels: Growing_season_extraction.pixel_info() (study box, cropland <= 50%, NLCD cropland < 5%, US only)
    ## seasons: same rule as Growing_season_extraction.define, on the 46 8-day composites instead of 12 months:
    ##   climatology = 2000-2024 mean of each composite (>= 5 years), gaps filled (circular), 3-composite moving mean
    ##   main season: around the highest peak; neighbouring composites are added while LAI keeps falling and stays
    ##     above min + ratio x amplitude (stops at the trough between two peaks)
    ##   second season: the most prominent other peak, prominence >= 30% of the amplitude, >= 6 composites (48 days),
    ##     edges at low + ratio x prominence
    ##   peaks only in Feb-Oct (composites starting DOY 33-297); amplitude < 0.1 m2/m2 -> no seasonality,
    ##     whole year used (n_season = 0)
    ##   both seasons are used; a season across 1 Jan belongs to the year of its peak
    ##   no regional rule: monsoon-dependent pixels get the monsoon season as their main (higher) season by themselves
    ## per year: LAI_GS (mean of all composites of both seasons), LAI_main, LAI_second (two-season pixels only);
    ##   a value needs >= 50% valid composites in its window
    ## outputs: Result2\00_aligned\MODIS_Terra_LAI\LAI_8day.npy  dic[pix] = 25 x 46
    ##          Result2\02_vegetation\MODIS_Terra_phenology\phenology_amp{20,30,40,50}.df   (pixel)
    ##          Result2\02_vegetation\MODIS_Terra_phenology\GS_LAI_amp{20,30,40,50}.df      (pixel-year)
    def __init__(self):
        self.tif_dir = data_root + rf'MODIS_Terra_LAI_8day\tif\\'
        self.aligned_dir = this_root + rf'Result2\00_aligned\MODIS_Terra_LAI\\'
        self.outdir = this_root + rf'Result2\02_vegetation\MODIS_Terra_phenology\\'
        T.mk_dir(self.aligned_dir, force=True)
        T.mk_dir(self.outdir, force=True)
        self.year_list = list(range(2000, 2025))
        self.n = 46
        self.ratio_list = [0.2, 0.3, 0.4, 0.5]
        self.prom_ratio = 0.3
        self.min_len_second = 6
        self.min_amplitude = 0.1
        self.min_year_clim = 5
        self.min_comp_valid = 30
        self.min_coverage = 0.5
        self.min_year_trend = 15
        self.tol = 0.02   ## expansion goes on over upticks smaller than 2% of the amplitude (8-day noise)
        pass

    def run(self):
        pix_info = Growing_season_extraction().pixel_info()
        self.tif_to_dic(pix_info.index)
        dic = T.load_npy(self.aligned_dir + 'LAI_8day.npy')
        clim_dic = {}
        for pix in tqdm(dic, desc='climatology'):
            clim = self.climatology(dic[pix])
            if clim is not None:
                clim_dic[pix] = clim
        for ratio in self.ratio_list:
            self.season_and_LAI(dic, clim_dic, pix_info, ratio)
        pass

    def tif_to_dic(self, pix_list):
        outf = self.aligned_dir + 'LAI_8day.npy'
        if os.path.isfile(outf):
            print('exists', outf)
            return
        cube = np.full((len(self.year_list), self.n, 468, 449), np.nan, dtype=np.float32)
        flist = sorted([f for f in os.listdir(self.tif_dir) if f.endswith('.tif')])
        for f in tqdm(flist, desc='read tif'):
            date = datetime.datetime.strptime(f[:8], '%Y%m%d')
            iy = date.year - self.year_list[0]
            ic = (date.timetuple().tm_yday - 1) // 8
            arr, originX, originY, pixelWidth, pixelHeight = ToRaster().raster2array(self.tif_dir + f)
            arr = np.array(arr, dtype=np.float32)
            arr[arr < 0] = np.nan
            cube[iy, ic] = arr
        dic = {}
        for pix in pix_list:
            r, c = pix
            vals = cube[:, :, r, c]
            if np.all(np.isnan(vals)):
                continue
            dic[pix] = vals.copy()
        print('pixels with MODIS Terra LAI:', len(dic), '/', len(pix_list))
        T.save_npy(dic, outf)

    def climatology(self, vals):
        n_valid = np.sum(~np.isnan(vals), axis=0)
        enough = n_valid >= self.min_year_clim
        if enough.sum() < self.min_comp_valid:
            return None
        clim = np.full(self.n, np.nan)
        clim[enough] = np.nanmean(vals[:, enough], axis=0)
        x = np.arange(self.n)
        clim = np.interp(x, x[enough], clim[enough], period=self.n)
        clim = (np.roll(clim, 1) + clim + np.roll(clim, -1)) / 3.
        return clim

    def define(self, c, ratio):
        ## seasons of one pixel: list of (peak, start, end) as unwrapped composite positions (peak in 0-45;
        ##   start may be < 0 and end > 45 for seasons across 1 Jan); main season first
        n = self.n
        lo, amp = c.min(), c.max() - c.min()
        if amp < self.min_amplitude:
            return [], amp
        tol = self.tol * amp
        allowed = np.zeros(n, dtype=bool)
        allowed[4:38] = True   ## Feb-Oct
        main = int(np.argmax(np.where(allowed, c, -np.inf)))

        def expand(p, thr):
            ## steps back / forward from peak p while LAI stays >= thr and does not rise; returns unwrapped s, e
            k = 0
            while k < n - 1:
                q, cur = (p - k - 1) % n, (p - k) % n
                if c[q] < thr or c[q] > c[cur] + tol:
                    break
                k += 1
            j = 0
            while j < n - 1 - k:
                q, cur = (p + j + 1) % n, (p + j) % n
                if c[q] < thr or c[q] > c[cur] + tol:
                    break
                j += 1
            return p - k, p + j

        s, e = expand(main, lo + ratio * amp)
        season_list = [(main, s, e)]
        best = None
        for p in range(n):
            if p == main or not allowed[p] or not (c[p] >= c[(p - 1) % n] and c[p] > c[(p + 1) % n]):
                continue
            fwd = [c[(p + k) % n] for k in range(1, (main - p) % n)]
            bwd = [c[(p - k) % n] for k in range(1, (p - main) % n)]
            low = max(min(fwd) if fwd else c[p], min(bwd) if bwd else c[p])
            prom = c[p] - low
            if prom >= self.prom_ratio * amp and (best is None or prom > best[0]):
                best = (prom, p, low)
        if best is not None:
            prom, p, low = best
            s2, e2 = expand(p, low + ratio * prom)
            ## no overlap with the main season
            main_set = set(np.arange(s, e + 1) % n)
            keep = [u for u in range(s2, e2 + 1) if u % n not in main_set]
            if len(keep) >= self.min_len_second:
                season_list.append((p, min(keep), max(keep)))
        return season_list, amp

    def window_LAI(self, vals, pos_list):
        ## mean LAI of each year over the composites pos_list (unwrapped, relative to the peak year)
        pos = np.array(pos_list)
        dy, ic = pos // self.n, pos % self.n
        pad = np.full((len(self.year_list) + 2, self.n), np.nan)
        pad[1:-1] = vals
        iy = np.arange(len(self.year_list))[:, None] + 1 + dy[None, :]
        v = pad[iy, ic[None, :]]
        cover = np.mean(~np.isnan(v), axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = np.nanmean(v, axis=1)
        out[cover < self.min_coverage] = np.nan
        return out

    def trend(self, y):
        x = np.array(self.year_list)
        ok = ~np.isnan(y)
        if ok.sum() < self.min_year_trend:
            return np.nan, np.nan
        r = stats.linregress(x[ok], y[ok])
        return r.slope, r.pvalue

    def season_and_LAI(self, dic, clim_dic, pix_info, ratio):
        tag = f'amp{int(round(ratio * 100))}'
        n = self.n
        pix_rows = []
        year_rows = []
        for pix in tqdm(clim_dic, desc=tag):
            c = clim_dic[pix]
            vals = dic[pix]
            season_list, amp = self.define(c, ratio)
            row = {'pix': pix, 'LAI_amplitude': amp, 'LAI_clim_min': c.min(), 'n_season': len(season_list),
                   'main_cross_year': 0}
            pos_second = []
            if len(season_list) == 0:   ## no seasonality: whole calendar year
                pos_main = list(range(n))
            else:
                p, s, e = season_list[0]
                pos_main = list(range(s, e + 1))
                row.update({'main_peak': p * 8 + 1, 'main_start': (s % n) * 8 + 1, 'main_end': (e % n) * 8 + 8,
                            'main_length': (e - s + 1) * 8, 'main_cross_year': int(s < 0 or e >= n)})
                if len(season_list) == 2:
                    p2, s2, e2 = season_list[1]
                    shift = (p2 // n) * n
                    pos_second = list(range(s2 - shift, e2 - shift + 1))
                    row.update({'second_peak': (p2 % n) * 8 + 1, 'second_start': (s2 % n) * 8 + 1,
                                'second_end': (e2 % n) * 8 + 8, 'second_length': (e2 - s2 + 1) * 8,
                                'second_cross_year': int(s2 - shift < 0 or e2 - shift >= n)})
            row['gs_length'] = (len(pos_main) + len(pos_second)) * 8
            lai_main = self.window_LAI(vals, pos_main)
            lai_gs = self.window_LAI(vals, pos_main + pos_second)
            lai_second = self.window_LAI(vals, pos_second) if pos_second else np.full(len(self.year_list), np.nan)
            row['GS_mean_LAI'] = np.nanmean(lai_gs) if np.any(~np.isnan(lai_gs)) else np.nan
            for name, y in [('GS', lai_gs), ('main', lai_main), ('second', lai_second)]:
                row[f'trend_{name}'], row[f'p_{name}'] = self.trend(y)
            pix_rows.append(row)
            for iy, year in enumerate(self.year_list):
                year_rows.append({'pix': pix, 'year': year, 'LAI_GS': lai_gs[iy], 'LAI_main': lai_main[iy],
                                  'LAI_second': lai_second[iy]})
        df = pd.DataFrame(pix_rows)
        df.index = pd.Index(df['pix'].tolist(), name='pix', tupleize_cols=False)   ## tuples, not a MultiIndex
        df = df.drop(columns='pix').join(pix_info)
        T.save_df(df, self.outdir + f'phenology_{tag}.df')
        T.df_to_excel(df.head(2000), self.outdir + f'phenology_{tag}_head')
        T.save_df(pd.DataFrame(year_rows), self.outdir + f'GS_LAI_{tag}.df')
        print(tag, '| pixels:', len(df), '| n_season 0/1/2:', (df['n_season'] == 0).sum(), (df['n_season'] == 1).sum(),
              (df['n_season'] == 2).sum())


class Phenology_threshold_compare(MODIS_Terra_phenology):
    ## Compare the growing seasons and the 2000-2024 LAI_GS trends of the 20 / 30 / 40 / 50% thresholds (2026-12-15)
    ## pixels: GS_mean_LAI >= 0.1 (same as Growing_season_definition); area weight = cos(lat)
    ## trend class of LAI_GS (linear, 2000-2024): greening (slope > 0, p < 0.05), browning (slope < 0, p < 0.05),
    ##   no trend
    ## tables (Result2\02_vegetation\MODIS_Terra_phenology\compare\):
    ##   threshold_summary.csv   per threshold and class: area with no seasonality / two seasons / main season
    ##                           across 1 Jan, median season length (area-weighted), greening / no trend / browning area
    ##   threshold_agreement.csv area where the trend class equals the 50% one; two-season pixels: greening and
    ##                           browning area of the main and of the second season
    ## maps: number of seasons, start / end month of the main and the second season, growing-season length (months),
    ##   LAI_GS trend class, for every threshold
    def __init__(self):
        super().__init__()
        self.cmp_dir = self.outdir + rf'compare\\'
        T.mk_dir(self.cmp_dir, force=True)
        self.mapper = Map_plotter(self.cmp_dir)
        self.class_list = ['All', 'Forest', 'Shrub', 'Grass', 'Savanna']
        self.LAI_threshold = 0.1
        pass

    def run(self):
        df_dic = {}
        for ratio in self.ratio_list:
            tag = f'amp{int(round(ratio * 100))}'
            df = T.load_df(self.outdir + f'phenology_{tag}.df')
            df = df[df['GS_mean_LAI'] >= self.LAI_threshold].copy()
            df['trend_class'] = 0
            df.loc[(df['trend_GS'] > 0) & (df['p_GS'] < 0.05), 'trend_class'] = 1
            df.loc[(df['trend_GS'] < 0) & (df['p_GS'] < 0.05), 'trend_class'] = -1
            df_dic[tag] = df
        self.summary(df_dic)
        self.agreement(df_dic)
        self.maps(df_dic)
        pass

    def area_pct(self, w, cond):
        return np.sum(w[cond]) / np.sum(w) * 100

    def weighted_median(self, v, w):
        ok = np.isfinite(v)
        v, w = v[ok], w[ok]
        i = np.argsort(v)
        cw = np.cumsum(w[i]) / np.sum(w)
        return v[i][np.searchsorted(cw, 0.5)]

    def summary(self, df_dic):
        rows = []
        for tag, df in df_dic.items():
            for cls in self.class_list:
                d = df if cls == 'All' else df[df['landcover_type'] == cls]
                if len(d) == 0:
                    continue
                w = d['area_weight'].values
                rows.append({'threshold': tag, 'class': cls, 'n_pixel': len(d),
                             'no_seasonality_%': self.area_pct(w, d['n_season'].values == 0),
                             'two_season_%': self.area_pct(w, d['n_season'].values == 2),
                             'main_across_new_year_%': self.area_pct(w, d['main_cross_year'].values == 1),
                             'median_gs_length_day': self.weighted_median(d['gs_length'].values.astype(float), w),
                             'greening_%': self.area_pct(w, d['trend_class'].values == 1),
                             'no_trend_%': self.area_pct(w, d['trend_class'].values == 0),
                             'browning_%': self.area_pct(w, d['trend_class'].values == -1)})
        out = pd.DataFrame(rows).round(1)
        out.to_csv(self.cmp_dir + 'threshold_summary.csv', index=False)
        print(out.to_string())

    def agreement(self, df_dic):
        ref = df_dic['amp50']
        rows = []
        for tag, df in df_dic.items():
            common = df.index.intersection(ref.index)
            w = df.loc[common, 'area_weight'].values
            same = df.loc[common, 'trend_class'].values == ref.loc[common, 'trend_class'].values
            row = {'threshold': tag, 'same_trend_class_as_amp50_%': self.area_pct(w, same)}
            two = df[df['n_season'] == 2]
            row['two_season_n_pixel'] = len(two)
            w2 = two['area_weight'].values
            for name in ['main', 'second']:
                if len(two) == 0:
                    continue
                row[f'two_season_{name}_greening_%'] = self.area_pct(
                    w2, ((two[f'trend_{name}'] > 0) & (two[f'p_{name}'] < 0.05)).values)
                row[f'two_season_{name}_browning_%'] = self.area_pct(
                    w2, ((two[f'trend_{name}'] < 0) & (two[f'p_{name}'] < 0.05)).values)
            rows.append(row)
        out = pd.DataFrame(rows).round(1)
        out.to_csv(self.cmp_dir + 'threshold_agreement.csv', index=False)
        print(out.to_string())

    def to_arr(self, df, col):
        arr = np.full((468, 449), np.nan)
        for (r, c), v in zip(df.index, df[col].values):
            arr[r, c] = v
        return arr

    def doy_to_month(self, doy):
        ## DOY (1-368, 8-day composites) -> calendar month 1-12 (non-leap year)
        doy = np.clip(np.array(doy, dtype=float), 1, 365)
        out = np.full(len(doy), np.nan)
        ok = np.isfinite(doy)
        out[ok] = [(datetime.date(2001, 1, 1) + datetime.timedelta(days=int(d) - 1)).month for d in doy[ok]]
        return out

    def maps(self, df_dic):
        for tag, df in df_dic.items():
            w = df['area_weight'].values
            self.mapper.plot_map(self.to_arr(df, 'n_season'), f'n_season_{tag}', 'viridis', 0, 2, 'Number of seasons',
                                 df['n_season'].values.astype(float), w, discrete_levels=[0, 1, 2])
            ## start / end month of the main and the second season (2026-12-15)
            for season in ['main', 'second']:
                if f'{season}_start' not in df.columns:
                    continue
                d = df[df[f'{season}_start'].notna()].copy()
                if len(d) == 0:
                    continue
                for edge in ['start', 'end']:
                    col = f'{season}_{edge}_month'
                    d[col] = self.doy_to_month(d[f'{season}_{edge}'].values)
                    self.mapper.plot_map(self.to_arr(d, col), f'{season}_{edge}_month_{tag}', 'Spectral', 1, 12,
                                         f'{season.capitalize()} season {edge} (month)', d[col].values,
                                         d['area_weight'].values, discrete_levels=list(range(1, 13)))
            df['gs_month'] = np.clip(np.round(df['gs_length'] / 30.4), 1, 12)
            self.mapper.plot_map(self.to_arr(df, 'gs_month'), f'gs_length_{tag}', 'Spectral', 1, 12,
                                 'Growing-season length (months)', df['gs_month'].values.astype(float), w,
                                 discrete_levels=list(range(1, 13)))
            self.mapper.plot_map(self.to_arr(df, 'trend_class'), f'LAI_GS_trend_class_{tag}', 'RdBu', -1, 1,
                                 'LAI_GS trend 2000-2024 (-1 browning, 0 none, 1 greening)',
                                 df['trend_class'].values.astype(float), w, discrete_levels=[-1, 0, 1])


def main():
    MODIS_Terra_phenology().run()
    Phenology_threshold_compare().run()
    pass


if __name__ == '__main__':
    main()
