# coding='utf-8'
## PPT figures, one class per slide figure (2026-11-28); drawn at slide size (13 x 6.3 in, the area under the title) with
##   large fonts so the back of the room can read them; the paper figures will be made later (paper_figures.py)
## Figure1  drought: did the West get drier?
##   a  GS SPEI03 / 06 / 12 / 24 / 48, area-weighted regional mean, 1982-2024 in one panel; SPEI12 bold, trend lines and
##      text for SPEI12 only (1982-2024 and 2000-2024, slope per decade, exact p)      <- drought_area_by_year.csv
##   b  map of the SPEI12 trend 1982-2024 (per decade, OLS of the GS SPEI12)           <- SPEI_GS_1958_2024{WIN}.df
##   c  % of the area wet (SPEI12 > 1 / 1.5 / 2, up) and dry (< -1 / -1.5 / -2, down)  <- drought_area_by_year.csv
##   d  map of dSPEI12 = mean 2000-2024 - mean 1982-1999                               <- decoupling_regions_SPEI12.df
## Figure2  vegetation: did it follow?
##   a  GS LAI, % of each pixel's mean: SNU 1982-2024 and GIMMS LAI4g 1982-2020, trends of both
##   b  map of the SNU LAI trend 1982-2024 (% of the pixel mean per decade, OLS)       <- GS_SNU{WIN}.df (2026-11-28: was dLAI)
##   c  GS VOD CXKu, % of each cell's mean, 1988-2021                                  <- Fig_VOD_ts_all.csv
##   d  map of the VOD trend 1988-end (% of the cell mean per decade, OLS, 0.25 deg)    <- VOD_GS_by_year.csv (was dVOD)
## Figure3  best SPEI scale for LAI (2026-11-28), 1982-2024, per pixel: GS LAI (SNU, % of mean) and GS SPEI03 / 06 / 12 /
##   24 / 36 / 48, both linearly detrended; Pearson r with each scale; best scale = scale with the largest r (pixels
##   whose r is <= 0 at every scale: 'no positive r')
##   a  map of the best scale;  b  map of the largest r;  c  area % of each best scale per vegetation group (Forest,
##   Shrub, Grass annual, Grass perennial, Savanna);  d  the same per decoupling class (decoupled, resistant, coupled)
##   per pixel table (for the best-scale decoupling in the SI): {R2}\03_response\best_scale\best_scale_LAI_detrended.df
## no NEE; trend text above the panel, no unit line (slopes per decade; LAI and VOD in % per decade) (2026-11-28)
## output : Result2_snuwin\00_overview\slides\  Slide_Figure1.png / .pdf, Slide_Figure2.png / .pdf, *_trends.csv
from Time_series_plotting import *
import warnings


class Slide_figure(Long_LAI_time_series):
    ## shared helpers for the slide figures
    def __init__(self):
        super().__init__('SNU', 1982, 2024)
        self.outdir = self.result2w + rf'00_overview\slides\\'
        T.mk_dir(self.outdir, force=True)
        self.years = np.arange(1982, 2025)
        self.split = 2000
        self.regions_dff = self.result2w + rf'03_response\decoupling_regions\decoupling_regions_SPEI12.df'
        self.area_csv = self.result2w + rf'01_drought\drought_analysis\drought_area_by_year.csv'
        self.font = {'font.size': 20, 'axes.titlesize': 19, 'axes.labelsize': 21, 'xtick.labelsize': 19,
                     'ytick.labelsize': 19, 'legend.fontsize': 15}
        self.trend_fs = 17   ## trend text above the panels
        self.map_fs = 15     ## map tick labels
        self.figsize = (13, 6.3)   ## slide area under the title, drawn at 100 %
        self.extent = [-124.529, -102.079, 25.579, 48.979]   ## template grid edges (468 x 449, 0.05 deg)
        self.line_h = 0.17   ## height of one text line above a panel (axes fraction)
        ## 2026-11-28: larger maps: cropped to the study box, right column with its own small vertical gap
        self.map_extent = [-125.3, -104.5, 29.6, 45.4]
        self.width_ratios = [1.3, 1]

    def p_text(self, p):
        return 'p<0.001' if p < 0.001 else f'p={p:.3f}' if p < 0.01 else f'p={p:.2f}'

    def star(self, p):
        return '**' if p < 0.01 else ('*' if p < 0.05 else '')

    def trend_lines(self, ax, y, color, rows, name, k=0, show_name=True):
        ## trend lines over the whole record (dotted) and 2000-end (solid); text above the panel, line k from the bottom
        y = y.dropna()
        yrs = y.index.values.astype(int)
        parts = []
        for a, b, ls in [(yrs[0], yrs[-1], ':'), (self.split, yrs[-1], '-')]:
            m = (yrs >= a) & (yrs <= b)
            sl, ic, _, p, _ = stats.linregress(yrs[m], y.values[m])
            xx = np.arange(a, b + 1)
            ax.plot(xx, sl * xx + ic, color=color, lw=2.4, ls=ls)
            parts.append(f'{str(a)[2:]}-{str(b)[2:]}: {sl * 10:+.2f} ({self.p_text(p)}){self.star(p)}')
            rows.append([name, f'{a}-{b}', sl * 10, p])
        ax.text(0.0, 1.03 + self.line_h * k, (f'{name}  ' if show_name else '') + '   '.join(parts), transform=ax.transAxes, color=color,
                fontsize=self.trend_fs, va='bottom')

    def letter(self, ax, s, unit='', n_lines=0):
        ## panel letter and, in grey, the unit of the trend text; above the n_lines of trend text
        y = 1.03 + self.line_h * n_lines
        ax.text(-0.13, y, s, transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom')
        if unit:
            ax.text(0.0, y, unit, transform=ax.transAxes, fontsize=self.trend_fs - 1, color='grey', va='bottom')

    def pix_map(self, df, col):
        arr = np.full((468, 449), np.nan)
        arr[np.array([p[0] for p in df.index]), np.array([p[1] for p in df.index])] = df[col].values
        return arr

    def map_axes(self, ax, title, letter=''):
        import cartopy.feature as cfeature
        import cartopy.crs as ccrs
        import matplotlib.ticker as mticker
        ax.add_feature(cfeature.STATES, linewidth=0.3)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        ax.plot([-125, -105, -105, -125, -125], [30, 30, 45, 45, 30], color='k', lw=1.5, transform=ccrs.PlateCarree())
        ax.set_extent(self.map_extent, crs=ccrs.PlateCarree())
        gl = ax.gridlines(draw_labels=True, linewidth=0)
        gl.top_labels = False
        gl.right_labels = False
        gl.xlocator = mticker.FixedLocator(range(-120, -100, 10))
        gl.ylocator = mticker.FixedLocator(range(30, 50, 5))
        gl.xlabel_style = {'size': self.map_fs}
        gl.ylabel_style = {'size': self.map_fs}
        ax.set_title(title, loc='left', fontsize=self.trend_fs)
        if letter:   ## 2026-11-28: letter just left of the title, clear of the trend text of the left panels
            ax.text(-0.01, 1.02, letter, transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom',
                    ha='right')

    def colorbar(self, fig, im, ax, ticks, label=''):
        cb = fig.colorbar(im, ax=ax, shrink=0.9, ticks=ticks, extend='both', pad=0.03)
        cb.ax.tick_params(labelsize=self.map_fs)
        cb.set_label(label, fontsize=self.map_fs)
        return cb

    def map_letter(self, ax, s):
        ax.text(-0.2, 1.02, s, transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom')

    def save(self, name, rows):
        plt.savefig(self.outdir + f'{name}.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.outdir + f'{name}.pdf', bbox_inches='tight')
        plt.close()
        out = pd.DataFrame(rows, columns=['series', 'period', 'slope_per_decade', 'p_value'])
        out.to_csv(self.outdir + f'{name}_trends.csv', index=False)
        print(out.round(4).to_string())
        print('saved', name)


class Figure1(Slide_figure):
    ## drought: SPEI time series at 5 scales, wet / dry area bars, dSPEI12 map, SPEI12 trend map
    def __init__(self):
        super().__init__()
        self.scales = ['SPEI03', 'SPEI06', 'SPEI12', 'SPEI24', 'SPEI48']
        self.scale_colors = {'SPEI03': '#FDAE6B', 'SPEI06': '#F16913', 'SPEI12': '#C2410C', 'SPEI24': '#8C2D04',
                             'SPEI48': '#3F1300'}
        self.main_scale = 'SPEI12'
        self.spei_dff = result_root + rf'\Dataframe\SPEI_long_term\SPEI_GS_1958_2024{WIN}.df'
        self.wet_classes = [('W1 moderate, SPEI > 1', '#6BAED6'), ('W2 severe, SPEI > 1.5', '#2171B5'),
                            ('W3 extreme, SPEI > 2', '#08306B')]
        self.dry_classes = [('D1 moderate, SPEI < -1', '#F4A259'), ('D2 severe, SPEI < -1.5', '#D9480F'),
                            ('D3 extreme, SPEI < -2', '#7F1D1D')]

    def spei_trend(self, reg):
        ## per pixel OLS slope of GS SPEI12 on year, 1982-2024, per decade
        sp = T.load_df(self.spei_dff)
        col = f'growing_{self.main_scale}'
        sp = sp[(sp['year'] >= self.years[0]) & (sp['year'] <= self.years[-1]) & sp['pix'].isin(set(reg.index))]
        arr = sp.pivot_table(index='pix', columns='year', values=col).reindex(index=reg.index, columns=self.years).values
        x = self.years - self.years.mean()
        ok = np.isfinite(arr).all(axis=1)
        slope = np.full(len(arr), np.nan)
        slope[ok] = (arr[ok] - arr[ok].mean(axis=1)[:, None]) @ x / np.sum(x ** 2) * 10
        out = pd.DataFrame({'trend': slope}, index=reg.index)
        print('SPEI12 trend 1982-2024, median per decade:', round(np.nanmedian(slope), 3))
        return out

    def run(self):
        import cartopy.crs as ccrs
        from matplotlib.colors import BoundaryNorm
        tab = pd.read_csv(self.area_csv)
        tab = tab[(tab['group'] == 'All') & (tab['year'] >= self.years[0]) & (tab['year'] <= self.years[-1])]
        reg = T.load_df(self.regions_dff)
        rows = []
        ## 2026-11-28 (3rd): same layout as Figure2: a SPEI time series, c wet / dry area below it, b dSPEI12 map over
        ##   the full height on the right; no trend map (spei_trend kept, not drawn)
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(14.5, self.figsize[1]))
            gsp = fig.add_gridspec(2, 2, width_ratios=[1, 1.2], height_ratios=[1.5, 1], wspace=0.34, hspace=0.6)
            ## a: SPEI time series
            ax = fig.add_subplot(gsp[0, 0])
            for sc in self.scales:
                d = tab[tab['scale'] == sc].set_index('year').sort_index()['mean_SPEI']
                if d.empty:
                    print(sc, 'not in', self.area_csv)
                    continue
                main = sc == self.main_scale
                ax.plot(d.index, d.values, color=self.scale_colors[sc], lw=3.4 if main else 1.5,
                        label=sc.replace('SPEI', '') + (' mo' if sc == self.scales[-1] else ''),
                        zorder=3 if main else 2)
                if main:
                    self.trend_lines(ax, d, self.scale_colors[sc], rows, sc)
            ax.axhline(0, color='grey', lw=0.8)
            ax.axvline(self.split, color='grey', lw=1.2, ls=':')
            ax.set_xlim(self.years[0], self.years[-1])
            ax.set_ylabel('SPEI')
            ax.legend(frameon=False, ncol=5, loc='upper right', fontsize=15, handlelength=0.9, columnspacing=0.6,
                      handletextpad=0.3, borderpad=0.1)   ## scale in months; the upper right is empty after 2000
            ax.spines[['top', 'right']].set_visible(False)
            self.letter(ax, 'a', n_lines=0)
            ## c: wet / dry area
            ax = fig.add_subplot(gsp[1, 0], sharex=ax)
            d = tab[tab['scale'] == self.main_scale].set_index('year').sort_index()
            for col, color in self.wet_classes:
                ax.bar(d.index, d[col], width=0.8, color=color)
            for col, color in self.dry_classes:
                ax.bar(d.index, -d[col], width=0.8, color=color)
            ax.axhline(0, color='k', lw=0.8)
            ax.axvline(self.split, color='grey', lw=1.2, ls=':')
            ax.set_ylim(-100, 100)
            ax.set_yticks([-100, 0, 100])
            ax.set_yticklabels(['100', '0', '100'])
            ax.set_ylabel('Area (%)')
            ax.text(0.99, 0.95, 'wet', transform=ax.transAxes, ha='right', va='top', color='#08306B', fontsize=19)
            ax.text(0.01, 0.05, 'dry', transform=ax.transAxes, ha='left', va='bottom', color='#7F1D1D', fontsize=19)
            ax.spines[['top', 'right']].set_visible(False)
            self.letter(ax, 'c')
            ## b: dSPEI12 map, full height (2026-11-28, 3rd)
            ax = fig.add_subplot(gsp[:, 1], projection=ccrs.PlateCarree())
            bounds = np.arange(-2, 2.01, 0.25)
            im = ax.imshow(self.pix_map(reg, 'dSPEI'), cmap='RdBu', norm=BoundaryNorm(bounds, 256, extend='both'),
                           extent=self.extent, transform=ccrs.PlateCarree(), interpolation='nearest')
            self.map_axes(ax, f'Δ{self.main_scale} (2000-24 − 1982-99)', 'b')
            cb = fig.colorbar(im, ax=ax, shrink=0.72, ticks=[-2, -1, 0, 1, 2], extend='both', pad=0.03)
            cb.ax.tick_params(labelsize=self.map_fs)
            self.save('Slide_Figure1', rows)


class Figure2(Slide_figure):
    ## vegetation: LAI and VOD time series with their change maps
    def __init__(self):
        super().__init__()
        self.vod_csv = self.result2w + rf'04_water_carbon\VODCA_CXKu\Fig_VOD_ts_all.csv'
        self.vod_cell_csv = self.result2w + rf'04_water_carbon\VODCA_CXKu\VOD_GS_by_year.csv'
        self.vod_lookup = self.result2w + rf'04_water_carbon\VODCA_CXKu\lookup_0.25deg.csv'
        self.vod_pre = (1988, 1999)
        self.colors = {'SNU': '#2E7D32', 'GIMMS': '#5B9BD5', 'VOD CXKu': '#6D4C41'}

    def run(self):
        import cartopy.crs as ccrs
        from matplotlib.colors import BoundaryNorm
        rows = []
        lai = {}
        for name, y0, y1 in [('SNU', 1982, 2024), ('GIMMS', 1982, 2020)]:
            obj = Long_LAI_time_series(name, y0, y1)
            df = obj.load()
            yrs = np.arange(y0, y1 + 1)
            lai[name] = pd.Series(obj.wmean(df, 'growing_LAI_rel', yrs), index=yrs)
            if name == 'SNU':
                lai_d = self.lai_delta(df, yrs)   ## 2026-11-28 (2nd): delta maps instead of trend maps
        vod = pd.read_csv(self.vod_csv).set_index('year')['mean']
        ## 2026-11-28 (3rd): LAI is the main figure (a time series, b dLAI map over the full height); VOD only as a
        ##   small supporting curve below the LAI (c); no VOD map
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(14.5, self.figsize[1]))   ## wider: room for the VOD trend text left of the map
            gsp = fig.add_gridspec(2, 2, width_ratios=[1, 1.2], height_ratios=[2, 1], wspace=0.34,
                                   hspace=0.75)   ## right column wide enough for the map to fill the height
            ## a: LAI
            ax = fig.add_subplot(gsp[0, 0])
            ax.plot(lai['GIMMS'].index, lai['GIMMS'].values, color=self.colors['GIMMS'], lw=2.4)
            ax.plot(lai['SNU'].index, lai['SNU'].values, color=self.colors['SNU'], lw=3)
            self.trend_lines(ax, lai['GIMMS'], self.colors['GIMMS'], rows, 'GIMMS', k=0)
            self.trend_lines(ax, lai['SNU'], self.colors['SNU'], rows, 'SNU', k=1)
            ax.axhline(0, color='grey', lw=0.8)
            ax.axvline(self.split, color='grey', lw=1.2, ls=':')
            ax.set_xlim(self.years[0], self.years[-1])
            ax.set_ylabel('LAI (%)')
            ax.spines[['top', 'right']].set_visible(False)
            self.letter(ax, 'a', n_lines=1)
            ## c: VOD (supporting, small)
            ax = fig.add_subplot(gsp[1, 0], sharex=ax)
            ax.plot(vod.index, vod.values, color=self.colors['VOD CXKu'], lw=3)
            self.trend_lines(ax, vod, self.colors['VOD CXKu'], rows, 'VOD CXKu', show_name=False)
            ax.axhline(0, color='grey', lw=0.8)
            ax.axvline(self.split, color='grey', lw=1.2, ls=':')
            ax.set_ylabel('VOD (%)', fontsize=17)   ## small panel: shorter label, clear of the letter c
            ax.spines[['top', 'right']].set_visible(False)
            self.letter(ax, 'c', n_lines=0)
            ## b: dLAI map (2026-11-28, 2nd; was the LAI trend map), full height
            ax = fig.add_subplot(gsp[:, 1], projection=ccrs.PlateCarree())
            bounds = np.arange(-20, 20.1, 4)
            im = ax.imshow(self.pix_map(lai_d, 'delta'), cmap='RdBu', norm=BoundaryNorm(bounds, 256, extend='both'),
                           extent=self.extent, transform=ccrs.PlateCarree(), interpolation='nearest')
            self.map_axes(ax, 'ΔLAI (2000-24 − 1982-99, %)', 'b')
            cb = fig.colorbar(im, ax=ax, shrink=0.72, ticks=[-20, -10, 0, 10, 20], extend='both', pad=0.03)
            cb.ax.tick_params(labelsize=self.map_fs)   ## shorter bar: the map does not fill the full height
            self.save('Slide_Figure2', rows)
        print('dLAI median (%):', round(np.nanmedian(lai_d['delta']), 2))

    def slope(self, arr, yrs, min_frac=0.8):
        ## OLS slope per decade of every row (NaN allowed; >= min_frac of the years needed)
        out = np.full(len(arr), np.nan)
        ok_rows = np.isfinite(arr).sum(axis=1) >= min_frac * len(yrs)
        for k in np.where(ok_rows)[0]:
            m = np.isfinite(arr[k])
            out[k] = np.polyfit(yrs[m], arr[k, m], 1)[0] * 10
        return out

    def lai_trend(self, df, yrs):
        ## per pixel trend of the GS LAI (% of the pixel mean), 1982-2024, %/decade
        arr = df.pivot_table(index='pix', columns='year', values='growing_LAI_rel').reindex(columns=yrs)
        x = yrs - yrs.mean()
        v = arr.values
        ok = np.isfinite(v).all(axis=1)
        tr = np.full(len(v), np.nan)
        tr[ok] = (v[ok] - v[ok].mean(axis=1)[:, None]) @ x / np.sum(x ** 2) * 10
        return pd.DataFrame({'trend': tr}, index=arr.index)

    def lai_delta(self, df, yrs):
        ## 2026-11-28: per pixel mean 2000-2024 - mean 1982-1999 of the GS LAI (% of the pixel mean)
        arr = df.pivot_table(index='pix', columns='year', values='growing_LAI_rel').reindex(columns=yrs)
        v = arr.values
        ok = np.isfinite(v).all(axis=1)
        d = np.full(len(v), np.nan)
        d[ok] = v[ok][:, yrs >= self.split].mean(axis=1) - v[ok][:, yrs < self.split].mean(axis=1)
        return pd.DataFrame({'delta': d}, index=arr.index)

    def vod_delta_map(self, min_pre=10, min_post_frac=0.8):
        ## 2026-11-28: VOD change per 0.25 deg cell, mean 2000-end - mean 1988-1999, % of the cell mean;
        ##   >= min_pre pre years and >= min_post_frac of the post years
        vod = pd.read_csv(self.vod_cell_csv)
        look = pd.read_csv(self.vod_lookup)[['r', 'c', 'lat', 'lon']]
        ycols = [c for c in vod.columns if c.isdigit()]
        yrs = np.array([int(c) for c in ycols])
        v = vod[ycols].values.astype(float)
        pre = (yrs >= self.vod_pre[0]) & (yrs <= self.vod_pre[1])
        post = yrs >= self.split
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            v = (v / np.nanmean(v, axis=1)[:, None] - 1) * 100
            ok = (np.isfinite(v[:, pre]).sum(axis=1) >= min_pre) & \
                 (np.isfinite(v[:, post]).sum(axis=1) >= min_post_frac * post.sum())
            vod['delta'] = np.where(ok, np.nanmean(v[:, post], axis=1) - np.nanmean(v[:, pre], axis=1), np.nan)
        cell = look.merge(vod[['r', 'c', 'delta']], on=['r', 'c'])
        lon_e = np.arange(-125, -102 + 0.001, 0.25)
        lat_e = np.arange(25.5, 49 + 0.001, 0.25)
        grid = np.full((len(lat_e) - 1, len(lon_e) - 1), np.nan)
        i = np.floor((cell['lat'].values - 25.5) / 0.25).astype(int)
        j = np.floor((cell['lon'].values + 125) / 0.25).astype(int)
        ok = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
        grid[i[ok], j[ok]] = cell['delta'].values[ok]
        return grid, (lon_e, lat_e)

    def vod_trend_map(self):
        ## VOD trend per 0.25 deg cell, 1988-end, % of the cell mean per decade
        vod = pd.read_csv(self.vod_cell_csv)
        look = pd.read_csv(self.vod_lookup)[['r', 'c', 'lat', 'lon']]
        ycols = [c for c in vod.columns if c.isdigit()]
        yrs = np.array([int(c) for c in ycols], dtype=float)
        v = vod[ycols].values.astype(float)
        with warnings.catch_warnings():   ## cells without data -> NaN
            warnings.simplefilter('ignore', category=RuntimeWarning)
            v = (v / np.nanmean(v, axis=1)[:, None] - 1) * 100
        vod['trend'] = self.slope(v, yrs)
        cell = look.merge(vod[['r', 'c', 'trend']], on=['r', 'c'])
        lon_e = np.arange(-125, -102 + 0.001, 0.25)
        lat_e = np.arange(25.5, 49 + 0.001, 0.25)
        grid = np.full((len(lat_e) - 1, len(lon_e) - 1), np.nan)
        i = np.floor((cell['lat'].values - 25.5) / 0.25).astype(int)
        j = np.floor((cell['lon'].values + 125) / 0.25).astype(int)
        ok = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
        grid[i[ok], j[ok]] = cell['trend'].values[ok]
        return grid, (lon_e, lat_e)


class Figure3(Slide_figure):
    ## best SPEI scale for the detrended GS LAI, 1982-2024
    def __init__(self):
        super().__init__()
        self.spei_dff = result_root + rf'\Dataframe\SPEI_long_term\SPEI_GS_1958_2024{WIN}.df'
        self.scales = ['SPEI03', 'SPEI06', 'SPEI12', 'SPEI24', 'SPEI36', 'SPEI48']
        self.scale_colors = ['#FDE725', '#7AD151', '#22A884', '#2A788E', '#414487', '#440154']
        self.none_color = '#D9D9D9'
        self.groups5 = ['Forest', 'Shrub', 'Grass annual', 'Grass perennial', 'Savanna']
        self.classes = ['decoupled', 'resistant', 'coupled']
        self.table_dir = self.result2w + rf'03_response\best_scale\\'
        T.mk_dir(self.table_dir, force=True)

    def detrend(self, v, yrs):
        x = yrs - yrs.mean()
        b = (v - v.mean(axis=1)[:, None]) @ x / np.sum(x ** 2)
        return v - v.mean(axis=1)[:, None] - b[:, None] * x[None, :]

    def best_scale(self):
        df = self.load()
        info = df.groupby('pix')[['lon', 'lat', 'area_weight', 'landcover_type']].first()
        m7 = self.group_masks(info)
        info['group5'] = ''
        for g, m in [('Forest', m7['Forest']), ('Shrub', m7['Shrub annual'] | m7['Shrub perennial']),
                     ('Grass annual', m7['Grass annual']), ('Grass perennial', m7['Grass perennial']),
                     ('Savanna', m7['Savanna'])]:
            info.loc[m, 'group5'] = g
        lai = df.pivot_table(index='pix', columns='year', values='growing_LAI_rel').reindex(index=info.index,
                                                                                          columns=self.years).values
        sp = T.load_df(self.spei_dff)
        sp = sp[(sp['year'] >= self.years[0]) & (sp['year'] <= self.years[-1]) & sp['pix'].isin(set(info.index))]
        ok = np.isfinite(lai).all(axis=1)
        yrs = self.years.astype(float)
        l_dt = np.full(lai.shape, np.nan)
        l_dt[ok] = self.detrend(lai[ok], yrs)
        n = len(self.years)
        R = np.full((len(info), len(self.scales)), np.nan)
        for k, sc in enumerate(self.scales):
            v = sp.pivot_table(index='pix', columns='year', values=f'growing_{sc}').reindex(index=info.index,
                                                                                           columns=self.years).values
            m = ok & np.isfinite(v).all(axis=1)
            a, b = l_dt[m], self.detrend(v[m], yrs)
            R[m, k] = np.sum(a * b, axis=1) / np.sqrt(np.sum(a ** 2, axis=1) * np.sum(b ** 2, axis=1))
        del sp
        has = np.isfinite(R).any(axis=1)
        k_best = np.zeros(len(info), dtype=int)
        k_best[has] = np.nanargmax(R[has], axis=1)
        r_max = np.full(len(info), np.nan)
        r_max[has] = R[has, k_best[has]]
        t = r_max * np.sqrt((n - 2) / (1 - r_max ** 2))
        out = info.copy()
        for k, sc in enumerate(self.scales):
            out[f'r_{sc}'] = R[:, k]
        out['r_max'] = r_max
        out['p_max'] = 2 * stats.t.sf(np.abs(t), n - 2)
        out['best_scale'] = np.where(r_max > 0, np.array(self.scales)[k_best], 'no positive r')
        out = out[has]
        reg = T.load_df(self.regions_dff)
        out['class'] = reg['class'].reindex(out.index).values
        T.save_df(out, self.table_dir + 'best_scale_LAI_detrended.df')
        print('pixels:', len(out), '| r > 0 and p < 0.05:',
              round(((out['r_max'] > 0) & (out['p_max'] < 0.05)).mean() * 100, 1), '%')
        return out

    def shares(self, d, by, cats):
        names = self.scales + ['no positive r']
        rows = []
        for c in cats:
            m = (d[by] == c).values
            w = d['area_weight'].values[m]
            b = d['best_scale'].values[m]
            rows.append([c, int(m.sum())] + [w[b == sname].sum() / w.sum() * 100 for sname in names])
        return pd.DataFrame(rows, columns=['set', 'n_pix'] + names)

    def run(self):
        import cartopy.crs as ccrs
        from matplotlib.colors import BoundaryNorm, ListedColormap
        d = self.best_scale()
        g_tab = self.shares(d, 'group5', self.groups5)
        c_tab = self.shares(d, 'class', self.classes)
        a_tab = self.shares(d.assign(all='All'), 'all', ['All'])
        tab = pd.concat([a_tab, g_tab, c_tab])
        tab.to_csv(self.table_dir + 'best_scale_area.csv', index=False)
        print(tab.round(1).to_string())
        names = self.scales + ['no positive r']
        cols = self.scale_colors + [self.none_color]
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(14, 5.2))
            gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.6)
            ## a: best scale map
            ax = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())
            code = pd.Series(range(len(names)), index=names).loc[d['best_scale'].values].values.astype(float)
            im = ax.imshow(self.pix_map(d.assign(code=code), 'code'), cmap=ListedColormap(cols),
                           norm=BoundaryNorm(np.arange(-0.5, len(names)), len(names)), extent=self.extent,
                           transform=ccrs.PlateCarree(), interpolation='nearest')
            self.map_axes(ax, 'best SPEI scale (months)', 'a')
            cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.03, ticks=range(len(names)))
            cb.ax.set_yticklabels([n.replace('SPEI', '') for n in self.scales] + ['r \u2264 0'], fontsize=self.map_fs)
            ax_a = ax
            ## b: area share of each best scale per vegetation group (colours as in a)
            ax = fig.add_subplot(gs[1])
            t = g_tab.set_index('set').reindex(self.groups5)
            y = np.arange(len(t))[::-1]
            left_v = np.zeros(len(t))
            for name, col in zip(names, cols):
                v = t[name].values
                ax.barh(y, v, left=left_v, color=col, height=0.75, edgecolor='white', linewidth=0.5)
                left_v += v
            ax.set_yticks(y)
            ax.set_yticklabels(self.groups5, fontsize=17)
            ax.set_xlim(0, 100)
            ax.set_xlabel('Area (%)')
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_title('area by vegetation type', loc='left', fontsize=self.map_fs + 4)
            self.letter(ax, 'b')
            ## match colour bar and panel b to the height of map a
            fig.canvas.draw()
            pm = ax_a.get_position()
            pc = cb.ax.get_position()
            cb.ax.set_position([pc.x0, pm.y0, pc.width, pm.height])
            pb = ax.get_position()
            ax.set_position([pb.x0, pm.y0, pb.width, pm.height])
            plt.savefig(self.outdir + 'Slide_Figure3.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Slide_Figure3.pdf', bbox_inches='tight')
            plt.close()
        print('saved Slide_Figure3')


def main():
    Figure1().run()   ## 2026-11-28 (3rd): a SPEI, b dSPEI12 map (large), c wet / dry area; no trend map
    # Figure2().run()   ## 2026-11-28 (3rd): a LAI, b dLAI map (large), c VOD curve (small) (done)
    # Figure3().run()   ## 2026-11-28 (done)


if __name__ == '__main__':
    main()
