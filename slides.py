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
        tr = self.spei_trend(reg)
        rows = []
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=self.figsize)
            outer = fig.add_gridspec(1, 2, width_ratios=self.width_ratios, wspace=0.45)
            left = outer[0].subgridspec(2, 1, hspace=0.6)
            right = outer[1].subgridspec(2, 1, hspace=0.4)
            ## a: SPEI time series
            ax = fig.add_subplot(left[0])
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
            ax = fig.add_subplot(left[1], sharex=ax)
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
            ## d: dSPEI12 map (2026-11-28: trend on top, delta below)
            ax = fig.add_subplot(right[1], projection=ccrs.PlateCarree())
            bounds = np.arange(-2, 2.01, 0.25)
            im = ax.imshow(self.pix_map(reg, 'dSPEI'), cmap='RdBu', norm=BoundaryNorm(bounds, 256, extend='both'),
                           extent=self.extent, transform=ccrs.PlateCarree(), interpolation='nearest')
            self.map_axes(ax, f'Δ{self.main_scale} (2000-24 − 1982-99)', 'd')
            self.colorbar(fig, im, ax, [-2, -1, 0, 1, 2])
            ## b: SPEI12 trend map
            ax = fig.add_subplot(right[0], projection=ccrs.PlateCarree())
            bounds = np.arange(-0.8, 0.81, 0.1)
            im = ax.imshow(self.pix_map(tr, 'trend'), cmap='RdBu', norm=BoundaryNorm(bounds, 256, extend='both'),
                           extent=self.extent, transform=ccrs.PlateCarree(), interpolation='nearest')
            self.map_axes(ax, f'{self.main_scale} trend 1982-2024 (/decade)', 'b')
            self.colorbar(fig, im, ax, [-0.8, -0.4, 0, 0.4, 0.8])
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
                lai_tr = self.lai_trend(df, yrs)
        vod = pd.read_csv(self.vod_csv).set_index('year')['mean']
        vmap, vedge = self.vod_trend_map()
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=self.figsize)
            outer = fig.add_gridspec(1, 2, width_ratios=self.width_ratios, wspace=0.45)
            left = outer[0].subgridspec(2, 1, hspace=0.95)
            right = outer[1].subgridspec(2, 1, hspace=0.4)
            ## a: LAI
            ax = fig.add_subplot(left[0])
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
            ## c: VOD
            ax = fig.add_subplot(left[1], sharex=ax)
            ax.plot(vod.index, vod.values, color=self.colors['VOD CXKu'], lw=3)
            self.trend_lines(ax, vod, self.colors['VOD CXKu'], rows, 'VOD CXKu', show_name=False)
            ax.axhline(0, color='grey', lw=0.8)
            ax.axvline(self.split, color='grey', lw=1.2, ls=':')
            ax.set_ylabel('VOD (%)')
            ax.spines[['top', 'right']].set_visible(False)
            self.letter(ax, 'c', n_lines=0)
            ## b: LAI trend map
            ax = fig.add_subplot(right[0], projection=ccrs.PlateCarree())
            bounds = np.arange(-10, 10.1, 2)
            im = ax.imshow(self.pix_map(lai_tr, 'trend'), cmap='RdBu', norm=BoundaryNorm(bounds, 256, extend='both'),
                           extent=self.extent, transform=ccrs.PlateCarree(), interpolation='nearest')
            self.map_axes(ax, 'LAI trend 1982-2024 (%/decade)', 'b')
            self.colorbar(fig, im, ax, [-10, -5, 0, 5, 10])
            ## d: VOD trend map (0.25 deg)
            ax = fig.add_subplot(right[1], projection=ccrs.PlateCarree())
            bounds = np.arange(-10, 10.1, 2)
            im = ax.pcolormesh(vedge[0], vedge[1], vmap, cmap='RdBu', norm=BoundaryNorm(bounds, 256, extend='both'),
                               transform=ccrs.PlateCarree())
            self.map_axes(ax, f'VOD trend 1988-{int(vod.index.max())} (%/decade)', 'd')
            self.colorbar(fig, im, ax, [-10, -5, 0, 5, 10])
            self.save('Slide_Figure2', rows)
        print('LAI trend median (%/decade):', round(np.nanmedian(lai_tr['trend']), 2),
              '| VOD trend median (cells):', round(np.nanmedian(vmap), 2))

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

def main():
    Figure1().run()
    Figure2().run()


if __name__ == '__main__':
    main()
