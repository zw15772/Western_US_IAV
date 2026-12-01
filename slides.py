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
            ax.set_ylim(-142, 132)   ## 2026-11-30: room for the legends above +100 and below -100
            ax.set_yticks([-100, 0, 100])
            ax.set_yticklabels(['100', '0', '100'])
            ax.set_ylabel('Area (%)')
            ## 2026-11-30: legend of the SPEI classes (was only the words wet / dry)
            import matplotlib.patches as mpatches
            leg_w = ax.legend(handles=[mpatches.Patch(color=c, label=l) for (_, c), l in
                                       zip(self.wet_classes, ['wet SPEI > 1', '> 1.5', '> 2'])],
                              loc='upper right', ncol=3, frameon=False, fontsize=14, handlelength=1.0,   ## few wet years after 2000
                              columnspacing=0.8, handletextpad=0.4, borderaxespad=0.1)
            ax.add_artist(leg_w)
            ax.legend(handles=[mpatches.Patch(color=c, label=l) for (_, c), l in
                               zip(self.dry_classes, ['dry SPEI < −1', '< −1.5', '< −2'])],
                      loc='lower left', ncol=3, frameon=False, fontsize=14, handlelength=1.0,   ## few dry years before 2000
                      columnspacing=0.8, handletextpad=0.4, borderaxespad=0.1)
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
                lai_c = self.lai_trend_class(df, yrs)   ## 2026-11-30: trend 2000-2024 (greening / no trend / browning)
        vod = pd.read_csv(self.vod_csv).set_index('year')['mean']
        ## 2026-11-28 (3rd): LAI is the main figure (a time series, b dLAI map over the full height); VOD only as a
        ##   small supporting curve below the LAI (c); no VOD map
        with plt.rc_context(self.font):
            ## 2026-11-30 (2nd): 2 x 2: a LAI | b dLAI map with its distribution (inset); c trend 2000-2024 map |
            ##   d trend classes by vegetation group
            fig = plt.figure(figsize=(16, 11))
            gsp = fig.add_gridspec(2, 2, width_ratios=[1, 1.05], wspace=0.4, hspace=0.42)
            ## a: LAI (VOD moved to its own SI figure)
            ax = fig.add_subplot(gsp[0, 0])
            line_h0 = self.line_h
            self.line_h = line_h0 * 0.7   ## taller panel than the old layout: same line spacing in inches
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
            self.line_h = line_h0
            ## b: dLAI map + area-weighted distribution of dLAI (inset over the Pacific)
            ax = fig.add_subplot(gsp[0, 1], projection=ccrs.PlateCarree())
            bounds = np.arange(-20, 20.1, 4)
            cmap_b = plt.get_cmap('RdBu')
            im = ax.imshow(self.pix_map(lai_d, 'delta'), cmap=cmap_b, norm=BoundaryNorm(bounds, 256, extend='both'),
                           extent=self.extent, transform=ccrs.PlateCarree(), interpolation='nearest')
            self.map_axes(ax, 'ΔLAI (2000-24 − 1982-99, %)', 'b')
            cb = fig.colorbar(im, ax=ax, shrink=0.9, ticks=[-20, -10, 0, 10, 20], extend='both', pad=0.03)
            cb.ax.tick_params(labelsize=self.map_fs)
            dv = lai_d['delta'].values
            wd = lai_c['area_weight'].reindex(lai_d.index).values if 'area_weight' in lai_c.columns \
                else np.ones(len(dv))
            okd = np.isfinite(dv) & np.isfinite(wd)
            edges = np.concatenate([[-np.inf], bounds, [np.inf]])
            hist = np.array([np.sum(wd[okd & (dv >= edges[k]) & (dv < edges[k + 1])]) for k in range(len(edges) - 1)])
            hist = hist / hist.sum() * 100
            norm_b = BoundaryNorm(bounds, 256, extend='both')
            mids = np.concatenate([[bounds[0] - 2], (bounds[:-1] + bounds[1:]) / 2, [bounds[-1] + 2]])
            ins = ax.inset_axes([0.07, 0.07, 0.2, 0.18])   ## 2026-11-30: south-west corner (Pacific), clear of land
            ins.bar(np.arange(len(hist)), hist, width=0.9, color=[cmap_b(norm_b(m)) for m in mids], edgecolor='none')
            ins.set_xticks([0, len(hist) // 2, len(hist) - 1])
            ins.set_xticklabels(['<-20', '0', '>20'], fontsize=10)
            ins.set_yticks([])
            ins.spines[['top', 'right']].set_visible(False)
            ins.patch.set_alpha(0.85)
            pos = np.sum(wd[okd & (dv > 0)]) / np.sum(wd[okd]) * 100
            ins.text(0.02, 0.97, f'>0: {pos:.0f}%', transform=ins.transAxes, ha='left', va='top', fontsize=12)
            ## c: LAI trend 2000-2024 per pixel, OLS p < 0.05: is it stable after the step?
            from matplotlib.colors import ListedColormap
            import matplotlib.patches as mpatches
            ax = fig.add_subplot(gsp[1, 0], projection=ccrs.PlateCarree())
            names = ['greening', 'no trend', 'browning']
            cols = ['#1B7837', '#D9D9D9', '#B35806']
            code = pd.Series(range(3), index=names).reindex(lai_c['cls'].values).values.astype(float)
            im_c = ax.imshow(self.pix_map(lai_c.assign(code=code), 'code'), cmap=ListedColormap(cols),
                             norm=BoundaryNorm(np.arange(-0.5, 3), 3), extent=self.extent, transform=ccrs.PlateCarree(),
                             interpolation='nearest')
            self.map_axes(ax, f'LAI trend {self.split}-{self.years[-1]}', 'c')
            fig.colorbar(im_c, ax=ax, shrink=0.9, pad=0.03).ax.set_visible(False)   ## same map size as b
            w = lai_c['area_weight'].values if 'area_weight' in lai_c.columns else np.ones(len(lai_c))
            ok = lai_c['cls'].notna().values
            share = {n: np.sum(w[ok & (lai_c['cls'].values == n)]) / np.sum(w[ok]) * 100 for n in names}
            ax.legend(handles=[mpatches.Patch(color=c, label=f'{n} {share[n]:.0f}%') for c, n in zip(cols, names)],
                      loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False, fontsize=self.map_fs,
                      handlelength=1.0, columnspacing=0.8)
            ## d: trend classes by vegetation group (area % of the group); right: area % of the study area
            ax = fig.add_subplot(gsp[1, 1])
            info = T.load_df(self.result2w + rf'03_response\best_scale\best_scale_LAI_detrended.df')
            grp = info['group5'].reindex(lai_c.index).values
            groups = ['All', 'Forest', 'Savanna', 'Shrub', 'Grass annual', 'Grass perennial']
            y = np.arange(len(groups))[::-1]
            for yy, g in zip(y, groups):
                m = ok & (np.ones(len(grp), bool) if g == 'All' else (grp == g))
                left = 0.
                for n, c in zip(names, cols):
                    v = np.sum(w[m & (lai_c['cls'].values == n)]) / np.sum(w[m]) * 100
                    ax.barh(yy, v, left=left, color=c, height=0.72, edgecolor='white', linewidth=0.5)
                    if v >= 8 and n != 'no trend':
                        ax.text(left + v / 2, yy, f'{v:.0f}', ha='center', va='center', fontsize=15, color='white')
                    left += v
                if g != 'All':
                    ax.text(101.5, yy, f'{np.sum(w[m]) / np.sum(w[ok]) * 100:.0f}%', va='center', fontsize=14,
                            color='grey')
            ax.text(101.5, y[0] + 0.75, 'area', fontsize=13, color='grey')
            ax.set_yticks(y)
            ax.set_yticklabels(groups, fontsize=17)
            ax.set_xlim(0, 100)
            ax.set_xlabel('Area of the group (%)')
            ax.spines[['top', 'right']].set_visible(False)
            self.letter(ax, 'd', n_lines=0)
            self.save('Slide_Figure2', rows)
        print('dLAI median (%):', round(np.nanmedian(lai_d['delta']), 2))
        print('LAI trend 2000-2024 (% of area):', {n: round(v, 1) for n, v in share.items()})
        ## SI: VOD time series on its own (2026-11-30)
        with plt.rc_context(self.font):
            fig, ax = plt.subplots(figsize=(8, 4))
            rows_v = []
            ax.plot(vod.index, vod.values, color=self.colors['VOD CXKu'], lw=3)
            self.trend_lines(ax, vod, self.colors['VOD CXKu'], rows_v, 'VOD CXKu', show_name=False)
            ax.axhline(0, color='grey', lw=0.8)
            ax.axvline(self.split, color='grey', lw=1.2, ls=':')
            ax.set_xlim(self.years[0], self.years[-1])
            ax.set_ylabel('VOD (%)')
            ax.spines[['top', 'right']].set_visible(False)
            self.save('Slide_FigureS_VOD', rows_v)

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

    def lai_trend_class(self, df, yrs, alpha=0.05):
        ## 2026-11-30: per pixel OLS of the GS LAI (% of mean) on year, 2000-end: greening (slope > 0, p < alpha),
        ##   browning (slope < 0, p < alpha), no trend; area weight from the df if present
        from scipy import stats as st
        arr = df.pivot_table(index='pix', columns='year', values='growing_LAI_rel').reindex(columns=yrs)
        m = yrs >= self.split
        v = arr.values[:, m]
        x = yrs[m].astype(float) - yrs[m].mean()
        ok = np.isfinite(v).all(axis=1)
        b = np.full(len(v), np.nan)
        p = np.full(len(v), np.nan)
        vv = v[ok] - v[ok].mean(axis=1)[:, None]
        bb = vv @ x / np.sum(x ** 2)
        res = vv - bb[:, None] * x[None, :]
        n = m.sum()
        se = np.sqrt(np.sum(res ** 2, axis=1) / (n - 2) / np.sum(x ** 2))
        b[ok] = bb
        p[ok] = 2 * st.t.sf(np.abs(bb / se), n - 2)
        cls = np.where(~ok, None, np.where(p >= alpha, 'no trend', np.where(b > 0, 'greening', 'browning')))
        out = pd.DataFrame({'slope': b * 10, 'p': p, 'cls': cls}, index=arr.index)
        if 'area_weight' in df.columns:
            out['area_weight'] = df.groupby('pix')['area_weight'].first().reindex(arr.index).values
        return out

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


class Figure4(Slide_figure):
    ## 2026-11-30: what sets the path under persistent drought, without the RF: area-weighted share of decoupled
    ##   (green) and coupled (brown) drought-affected pixels in 8 equal-count bins of one driver per panel, and the
    ##   mean LAI of each class through time
    ## pixels: decoupled / resistant / coupled of the best-scale classes (definition C), drivers from
    ##   {R2}\03_response\decoupling_drivers\selected\best_scale\decoupling_drivers_best.df
    ## a drought level (SPEI 2000-2024), b change of pre-season P; c Jul-Sep share of P, d LAI before 2000,
    ##   e tree cover before 2000; f mean GS LAI (% of mean) of each class, the 6 years with the largest area of
    ##   severe drought (SPEI12 < -1.5) shaded
    ## output: {R2}\00_overview\slides\Slide_Figure4.png / .pdf, Slide_Figure4_bins.csv, Slide_Figure4_ts.csv
    def __init__(self):
        super().__init__()
        self.drivers_dff = self.result2w + rf'03_response\decoupling_drivers\selected\best_scale\decoupling_drivers_best.df'
        self.panels = [('SPEI_post', 'SPEI 2000-2024', False, 'a', 'drought level'),   ## 2026-12-01: more negative to the left
                       ('dP_ant', 'Δ pre-season P (%)', True, 'b', 'pre-season water'),
                       ('summerP_share', 'Jul-Sep share of P', False, 'c', 'monsoon dependence'),
                       ('AI_pre', 'P/PET before 2000', False, 'd', 'water background'),   ## 2026-12-01: was LAI_pre
                       ('TRE_pre', 'tree cover before 2000 (%)', False, 'e', 'woody cover')]
        self.cls_colors = {'decoupled': '#4DAC26', 'resistant': '#E6AB02', 'coupled': '#A6611A'}
        self.n_bins = 8
        ## 2026-12-01: d by vegetation group (coupled % only): LAI_pre acts in opposite ways in perennial grass and
        ##   savanna, so the pooled bins hide it; False = old pooled panel d
        self.d_by_group = True   ## only used when panel d is LAI_pre
        self.show_f = False   ## 2026-12-01: panel f (class LAI through time) left out; True = old panel f
        self.d_groups = {'Grass perennial': ('#1B9E77', 6), 'Savanna': ('#D95F02', 6),
                         'Shrub': ('#BBBBBB', 4), 'Grass annual': ('#BBBBBB', 4), 'Forest': ('#BBBBBB', 4)}

    def panel_d_groups(self, ax, D, lab):
        ## coupled % in equal-count bins of LAI_pre within each vegetation group
        w_all = D['area_weight'].values
        rows = []
        for g, (col, nb) in self.d_groups.items():
            m0 = (D['group'].values == g) & np.isfinite(D['LAI_pre'].values)
            x = D['LAI_pre'].values[m0]
            w = w_all[m0]
            c = D['class'].values[m0] == 'coupled'
            q = np.unique(np.nanquantile(x, np.linspace(0, 1, nb + 1)))
            b = np.clip(np.digitize(x, q[1:-1]), 0, len(q) - 2)
            xs = [np.median(x[b == k]) for k in range(len(q) - 1)]
            ys = [np.sum(w[(b == k) & c]) / np.sum(w[b == k]) * 100 for k in range(len(q) - 1)]
            main = col != '#BBBBBB'
            ax.plot(xs, ys, color=col, lw=3.5 if main else 1.8, marker='o', ms=8 if main else 5, zorder=3 if main else 2)
            ax.text(xs[-1] + 0.04, ys[-1], g.replace('Grass ', ''), color=col if main else 'grey',
                    fontsize=15 if main else 12, va='center', fontweight='bold' if main else 'normal')
            rows += [[g, k, xs[k], ys[k], int((b == k).sum())] for k in range(len(xs))]
        ax.set_ylim(0, 40)
        ax.set_xlim(right=ax.get_xlim()[1] + 0.45)
        ax.set_xlabel(lab)
        ax.set_ylabel('coupled area (%)')
        pd.DataFrame(rows, columns=['group', 'bin', 'LAI_pre_median', 'coupled_%', 'n']).to_csv(
            self.outdir + 'Slide_Figure4_d_groups.csv', index=False)
        print(pd.DataFrame(rows, columns=['group', 'bin', 'LAI_pre_median', 'coupled_%', 'n']).round(2).to_string())

    def run(self):
        D = T.load_df(self.drivers_dff)
        D = D[D['class'].isin(list(self.cls_colors))]
        w = D['area_weight'].values
        cls = D['class'].values
        tot = {c: np.sum(w[cls == c]) / np.sum(w) * 100 for c in ['decoupled', 'coupled']}
        bins_rows = []
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(2, 3, figsize=(19, 10.5))
            plt.subplots_adjust(wspace=0.32, hspace=0.55)
            for ax, (v, lab, inv, L, head) in zip(axs.flat, self.panels):
                if v == 'LAI_pre' and self.d_by_group:
                    self.panel_d_groups(ax, D, lab)
                    ax.set_title(f'{L}  {head}, by type', loc='left', fontweight='bold')
                    ax.spines[['top', 'right']].set_visible(False)
                    continue
                x = D[v].values
                ok = np.isfinite(x)
                q = np.unique(np.nanquantile(x[ok], np.linspace(0, 1, self.n_bins + 1)))
                b = np.clip(np.digitize(x, q[1:-1]), 0, len(q) - 2)
                xs, ys = [], {c: [] for c in tot}
                for k in range(len(q) - 1):
                    m = ok & (b == k)
                    xs.append(np.median(x[m]))
                    for c in tot:
                        ys[c].append(np.sum(w[m & (cls == c)]) / np.sum(w[m]) * 100)
                    bins_rows.append([v, k, xs[-1], ys['decoupled'][-1], ys['coupled'][-1], int(m.sum())])
                for c in tot:
                    ax.plot(xs, ys[c], color=self.cls_colors[c], lw=3.5, marker='o', ms=8, label=c)
                    ax.axhline(tot[c], color=self.cls_colors[c], lw=1.2, ls=':')
                if inv:
                    ax.invert_xaxis()   ## drier / larger loss to the right in every panel
                ax.set_ylim(0, 70)
                ax.set_xlabel(lab)
                if L in 'ad':
                    ax.set_ylabel('area of the class (%)')
                ax.set_title(f'{L}  {head}', loc='left', fontweight='bold')
                ax.spines[['top', 'right']].set_visible(False)
            axs[0, 0].legend(frameon=False, loc='upper left', fontsize=17)
            ts, severe = {}, []
            if not self.show_f:
                axs[1, 2].axis('off')
            ## f: mean LAI of each class through time
            if self.show_f:
                ax = axs[1, 2]
                obj = Long_LAI_time_series('SNU', self.years[0], self.years[-1])
                df = obj.load()
                df = df[df['pix'].isin(set(D.index))].copy()
                df['class'] = D['class'].reindex(df['pix'].values).values
                ts = {}
                for c in self.cls_colors:
                    d = df[df['class'] == c]
                    ts[c] = pd.Series(obj.wmean(d, 'growing_LAI_rel', self.years), index=self.years)
                area = pd.read_csv(self.area_csv)
                area = area[(area['group'] == 'All') & (area['scale'] == 'SPEI12')].set_index('year')
                col = [c for c in area.columns if c.startswith('D2')][0]
                severe = area[col].reindex(self.years).nlargest(6).index.values
                for y in severe:
                    ax.axvspan(y - 0.5, y + 0.5, color='#F4A259', alpha=0.25, lw=0)
                for c in self.cls_colors:
                    ax.plot(ts[c].index, ts[c].values, color=self.cls_colors[c], lw=2.8, label=c)
                ax.axhline(0, color='grey', lw=0.8)
                ax.axvline(self.split, color='grey', lw=1.2, ls=':')
                ax.set_xlim(self.years[0], self.years[-1])
                ax.set_ylabel('LAI (%)')
                ax.set_title('f  leaf area through time', loc='left', fontweight='bold')
                ax.legend(frameon=False, fontsize=15, loc='upper left', ncol=3, handlelength=1.2, columnspacing=0.8)
                ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir + 'Slide_Figure4.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Slide_Figure4.pdf', bbox_inches='tight')
            plt.close()
        pd.DataFrame(bins_rows, columns=['driver', 'bin', 'median', 'decoupled_%', 'coupled_%', 'n']).to_csv(
            self.outdir + 'Slide_Figure4_bins.csv', index=False)
        if self.show_f:
            pd.DataFrame(ts).to_csv(self.outdir + 'Slide_Figure4_ts.csv')
            print('severe drought years (shaded):', sorted(severe))
        print('saved Slide_Figure4')


class Figure5(Slide_figure):
    ## 2026-11-30: persistent drought, 2000-2024: did the drought keep intensifying, and did LAI keep changing?
    ##   drought-affected pixels (definition C, best scale) <- decoupling_LAI_SPEI_trend_best.df
    ##   a map of the SPEI trend 2000-2024 (OLS of the GS SPEI at each pixel's best scale, p < 0.05):
    ##     drying / no trend / wetting
    ##   b map of the SNU GS LAI trend 2000-2024 (p < 0.05): greening / no trend / browning
    ##   c area % of each class by vegetation group: upper bar SPEI trend, lower bar LAI trend; right: area % of
    ##     the drought-affected area
    ## output: {R2}\00_overview\slides\Slide_Figure5.png / .pdf, Slide_Figure5_shares.csv
    def __init__(self):
        super().__init__()
        self.trend_dff = self.result2w + rf'03_response\decoupling_regions\best_scale\LAI_trend\decoupling_LAI_SPEI_trend_best.df'
        self.spei_names = ['drying', 'no trend', 'wetting']
        self.spei_cols = ['#B2182B', '#D9D9D9', '#2166AC']
        self.lai_names = ['greening', 'no trend', 'browning']
        self.lai_cols = ['#1B7837', '#D9D9D9', '#B35806']
        self.groups = ['All', 'Forest', 'Savanna', 'Shrub', 'Grass annual', 'Grass perennial']

    def class_map(self, fig, ax, D, col, names, cols, title, letter):
        import cartopy.crs as ccrs
        from matplotlib.colors import ListedColormap, BoundaryNorm
        import matplotlib.patches as mpatches
        code = pd.Series(range(3), index=names).reindex(D[col].values).values.astype(float)
        ax.imshow(self.pix_map(D.assign(code=code), 'code'), cmap=ListedColormap(cols),
                  norm=BoundaryNorm(np.arange(-0.5, 3), 3), extent=self.extent, transform=ccrs.PlateCarree(),
                  interpolation='nearest')
        self.map_axes(ax, title, letter)
        w = D['area_weight'].values
        share = {n: np.sum(w[D[col].values == n]) / np.sum(w) * 100 for n in names}
        ax.legend(handles=[mpatches.Patch(color=c, label=f'{n} {share[n]:.0f}%') for c, n in zip(cols, names)],
                  loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=self.map_fs,
                  handlelength=1.0, columnspacing=0.8)   ## 2026-11-30: 2 columns, the two map legends overlapped
        return share

    def run(self):
        import cartopy.crs as ccrs
        D = T.load_df(self.trend_dff)
        D['lai_cls'] = D['trend'].map({'increasing': 'greening', 'no trend': 'no trend', 'declining': 'browning'})
        w = D['area_weight'].values
        rows = []
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(22, 7.5))
            ## 2026-11-30: empty column between b and c, room for the group names of c
            gsp = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.45, 1.05], wspace=0.18)
            ax = fig.add_subplot(gsp[0, 0], projection=ccrs.PlateCarree())
            sh_s = self.class_map(fig, ax, D, 'SPEI_trend', self.spei_names, self.spei_cols,
                                  f'SPEI trend {self.split}-{self.years[-1]} (best scale)', 'a')
            ax = fig.add_subplot(gsp[0, 1], projection=ccrs.PlateCarree())
            sh_l = self.class_map(fig, ax, D, 'lai_cls', self.lai_names, self.lai_cols,
                                  f'LAI trend {self.split}-{self.years[-1]}', 'b')
            ## c: two bars per group, SPEI trend (upper) and LAI trend (lower)
            ax = fig.add_subplot(gsp[0, 3])
            y0 = np.arange(len(self.groups))[::-1] * 1.0
            for yy, g in zip(y0, self.groups):
                m = np.ones(len(D), bool) if g == 'All' else (D['group'].values == g)
                for dy, col, names, cols, var in [(0.2, 'SPEI_trend', self.spei_names, self.spei_cols, 'SPEI'),
                                                  (-0.2, 'lai_cls', self.lai_names, self.lai_cols, 'LAI')]:
                    left = 0.
                    for n, c in zip(names, cols):
                        v = np.sum(w[m & (D[col].values == n)]) / np.sum(w[m]) * 100
                        ax.barh(yy + dy, v, left=left, color=c, height=0.36, edgecolor='white', linewidth=0.5)
                        if v >= 8 and n != 'no trend':
                            ax.text(left + v / 2, yy + dy, f'{v:.0f}', ha='center', va='center', fontsize=13,
                                    color='white')
                        left += v
                        rows.append([g, var, n, v])
                    ax.text(-1.5, yy + dy, var, ha='right', va='center', fontsize=12, color='grey')
                ax.text(101.5, yy, f'{np.sum(w[m]) / np.sum(w) * 100:.0f}%', va='center', fontsize=14, color='grey')
            ax.text(101.5, y0[0] + 0.55, 'area', fontsize=13, color='grey')
            ax.set_yticks(y0)
            ax.set_yticklabels(self.groups, fontsize=17)
            ax.tick_params(axis='y', pad=42, length=0)
            ax.set_xlim(0, 100)
            ax.set_xlabel('Area of the group (%)')
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.set_title('by vegetation group', loc='left', fontsize=self.trend_fs)
            ax.text(-0.02, 1.02, 'c', transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom', ha='right')
            plt.savefig(self.outdir + 'Slide_Figure5.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Slide_Figure5.pdf', bbox_inches='tight')
            plt.close()
        out = pd.DataFrame(rows, columns=['group', 'variable', 'class', 'area_%_of_group'])
        out.to_csv(self.outdir + 'Slide_Figure5_shares.csv', index=False)
        print('SPEI trend (% of drought-affected area):', {k: round(v, 1) for k, v in sh_s.items()})
        print('LAI trend (% of drought-affected area):', {k: round(v, 1) for k, v in sh_l.items()})
        print(out.pivot_table(index=['group', 'variable'], columns='class', values='area_%_of_group').round(1))
        print('saved Slide_Figure5')


class Figure6(Figure5):
    ## 2026-12-01: what became of the decoupled and resistant areas after 2000?
    ##   drought-affected pixels (definition C, best scale) <- decoupling_LAI_SPEI_trend_best.df
    ##   a map: decoupled + resistant pixels coloured by their SNU GS LAI trend 2000-2024 (p < 0.05):
    ##     greening / no trend / browning (coupled and not-dry pixels left white)
    ##   b area % of greening / no trend / browning in each class, split by the SPEI trend 2000-2024
    ##     (no trend vs drying; wetting pixels, 3% of the area, left out of b)
    ##   c browning % of decoupled and resistant pixels by vegetation group
    ## output: {R2}\00_overview\slides\Slide_Figure6.png / .pdf, Slide_Figure6_shares.csv
    def __init__(self):
        super().__init__()
        self.cls_colors = {'decoupled': '#4DAC26', 'resistant': '#E6AB02', 'coupled': '#A6611A'}
        self.groups5 = ['Forest', 'Savanna', 'Shrub', 'Grass annual', 'Grass perennial']

    def share(self, D, m, col, val):
        w = D['area_weight'].values
        return np.sum(w[m & (D[col].values == val)]) / np.sum(w[m]) * 100 if m.any() else np.nan

    def run(self):
        import cartopy.crs as ccrs
        D = T.load_df(self.trend_dff)
        D['lai_cls'] = D['trend'].map({'increasing': 'greening', 'no trend': 'no trend', 'declining': 'browning'})
        cls = D['class'].values
        rows = []
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(22, 7.5))
            gsp = fig.add_gridspec(1, 5, width_ratios=[1, 0.22, 1.05, 0.3, 0.85], wspace=0.25)   ## 2026-12-01: spacer a | b
            ## a
            ax = fig.add_subplot(gsp[0, 0], projection=ccrs.PlateCarree())
            Dr = D[np.isin(cls, ['decoupled', 'resistant'])]
            self.class_map(fig, ax, Dr, 'lai_cls', self.lai_names, self.lai_cols,
                           f'decoupled + resistant: LAI trend {self.split}-{self.years[-1]}', 'a')
            ## b
            ax = fig.add_subplot(gsp[0, 2])
            yy = 0.
            yt, yl = [], []
            for c in ['decoupled', 'resistant', 'coupled']:
                for st in ['no trend', 'drying']:
                    m = (cls == c) & (D['SPEI_trend'].values == st)
                    left = 0.
                    for n, col in zip(self.lai_names, self.lai_cols):
                        v = self.share(D, m, 'lai_cls', n)
                        ax.barh(yy, v, left=left, color=col, height=0.75, edgecolor='white', linewidth=0.5)
                        if v >= 8 and n != 'no trend':
                            ax.text(left + v / 2, yy, f'{v:.0f}', ha='center', va='center', fontsize=15, color='white')
                        left += v
                        rows.append(['b', c, st, n, v])
                    ax.text(101.5, yy, f'n={int(m.sum())}', va='center', fontsize=12, color='grey')
                    yt.append(yy)
                    yl.append('SPEI no trend' if st == 'no trend' else 'SPEI drying')
                    yy -= 1
                ## class name above its two bars (2026-12-01: was left of the axis, ran into a)
                ax.text(0, yy + 2.55, c, color=self.cls_colors[c], fontsize=18, fontweight='bold', va='bottom', ha='left')
                yy -= 0.8
            ax.set_yticks(yt)
            ax.set_yticklabels(yl, fontsize=14)
            ax.tick_params(axis='y', length=0, pad=8)
            ax.set_xlim(0, 100)
            ax.set_xlabel('Area of the class (%)')
            ax.spines[['top', 'right', 'left']].set_visible(False)
            ax.set_title('LAI trend by class and SPEI trend', loc='left', fontsize=self.trend_fs)
            ax.text(-0.02, 1.02, 'b', transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom', ha='right')
            ## c
            ax = fig.add_subplot(gsp[0, 4])
            y0 = np.arange(len(self.groups5))[::-1] * 1.0
            for yy, g in zip(y0, self.groups5):
                for dy, c in [(0.2, 'decoupled'), (-0.2, 'resistant')]:
                    m = (cls == c) & (D['group'].values == g)
                    v = self.share(D, m, 'lai_cls', 'browning')
                    ax.barh(yy + dy, v, color=self.cls_colors[c], height=0.36)
                    ax.text(v + 1.5, yy + dy, f'{v:.0f}', va='center', fontsize=14)
                    rows.append(['c', c, g, 'browning', v])
            ax.set_yticks(y0)
            ax.set_yticklabels(self.groups5, fontsize=16)
            ax.tick_params(axis='y', length=0)
            ax.set_xlim(0, 100)
            ax.set_xlabel('browning (% of the class)')
            ax.spines[['top', 'right']].set_visible(False)
            import matplotlib.patches as mpatches
            ax.legend(handles=[mpatches.Patch(color=self.cls_colors[c], label=c) for c in ['decoupled', 'resistant']],
                      frameon=False, fontsize=15, loc='lower right')
            ax.set_title('browning within decoupled / resistant', loc='left', fontsize=self.trend_fs)
            ax.text(-0.02, 1.02, 'c', transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom', ha='right')
            plt.savefig(self.outdir + 'Slide_Figure6.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Slide_Figure6.pdf', bbox_inches='tight')
            plt.close()
        out = pd.DataFrame(rows, columns=['panel', 'class', 'split', 'lai_class', 'area_%'])
        out.to_csv(self.outdir + 'Slide_Figure6_shares.csv', index=False)
        print(out.round(1).to_string())
        print('saved Slide_Figure6')


class Figure7(Slide_figure):
    ## 2026-12-01: carbon side of the drought-affected area: GCB2026 inversion NEE, in the style of
    ##   signal_time_series panel d (2026-12-01, 2nd version: median + IQR after 2000 instead of every member;
    ##   all members are in the SI, cams_inversion_processing.py Fig_GCB_NEE_all_members_drought-affected)
    ##   <- {R2}\04_water_carbon\GCB_inversions\drought_affected\GCB_NEE_members_drought-affected.csv
    ##      (GCB_inversions_drought: each 1 deg cell weighted by its drought-affected area)
    ## lines: GCB median and IQR of the members (years with >= 5 members, 2001-2024); CAMS and CarboScope (the two
    ##   members starting before 1982) thin, with trends over the whole record (dotted), 1982-1999 (dashed),
    ##   2000-2024 (solid); text: member agreement on the 2001-2024 trend (members covering >= 90% of the years)
    ## output: {R2}\00_overview\slides\Slide_Figure7.png / .pdf, Slide_Figure7_series.csv
    def __init__(self):
        super().__init__()
        self.nee_csv = self.result2w + rf'04_water_carbon\GCB_inversions\drought_affected\GCB_NEE_members_drought-affected.csv'
        self.min_members = 5
        self.trend_period = (2001, 2024)
        self.style = {'GCB median': '#1B7837', 'CAMS': '#6A3D9A', 'CarboScope': '#E08A1E'}
        self.keys = {'CAMS': 'cams_insitu', 'CarboScope': 'carboscope'}
        self.rc = {'font.size': 17, 'axes.titlesize': 18, 'axes.labelsize': 18, 'xtick.labelsize': 16,
                   'ytick.labelsize': 16, 'legend.fontsize': 16}

    def p_text(self, p):
        return f'p = {p:.2g}' if p >= 0.001 else f'p = {p:.1e}'

    def trend_lines(self, y):
        from scipy import stats
        y = y.dropna()
        yrs = y.index.values.astype(int)
        out = []
        for t0, t1, ls in [(yrs[0], yrs[-1], ':'), (yrs[0], 1999, '--'), (2000, yrs[-1], '-')]:
            m = (yrs >= t0) & (yrs <= t1)
            if m.sum() < 8 or (ls != ':' and yrs[0] >= 2000):
                continue
            sl, ic, _, p, _ = stats.linregress(yrs[m], y.values[m])
            out.append((t0, t1, ls, sl, ic, p))
        return out

    def agreement(self, g):
        from scipy import stats
        t0, t1 = self.trend_period
        tr = []
        for m in g.columns:
            d = g.loc[t0:t1, m].dropna()
            if len(d) >= 0.9 * (t1 - t0 + 1):
                sl, _, _, p, _ = stats.linregress(d.index.values, d.values)
                tr.append((sl * 10, p))
        tr = np.array(tr)
        pos, sig = tr[:, 0] > 0, tr[:, 1] < 0.05
        return (f'GCB median: {int(pos.sum())}/{len(tr)} inversions covering {t0}-{t1} have a positive trend '
                f'({int((pos & sig).sum())} with p<0.05), member trends {tr[:, 0].min():+.0f} to {tr[:, 0].max():+.0f} Tg C/dec')

    def run(self):
        g = pd.read_csv(self.nee_csv, index_col=0)
        g.columns = [str(c).replace('\x00', '').strip() for c in g.columns]
        g = g.loc[1982:2024]
        n = g.notna().sum(axis=1)
        s = {'GCB median': g.median(axis=1).where(n >= self.min_members),
             'lo': g.quantile(0.25, axis=1).where(n >= self.min_members),
             'hi': g.quantile(0.75, axis=1).where(n >= self.min_members)}
        for name, key in self.keys.items():
            col = [c for c in g.columns if c.lower().replace('-', '_') == key]
            s[name] = g[col[0]] if col else pd.Series(dtype=float)
        text = []
        with plt.rc_context(self.rc):
            fig, ax = plt.subplots(figsize=(16, 5.5))
            for name in ['GCB median', 'CAMS', 'CarboScope']:
                y = s[name].dropna()
                col = self.style[name]
                ax.plot(y.index, y.values, color=col, lw=2.6 if name == 'GCB median' else 1.4, label=name)
                if name == 'GCB median':
                    ax.fill_between(y.index, s['lo'].reindex(y.index), s['hi'].reindex(y.index), color=col, alpha=0.2,
                                    lw=0)
                tl = self.trend_lines(y)
                for t0, t1, ls, sl, ic, p in tl:
                    xx = np.arange(t0, t1 + 1)
                    ax.plot(xx, sl * xx + ic, color=col, lw=2, ls=ls)
                if name == 'GCB median':
                    text.append((self.agreement(g), col))
                else:
                    text.append((name + ': ' + ' | '.join(f'{t0}-{t1} {sl * 10:+.1f} Tg C/dec ({self.p_text(p)})'
                                                          for t0, t1, ls, sl, ic, p in tl), col))
            for k, (t, col) in enumerate(text):
                ax.text(0.01, 0.04 + 0.1 * (len(text) - 1 - k), t, transform=ax.transAxes, fontsize=13, color=col,
                        va='bottom')
            ax.axhline(0, color='grey', lw=0.8)
            ax.axvline(2000, color='grey', lw=1.2, ls=':')
            ylo, yhi = ax.get_ylim()
            ax.set_ylim(ylo - 0.5 * (yhi - ylo), yhi)   ## room for the trend text
            ax.set_xlim(1982, 2024)
            ax.set_xlabel('Year')
            ax.set_ylabel('NEE, drought-affected area\n(Tg C / yr, + = release)')
            ax.legend(frameon=False, loc='upper left', ncol=3)
            ax.spines[['top', 'right']].set_visible(False)
            plt.tight_layout()
            plt.savefig(self.outdir + 'Slide_Figure7.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Slide_Figure7.pdf', bbox_inches='tight')
            plt.close()
        pd.DataFrame({k: v for k, v in s.items()}).to_csv(self.outdir + 'Slide_Figure7_series.csv')
        for t, _ in text:
            print(t)
        print('saved Slide_Figure7')


def main():
    # Figure1().run()   ## 2026-11-30: legend of the wet / dry classes in c, outside the bars (done)
    # Figure2().run()   ## 2026-11-30: 2 x 2; smaller dLAI distribution inset (done)
    # Figure5().run()   ## 2026-11-30: SPEI and LAI trends 2000-2024 of the drought-affected pixels, by group
    # Figure6().run()   ## 2026-12-01: what became of the decoupled and resistant areas
    Figure7().run()   ## 2026-12-01: NEE of the drought-affected area after 2000 (median)
    # Figure4().run()   ## 2026-11-30: drivers (2026-12-01: d by vegetation group) of decoupled / coupled shown as binned shares + class LAI series
    # Figure3().run()   ## 2026-11-28 (done)


if __name__ == '__main__':
    main()
