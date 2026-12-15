# coding='utf-8'
## Where are LAI and SPEI decoupled? Step 1: define the regions (2026-11-27)
## data   : SNU GS LAI (growing_LAI_rel, % of mean; pixels complete 1982-2024) and GS SPEI12 (SPEI_GS_1958_2024{WIN}.df)
## states : mean SPEI12 of each period (1982-1999, 2000-2024): wet > 0.5, normal -0.5 to 0.5, dry < -0.5
## classes (pixels dry after 2000 only, i.e. mean SPEI12 2000-2024 < -0.5):
##   decoupled  : dLAI > 0, p < 0.05   (dry after 2000, LAI higher than before)
##   coupled    : dLAI < 0, p < 0.05   (dry after 2000, LAI lower)
##   resistant  : dLAI not significant
##   not dry    : mean SPEI12 2000-2024 >= -0.5 (background, not analysed further)
##   dLAI = mean 2000-2024 - mean 1982-1999 of LAI (% of mean); p of Welch t test (unequal variances)
##   (the size of the SPEI drop is not a condition; it is kept in the table for later steps)
## output : {R2}\03_response\decoupling_regions\
##   decoupling_regions_{scale}.df     per pixel: lon, lat, group, SPEI pre / post / state, dLAI, p, class
##   decoupling_regions_area_{scale}.csv   area % of each class per group
##   decoupling_transition_{scale}.csv     area % of the pre -> post SPEI state transitions (All)
##   Fig_decoupling_regions_{scale}        map of the classes, transition matrix, area % by group
from Time_series_plotting import *


class Decoupling_regions(Long_LAI_time_series):
    def __init__(self):
        super().__init__('SNU', 1982, 2024)
        self.outdir = self.result2w + rf'03_response\decoupling_regions\\'
        T.mk_dir(self.outdir, force=True)
        self.spei_dff = result_root + rf'\Dataframe\SPEI_long_term\SPEI_GS_1958_2024{WIN}.df'
        self.scale = 'SPEI12'
        self.years = np.arange(1982, 2025)
        self.split = 2000
        self.wet_thr, self.dry_thr = 0.5, -0.5
        self.alpha = 0.05
        self.class_names = ['decoupled', 'coupled', 'resistant', 'not dry']
        self.class_labels = ['decoupled: dry after 2000, LAI up', 'coupled: dry after 2000, LAI down',
                             'resistant: dry after 2000, LAI no change', 'not dry after 2000']
        self.class_colors = ['#4DAC26', '#A6611A', '#E6AB02', '#D9D9D9']
        self.states = ['wet', 'normal', 'dry']
        self.groups = ['All', 'Forest', 'Shrub annual', 'Shrub perennial', 'Grass annual', 'Grass perennial', 'Savanna']

    def run(self):
        info, lai, spei = self.load_arrays()
        df = self.classify(info, lai, spei)
        self.area_table(df)
        trans = self.transition(df)
        self.figure(df, trans)

    def load_arrays(self):
        ## pixel x year arrays of GS LAI (% of mean) and GS SPEI, pixels complete 1982-2024
        df = self.load()
        sp = T.load_df(self.spei_dff)
        sp = sp[(sp['year'] >= self.years[0]) & (sp['year'] <= self.years[-1])]
        col = f'growing_{self.scale}'
        df = df.merge(sp[['pix', 'year', col]], on=['pix', 'year'], how='inner')
        info = df.groupby('pix')[['lon', 'lat', 'area_weight', 'landcover_type']].first()
        lai = df.pivot_table(index='pix', columns='year', values='growing_LAI_rel').reindex(
            index=info.index, columns=self.years).values
        spei = df.pivot_table(index='pix', columns='year', values=col).reindex(index=info.index, columns=self.years).values
        ok = np.isfinite(lai).all(axis=1) & np.isfinite(spei).all(axis=1)
        print(f'pixels with LAI and {self.scale} in every year {self.years[0]}-{self.years[-1]}: {int(ok.sum())} of {len(ok)}')
        return info[ok], lai[ok], spei[ok]

    def state(self, v):
        return np.where(v > self.wet_thr, 'wet', np.where(v < self.dry_thr, 'dry', 'normal'))

    def classify(self, info, lai, spei):
        pre, post = self.years < self.split, self.years >= self.split
        s_pre, s_post = spei[:, pre].mean(axis=1), spei[:, post].mean(axis=1)
        d_lai = lai[:, post].mean(axis=1) - lai[:, pre].mean(axis=1)
        p_lai = stats.ttest_ind(lai[:, post], lai[:, pre], axis=1, equal_var=False).pvalue
        dry = s_post < self.dry_thr
        cls = np.where(~dry, 'not dry',
                       np.where((d_lai > 0) & (p_lai < self.alpha), 'decoupled',
                                np.where((d_lai < 0) & (p_lai < self.alpha), 'coupled', 'resistant')))
        df = info.copy()
        masks = self.group_masks(info)
        df['group'] = ''
        for g in self.groups[1:]:
            if g in masks:
                df.loc[masks[g], 'group'] = g
        df['SPEI_pre'], df['SPEI_post'] = s_pre, s_post
        df['dSPEI'] = s_post - s_pre
        df['state_pre'], df['state_post'] = self.state(s_pre), self.state(s_post)
        df['dLAI'], df['dLAI_p'] = d_lai, p_lai
        df['class'] = cls
        T.save_df(df, self.outdir + f'decoupling_regions_{self.scale}.df')
        return df

    def area_table(self, df):
        w = df['area_weight'].values
        rows = []
        masks = self.group_masks(df)
        for g in self.groups:
            m = masks[g] if g in masks else np.ones(len(df), bool)
            row = [g, int(m.sum())]
            for c in self.class_names:
                row.append(np.sum(w[m & (df['class'].values == c)]) / np.sum(w[m]) * 100)
            dry = m & (df['class'].values != 'not dry')
            for c in self.class_names[:3]:   ## share among the pixels dry after 2000
                row.append(np.sum(w[dry & (df['class'].values == c)]) / np.sum(w[dry]) * 100 if dry.any() else np.nan)
            rows.append(row)
        tab = pd.DataFrame(rows, columns=['group', 'n_pix'] + [f'{c}_%' for c in self.class_names] +
                                         [f'{c}_%_of_dry' for c in self.class_names[:3]])
        tab.to_csv(self.outdir + f'decoupling_regions_area_{self.scale}.csv', index=False)
        print(tab.round(1).to_string())
        return tab

    def transition(self, df):
        ## area % of each pre -> post SPEI state (All pixels)
        w = df['area_weight'].values
        mat = pd.DataFrame(0., index=self.states, columns=self.states)
        for a in self.states:
            for b in self.states:
                sel = (df['state_pre'].values == a) & (df['state_post'].values == b)
                mat.loc[a, b] = np.sum(w[sel]) / np.sum(w) * 100
        mat.index.name = 'pre (1982-1999)'
        mat.to_csv(self.outdir + f'decoupling_transition_{self.scale}.csv')
        print('SPEI state transition (area %), rows 1982-1999, columns 2000-2024:')
        print(mat.round(1).to_string())
        return mat

    def figure(self, df, trans):
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        import matplotlib.patches as mpatches
        import matplotlib.ticker as mticker
        from matplotlib.colors import ListedColormap, BoundaryNorm
        font = {'font.size': 22, 'axes.titlesize': 24, 'axes.labelsize': 22, 'xtick.labelsize': 20, 'ytick.labelsize': 20}
        tab = pd.read_csv(self.outdir + f'decoupling_regions_area_{self.scale}.csv').set_index('group')
        with plt.rc_context(font):
            fig = plt.figure(figsize=(20, 15))
            ## a: map of the classes
            k = pd.Series(range(len(self.class_names)), index=self.class_names).loc[df['class'].values].values.astype(float)
            arr = np.full((468, 449), np.nan)
            arr[np.array([p[0] for p in df.index]), np.array([p[1] for p in df.index])] = k
            ax = fig.add_axes([0.0, 0.40, 0.55, 0.56], projection=ccrs.PlateCarree())
            ax.imshow(arr, cmap=ListedColormap(self.class_colors),
                      norm=BoundaryNorm(np.arange(-0.5, len(self.class_names)), len(self.class_names)),
                      extent=[-124.529, -102.079, 25.579, 48.979], transform=ccrs.PlateCarree(), interpolation='nearest')
            ax.add_feature(cfeature.STATES, linewidth=0.3)
            ax.add_feature(cfeature.LAND, facecolor='none', edgecolor='black', linewidth=0.4)
            ax.plot([-125, -105, -105, -125, -125], [30, 30, 45, 45, 30], color='k', lw=1.5, transform=ccrs.PlateCarree())
            ax.set_extent([-125, -102, 28, 49], crs=ccrs.PlateCarree())
            gl = ax.gridlines(draw_labels=True, linewidth=0)
            gl.top_labels = False
            gl.right_labels = False
            gl.xlocator = mticker.FixedLocator(range(-120, -100, 10))
            gl.ylocator = mticker.FixedLocator(range(30, 50, 5))
            ax.set_title(f'a  {self.scale}: dry after 2000 = mean 2000-2024 < {self.dry_thr}; '
                         f'LAI change p < {self.alpha}', loc='left', fontsize=20)
            ## b: SPEI state transition matrix
            ax = fig.add_axes([0.64, 0.52, 0.30, 0.36])
            v = trans.values
            ax.imshow(v, cmap='Oranges', vmin=0, vmax=max(v.max(), 1))
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f'{v[i, j]:.1f}', ha='center', va='center', fontsize=22,
                            color='white' if v[i, j] > v.max() * 0.6 else 'black')
            ax.set_xticks(range(3))
            ax.set_xticklabels(self.states)
            ax.set_yticks(range(3))
            ax.set_yticklabels(self.states)
            ax.set_xlabel(f'2000-2024 mean {self.scale}')
            ax.set_ylabel(f'1982-1999 mean {self.scale}')
            ax.set_title('b  state change (area %)', loc='left', fontsize=20)
            ## c: area % by group
            ax = fig.add_axes([0.20, 0.06, 0.62, 0.28])
            t = tab.reindex(self.groups)
            y = np.arange(len(t))[::-1]
            left = np.zeros(len(t))
            for c, col in zip(self.class_names, self.class_colors):
                vv = t[f'{c}_%'].values
                ax.barh(y, vv, left=left, color=col, height=0.72, edgecolor='white', linewidth=0.5)
                for yy, l0, x in zip(y, left, vv):
                    if x >= 7:
                        ax.text(l0 + x / 2, yy, f'{x:.0f}', ha='center', va='center', fontsize=18,
                                color='black' if c in ['not dry', 'resistant'] else 'white')
                left += vv
            ax.set_yticks(y)
            ax.set_yticklabels(list(t.index))
            ax.set_xlim(0, 100)
            ax.set_xlabel('Area (%)')
            ax.set_title('c', loc='left', fontsize=20, fontweight='bold')
            ax.spines[['top', 'right']].set_visible(False)
            handles = [mpatches.Patch(color=c, label=n) for c, n in zip(self.class_colors, self.class_labels)]
            fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.11),
                       fontsize=20)
            plt.savefig(self.outdir + f'Fig_decoupling_regions_{self.scale}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_decoupling_regions_{self.scale}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', f'Fig_decoupling_regions_{self.scale}')


class Decoupling_LAI_trend(Decoupling_regions):
    ## 2026-11-28: within the three classes of decoupling_regions (which already compare the level 1982-1999 vs
    ##   2000-2024), is LAI still changing during the drought period? per pixel OLS of GS LAI (% of mean) on year,
    ##   2000-2024: increasing (slope > 0, p < 0.05), declining (slope < 0, p < 0.05), no trend (p >= 0.05)
    ## checks (csv only): sign only (slope > 0 / <= 0); end in 2022 (2023 was an exceptionally wet year)
    ## output : {R2}\03_response\decoupling_regions\LAI_trend\
    ##   decoupling_LAI_trend_{scale}.df          per pixel: class, slope (% per decade), p, trend; same for 2000-2022
    ##   decoupling_LAI_trend_area_{scale}.csv    area % increasing / no trend / declining per class (3 versions)
    ##   Fig_decoupling_LAI_trend_{scale}         a-c map of the 2000-2024 trend in each class, d area % per class
    ##   decoupling_LAI_trend_veg_{scale}.csv     2026-11-28: the same per vegetation group x class (3 versions), n, median slope
    ##   Fig_decoupling_LAI_trend_veg_{scale}     2026-11-28: a-c one panel per class, bars per vegetation group (p < 0.05);
    ##                                            groups with fewer than self.min_n pixels are pale and marked with n
    def __init__(self):
        super().__init__()
        self.regions_dff = self.outdir + f'decoupling_regions_{self.scale}.df'
        self.outdir = self.outdir + rf'LAI_trend\\'
        T.mk_dir(self.outdir, force=True)
        self.dry_classes = ['decoupled', 'resistant', 'coupled']
        self.trend_names = ['increasing', 'no trend', 'declining']
        self.trend_colors = ['#1B7837', '#BDBDBD', '#B35806']
        self.check_end = 2022
        self.min_n = 100   ## vegetation group x class cells with fewer pixels are shown pale

    def run(self):
        info, lai, spei = self.load_arrays()
        reg = T.load_df(self.regions_dff)
        keep = reg.reindex(info.index)['class'].isin(self.dry_classes).values
        info, lai = info[keep], lai[keep]
        df = reg.reindex(info.index)[['lon', 'lat', 'area_weight', 'landcover_type', 'group', 'class', 'dLAI']].copy()
        for tag, end in [('', self.years[-1]), (f'_{self.check_end}', self.check_end)]:
            m = (self.years >= self.split) & (self.years <= end)
            b, p = self.seg_trend(lai[:, m], self.years[m].astype(float))
            df[f'slope{tag}'], df[f'p{tag}'] = b * 10, p
            df[f'trend{tag}'] = np.where(p >= self.alpha, 'no trend', np.where(b > 0, 'increasing', 'declining'))
        df['trend_sign'] = np.where(df['slope'] > 0, 'increasing', 'declining')
        T.save_df(df, self.outdir + f'decoupling_LAI_trend_{self.scale}.df')
        tab = self.area_table(df)
        self.figure(df, tab)
        self.veg_figure(self.veg_table(df))   ## 2026-11-28

    def seg_trend(self, y, years):
        ## OLS slope (per year) and two-sided p of every row of y on years
        x = years - years.mean()
        sxx = np.sum(x ** 2)
        b = (y - y.mean(axis=1)[:, None]) @ x / sxx
        res = y - y.mean(axis=1)[:, None] - b[:, None] * x[None, :]
        se = np.sqrt(np.sum(res ** 2, axis=1) / (len(years) - 2) / sxx)
        return b, 2 * stats.t.sf(np.abs(b / se), len(years) - 2)

    def area_table(self, df):
        w = df['area_weight'].values
        rows = []
        for version, col in [(f'{self.split}-{self.years[-1]}, p < {self.alpha}', 'trend'),
                             (f'{self.split}-{self.years[-1]}, sign only', 'trend_sign'),
                             (f'{self.split}-{self.check_end}, p < {self.alpha}', f'trend_{self.check_end}')]:
            for c in self.dry_classes:
                m = df['class'].values == c
                slope = df[f'slope_{self.check_end}' if col == f'trend_{self.check_end}' else 'slope'].values
                row = [version, c, int(m.sum()), np.median(slope[m])]
                for t in self.trend_names:
                    row.append(np.sum(w[m & (df[col].values == t)]) / np.sum(w[m]) * 100)
                rows.append(row)
        tab = pd.DataFrame(rows, columns=['version', 'class', 'n_pix', 'median_slope_%_per_decade'] +
                                         [f'{t}_%' for t in self.trend_names])
        tab.to_csv(self.outdir + f'decoupling_LAI_trend_area_{self.scale}.csv', index=False)
        print(tab.round(1).to_string())
        return tab

    def figure(self, df, tab):
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        import matplotlib.patches as mpatches
        import matplotlib.ticker as mticker
        from matplotlib.colors import ListedColormap, BoundaryNorm
        font = {'font.size': 22, 'axes.titlesize': 24, 'axes.labelsize': 22, 'xtick.labelsize': 20, 'ytick.labelsize': 20}
        rows = np.array([p[0] for p in df.index])
        cols = np.array([p[1] for p in df.index])
        with plt.rc_context(font):
            fig = plt.figure(figsize=(26, 17))
            ## a-c: 2000-2024 trend of the pixels of each class (other dry pixels in pale grey)
            for kk, c in enumerate(self.dry_classes):
                arr = np.full((468, 449), np.nan)
                arr[rows, cols] = 3   ## other classes
                m = df['class'].values == c
                arr[rows[m], cols[m]] = pd.Series(range(3), index=self.trend_names).loc[df['trend'].values[m]].values
                ax = fig.add_axes([0.0 + kk * 0.33, 0.40, 0.32, 0.55], projection=ccrs.PlateCarree())
                ax.imshow(arr, cmap=ListedColormap(self.trend_colors + ['#F4F4F4']), norm=BoundaryNorm(np.arange(-0.5, 4), 4),
                          extent=[-124.529, -102.079, 25.579, 48.979], transform=ccrs.PlateCarree(), interpolation='nearest')
                ax.add_feature(cfeature.STATES, linewidth=0.3)
                ax.add_feature(cfeature.LAND, facecolor='none', edgecolor='black', linewidth=0.4)
                ax.plot([-125, -105, -105, -125, -125], [30, 30, 45, 45, 30], color='k', lw=1.5,
                        transform=ccrs.PlateCarree())
                ax.set_extent([-125, -102, 28, 49], crs=ccrs.PlateCarree())
                gl = ax.gridlines(draw_labels=True, linewidth=0)
                gl.top_labels = False
                gl.right_labels = False
                gl.left_labels = kk == 0
                gl.xlocator = mticker.FixedLocator(range(-120, -100, 10))
                gl.ylocator = mticker.FixedLocator(range(30, 50, 5))
                ax.set_title(f'{"abc"[kk]}  {c}', loc='left', fontweight='bold')
            ## d: area % per class
            ax = fig.add_axes([0.22, 0.06, 0.56, 0.25])
            t = tab[tab['version'] == f'{self.split}-{self.years[-1]}, p < {self.alpha}'].set_index('class').reindex(
                self.dry_classes)
            y = np.arange(len(t))[::-1]
            left = np.zeros(len(t))
            for name, col in zip(self.trend_names, self.trend_colors):
                vv = t[f'{name}_%'].values
                ax.barh(y, vv, left=left, color=col, height=0.7, edgecolor='white', linewidth=0.5)
                for yy, l0, x in zip(y, left, vv):
                    if x >= 5:
                        ax.text(l0 + x / 2, yy, f'{x:.0f}', ha='center', va='center', fontsize=20,
                                color='black' if name == 'no trend' else 'white')
                left += vv
            for yy, sl in zip(y, t['median_slope_%_per_decade'].values):
                ax.text(101, yy, f'median {sl:+.1f} %/decade', va='center', fontsize=18)
            ax.set_yticks(y)
            ax.set_yticklabels(list(t.index))
            ax.set_xlim(0, 100)
            ax.set_xlabel('Area (%)')
            ax.set_title(f'd  LAI trend {self.split}-{self.years[-1]} (p < {self.alpha})', loc='left', fontweight='bold')
            ax.spines[['top', 'right']].set_visible(False)
            handles = [mpatches.Patch(color=c, label=n) for c, n in zip(self.trend_colors, self.trend_names)]
            handles.append(mpatches.Patch(color='#F4F4F4', label='other classes'))
            fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06),
                       fontsize=20)
            plt.savefig(self.outdir + f'Fig_decoupling_LAI_trend_{self.scale}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_decoupling_LAI_trend_{self.scale}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', f'Fig_decoupling_LAI_trend_{self.scale}')

    def veg_table(self, df):
        ## area % increasing / no trend / declining per vegetation group x class, 3 versions
        w = df['area_weight'].values
        rows = []
        for version, col, scol in [(f'{self.split}-{self.years[-1]}, p < {self.alpha}', 'trend', 'slope'),
                                   (f'{self.split}-{self.years[-1]}, sign only', 'trend_sign', 'slope'),
                                   (f'{self.split}-{self.check_end}, p < {self.alpha}', f'trend_{self.check_end}',
                                    f'slope_{self.check_end}')]:
            for g in self.groups[1:]:
                for c in self.dry_classes:
                    m = (df['group'].values == g) & (df['class'].values == c)
                    if m.sum() == 0:
                        continue
                    row = [version, g, c, int(m.sum()), np.median(df[scol].values[m])]
                    for t in self.trend_names:
                        row.append(np.sum(w[m & (df[col].values == t)]) / np.sum(w[m]) * 100)
                    rows.append(row)
        tab = pd.DataFrame(rows, columns=['version', 'group', 'class', 'n_pix', 'median_slope_%_per_decade'] +
                                         [f'{t}_%' for t in self.trend_names])
        tab.to_csv(self.outdir + f'decoupling_LAI_trend_veg_{self.scale}.csv', index=False)
        print(tab[tab['version'] == tab['version'].iloc[0]].round(1).to_string())
        return tab

    def veg_figure(self, tab):
        import matplotlib.patches as mpatches
        font = {'font.size': 22, 'axes.titlesize': 24, 'axes.labelsize': 22, 'xtick.labelsize': 20, 'ytick.labelsize': 20}
        t_all = tab[tab['version'] == f'{self.split}-{self.years[-1]}, p < {self.alpha}']
        with plt.rc_context(font):
            fig, axs = plt.subplots(1, 3, figsize=(27, 9), sharey=True)
            for kk, (ax, c) in enumerate(zip(axs, self.dry_classes)):
                t = t_all[t_all['class'] == c].set_index('group').reindex(self.groups[1:])
                y = np.arange(len(t))[::-1]
                left = np.zeros(len(t))
                small = (t['n_pix'].fillna(0).values < self.min_n)
                for name, col in zip(self.trend_names, self.trend_colors):
                    vv = t[f'{name}_%'].fillna(0).values
                    for yy, l0, x, sm in zip(y, left, vv, small):
                        ax.barh(yy, x, left=l0, color=col, height=0.7, edgecolor='white', linewidth=0.5,
                                alpha=0.35 if sm else 1)
                        if x >= 8 and not sm:
                            ax.text(l0 + x / 2, yy, f'{x:.0f}', ha='center', va='center', fontsize=18,
                                    color='black' if name == 'no trend' else 'white')
                    left += vv
                for yy, sl, n, sm in zip(y, t['median_slope_%_per_decade'].values, t['n_pix'].fillna(0).values, small):
                    txt = f'n = {int(n)}' if sm else f'{sl:+.1f}'
                    ax.text(102, yy, txt, va='center', fontsize=18, color='grey' if sm else 'black')
                ax.set_yticks(y)
                ax.set_yticklabels(list(t.index))
                ax.set_xlim(0, 100)
                ax.set_xlabel('Area (%)')
                ax.set_title(f'{"abc"[kk]}  {c}', loc='left', fontweight='bold')
                ax.spines[['top', 'right']].set_visible(False)
            handles = [mpatches.Patch(color=c, label=n) for c, n in zip(self.trend_colors, self.trend_names)]
            fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.1), fontsize=20)
            fig.suptitle(f'LAI trend {self.split}-{self.years[-1]} (p < {self.alpha}) by vegetation group; '
                         f'right: median slope (% per decade)', x=0.05, ha='left', y=1.02, fontsize=22)
            plt.subplots_adjust(wspace=0.32)
            plt.savefig(self.outdir + f'Fig_decoupling_LAI_trend_veg_{self.scale}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_decoupling_LAI_trend_veg_{self.scale}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', f'Fig_decoupling_LAI_trend_veg_{self.scale}')


class Decoupling_regions_best(Decoupling_regions):
    ## 2026-11-28: main version of the decoupling regions. Each pixel uses its own best SPEI scale (slides.Figure3:
    ##   the scale 03 / 06 / 12 / 24 / 36 / 48 with the largest r between detrended GS LAI and detrended GS SPEI,
    ##   1982-2024) instead of SPEI12 everywhere
    ## classes: dry after 2000 (2026-11-28, definition C) = mean best-scale SPEI 2000-2024 < -0.5 and SPEI lower than
    ##   1982-1999 (Welch t test, p < 0.05); then dLAI Welch p < 0.05: decoupled (up) / coupled (down) / resistant
    ##   plus 'no response': r <= 0 at every scale (no best scale), a class of its own (dark grey)
    ## vegetation: 5 groups (Forest, Shrub = annual + perennial, Grass annual, Grass perennial, Savanna)
    ## SPEI levels (2026-11-28, was dSPEI, then cumulative): the shares of decoupled / resistant / coupled in each
    ##   interval of the mean best-scale SPEI 2000-2024: -0.5 to -1, -1 to -1.5, -1.5 to -2, < -2 (as the columns of e)
    ## output : {R2}\03_response\decoupling_regions\best_scale\
    ##   decoupling_regions_best.df             per pixel: group, best scale, r, SPEI pre / post, dSPEI, dLAI, p, class,
    ##                                          class_SPEI12
    ##   decoupling_regions_area_best.csv       area % of each class per group (All + 5)
    ##   decoupling_SPEI_tiers_best.csv         shares of the 3 dry classes per SPEI 2000-24 interval, per group
    ##   decoupling_best_vs_SPEI12.csv          area % cross table, SPEI12 class (rows) x best-scale class (columns)
    ##   decoupling_transition_best.csv         2026-11-28: area % of 1982-1999 state (wet / normal / dry) x 2000-2024
    ##                                          state (normal, -0.5 to -1, -1 to -1.5, -1.5 to -2, < -2), best-scale SPEI
    ##   Fig_decoupling_regions_best            a class map, b vegetation map, c area % by group, d heat map of the
    ##                                          decoupled % of each group's dry pixels per SPEI interval,
    ##                                          e state change matrix
    def __init__(self):
        super().__init__()
        self.best_dff = self.result2w + rf'03_response\best_scale\best_scale_LAI_detrended.df'
        self.outdir = self.outdir + rf'best_scale\\'
        T.mk_dir(self.outdir, force=True)
        self.scale = 'best'
        self.scales = ['SPEI03', 'SPEI06', 'SPEI12', 'SPEI24', 'SPEI36', 'SPEI48']
        self.dry_classes = ['decoupled', 'resistant', 'coupled']
        self.class_names = ['decoupled', 'resistant', 'coupled', 'not dry', 'no response']
        self.class_labels = ['decoupled: dry, LAI up', 'resistant: dry, LAI no change', 'coupled: dry, LAI down',
                             'not (significantly) drier after 2000', 'no response (r ≤ 0 at every scale)']
        ## 2026-12-01: names shown on the figures (class values in the df stay decoupled / resistant / coupled)
        self.class_labels = ['Decoupled', 'Resistant',   ## 2026-12-03: class terms, explained on the slides
                             'Coupled', 'not (significantly) drier after 2000',
                             'no response (r ≤ 0 at every scale)']
        self.class_colors = ['#4DAC26', '#B8E186', '#A6611A', '#D9D9D9', '#737373']   ## 2026-12-05: resistant light green (was #E6AB02)
        self.groups5 = ['Forest', 'Shrub', 'Grass annual', 'Grass perennial', 'Savanna']
        self.veg_colors = ['#1B7837', '#8C510A', '#FDD835', '#9CCC65', '#E08E45']
        self.groups = ['All'] + self.groups5
        ## 2026-11-28: intervals of the mean best-scale SPEI 2000-2024, the same dry levels as the columns of e
        self.tiers = [('-0.5 to -1', '-0.5\n~-1'), ('-1 to -1.5', '-1\n~-1.5'), ('-1.5 to -2', '-1.5\n~-2'),
                      ('< -2', '<-2')]
        self.min_n_tier = 100   ## 2026-11-28: tiers with fewer dry pixels are pale in d, labelled with n

    def run(self):
        info, lai, spei = self.load_best()
        df = self.classify_best(info, lai, spei)
        self.area_table_best(df)
        tiers = self.tier_table(df)
        self.compare_SPEI12(df)
        trans = self.transition_best(df)
        self.figure_best(df, tiers, trans)

    def load_best(self):
        ## GS LAI (% of mean) and, per pixel, the GS SPEI of its best scale; 'no response' pixels keep NaN SPEI
        bs = T.load_df(self.best_dff)
        info = bs[['lon', 'lat', 'area_weight', 'landcover_type', 'group5', 'best_scale', 'r_max', 'p_max']].copy()
        info = info.rename(columns={'group5': 'group'})
        info['class_SPEI12'] = bs['class'].values
        df = self.load()
        lai = df.pivot_table(index='pix', columns='year', values='growing_LAI_rel').reindex(
            index=info.index, columns=self.years).values
        del df
        sp = T.load_df(self.spei_dff)
        sp = sp[(sp['year'] >= self.years[0]) & (sp['year'] <= self.years[-1]) & sp['pix'].isin(set(info.index))]
        spei = np.full(lai.shape, np.nan)
        for sc in self.scales:
            m = (info['best_scale'] == sc).values
            if m.any():
                spei[m] = sp.pivot_table(index='pix', columns='year', values=f'growing_{sc}').reindex(
                    index=info.index[m], columns=self.years).values
        del sp
        no_resp = (info['best_scale'] == 'no positive r').values
        ok = np.isfinite(lai).all(axis=1) & (np.isfinite(spei).all(axis=1) | no_resp)
        print(f'pixels: {int(ok.sum())} of {len(ok)} | no response: {int((ok & no_resp).sum())}')
        return info[ok], lai[ok], spei[ok]

    def classify_best(self, info, lai, spei):
        pre, post = self.years < self.split, self.years >= self.split
        no_resp = (info['best_scale'] == 'no positive r').values
        s_pre, s_post = np.full(len(info), np.nan), np.full(len(info), np.nan)
        s_pre[~no_resp] = spei[~no_resp][:, pre].mean(axis=1)
        s_post[~no_resp] = spei[~no_resp][:, post].mean(axis=1)
        d_lai = lai[:, post].mean(axis=1) - lai[:, pre].mean(axis=1)
        p_lai = stats.ttest_ind(lai[:, post], lai[:, pre], axis=1, equal_var=False).pvalue
        ## 2026-11-28 (definition C): dry = mean SPEI 2000-2024 < -0.5 AND SPEI lower after 2000 (Welch t test,
        ##   p < 0.05), the same test as dLAI; A (SPEI post < -0.5 only) and B (+ dSPEI < -0.5) in check_dry_definition.py
        p_spei = np.full(len(info), np.nan)
        p_spei[~no_resp] = stats.ttest_ind(spei[~no_resp][:, post], spei[~no_resp][:, pre], axis=1,
                                           equal_var=False).pvalue
        dry = (s_post < self.dry_thr) & (s_post - s_pre < 0) & (p_spei < self.alpha)
        cls = np.where(no_resp, 'no response', np.where(~dry, 'not dry',
                       np.where((d_lai > 0) & (p_lai < self.alpha), 'decoupled',
                                np.where((d_lai < 0) & (p_lai < self.alpha), 'coupled', 'resistant'))))
        df = info.copy()
        df['SPEI_pre'], df['SPEI_post'] = s_pre, s_post
        df['dSPEI'] = s_post - s_pre
        df['dSPEI_p'] = p_spei
        df['dLAI'], df['dLAI_p'] = d_lai, p_lai
        df['class'] = cls
        T.save_df(df, self.outdir + 'decoupling_regions_best.df')
        return df

    def gmask(self, df, g):
        return np.ones(len(df), bool) if g == 'All' else (df['group'].values == g)

    def area_table_best(self, df):
        w = df['area_weight'].values
        rows = []
        for g in self.groups:
            m = self.gmask(df, g)
            row = [g, int(m.sum())]
            row += [np.sum(w[m & (df['class'].values == c)]) / np.sum(w[m]) * 100 for c in self.class_names]
            dry = m & np.isin(df['class'].values, self.dry_classes)
            row += [np.sum(w[dry & (df['class'].values == c)]) / np.sum(w[dry]) * 100 if dry.any() else np.nan
                    for c in self.dry_classes]
            rows.append(row)
        tab = pd.DataFrame(rows, columns=['group', 'n_pix'] + [f'{c}_%' for c in self.class_names] +
                                         [f'{c}_%_of_dry' for c in self.dry_classes])
        tab.to_csv(self.outdir + 'decoupling_regions_area_best.csv', index=False)
        print(tab.round(1).to_string())
        return tab

    def tier_table(self, df):
        ## shares of the three dry classes in each interval of the mean best-scale SPEI 2000-2024 (2026-11-28)
        w = df['area_weight'].values
        dry = np.isin(df['class'].values, self.dry_classes)
        sp = df['SPEI_post'].values
        cond = {'-0.5 to -1': (sp < -0.5) & (sp >= -1), '-1 to -1.5': (sp < -1) & (sp >= -1.5),
                '-1.5 to -2': (sp < -1.5) & (sp >= -2), '< -2': sp < -2}
        rows = []
        for g in self.groups:
            gm = self.gmask(df, g) & (df['class'].values != 'no response')   ## area % of the group without 'no response'
            for tier, _ in self.tiers:
                m = gm & dry & cond[tier]
                row = [g, tier, int(m.sum()), np.sum(w[m]) / np.sum(w[gm]) * 100,
                       np.sum(w[m]) / np.sum(w[gm & dry]) * 100]   ## 2026-11-28: area % of the group's dry pixels
                row += [np.sum(w[m & (df['class'].values == c)]) / np.sum(w[m]) * 100 if m.any() else np.nan
                        for c in self.dry_classes]
                rows.append(row)
        tab = pd.DataFrame(rows, columns=['group', 'tier', 'n_pix', 'area_%_of_group', 'area_%_of_dry'] +
                                         [f'{c}_%' for c in self.dry_classes])
        tab.to_csv(self.outdir + 'decoupling_SPEI_tiers_best.csv', index=False)
        print(tab.round(1).to_string())
        return tab

    def transition_best(self, df):
        ## 2026-11-28: area % of the 1982-1999 state x the 2000-2024 state (finer dry levels), best-scale SPEI,
        ##   without the 'no response' pixels
        d = df[df['class'].values != 'no response']
        w = d['area_weight'].values
        pre = self.state(d['SPEI_pre'].values)
        sp = d['SPEI_post'].values
        ## 2026-11-28: no pixel is wet after 2000 (max 0.17), so the columns are normal and dry levels of 0.5 to < -2
        post = np.where(sp >= -0.5, 'normal', np.where(sp >= -1, '-0.5 to -1', np.where(sp >= -1.5, '-1 to -1.5',
                        np.where(sp >= -2, '-1.5 to -2', '< -2'))))
        cols = ['normal', '-0.5 to -1', '-1 to -1.5', '-1.5 to -2', '< -2']
        mat = pd.DataFrame(0., index=self.states, columns=cols)
        for a in self.states:
            for b in cols:
                mat.loc[a, b] = np.sum(w[(pre == a) & (post == b)]) / np.sum(w) * 100
        mat.index.name = 'pre (1982-1999)'
        mat.to_csv(self.outdir + 'decoupling_transition_best.csv')
        print('state change (area %), rows 1982-1999, columns 2000-2024 (best-scale SPEI):')
        print(mat.round(1).to_string())
        return mat

    def compare_SPEI12(self, df):
        ## area % cross table: SPEI12 class (rows) x best-scale class (columns)
        w = df['area_weight'].values
        rows_c = ['decoupled', 'resistant', 'coupled', 'not dry']
        mat = pd.DataFrame(0., index=rows_c, columns=self.class_names)
        for a in rows_c:
            for b in self.class_names:
                mat.loc[a, b] = np.sum(w[(df['class_SPEI12'].values == a) & (df['class'].values == b)]) / np.sum(w) * 100
        mat.index.name = 'SPEI12 class'
        mat.to_csv(self.outdir + 'decoupling_best_vs_SPEI12.csv')
        same = sum(mat.loc[c, c] for c in rows_c)
        print('area % SPEI12 class (rows) x best-scale class (columns):')
        print(mat.round(1).to_string())
        print(f'same class: {same:.1f} % of the area')
        return mat

    def figure_saved(self):
        ## 2026-11-30: redraw Fig_decoupling_regions_best from the saved df and csv (no SPEI read)
        df = T.load_df(self.outdir + 'decoupling_regions_best.df')
        tiers = pd.read_csv(self.outdir + 'decoupling_SPEI_tiers_best.csv')
        trans = pd.read_csv(self.outdir + 'decoupling_transition_best.csv', index_col=0)
        self.figure_best(df, tiers, trans)

    def figure_best(self, df, tiers, trans=None):
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        import matplotlib.patches as mpatches
        import matplotlib.ticker as mticker
        from matplotlib.colors import ListedColormap, BoundaryNorm
        font = {'font.size': 22, 'axes.titlesize': 24, 'axes.labelsize': 22, 'xtick.labelsize': 20, 'ytick.labelsize': 20}
        ## 2026-11-28: 'no response' pixels are left out of this figure (blank on the maps, not in the area % of c);
        ##   they stay in the df and the csv tables
        df = df[df['class'].values != 'no response']
        show = self.class_names[:4]
        w_all = df['area_weight'].values
        rows_c = []
        for gg in self.groups:
            m = self.gmask(df, gg)
            rows_c.append([gg] + [np.sum(w_all[m & (df['class'].values == c)]) / np.sum(w_all[m]) * 100 for c in show])
        tab = pd.DataFrame(rows_c, columns=['group'] + [f'{c}_%' for c in show]).set_index('group')
        rr = np.array([p[0] for p in df.index])
        cc = np.array([p[1] for p in df.index])

        def draw_map(ax, codes, colors, title):
            arr = np.full((468, 449), np.nan)
            arr[rr, cc] = codes
            ax.imshow(arr, cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(-0.5, len(colors)), len(colors)),
                      extent=[-124.529, -102.079, 25.579, 48.979], transform=ccrs.PlateCarree(), interpolation='nearest')
            ax.add_feature(cfeature.STATES, linewidth=0.3)
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
            ax.plot([-125, -105, -105, -125, -125], [30, 30, 45, 45, 30], color='k', lw=1.5, transform=ccrs.PlateCarree())
            ax.set_extent([-125.3, -104.5, 29.6, 45.4], crs=ccrs.PlateCarree())
            gl = ax.gridlines(draw_labels=True, linewidth=0)
            gl.top_labels = False
            gl.right_labels = False
            gl.xlocator = mticker.FixedLocator(range(-120, -100, 10))
            gl.ylocator = mticker.FixedLocator(range(30, 50, 5))
            ax.set_title(title, loc='left', fontweight='bold')

        with plt.rc_context(font):
            fig = plt.figure(figsize=(28, 15))   ## 2026-11-28: wider for e
            ## a: classes
            ax = fig.add_axes([0.08, 0.50, 0.36, 0.44], projection=ccrs.PlateCarree())
            code = pd.Series(range(len(show)), index=show).loc[df['class'].values].values
            draw_map(ax, code.astype(float), self.class_colors[:4], 'a  LAI after vs before 2000 (best SPEI scale)')
            ax.legend(handles=[mpatches.Patch(color=c, label=n) for c, n in zip(self.class_colors[:4], self.class_labels[:4])],
                      loc='upper left', bbox_to_anchor=(0.0, -0.07), ncol=2, frameon=False, fontsize=17,
                      handlelength=1.2, columnspacing=1.0)
            ## b: vegetation groups
            ax = fig.add_axes([0.50, 0.50, 0.36, 0.44], projection=ccrs.PlateCarree())
            g = df['group'].values
            code = np.full(len(df), np.nan)
            for k, gg in enumerate(self.groups5):
                code[g == gg] = k
            draw_map(ax, code, self.veg_colors, 'b  vegetation type')
            ax.legend(handles=[mpatches.Patch(color=c, label=n) for c, n in zip(self.veg_colors, self.groups5)],
                      loc='upper left', bbox_to_anchor=(0.0, -0.07), ncol=3, frameon=False, fontsize=17,
                      handlelength=1.2, columnspacing=1.0)
            ## c: area % of each class per group
            ax = fig.add_axes([0.08, 0.02, 0.23, 0.30])
            t = tab.reindex(self.groups)
            y = np.arange(len(t))[::-1]
            left = np.zeros(len(t))
            for c, col in zip(show, self.class_colors[:4]):
                vv = t[f'{c}_%'].values
                ax.barh(y, vv, left=left, color=col, height=0.72, edgecolor='white', linewidth=0.5)
                for yy, l0, x in zip(y, left, vv):
                    if x >= 8:
                        ax.text(l0 + x / 2, yy, f'{x:.0f}', ha='center', va='center', fontsize=17,
                                color='black' if c in ['not dry', 'resistant'] else 'white')
                left += vv
            ax.set_yticks(y)
            ax.set_yticklabels(list(t.index))
            ax.set_xlim(0, 100)
            ax.set_xlabel('Area (%)')
            ax.set_title('c  area by vegetation type', loc='left', fontweight='bold')
            ax.spines[['top', 'right']].set_visible(False)
            ## d: heat map (2026-11-28): decoupled % of the dry pixels of each group in each SPEI 2000-2024 interval,
            ##   rows = All + 5 groups, columns = dry levels (as e); cells with < min_n_tier pixels: grey number with *
            ta = tiers.set_index(['group', 'tier'])
            tnames = [t for t, _ in self.tiers]
            v = np.array([[ta.loc[(gg, t), 'decoupled_%'] if (gg, t) in ta.index else np.nan for t in tnames]
                          for gg in self.groups])
            n = np.array([[ta.loc[(gg, t), 'n_pix'] if (gg, t) in ta.index else 0 for t in tnames]
                          for gg in self.groups])
            ## 2026-11-30: diverging colours centred on 40 % (decoupled share of all drought-affected pixels):
            ##   green above, brown below
            bounds = np.arange(0, 81, 10)
            cmap_d = plt.get_cmap('BrBG')
            ax = fig.add_axes([0.42, 0.04, 0.20, 0.27])
            im = ax.imshow(v, cmap=cmap_d, norm=BoundaryNorm(bounds, cmap_d.N), aspect='auto')
            for i in range(v.shape[0]):
                for j in range(v.shape[1]):
                    if np.isfinite(v[i, j]):
                        small = n[i, j] < self.min_n_tier
                        ax.text(j, i, f'{v[i, j]:.0f}' + ('*' if small else ''), ha='center', va='center', fontsize=18,
                                color=(('#CCCCCC' if (v[i, j] >= 65 or v[i, j] < 15) else 'grey') if small else
                                       ('white' if (v[i, j] >= 65 or v[i, j] < 15) else 'black')))
            ax.set_xticks(range(len(tnames)))
            ax.set_xticklabels([l for _, l in self.tiers], fontsize=16)
            ax.set_yticks(range(len(self.groups)))
            ax.set_yticklabels(self.groups, fontsize=17)
            ax.set_xlabel(f'mean SPEI 2000-2024 (* n < {self.min_n_tier})')
            ax.set_title('d  Decoupled (%)', loc='left', fontweight='bold')
            cb = fig.colorbar(im, ax=ax, pad=0.03, fraction=0.05, ticks=bounds)
            cb.ax.tick_params(labelsize=14)
            ## e: state change matrix (2026-11-28)
            if trans is not None:
                ax_e = fig.add_axes([0.79, 0.06, 0.20, 0.24])
                v = trans.values
                ax_e.imshow(v, cmap='Oranges', vmin=0, vmax=max(v.max(), 1), aspect='auto')
                for i in range(v.shape[0]):
                    for j in range(v.shape[1]):
                        ax_e.text(j, i, f'{v[i, j]:.1f}', ha='center', va='center', fontsize=19,
                                  color='white' if v[i, j] > v.max() * 0.6 else 'black')
                ax_e.set_xticks(range(v.shape[1]))
                ax_e.set_xticklabels(['normal', '-0.5\n~-1', '-1\n~-1.5', '-1.5\n~-2', '<-2'], fontsize=17)
                ax_e.set_yticks(range(v.shape[0]))
                ax_e.set_yticklabels(list(trans.index), fontsize=18)
                ax_e.set_xlabel('mean SPEI 2000-2024')
                ax_e.set_ylabel('mean SPEI 1982-1999')
                ax_e.set_title('e  state change (area %)', loc='left', fontweight='bold')
            plt.savefig(self.outdir + 'Fig_decoupling_regions_best.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Fig_decoupling_regions_best.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_decoupling_regions_best')
        ## 2026-12-01: slide version (slide 8): a = class map, b = area by vegetation type, larger fonts
        font_s = dict(font)
        font_s.update({'font.size': 24, 'axes.labelsize': 24, 'xtick.labelsize': 22, 'ytick.labelsize': 22})
        with plt.rc_context(font_s):
            fig = plt.figure(figsize=(14, 7.6))
            ax = fig.add_axes([0.06, 0.24, 0.52, 0.70], projection=ccrs.PlateCarree())
            code = pd.Series(range(len(show)), index=show).loc[df['class'].values].values
            draw_map(ax, code.astype(float), self.class_colors[:4], 'a  LAI after vs before 2000')
            ax.legend(handles=[mpatches.Patch(color=c, label=n) for c, n in
                               zip(self.class_colors[:4], ['Decoupled', 'Resistant', 'Coupled', 'not megadrought'])],
                      loc='upper left', bbox_to_anchor=(0.0, -0.09), ncol=4, frameon=False, fontsize=21,
                      handlelength=1.1, columnspacing=1.0, handletextpad=0.4)
            ax = fig.add_axes([0.75, 0.30, 0.24, 0.58])
            t = tab.reindex(self.groups)
            y = np.arange(len(t))[::-1]
            left = np.zeros(len(t))
            for c, col in zip(show, self.class_colors[:4]):
                vv = t[f'{c}_%'].values
                ax.barh(y, vv, left=left, color=col, height=0.75, edgecolor='white', linewidth=0.5)
                for yy, l0, x in zip(y, left, vv):
                    if x >= 10:
                        ax.text(l0 + x / 2, yy, f'{x:.0f}', ha='center', va='center', fontsize=19,
                                color='black' if c in ['not dry', 'resistant'] else 'white')
                left += vv
            ax.set_yticks(y)
            ax.set_yticklabels([g.replace('Grass ', 'Grass\n') for g in t.index], fontsize=21)
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 50, 100])
            ax.set_xlabel('Area (%)')
            ax.set_title('b  by vegetation type', loc='left', fontweight='bold', fontsize=24)
            ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir + 'Slide_decoupling_regions_best.png', dpi=300, bbox_inches='tight')
            plt.close()
        print('saved Slide_decoupling_regions_best')
        ## 2026-12-05: slide 7 map on its own: title above, plain-language legend in two rows below
        ##   (gain / no significant change / loss / outside the megadrought area)
        with plt.rc_context(font_s):
            fig = plt.figure(figsize=(8.4, 8.6))
            ax = fig.add_axes([0.08, 0.22, 0.90, 0.66], projection=ccrs.PlateCarree())
            code = pd.Series(range(len(show)), index=show).loc[df['class'].values].values
            draw_map(ax, code.astype(float), self.class_colors[:4], '')
            fig.text(0.08, 0.975, 'Mean leaf area during the megadrought vs. before', ha='left', va='top',
                     fontsize=24, fontweight='bold')
            fig.text(0.08, 0.925, '2000–2024 compared with 1982–1999', ha='left', va='top', fontsize=21, color='0.35')
            ax.legend(handles=[mpatches.Patch(color=c, label=n) for c, n in
                               zip(self.class_colors[:4], ['Leaf area gain', 'No significant change', 'Leaf area loss',
                                                           'Outside the megadrought area'])],
                      loc='upper left', bbox_to_anchor=(0.0, -0.07), ncol=2, frameon=False, fontsize=21,
                      handlelength=1.1, columnspacing=1.2, handletextpad=0.4)
            plt.savefig(self.outdir + 'Slide7_class_map_best.png', dpi=300, bbox_inches='tight')
            plt.close()
        print('saved Slide7_class_map_best')


class Decoupling_LAI_trend_best(Decoupling_LAI_trend):
    ## 2026-11-28: Decoupling_LAI_trend on the main decoupling classes (Decoupling_regions_best: best SPEI scale,
    ##   definition C) and the 5 vegetation groups; method unchanged (OLS of GS LAI on year 2000-2024, p < 0.05;
    ##   checks: sign only, end in 2022)
    ## output : {R2}\03_response\decoupling_regions\best_scale\LAI_trend\  (same files as Decoupling_LAI_trend, *_best)
    def __init__(self):
        super().__init__()
        base = self.result2w + rf'03_response\decoupling_regions\best_scale\\'
        self.regions_dff = base + 'decoupling_regions_best.df'
        self.outdir = base + rf'LAI_trend\\'
        T.mk_dir(self.outdir, force=True)
        self.scale = 'best'   ## used in the output file names
        self.groups = ['All', 'Forest', 'Shrub', 'Grass annual', 'Grass perennial', 'Savanna']

    def run(self):
        super().run()
        self.spei_trend_check()   ## 2026-11-28

    def spei_trend_check(self):
        ## 2026-11-28: is the drought still intensifying after 2000? per pixel OLS of the best-scale GS SPEI on year,
        ##   2000-2024 (as the LAI trend): drying (slope < 0, p < 0.05), no trend, wetting (slope > 0, p < 0.05);
        ##   crossed with the LAI trend within each class
        ## output: decoupling_LAI_SPEI_trend_best.df (per pixel), decoupling_SPEI_LAI_trend_best.csv (area % of each
        ##   class x group: SPEI trend x LAI trend), Fig_SPEI_LAI_trend_best (All: one 3 x 3 heat map per class)
        df = T.load_df(self.outdir + f'decoupling_LAI_trend_{self.scale}.df')
        info, lai, spei = Decoupling_regions_best().load_best()
        del lai
        keep = info.index.isin(df.index) & (info['best_scale'] != 'no positive r').values
        info, spei = info[keep], spei[keep]
        m = self.years >= self.split
        b, p = self.seg_trend(spei[:, m], self.years[m].astype(float))
        st = pd.DataFrame({'SPEI_slope': b * 10, 'SPEI_p': p}, index=info.index)   ## SPEI per decade
        st['SPEI_trend'] = np.where(p >= self.alpha, 'no trend', np.where(b < 0, 'drying', 'wetting'))
        df = df.join(st, how='inner')
        T.save_df(df, self.outdir + f'decoupling_LAI_SPEI_trend_{self.scale}.df')
        s_names = ['drying', 'no trend', 'wetting']
        w = df['area_weight'].values
        rows = []
        for g in self.groups:
            gm = np.ones(len(df), bool) if g == 'All' else (df['group'].values == g)
            for c in self.dry_classes:
                cm = gm & (df['class'].values == c)
                if cm.sum() == 0:
                    continue
                for sn in s_names:
                    row = [g, c, sn, int(cm.sum()), np.median(df['SPEI_slope'].values[cm])]
                    row += [np.sum(w[cm & (df['SPEI_trend'].values == sn) & (df['trend'].values == t)]) /
                            np.sum(w[cm]) * 100 for t in self.trend_names]
                    rows.append(row)
        tab = pd.DataFrame(rows, columns=['group', 'class', 'SPEI_trend', 'n_class', 'median_SPEI_slope_per_decade'] +
                                         [f'LAI_{t}_%' for t in self.trend_names])
        tab['SPEI_trend_%'] = tab[[f'LAI_{t}_%' for t in self.trend_names]].sum(axis=1)
        tab.to_csv(self.outdir + f'decoupling_SPEI_LAI_trend_{self.scale}.csv', index=False)
        print(tab[tab['group'] == 'All'].round(1).to_string())
        self.spei_trend_all_figure(tab)   ## 2026-11-30: drawing moved to its own method (redraw from the csv)
        self.spei_trend_veg_figure(tab)   ## 2026-11-28
        return tab

    def spei_trend_all_figure(self, tab=None):
        ## figure: All, one heat map per class, rows = SPEI trend, columns = LAI trend, area % of the class;
        ##   tab = None reads the csv of spei_trend_check (2026-11-30)
        from matplotlib.colors import BoundaryNorm
        if tab is None:
            tab = pd.read_csv(self.outdir + f'decoupling_SPEI_LAI_trend_{self.scale}.csv')
        s_names = ['drying', 'no trend', 'wetting']
        font = {'font.size': 22, 'axes.titlesize': 24, 'axes.labelsize': 22, 'xtick.labelsize': 20, 'ytick.labelsize': 20}
        t_all = tab[tab['group'] == 'All'].set_index(['class', 'SPEI_trend'])
        bounds = np.arange(0, 61, 10)
        with plt.rc_context(font):
            fig, axs = plt.subplots(1, 3, figsize=(24, 7))
            for kk, (ax, c) in enumerate(zip(axs, self.dry_classes)):
                v = np.array([[t_all.loc[(c, sn), f'LAI_{t}_%'] for t in self.trend_names] for sn in s_names])
                im = ax.imshow(v, cmap='Oranges', norm=BoundaryNorm(bounds, plt.get_cmap('Oranges').N, extend='max'))
                for i in range(3):
                    for j in range(3):
                        ax.text(j, i, f'{v[i, j]:.0f}', ha='center', va='center', fontsize=22,
                                color='white' if v[i, j] >= 40 else 'black')
                ax.set_xticks(range(3))
                ax.set_xticklabels(['greening', 'no trend', 'browning'])   ## LAI increasing / no trend / declining
                ax.set_yticks(range(3))
                ax.set_yticklabels(s_names if kk == 0 else [])
                ax.set_xlabel(f'LAI trend {self.split}-{self.years[-1]}')
                if kk == 0:
                    ax.set_ylabel(f'SPEI trend {self.split}-{self.years[-1]}')
                ax.set_title(f'{"abc"[kk]}  {dict(decoupled="Decoupled", resistant="Resistant", coupled="Coupled")[c]}',
                             loc='left', fontweight='bold')   ## 2026-12-01: class names
            cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02, ticks=bounds)
            cb.set_label('area % of the class')
            plt.savefig(self.outdir + f'Fig_SPEI_LAI_trend_{self.scale}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_SPEI_LAI_trend_{self.scale}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', f'Fig_SPEI_LAI_trend_{self.scale}')

    def spei_trend_veg_figure(self, tab=None):
        ## 2026-11-28: the SPEI trend x LAI trend heat maps for every vegetation group: rows = classes (decoupled,
        ##   resistant, coupled), columns = 5 groups; cells = area % of the class within the group; group x class
        ##   cells with fewer than self.min_n pixels: pale numbers and n in the title. tab = None reads the csv
        from matplotlib.colors import BoundaryNorm
        if tab is None:
            tab = pd.read_csv(self.outdir + f'decoupling_SPEI_LAI_trend_{self.scale}.csv')
        s_names = ['drying', 'no trend', 'wetting']
        t_short = ['greening', 'no\ntrend', 'browning']   ## LAI increasing / no trend / declining
        groups5 = self.groups[1:]
        tt = tab.set_index(['group', 'class', 'SPEI_trend'])
        bounds = np.arange(0, 61, 10)
        font = {'font.size': 18, 'axes.titlesize': 18, 'axes.labelsize': 18, 'xtick.labelsize': 15, 'ytick.labelsize': 15}
        with plt.rc_context(font):
            fig, axs = plt.subplots(3, 5, figsize=(24, 13.5))
            for i, c in enumerate(self.dry_classes):
                for j, g in enumerate(groups5):
                    ax = axs[i, j]
                    if (g, c, 'no trend') not in tt.index:
                        ax.axis('off')
                        continue
                    n = int(tt.loc[(g, c, 'no trend'), 'n_class'])
                    small = n < self.min_n
                    v = np.array([[tt.loc[(g, c, sn), f'LAI_{t}_%'] for t in self.trend_names] for sn in s_names])
                    im = ax.imshow(v, cmap='Oranges', norm=BoundaryNorm(bounds, plt.get_cmap('Oranges').N, extend='max'),
                                   alpha=0.35 if small else 1)
                    for a in range(3):
                        for b in range(3):
                            ax.text(b, a, f'{v[a, b]:.0f}', ha='center', va='center', fontsize=16,
                                    color='grey' if small else ('white' if v[a, b] >= 40 else 'black'))
                    ax.set_xticks(range(3))
                    ax.set_xticklabels(t_short if i == 2 else [])
                    ax.set_yticks(range(3))
                    ax.set_yticklabels(s_names if j == 0 else [])
                    if i == 0:
                        ax.set_title(g, fontweight='bold')
                    if small:
                        ax.text(0.5, 1.02, f'n = {n}', transform=ax.transAxes, ha='center', va='bottom', fontsize=14,
                                color='grey')
                    if j == 0:
                        ax.set_ylabel(f'{c}\nSPEI trend', fontweight='bold')
                    if i == 2:
                        ax.set_xlabel('LAI trend')
            cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.02, ticks=bounds)
            cb.set_label('area % of the class (within the group)')
            fig.suptitle(f'SPEI trend x LAI trend {self.split}-{self.years[-1]} (p < {self.alpha}), best-scale SPEI',
                         x=0.45, y=0.97, fontsize=20)
            plt.savefig(self.outdir + f'Fig_SPEI_LAI_trend_veg_{self.scale}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_SPEI_LAI_trend_veg_{self.scale}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', f'Fig_SPEI_LAI_trend_veg_{self.scale}')

    def load_arrays(self):
        ## the LAI arrays as in the parent (pixel set: LAI and SPEI12 complete 1982-2024); the classes come from the df
        sc = self.scale
        self.scale = 'SPEI12'
        out = super().load_arrays()
        self.scale = sc
        return out


    def figure(self, df, tab):
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        import matplotlib.patches as mpatches
        import matplotlib.ticker as mticker
        from matplotlib.colors import ListedColormap, BoundaryNorm
        font = {'font.size': 22, 'axes.titlesize': 24, 'axes.labelsize': 22, 'xtick.labelsize': 20, 'ytick.labelsize': 20}
        rows = np.array([p[0] for p in df.index])
        cols = np.array([p[1] for p in df.index])
        with plt.rc_context(font):
            fig = plt.figure(figsize=(26, 17))
            ## a-c: 2000-2024 trend of the pixels of each class only (2026-11-28: no grey background of the other classes)
            for kk, c in enumerate(self.dry_classes):
                arr = np.full((468, 449), np.nan)
                m = df['class'].values == c
                arr[rows[m], cols[m]] = pd.Series(range(3), index=self.trend_names).loc[df['trend'].values[m]].values
                ax = fig.add_axes([0.0 + kk * 0.33, 0.35, 0.32, 0.55], projection=ccrs.PlateCarree())   ## lower: maps cropped
                ax.imshow(arr, cmap=ListedColormap(self.trend_colors), norm=BoundaryNorm(np.arange(-0.5, 3), 3),
                          extent=[-124.529, -102.079, 25.579, 48.979], transform=ccrs.PlateCarree(), interpolation='nearest')
                ax.add_feature(cfeature.STATES, linewidth=0.3)
                ax.add_feature(cfeature.LAND, facecolor='none', edgecolor='black', linewidth=0.4)
                ax.plot([-125, -105, -105, -125, -125], [30, 30, 45, 45, 30], color='k', lw=1.5,
                        transform=ccrs.PlateCarree())
                ax.set_extent([-125.3, -104.5, 29.6, 45.4], crs=ccrs.PlateCarree())   ## study box, as the other figures
                gl = ax.gridlines(draw_labels=True, linewidth=0)
                gl.top_labels = False
                gl.right_labels = False
                gl.left_labels = kk == 0
                gl.xlocator = mticker.FixedLocator(range(-120, -100, 10))
                gl.ylocator = mticker.FixedLocator(range(30, 50, 5))
                ax.set_title(f'{"abc"[kk]}  {c}', loc='left', fontweight='bold')
            ## d: area % per class
            ax = fig.add_axes([0.22, 0.06, 0.56, 0.25])
            t = tab[tab['version'] == f'{self.split}-{self.years[-1]}, p < {self.alpha}'].set_index('class').reindex(
                self.dry_classes)
            y = np.arange(len(t))[::-1]
            left = np.zeros(len(t))
            for name, col in zip(self.trend_names, self.trend_colors):
                vv = t[f'{name}_%'].values
                ax.barh(y, vv, left=left, color=col, height=0.7, edgecolor='white', linewidth=0.5)
                for yy, l0, x in zip(y, left, vv):
                    if x >= 5:
                        ax.text(l0 + x / 2, yy, f'{x:.0f}', ha='center', va='center', fontsize=20,
                                color='black' if name == 'no trend' else 'white')
                left += vv
            for yy, sl in zip(y, t['median_slope_%_per_decade'].values):
                ax.text(101, yy, f'median {sl:+.1f} %/decade', va='center', fontsize=18)
            ax.set_yticks(y)
            ax.set_yticklabels(list(t.index))
            ax.set_xlim(0, 100)
            ax.set_xlabel('Area (%)')
            ax.set_title(f'd  LAI trend {self.split}-{self.years[-1]} (p < {self.alpha})', loc='left', fontweight='bold')
            ax.spines[['top', 'right']].set_visible(False)
            handles = [mpatches.Patch(color=c, label=n) for c, n in zip(self.trend_colors, self.trend_names)]
            fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06),
                       fontsize=20)
            plt.savefig(self.outdir + f'Fig_decoupling_LAI_trend_{self.scale}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_decoupling_LAI_trend_{self.scale}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', f'Fig_decoupling_LAI_trend_{self.scale}')


def main():
    # Decoupling_regions().run()
    # Decoupling_LAI_trend().run()   ## 2026-11-28
    # Decoupling_regions_best().run()   ## 2026-11-28: main version, best SPEI scale
    # Decoupling_LAI_trend_best().run()   ## 2026-11-28: LAI trend 2000-2024 in the best-scale classes
    # Decoupling_LAI_trend_best().spei_trend_veg_figure()   ## 2026-11-28: from the csv of run(), fast
    # Decoupling_regions_best().figure_saved()   ## 2026-11-30: diverging colours in d, from the saved files, fast
    # Decoupling_LAI_trend_best().spei_trend_all_figure()   ## 2026-11-30: LAI labels greening / browning, from the csv
    ## 2026-12-01: class names on the figures -> Higher / Unchanged / Lower, both from the saved files, fast
    Decoupling_regions_best().figure_saved()   ## 2026-12-01: + slide version Slide_decoupling_regions_best.png
    # Decoupling_LAI_trend_best().spei_trend_all_figure()   ## (done)


if __name__ == '__main__':
    main()
