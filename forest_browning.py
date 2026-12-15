# coding='utf-8'
## 2026-12-01: why do forests in the megadrought area brown? Step 1: fire
##   megadrought pixels (best-scale classes, definition C) <- decoupling_LAI_SPEI_trend_best.df (SNU GS LAI trend
##   2000-2024, OLS, p < 0.05: increasing / no trend / declining)
##   fire <- Result\Dataframe\MTBS\ (MTBS perimeters, 1984-2024, on the 0.05 deg grid, MTBS_processing.py):
##     burned = share of the pixel inside fire perimeters 2000-2024 >= 0.1 (as min_frac of MTBS_processing)
##     burn year = first year 2000-2024 with >= 0.1 of the pixel inside a perimeter
##   a map: megadrought forest, browning + burned / browning + not burned / not browning
##   b % burned (area) by LAI trend, forest and savanna, Higher + Unchanged and Lower
##   c burn year of the browning forest that burned (% of that area per year)
## output: {R2}\03_response\forest_browning\
##   fire_by_trend.csv        per group x class set x LAI trend: n, % burned, mean burned fraction
##   forest_fire_pixels.df    per megadrought pixel: class, group, trend, burned fraction 2000-2024, burn year
##   Fig_forest_fire.png / .pdf
from slides import *


class Forest_fire(Figure6):
    def __init__(self):
        super().__init__()
        self.mtbs_dir = result_root + rf'Dataframe\MTBS\\'
        self.outdir2 = self.result2w + rf'03_response\forest_browning\\'
        T.mk_dir(self.outdir2, force=True)
        self.min_frac = 0.1
        self.trend_names = {'increasing': 'greening', 'no trend': 'no trend', 'declining': 'browning'}
        self.set_list = [('Resistant + Decoupled', ['decoupled', 'resistant']), ('Coupled', ['coupled'])]

    def load(self):
        D = T.load_df(self.trend_dff)
        D = D[D['class'].isin(['decoupled', 'resistant', 'coupled'])].copy()
        D['lai_cls'] = D['trend'].map(self.trend_names)
        fire = T.load_df(self.mtbs_dir + 'MTBS_fire.df')
        D['burn_frac'] = fire['burn_frac_2000_2024'].reindex(D.index).fillna(0).values
        frac = np.load(self.mtbs_dir + 'burn_frac_1984_2024.npy')   ## year x row x col, 1984-2024
        years = np.arange(1984, 2025)
        k0 = int(np.where(years == 2000)[0][0])
        rr = np.array([p[0] for p in D.index])
        cc = np.array([p[1] for p in D.index])
        b = frac[k0:, rr, cc] >= self.min_frac   ## year x pixel, 2000-2024
        D['burn_year'] = np.where(b.any(axis=0), years[k0:][np.argmax(b, axis=0)], np.nan)
        D['burned'] = D['burn_frac'] >= self.min_frac
        T.save_df(D, self.outdir2 + 'forest_fire_pixels.df')
        return D

    def wpct(self, D, m):
        w = D['area_weight'].values
        return np.sum(w[m & D['burned'].values]) / np.sum(w[m]) * 100 if m.any() else np.nan

    def table(self, D):
        rows = []
        for g in ['All'] + self.groups5:
            mg = np.ones(len(D), bool) if g == 'All' else (D['group'].values == g)
            for sname, sl in self.set_list:
                ms = mg & D['class'].isin(sl).values
                for t in ['greening', 'no trend', 'browning']:
                    m = ms & (D['lai_cls'].values == t)
                    rows.append([g, sname, t, int(m.sum()), self.wpct(D, m),
                                 D['burn_frac'].values[m].mean() if m.any() else np.nan])
        tab = pd.DataFrame(rows, columns=['group', 'classes', 'LAI_trend', 'n_pix', 'burned_%', 'mean_burn_frac'])
        tab.to_csv(self.outdir2 + 'fire_by_trend.csv', index=False)
        print(tab.round(1).to_string())
        return tab

    def run(self):
        import cartopy.crs as ccrs
        D = self.load()
        tab = self.table(D)
        F = D[D['group'] == 'Forest']
        w = F['area_weight'].values
        brown = F['lai_cls'].values == 'browning'
        print('megadrought forest pixels:', len(F), '| browning:', int(brown.sum()),
              '| browning area burned 2000-2024: %.1f%%' % (np.sum(w[brown & F['burned'].values]) / np.sum(w[brown]) * 100),
              '| not browning area burned: %.1f%%' % (np.sum(w[~brown & F['burned'].values]) / np.sum(w[~brown]) * 100))
        names = ['browning, burned', 'browning, not burned', 'not browning']
        cols = ['#7F0000', '#E08214', '#D9D9D9']
        F = F.assign(fire_cls=np.where(brown & F['burned'].values, names[0], np.where(brown, names[1], names[2])))
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(19, 6.4))
            gsp = fig.add_gridspec(1, 4, width_ratios=[1.15, 0.05, 1, 1], wspace=0.35)
            ## a: map
            ax = fig.add_subplot(gsp[0, 0], projection=ccrs.PlateCarree())
            self.class_map(fig, ax, F, 'fire_cls', names, cols, 'Megadrought forest', 'a')
            ## b: % burned by LAI trend
            ax = fig.add_subplot(gsp[0, 2])
            x = np.arange(3)
            for g, dx, col in [('Forest', -0.19, '#7F0000'), ('Savanna', 0.19, '#BF812D')]:
                t = tab[(tab['group'] == g) & (tab['classes'] == 'Resistant + Decoupled')].set_index('LAI_trend').reindex(
                    ['greening', 'no trend', 'browning'])
                ax.bar(x + dx, t['burned_%'].values, width=0.36, color=col, label=g)
                for xx, v in zip(x + dx, t['burned_%'].values):
                    if np.isfinite(v):
                        ax.text(xx, v + 0.8, f'{v:.0f}', ha='center', va='bottom', fontsize=18)
            ax.set_xticks(x)
            ax.set_xticklabels(['greening', 'no trend', 'browning'], fontsize=18)
            ax.set_ylabel('Burned 2000-2024 (% of area)')
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_ylim(0, np.nanmax(tab.loc[tab['group'].isin(['Forest', 'Savanna']) & (tab['classes'] == 'Resistant + Decoupled'),
                                          'burned_%']) * 1.45)
            ax.legend(frameon=False, fontsize=17, loc='upper center', ncol=2)
            ax.set_title('Share burned, by LAI trend', loc='left', fontsize=self.trend_fs + 2, fontweight='bold')
            ax.text(-0.18, 1.04, 'b', transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom')
            ## c: burn year of the browning forest that burned
            ax = fig.add_subplot(gsp[0, 3])
            Fb = F[brown & F['burned'].values]
            yrs = np.arange(2000, 2025)
            v = np.array([np.sum(Fb['area_weight'].values[Fb['burn_year'].values == y]) for y in yrs])
            v = v / v.sum() * 100 if v.sum() > 0 else v
            ax.bar(yrs, v, width=0.8, color='#7F0000')
            ax.set_xlim(1999.3, 2024.7)
            ax.set_xticks([2000, 2010, 2020])
            ax.set_ylabel('% of burned browning forest')
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_title('When did it burn?', loc='left', fontsize=self.trend_fs + 2, fontweight='bold')
            ax.text(-0.18, 1.04, 'c', transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom')
            plt.savefig(self.outdir2 + 'Fig_forest_fire.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Fig_forest_fire.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_forest_fire')


class Forest_fire_bins(Forest_fire):
    ## 2026-12-02: all megadrought forest pixels (greening / no trend / browning, all three classes),
    ##   split by burned fraction 2000-2024 (union of MTBS perimeters):
    ##   0 (no MTBS record) / 0-0.1 / 0.1-0.5 / >= 0.5; per bin: area-weighted % browning, no trend, greening
    ##   (browning % = weighted area of significant browning pixels / weighted area of all pixels in the bin);
    ##   continuous check: burn_frac vs LAI slope 2000-2024 (Spearman, forest only, so absolute slope)
    ## output: {R2}\03_response\forest_browning\
    ##   forest_browning_by_burn_frac.csv   per class set x burn bin: n, % of forest area, % browning / no trend / greening
    ##   Fig_forest_browning_by_burn_frac.png / .pdf
    def __init__(self):
        super().__init__()
        self.bin_names = ['0', '0–0.1', '0.1–0.5', '≥ 0.5']
        self.trend_cols = {'browning': '#B35806', 'no trend': '#D9D9D9', 'greening': '#A6DBA0'}

    def burn_bin(self, x):
        return np.where(x <= 0, self.bin_names[0], np.where(x < 0.1, self.bin_names[1],
                        np.where(x < 0.5, self.bin_names[2], self.bin_names[3])))

    def table_bins(self, F):
        rows = []
        for sname, sl in [('All classes', ['decoupled', 'resistant', 'coupled']), ('Resistant + Decoupled', ['decoupled', 'resistant'])]:
            Fs = F[F['class'].isin(sl)]
            w_all = Fs['area_weight'].sum()
            for b in self.bin_names:
                Fb = Fs[Fs['burn_bin'] == b]
                w = Fb['area_weight'].values
                row = [sname, b, len(Fb), w.sum() / w_all * 100]
                for t in ['browning', 'no trend', 'greening']:
                    row.append(np.sum(w[Fb['lai_cls'].values == t]) / w.sum() * 100 if len(Fb) else np.nan)
                rows.append(row)
        tab = pd.DataFrame(rows, columns=['classes', 'burn_frac_bin', 'n_pix', 'forest_area_%', 'browning_%', 'no_trend_%', 'greening_%'])
        tab.to_csv(self.outdir2 + 'forest_browning_by_burn_frac.csv', index=False)
        print(tab.round(1).to_string())
        return tab

    def run(self):
        from scipy import stats
        D = self.load()
        F = D[D['group'] == 'Forest'].copy()
        F['burn_bin'] = self.burn_bin(F['burn_frac'].values)
        print('megadrought forest pixels:', len(F), '| burned (>= 0.1) but no single year >= 0.1 (burn_year NaN):',
              int((F['burned'] & F['burn_year'].isna()).sum()))
        tab = self.table_bins(F)
        t = tab[tab['classes'] == 'All classes'].set_index('burn_frac_bin').reindex(self.bin_names)
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(1, 2, figsize=(17, 6.6), gridspec_kw={'width_ratios': [1, 1.1], 'wspace': 0.3})
            ## a: share of browning / no trend / greening per burn bin (stacked, area-weighted)
            ax = axs[0]
            x = np.arange(len(self.bin_names))
            bottom = np.zeros(len(x))
            for tr, col in [('browning', 'browning_%'), ('no trend', 'no_trend_%'), ('greening', 'greening_%')]:
                v = t[col].values
                ax.bar(x, v, bottom=bottom, width=0.7, color=self.trend_cols[tr], label=tr, edgecolor='white')
                bottom += v
            for xx, v, n in zip(x, t['browning_%'].values, t['n_pix'].values):
                ax.text(xx, v / 2, f'{v:.0f}%', ha='center', va='center', fontsize=20, color='white', fontweight='bold')
                ax.text(xx, 101.5, f'n={n}', ha='center', va='bottom', fontsize=16, color='0.35')
            ax.set_xticks(x)
            ax.set_xticklabels(self.bin_names, fontsize=20)
            ax.set_xlabel('Burned fraction of pixel, 2000–2024')   ## 2026-12-02: shorter label
            ax.set_ylabel('% of forest area')
            ax.set_ylim(0, 112)
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(frameon=False, fontsize=17, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)
            ax.set_title('LAI trend by burned fraction', loc='left', fontsize=self.trend_fs + 3, fontweight='bold', pad=30)
            ax.text(-0.16, 1.1, 'a', transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom')
            ## b: continuous burned fraction vs LAI slope
            ax = axs[1]
            xx, yy = F['burn_frac'].values, F['slope'].values
            ok = np.isfinite(xx) & np.isfinite(yy)
            xx, yy = xx[ok], yy[ok]
            ax.scatter(xx, yy, s=14, color='0.6', alpha=0.5, lw=0)
            edges = np.array([0, 1e-9, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001])
            mid, med = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (xx >= lo) & (xx < hi)
                if m.sum() >= 10:
                    mid.append(xx[m].mean())
                    med.append(np.median(yy[m]))
            ax.plot(mid, med, '-o', color='#B35806', lw=3, ms=8, label='bin median')
            ax.axhline(0, color='k', lw=1, ls='--')
            rho, p = stats.spearmanr(xx, yy)
            ax.text(0.97, 0.95, f'Spearman ρ = {rho:.2f}, p = {p:.1e}\nn = {len(xx)}', transform=ax.transAxes,
                    ha='right', va='top', fontsize=18)
            ax.set_xlabel('Burned fraction of pixel, 2000–2024')   ## 2026-12-02: shorter label (was cut)
            ax.set_ylabel('LAI trend 2000–2024 (% per decade)')   ## 2026-12-02: slope is % of mean per decade
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(frameon=False, fontsize=17, loc='lower left')
            ax.set_title('LAI trend vs burned fraction', loc='left', fontsize=self.trend_fs + 3, fontweight='bold', pad=30)
            ax.text(-0.16, 1.1, 'b', transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom')
            plt.savefig(self.outdir2 + 'Fig_forest_browning_by_burn_frac.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Fig_forest_browning_by_burn_frac.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_forest_browning_by_burn_frac', '| Spearman rho %.3f p %.2e' % (rho, p))


class Forest_panel(Forest_fire):
    ## 2026-12-03: why does the megadrought forest brown? pixel x year panel of the megadrought forest
    ##   (group Forest, all three classes, greening / no trend / browning), 1982-2024
    ## per pixel-year:
    ##   LAI_anom      GS LAI (% of mean) minus the pixel's 1982-1999 mean
    ##   SPEI03        current-year drought: GS mean SPEI03
    ##   SPEI12_prev3  multiyear drought: mean GS SPEI12 of the 3 previous years (t-3 .. t-1)
    ##   n_dry_prev    consecutive dry years just before t (GS SPEI12 <= -1, ending at t-1)
    ##   SPEI_slope    persistent drying: pixel's best-scale SPEI trend 2000-2024 (per decade, from the trend df)
    ##   burn_frac_yr  MTBS burned fraction of that year; fire_year = first year 2000-2024 with >= 0.1 (burn_year);
    ##   t_fire        year - fire_year (NaN if the pixel never burned >= 0.1 in one year)
    ## figures:
    ##   Fig_forest_panel_unburned: forest with no MTBS record 2000-2024 (burn_frac = 0)
    ##     a median LAI_anom by current-year SPEI03 bin, one line per n_dry_prev group (0 / 1 / >= 2 years)
    ##     b mean LAI_anom 1982-2024, browning vs not browning, with the regional GS SPEI12 as bars
    ##   Fig_forest_panel_fire: forest that burned (fire_year 2000-2024)
    ##     a median LAI_anom by years since fire (-8 .. +15), browning vs not browning
    ##     b median GS SPEI12 by years since fire (was it dry before the fire?)
    ## output: {R2}\03_response\forest_browning\
    ##   forest_panel.df (pixel x year), forest_panel_unburned.csv, forest_panel_fire.csv, the two figures
    def __init__(self):
        super().__init__()
        self.dry_thr = -1
        self.spei_bins = [-np.inf, -1.5, -1, -0.5, 0.5, np.inf]
        self.spei_bin_names = ['≤ −1.5', '−1.5 to −1', '−1 to −0.5', '−0.5 to 0.5', '> 0.5']
        self.t_range = np.arange(-8, 16)

    def build(self):
        from decoupling_regions import Decoupling_regions_best
        R = Decoupling_regions_best()
        D = self.load()
        F = D[D['group'] == 'Forest'].copy()
        years = R.years
        info, lai, _ = R.load_best()
        lai = pd.DataFrame(lai, index=info.index, columns=years).reindex(F.index)
        sp = T.load_df(R.spei_dff)
        sp = sp[(sp['year'] >= years[0] - 3) & (sp['year'] <= years[-1]) & sp['pix'].isin(set(F.index))]
        yrs3 = np.arange(years[0] - 3, years[-1] + 1)
        s03 = sp.pivot_table(index='pix', columns='year', values='growing_SPEI03').reindex(index=F.index, columns=yrs3)
        s12 = sp.pivot_table(index='pix', columns='year', values='growing_SPEI12').reindex(index=F.index, columns=yrs3)
        frac = np.load(self.mtbs_dir + 'burn_frac_1984_2024.npy')
        fy = np.arange(1984, 2025)
        rr = np.array([p[0] for p in F.index]); cc = np.array([p[1] for p in F.index])
        rows = []
        a12 = s12.values
        for i, pix in enumerate(F.index):
            base = np.nanmean(lai.values[i, years < self.split])
            for j, y in enumerate(years):
                k = y - yrs3[0]
                prev = a12[i, k - 3:k]
                n_dry = 0
                for v in prev[::-1]:
                    if np.isfinite(v) and v <= self.dry_thr:
                        n_dry += 1
                    else:
                        break
                bf = frac[y - fy[0], rr[i], cc[i]] if y >= fy[0] else np.nan
                rows.append([pix, y, lai.values[i, j] - base, s03.values[i, k], a12[i, k], np.nanmean(prev), n_dry, bf])
        P = pd.DataFrame(rows, columns=['pix', 'year', 'LAI_anom', 'SPEI03', 'SPEI12', 'SPEI12_prev3', 'n_dry_prev',
                                        'burn_frac_yr'])
        for c in ['class', 'lai_cls', 'burn_frac', 'burn_year', 'area_weight', 'SPEI_slope']:
            P[c] = F[c].reindex(P['pix']).values
        P['t_fire'] = P['year'] - P['burn_year']
        T.save_df(P, self.outdir2 + 'forest_panel.df')
        print('forest panel:', F.shape[0], 'pixels x', len(years), 'years | burned pixels:', int(F['burn_year'].notna().sum()))
        return P

    def wmed(self, v, w):
        ok = np.isfinite(v) & np.isfinite(w)
        if ok.sum() < 20:
            return np.nan
        v, w = v[ok], w[ok]
        o = np.argsort(v)
        cw = np.cumsum(w[o])
        return v[o][np.searchsorted(cw, cw[-1] / 2)]

    def run(self):
        P = self.build()
        P['brown'] = P['lai_cls'] == 'browning'
        ## ---- unburned forest ----
        U = P[P['burn_frac'] <= 0].copy()
        U['spei_bin'] = pd.cut(U['SPEI03'], self.spei_bins, labels=self.spei_bin_names)
        U['dry_grp'] = np.where(U['n_dry_prev'] >= 2, '≥ 2 dry years before', np.where(U['n_dry_prev'] == 1,
                                '1 dry year before', 'no dry year before'))
        tab = U.groupby(['dry_grp', 'spei_bin'], observed=False).apply(
            lambda d: pd.Series({'n': len(d), 'LAI_anom_median': self.wmed(d['LAI_anom'].values, d['area_weight'].values)}))
        tab.to_csv(self.outdir2 + 'forest_panel_unburned.csv')
        print(tab.round(2).to_string())
        reg = P.groupby('year').apply(lambda d: np.average(d['SPEI12'], weights=d['area_weight']))
        ts = U.groupby(['year', 'brown']).apply(lambda d: np.average(d['LAI_anom'], weights=d['area_weight'])).unstack()
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(1, 2, figsize=(19, 6.8), gridspec_kw={'width_ratios': [1, 1.3], 'wspace': 0.28})
            ax = axs[0]
            x = np.arange(len(self.spei_bin_names))
            for g, col in [('no dry year before', '#4393C3'), ('1 dry year before', '#F4A582'),
                           ('≥ 2 dry years before', '#B2182B')]:
                if g in tab.index.get_level_values(0):
                    t = tab.loc[g].reindex(self.spei_bin_names)
                    ax.plot(x, t['LAI_anom_median'].values, '-o', color=col, lw=3, ms=9, label=g)
            ax.axhline(0, color='k', lw=1, ls='--')
            ax.set_xticks(x)
            ax.set_xticklabels(self.spei_bin_names, fontsize=16, rotation=20)
            ax.set_xlabel('Current-year GS SPEI03 (wetter →)')
            ax.set_ylabel('LAI anomaly (% vs 1982–1999)')
            ax.legend(frameon=False, fontsize=16, loc='lower right')
            ax.set_title('a  Unburned forest: drought now and before', loc='left', fontweight='bold', fontsize=20)
            ax.spines[['top', 'right']].set_visible(False)
            ax = axs[1]
            ax2 = ax.twinx()
            ax2.bar(reg.index, reg.values, color=np.where(reg.values < 0, '#E6B8A2', '#B8CCE4'), width=0.8, zorder=0)
            ax2.set_ylabel('regional GS SPEI12')
            ax2.set_ylim(-3, 3)
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
            for b, col, lab in [(True, '#B35806', 'browning'), (False, '#4D4D4D', 'not browning')]:
                if b in ts.columns:
                    ax.plot(ts.index, ts[b].values, color=col, lw=3, label=lab)
            ax.axhline(0, color='k', lw=1, ls='--')
            ax.axvline(self.split - 0.5, color='grey', lw=1, ls=':')
            ax.set_ylabel('LAI anomaly (% vs 1982–1999)')
            ax.legend(frameon=False, fontsize=16, loc='lower left')
            ax.set_title('b  Unburned forest: when did LAI fall?', loc='left', fontweight='bold', fontsize=20)
            plt.savefig(self.outdir2 + 'Fig_forest_panel_unburned.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Fig_forest_panel_unburned.pdf', bbox_inches='tight')
            plt.close()
        ## ---- burned forest: event study ----
        B = P[P['t_fire'].between(self.t_range[0], self.t_range[-1])].copy()
        rows = []
        for t in self.t_range:
            for b in [True, False]:
                d = B[(B['t_fire'] == t) & (B['brown'] == b)]
                rows.append([t, b, len(d), self.wmed(d['LAI_anom'].values, d['area_weight'].values),
                             self.wmed(d['SPEI12'].values, d['area_weight'].values)])
        E = pd.DataFrame(rows, columns=['t_fire', 'browning', 'n', 'LAI_anom_median', 'SPEI12_median'])
        E.to_csv(self.outdir2 + 'forest_panel_fire.csv', index=False)
        print(E.round(2).to_string())
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(1, 2, figsize=(19, 6.5), gridspec_kw={'wspace': 0.28})
            for ax, col_v, ylab, L, tt in [(axs[0], 'LAI_anom_median', 'LAI anomaly (% vs 1982–1999)', 'a',
                                            'Burned forest: LAI around the fire'),
                                           (axs[1], 'SPEI12_median', 'GS SPEI12', 'b', 'Was it dry before the fire?')]:
                for b, col, lab in [(True, '#B35806', 'browning'), (False, '#4D4D4D', 'not browning')]:
                    e = E[E['browning'] == b]
                    ax.plot(e['t_fire'], e[col_v], '-o', color=col, lw=3, ms=7, label=lab)
                ax.axvline(0, color='#E31A1C', lw=2, ls='--')
                ax.axhline(0 if col_v == 'LAI_anom_median' else self.dry_thr, color='k', lw=1, ls=':')
                ax.set_xlabel('Years since fire')
                ax.set_ylabel(ylab)
                ax.legend(frameon=False, fontsize=16)
                ax.set_title(f'{L}  {tt}', loc='left', fontweight='bold', fontsize=20)
                ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir2 + 'Fig_forest_panel_fire.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Fig_forest_panel_fire.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_forest_panel_unburned / Fig_forest_panel_fire')


class Forest_panel_drought(Forest_panel):
    ## 2026-12-03: megadrought forest (group Forest, all three classes), burned and unburned, 2000-2024 only
    ##   (no 2000 AVHRR -> MODIS step): does a dry year cost more leaf area after a long / severe / repeated drought?
    ## per pixel-year (t = 2000-2024; drought year = GS SPEI12 <= -1; windows end at t-1):
    ##   LAI_anom      GS LAI (% of mean) minus the pixel's 2000-2024 mean
    ##   SPEI03        current-year drought (GS SPEI03)
    ##   dur_prev      duration: consecutive drought years just before t
    ##   sev_prev      severity: sum of (-1 - SPEI12) over those years
    ##   freq_prev10   frequency: multiyear droughts (runs >= 2 drought years) that ended in t-10 .. t-1
    ##   since_dry     recovery time: years since the last drought year (capped at 10)
    ##   fire period   years since fire (single-year burned fraction >= 0.1): 0, 1-2, 3-5, 6-10, > 10; reference
    ##                 = before the fire or never burned
    ## models (OLS, pixel fixed effects by demeaning, SE clustered by 1 deg block, area-weighted):
    ##   M_duration  LAI_anom ~ SPEI03 + dur_prev + SPEI03 x dur_prev + fire periods
    ##   M_severity  same with sev_prev;  M_frequency  same with freq_prev10;  M_recovery  SPEI03 + since_dry + fire
    ## figure (fire year to 5 years after left out): LAI_anom by current SPEI03 bin, lines by
    ##   a duration (0 / 1 / >= 2 years), b severity (0 / 0-1 / > 1), c frequency (0 / 1 / >= 2), d coefficients
    ## output: {R2}\03_response\forest_browning\
    ##   forest_panel_drought.df, forest_panel_drought_bins.csv, forest_panel_drought_models.csv,
    ##   Fig_forest_panel_drought.png / .pdf
    def __init__(self):
        super().__init__()
        self.years2 = np.arange(2000, 2025)
        self.groups_sel = ['Forest']   ## 2026-12-03: vegetation groups in the panel (Veg_panel_drought: all five)
        self.panel_name = 'forest_panel_drought'
        self.fire_periods = [('fire year', 0, 0), ('1-2 yr after', 1, 2), ('3-5 yr after', 3, 5),
                             ('6-10 yr after', 6, 10), ('> 10 yr after', 11, 99)]

    def build2(self):
        from decoupling_regions import Decoupling_regions_best
        R = Decoupling_regions_best()
        D = self.load()
        F = D[D['group'].isin(self.groups_sel)].copy()
        info, lai, _ = R.load_best()
        lai = pd.DataFrame(lai, index=info.index, columns=R.years).reindex(index=F.index, columns=self.years2)
        sp = T.load_df(R.spei_dff)
        yall = np.arange(1985, 2025)
        sp = sp[(sp['year'] >= yall[0]) & (sp['year'] <= yall[-1]) & sp['pix'].isin(set(F.index))]
        s03 = sp.pivot_table(index='pix', columns='year', values='growing_SPEI03').reindex(index=F.index, columns=yall).values
        s12 = sp.pivot_table(index='pix', columns='year', values='growing_SPEI12').reindex(index=F.index, columns=yall).values
        rows = []
        L = lai.values
        for i, pix in enumerate(F.index):
            base = np.nanmean(L[i])
            dry = np.isfinite(s12[i]) & (s12[i] <= self.dry_thr)
            runs, k = [], 0   ## (first index, last index) of every run of drought years
            while k < len(yall):
                if dry[k]:
                    k0 = k
                    while k < len(yall) and dry[k]:
                        k += 1
                    runs.append((k0, k - 1))
                else:
                    k += 1
            for j, y in enumerate(self.years2):
                k = y - yall[0]
                dur, sev, m = 0, 0.0, k - 1
                while m >= 0 and dry[m]:
                    dur += 1; sev += self.dry_thr - s12[i, m]; m -= 1
                freq = sum(1 for a, b in runs if b - a + 1 >= 2 and k - 10 <= b <= k - 1)
                last = [m for m in range(k - 1, -1, -1) if dry[m]]
                since = min(k - last[0], 10) if last else 10
                rows.append([pix, y, L[i, j] - base, s03[i, k], s12[i, k], dur, sev, freq, since])
        P = pd.DataFrame(rows, columns=['pix', 'year', 'LAI_anom', 'SPEI03', 'SPEI12', 'dur_prev', 'sev_prev',
                                        'freq_prev10', 'since_dry'])
        for c in ['lon', 'lat', 'group', 'class', 'lai_cls', 'burn_frac', 'burn_year', 'area_weight']:
            P[c] = F[c].reindex(P['pix']).values
        P['t_fire'] = P['year'] - P['burn_year']
        for name, a, b in self.fire_periods:
            P[name] = (P['t_fire'] >= a) & (P['t_fire'] <= b)
        T.save_df(P, self.outdir2 + self.panel_name + '.df')
        print('panel 2000-2024:', P['pix'].nunique(), 'pixels |', len(P), 'pixel-years | burned pixels:',
              int(F['burn_year'].notna().sum()))
        return P

    def fe_ols(self, P, xcols):
        ## pixel fixed effects (demeaning within pixel), area weights, SE clustered by 1 deg block
        d = P.dropna(subset=['LAI_anom'] + xcols).copy()
        X = d[xcols].astype(float)
        y = d['LAI_anom'].astype(float)
        Xd = X - X.groupby(d['pix']).transform('mean')
        yd = y - y.groupby(d['pix']).transform('mean')
        w = d['area_weight'].values.astype(float)
        Xv, yv = Xd.values, yd.values
        sw = np.sqrt(w)
        XtWX = (Xv * w[:, None]).T @ Xv
        beta = np.linalg.solve(XtWX, (Xv * w[:, None]).T @ yv)
        e = yv - Xv @ beta
        g = (np.floor(d['lon'].values) * 1000 + np.floor(d['lat'].values)).astype(int)
        meat = np.zeros((len(xcols), len(xcols)))
        for k in np.unique(g):
            m = g == k
            u = (Xv[m] * (w[m] * e[m])[:, None]).sum(axis=0)
            meat += np.outer(u, u)
        inv = np.linalg.inv(XtWX)
        se = np.sqrt(np.diag(inv @ meat @ inv))
        return pd.DataFrame({'term': xcols, 'coef': beta, 'se': se, 'lo': beta - 1.96 * se, 'hi': beta + 1.96 * se,
                             'n': len(d), 'n_blocks': len(np.unique(g))})

    def run(self):
        P = self.build2()
        fire = [n for n, _, _ in self.fire_periods]
        P['SPEI03_x_dur'] = P['SPEI03'] * P['dur_prev']
        P['SPEI03_x_sev'] = P['SPEI03'] * P['sev_prev']
        P['SPEI03_x_freq'] = P['SPEI03'] * P['freq_prev10']
        models = {'M_duration': ['SPEI03', 'dur_prev', 'SPEI03_x_dur'],
                  'M_severity': ['SPEI03', 'sev_prev', 'SPEI03_x_sev'],
                  'M_frequency': ['SPEI03', 'freq_prev10', 'SPEI03_x_freq'],
                  'M_recovery': ['SPEI03', 'since_dry']}
        res = []
        for name, xc in models.items():
            r = self.fe_ols(P, xc + fire)
            r.insert(0, 'model', name)
            res.append(r)
        res = pd.concat(res, ignore_index=True)
        res.to_csv(self.outdir2 + 'forest_panel_drought_models.csv', index=False)
        print(res.round(3).to_string())
        ## binned medians, fire year to 5 years after left out
        Q = P[~(P['t_fire'].between(0, 5))].copy()
        Q['spei_bin'] = pd.cut(Q['SPEI03'], self.spei_bins, labels=self.spei_bin_names)
        Q['dur_grp'] = np.where(Q['dur_prev'] >= 2, '≥ 2 yr', np.where(Q['dur_prev'] == 1, '1 yr', '0 yr'))
        Q['sev_grp'] = np.where(Q['sev_prev'] > 1, '> 1', np.where(Q['sev_prev'] > 0, '0–1', '0'))
        Q['freq_grp'] = np.where(Q['freq_prev10'] >= 2, '≥ 2', np.where(Q['freq_prev10'] == 1, '1', '0'))
        rows = []
        for gcol, groups in [('dur_grp', ['0 yr', '1 yr', '≥ 2 yr']), ('sev_grp', ['0', '0–1', '> 1']),
                             ('freq_grp', ['0', '1', '≥ 2'])]:
            for g in groups:
                for b in self.spei_bin_names:
                    d = Q[(Q[gcol] == g) & (Q['spei_bin'] == b)]
                    rows.append([gcol, g, b, len(d), self.wmed(d['LAI_anom'].values, d['area_weight'].values)])
        tab = pd.DataFrame(rows, columns=['grouping', 'group', 'SPEI03_bin', 'n', 'LAI_anom_median'])
        tab.to_csv(self.outdir2 + 'forest_panel_drought_bins.csv', index=False)
        cols = ['#4393C3', '#F4A582', '#B2182B']
        x = np.arange(len(self.spei_bin_names))
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(1, 4, figsize=(30, 7.5), gridspec_kw={'width_ratios': [1, 1, 1, 1.15], 'wspace': 0.3})
            for ax, (gcol, title, gl, L) in zip(axs[:3], [('dur_grp', 'Duration of the drought before', ['0 yr', '1 yr', '≥ 2 yr'], 'a'),
                                                       ('sev_grp', 'Severity of the drought before', ['0', '0–1', '> 1'], 'b'),
                                                       ('freq_grp', 'Multiyear droughts in the last 10 yr', ['0', '1', '≥ 2'], 'c')]):
                for g, col in zip(gl, cols):
                    t = tab[(tab['grouping'] == gcol) & (tab['group'] == g)].set_index('SPEI03_bin').reindex(self.spei_bin_names)
                    ax.plot(x, t['LAI_anom_median'].values, '-o', color=col, lw=3, ms=9, label=g)
                ax.axhline(0, color='k', lw=1, ls='--')
                ax.set_xticks(x)
                ax.set_xticklabels(self.spei_bin_names, fontsize=16, rotation=20)
                ax.set_xlabel('Current-year GS SPEI03 (wetter →)')
                if L == 'a':
                    ax.set_ylabel('LAI anomaly (% vs 2000–2024 mean)')
                ax.legend(frameon=False, fontsize=17, loc='lower right')
                ax.set_title(f'{L}  {title}', loc='left', fontweight='bold', fontsize=20)
                ax.spines[['top', 'right']].set_visible(False)
            ax = axs[3]
            show = [('M_duration', 'dur_prev', 'duration (per yr)'), ('M_duration', 'SPEI03_x_dur', 'SPEI03 × duration'),
                    ('M_severity', 'sev_prev', 'severity (per unit)'), ('M_severity', 'SPEI03_x_sev', 'SPEI03 × severity'),
                    ('M_frequency', 'freq_prev10', 'MYD frequency (per event)'), ('M_frequency', 'SPEI03_x_freq', 'SPEI03 × frequency'),
                    ('M_recovery', 'since_dry', 'years since drought'), ('M_duration', 'SPEI03', 'current SPEI03 (per unit)')] + \
                   [('M_duration', f, f) for f in fire]
            yy = np.arange(len(show))[::-1]
            for yi, (m, term, lab) in zip(yy, show):
                r = res[(res['model'] == m) & (res['term'] == term)].iloc[0]
                c = '#E31A1C' if term in fire else ('#B2182B' if r['hi'] < 0 else ('#2166AC' if r['lo'] > 0 else '0.5'))
                ax.errorbar(r['coef'], yi, xerr=[[r['coef'] - r['lo']], [r['hi'] - r['coef']]], fmt='o', color=c, ms=9,
                            lw=2.5, capsize=4)
            ax.axvline(0, color='k', lw=1)
            ax.set_yticks(yy)
            ax.set_yticklabels([l for _, _, l in show], fontsize=16)
            ax.set_xlabel('Effect on LAI anomaly (%), 95% CI')
            ax.set_title('d  Pixel fixed-effects models', loc='left', fontweight='bold', fontsize=20)
            ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir2 + 'Fig_forest_panel_drought.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Fig_forest_panel_drought.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_forest_panel_drought')


class Veg_panel_drought(Forest_panel_drought):
    ## 2026-12-03: does drought leave a memory in every vegetation type, or only in forest?
    ##   same panel and fixed-effects models as Forest_panel_drought (2000-2024, burned + unburned, fire periods in
    ##   the model), fitted for each vegetation group of the megadrought area
    ##   + memory of the LAI itself: AR1 = lag-1 autocorrelation of the detrended GS LAI anomaly 2000-2024 per pixel
    ##     (fire year to 5 years after set to NaN)
    ## output: {R2}\03_response\forest_browning\
    ##   veg_panel_drought.df, veg_panel_drought_models.csv (model x group x term), veg_panel_AR1.csv,
    ##   Fig_veg_panel_drought.png / .pdf: a current-year SPEI03, b duration, c SPEI03 x duration, d severity,
    ##   e frequency, f years since drought (coefficients with 95% CI per group), g AR1 by group
    def __init__(self):
        super().__init__()
        self.groups_sel = ['Forest', 'Savanna', 'Shrub', 'Grass perennial', 'Grass annual']
        self.panel_name = 'veg_panel_drought'
        self.group_colors = {'Forest': '#1B5E20', 'Savanna': '#8C6D31', 'Shrub': '#C49A6C',
                             'Grass perennial': '#7FBF7B', 'Grass annual': '#E6C229'}

    def ar1(self, P):
        rows = []
        for pix, d in P.groupby('pix'):
            v = d.sort_values('year')
            y = np.where(v['t_fire'].between(0, 5), np.nan, v['LAI_anom'].values)
            t = v['year'].values.astype(float)
            ok = np.isfinite(y)
            if ok.sum() < 15:
                continue
            b = np.polyfit(t[ok], y[ok], 1)
            r = y - np.polyval(b, t)
            a, c = r[:-1], r[1:]
            m = np.isfinite(a) & np.isfinite(c)
            if m.sum() >= 12:
                rows.append([pix, v['group'].iloc[0], v['area_weight'].iloc[0], np.corrcoef(a[m], c[m])[0, 1]])
        return pd.DataFrame(rows, columns=['pix', 'group', 'area_weight', 'AR1'])

    def run(self):
        P = self.build2()
        fire = [n for n, _, _ in self.fire_periods]
        P['SPEI03_x_dur'] = P['SPEI03'] * P['dur_prev']
        models = {'M_duration': ['SPEI03', 'dur_prev', 'SPEI03_x_dur'], 'M_severity': ['SPEI03', 'sev_prev'],
                  'M_frequency': ['SPEI03', 'freq_prev10'], 'M_recovery': ['SPEI03', 'since_dry']}
        res = []
        for g in self.groups_sel:
            Pg = P[P['group'] == g]
            fg = [f for f in fire if Pg[f].sum() >= 30]   ## fire periods with enough pixel-years
            for name, xc in models.items():
                r = self.fe_ols(Pg, xc + fg)
                r.insert(0, 'group', g)
                r.insert(0, 'model', name)
                res.append(r)
        res = pd.concat(res, ignore_index=True)
        res.to_csv(self.outdir2 + 'veg_panel_drought_models.csv', index=False)
        print(res[~res['term'].isin(fire)].round(3).to_string())
        A = self.ar1(P)
        at = A.groupby('group').apply(lambda d: pd.Series({'n': len(d), 'AR1_median': self.wmed(d['AR1'].values, d['area_weight'].values),
                                                             'AR1_q25': np.nanpercentile(d['AR1'], 25), 'AR1_q75': np.nanpercentile(d['AR1'], 75)}))
        at.to_csv(self.outdir2 + 'veg_panel_AR1.csv')
        print(at.round(3).to_string())
        panels = [('M_duration', 'SPEI03', 'a  Current-year SPEI03 (per unit)'),
                  ('M_duration', 'dur_prev', 'b  Duration (per drought year before)'),
                  ('M_duration', 'SPEI03_x_dur', 'c  SPEI03 × duration'),
                  ('M_severity', 'sev_prev', 'd  Severity (per unit before)'),
                  ('M_frequency', 'freq_prev10', 'e  Frequency (per MYD, last 10 yr)'),
                  ('M_recovery', 'since_dry', 'f  Years since drought (per yr)')]
        gl = self.groups_sel
        y = np.arange(len(gl))[::-1]
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(1, 7, figsize=(34, 6.5), gridspec_kw={'wspace': 0.12})
            for ax, (m, term, title) in zip(axs[:6], panels):
                for yi, g in zip(y, gl):
                    r = res[(res['model'] == m) & (res['group'] == g) & (res['term'] == term)]
                    if len(r):
                        r = r.iloc[0]
                        ax.errorbar(r['coef'], yi, xerr=[[r['coef'] - r['lo']], [r['hi'] - r['coef']]], fmt='o',
                                    color=self.group_colors[g], ms=11, lw=3, capsize=5)
                ax.axvline(0, color='k', lw=1)
                ax.set_yticks(y)
                ax.set_yticklabels(gl if ax is axs[0] else [], fontsize=20)
                ax.set_title(title, loc='left', fontweight='bold', fontsize=17)
                ax.spines[['top', 'right']].set_visible(False)
                ax.set_ylim(-0.6, len(gl) - 0.4)
            axs[0].set_xlabel('Effect on LAI anomaly (%)')
            ax = axs[6]
            for yi, g in zip(y, gl):
                if g in at.index:
                    r = at.loc[g]
                    ax.errorbar(r['AR1_median'], yi, xerr=[[r['AR1_median'] - r['AR1_q25']], [r['AR1_q75'] - r['AR1_median']]],
                                fmt='s', color=self.group_colors[g], ms=11, lw=3, capsize=5)
            ax.axvline(0, color='k', lw=1)
            ax.set_yticks(y)
            ax.set_yticklabels([])
            ax.set_ylim(-0.6, len(gl) - 0.4)
            ax.set_xlabel('median, 25–75%')
            ax.set_title('g  LAI memory (AR1)', loc='left', fontweight='bold', fontsize=17)
            ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir2 + 'Fig_veg_panel_drought.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Fig_veg_panel_drought.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_veg_panel_drought')


class Veg_trend_decomposition(Veg_panel_drought):
    ## 2026-12-03: why is browning most common in forest when grass and shrub respond more to the current year?
    ##   split the LAI trend 2000-2024 of every megadrought pixel into the parts of the fixed-effects models of
    ##   Veg_panel_drought (coefficients of its own vegetation group):
    ##     current year   b_SPEI03 x SPEI03
    ##     multiyear drought (memory)  M_duration: b_dur x dur_prev + b_int x SPEI03 x dur_prev
    ##                                 M_severity: b_sev x sev_prev;  M_frequency: b_freq x freq_prev10
    ##     fire           sum of b_period x fire period
    ##     residual       observed - (current year + multiyear drought + fire)
    ##   trend = OLS slope 2000-2024 of each part per pixel (% per decade; pixels with >= 20 years)
    ## input : veg_panel_drought.df and veg_panel_drought_models.csv (Veg_panel_drought().run() first)
    ## output: {R2}\03_response\forest_browning\
    ##   veg_trend_parts_pixels.df     per pixel: group, class, LAI trend class, slope of each part (3 models)
    ##   veg_trend_parts.csv           area-weighted mean slope of each part per group (and forest per trend class)
    ##   Fig_veg_trend_parts.png / .pdf
    ##     a parts of the trend per vegetation group (M_duration), observed trend as a black diamond
    ##     b forest by its LAI trend class (browning / no trend / greening)
    ##     c multiyear-drought part under the three models (duration / severity / frequency)
    ##     d observed trend per group (box: 25-75%, line: median), share of pixels with trend < -5 %/decade
    ##   + scale_check: best SPEI scale per group and SPEI trend 2000-2024 per fixed scale (Fig_veg_scale_trend)
    def __init__(self):
        super().__init__()
        self.parts = ['current year', 'multiyear drought', 'fire', 'residual']
        self.part_colors = {'current year': '#4393C3', 'multiyear drought': '#B2182B', 'fire': '#FF7F00',
                            'residual': '#BDBDBD'}
        self.memory_terms = {'M_duration': ['dur_prev', 'SPEI03_x_dur'], 'M_severity': ['sev_prev'],
                             'M_frequency': ['freq_prev10']}

    def slopes(self, P, col):
        Y = P.pivot_table(index='pix', columns='year', values=col).reindex(columns=self.years2)
        y = Y.values
        x = self.years2.astype(float)
        ok = np.isfinite(y)
        n = ok.sum(axis=1)
        xm = np.where(ok, x[None, :], np.nan)
        xc = xm - np.nanmean(xm, axis=1)[:, None]
        yc = y - np.nanmean(y, axis=1)[:, None]
        b = np.nansum(xc * yc, axis=1) / np.nansum(xc ** 2, axis=1) * 10
        return pd.Series(np.where(n >= 20, b, np.nan), index=Y.index)

    def scale_check(self, out):
        ## 2026-12-03: which water timescale does each vegetation group follow, and did that timescale keep drying?
        ##   best scale (largest r of detrended GS LAI vs SPEI, 1982-2024) per group, area %;
        ##   OLS trend 2000-2024 of the GS SPEI at every fixed scale (per decade), area-weighted mean per group,
        ##   and of the SPEI at the pixel's own best scale (SPEI_slope of the trend df)
        ## output: veg_best_scale_share.csv, veg_SPEI_trend_by_scale.csv, Fig_veg_scale_trend.png / .pdf
        from decoupling_regions import Decoupling_regions_best
        R = Decoupling_regions_best()
        bs = T.load_df(R.best_dff)['best_scale'].reindex(out.index)
        out = out.copy()
        out['best_scale'] = bs.values
        out['SPEI_slope_best'] = T.load_df(self.trend_dff)['SPEI_slope'].reindex(out.index).values
        sp = T.load_df(R.spei_dff)
        sp = sp[(sp['year'] >= self.years2[0]) & (sp['year'] <= self.years2[-1]) & sp['pix'].isin(set(out.index))]
        x = self.years2.astype(float) - self.years2.mean()
        for sc in R.scales:
            Y = sp.pivot_table(index='pix', columns='year', values=f'growing_{sc}').reindex(index=out.index, columns=self.years2).values
            out[f'trend_{sc}'] = (Y - Y.mean(axis=1)[:, None]) @ x / np.sum(x ** 2) * 10
        gl = self.groups_sel
        sh = []
        for g in gl:
            d = out[out['group'] == g]
            w = d['area_weight'].values
            sh.append([g] + [np.sum(w[d['best_scale'].values == sc]) / np.sum(w) * 100 for sc in R.scales + ['no positive r']])
        sh = pd.DataFrame(sh, columns=['group'] + R.scales + ['no positive r'])
        sh.to_csv(self.outdir2 + 'veg_best_scale_share.csv', index=False)
        tr = []
        for g in gl:
            d = out[out['group'] == g]
            w = d['area_weight'].values
            row = [g]
            for c in [f'trend_{sc}' for sc in R.scales] + ['SPEI_slope_best']:
                v = d[c].values.astype(float); ok = np.isfinite(v)
                row.append(np.sum(v[ok] * w[ok]) / np.sum(w[ok]))
            tr.append(row)
        tr = pd.DataFrame(tr, columns=['group'] + [f'trend_{sc}' for sc in R.scales] + ['trend_own_best_scale'])
        tr.to_csv(self.outdir2 + 'veg_SPEI_trend_by_scale.csv', index=False)
        print(sh.round(1).to_string()); print(tr.round(3).to_string())
        months = [int(sc[4:]) for sc in R.scales]
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(1, 3, figsize=(28, 7), gridspec_kw={'width_ratios': [1.2, 1.1, 0.8], 'wspace': 0.35})
            ax = axs[0]
            y = np.arange(len(gl))[::-1]
            left = np.zeros(len(gl))
            cm = plt.get_cmap('YlGnBu')
            for k, sc in enumerate(R.scales + ['no positive r']):
                v = sh[sc].values
                c = cm(0.15 + 0.85 * k / (len(R.scales) - 1)) if sc != 'no positive r' else '#D9D9D9'
                ax.barh(y, v, left=left, color=c, height=0.7, label=sc.replace('SPEI', '') + ' mo' if sc != 'no positive r' else 'no r > 0')
                left += v
            ax.set_yticks(y)
            ax.set_yticklabels(gl, fontsize=19)
            ax.set_xlabel('% of area')
            ax.legend(frameon=False, fontsize=15, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.15))
            ax.set_title('a  Water timescale each group follows (best scale)', loc='left', fontweight='bold', fontsize=19)
            ax.spines[['top', 'right']].set_visible(False)
            ax = axs[1]
            for g in gl:
                t = tr[tr['group'] == g].iloc[0]
                ax.plot(months, [t[f'trend_{sc}'] for sc in R.scales], '-o', color=self.group_colors[g], lw=3, ms=9, label=g)
            ax.axhline(0, color='k', lw=1)
            ax.set_xticks(months)
            ax.set_xlabel('SPEI scale (months)')
            ax.set_ylabel('SPEI trend 2000–2024 (/decade)')
            ax.legend(frameon=False, fontsize=15)
            ax.set_title('b  Short scales flat, long scales drying?', loc='left', fontweight='bold', fontsize=19)
            ax.spines[['top', 'right']].set_visible(False)
            ax = axs[2]
            ax.barh(y, tr['trend_own_best_scale'].values, color=[self.group_colors[g] for g in gl], height=0.7)
            ax.axvline(0, color='k', lw=1)
            ax.set_yticks(y)
            ax.set_yticklabels([])
            ax.set_xlabel('SPEI trend 2000–2024 (/decade)')
            ax.set_title('c  At each pixel\'s own scale', loc='left', fontweight='bold', fontsize=19)
            ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir2 + 'Fig_veg_scale_trend.png', dpi=250, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Fig_veg_scale_trend.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_veg_scale_trend')

    def run(self):
        P = T.load_df(self.outdir2 + self.panel_name + '.df')
        coef = pd.read_csv(self.outdir2 + 'veg_panel_drought_models.csv')
        fire = [n for n, _, _ in self.fire_periods]
        P['SPEI03_x_dur'] = P['SPEI03'] * P['dur_prev']
        out = P.groupby('pix')[['group', 'class', 'lai_cls', 'area_weight']].first()
        out['observed'] = self.slopes(P, 'LAI_anom').reindex(out.index)
        for m, mterms in self.memory_terms.items():
            cur = np.zeros(len(P)); mem = np.zeros(len(P)); fir = np.zeros(len(P))
            for g in self.groups_sel:
                c = coef[(coef['model'] == m) & (coef['group'] == g)].set_index('term')['coef']
                gm = (P['group'] == g).values
                cur[gm] = c['SPEI03'] * P.loc[gm, 'SPEI03'].values
                mem[gm] = sum(c[t] * P.loc[gm, t].values for t in mterms)
                fir[gm] = sum(c[f] * P.loc[gm, f].values.astype(float) for f in fire if f in c.index)
            P['_cur'], P['_mem'], P['_fire'] = cur, mem, fir
            for col, part in [('_cur', 'current year'), ('_mem', 'multiyear drought'), ('_fire', 'fire')]:
                out[f'{part}|{m}'] = self.slopes(P, col).reindex(out.index)
            out[f'residual|{m}'] = out['observed'] - out[[f'{p}|{m}' for p in self.parts[:3]]].sum(axis=1)
        T.save_df(out, self.outdir2 + 'veg_trend_parts_pixels.df')
        self.scale_check(out)   ## 2026-12-03: best scale per group and SPEI trend per scale
        ## area-weighted means
        def wmean(d, col):
            v, w = d[col].values.astype(float), d['area_weight'].values.astype(float)
            ok = np.isfinite(v)
            return np.sum(v[ok] * w[ok]) / np.sum(w[ok]) if ok.any() else np.nan
        rows = []
        sets = [(g, 'all', out[out['group'] == g]) for g in self.groups_sel] + \
               [('Forest', t, out[(out['group'] == 'Forest') & (out['lai_cls'] == t)]) for t in ['browning', 'no trend', 'greening']]
        for g, t, d in sets:
            row = [g, t, len(d), wmean(d, 'observed'),
                   np.sum(d['area_weight'].values[d['observed'].values < -5]) / np.sum(d['area_weight'].values) * 100]
            for m in self.memory_terms:
                row += [wmean(d, f'{p}|{m}') for p in self.parts]
            rows.append(row)
        cols = ['group', 'LAI_trend', 'n_pix', 'observed', 'area_slope_lt_-5_%'] + \
               [f'{p}|{m}' for m in self.memory_terms for p in self.parts]
        tab = pd.DataFrame(rows, columns=cols)
        tab.to_csv(self.outdir2 + 'veg_trend_parts.csv', index=False)
        print(tab.round(2).T.to_string())
        ## figure
        gl = self.groups_sel
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(1, 4, figsize=(32, 7.5), gridspec_kw={'width_ratios': [1.4, 0.9, 1, 1], 'wspace': 0.32})
            for ax, (keys, labels, L, title) in zip(axs[:2], [
                    ([(g, 'all') for g in gl], gl, 'a', 'Parts of the LAI trend 2000–2024'),
                    ([('Forest', t) for t in ['browning', 'no trend', 'greening']], ['browning', 'no trend', 'greening'],
                     'b', 'Forest, by LAI trend')]):
                x = np.arange(len(keys))
                wd = 0.8 / len(self.parts)
                for k, p in enumerate(self.parts):
                    v = [tab[(tab['group'] == g) & (tab['LAI_trend'] == t)][f'{p}|M_duration'].values[0] for g, t in keys]
                    ax.bar(x - 0.4 + wd * (k + 0.5), v, width=wd, color=self.part_colors[p], label=p if L == 'a' else None)
                obs = [tab[(tab['group'] == g) & (tab['LAI_trend'] == t)]['observed'].values[0] for g, t in keys]
                ax.scatter(x, obs, marker='D', s=160, color='k', zorder=5, label='observed' if L == 'a' else None)
                ax.axhline(0, color='k', lw=1)
                ax.set_xticks(x)
                ax.set_xticklabels([l.replace(' ', '\n') for l in labels], fontsize=18)
                if L == 'a':
                    ax.set_ylabel('LAI trend (% per decade)')
                    ax.legend(frameon=False, fontsize=16, loc='lower left', ncol=1)
                ax.set_title(f'{L}  {title}', loc='left', fontweight='bold', fontsize=20)
                ax.spines[['top', 'right']].set_visible(False)
            ax = axs[2]
            x = np.arange(len(gl))
            for k, (m, lab, mk) in enumerate([('M_duration', 'duration', 'o'), ('M_severity', 'severity', 's'),
                                              ('M_frequency', 'frequency', '^')]):
                v = [tab[(tab['group'] == g) & (tab['LAI_trend'] == 'all')][f'multiyear drought|{m}'].values[0] for g in gl]
                ax.scatter(x + (k - 1) * 0.2, v, marker=mk, s=150, color='#B2182B', alpha=[1, 0.7, 0.45][k], label=lab)
            ax.axhline(0, color='k', lw=1)
            ax.set_xticks(x)
            ax.set_xticklabels([l.replace(' ', '\n') for l in gl], fontsize=18)
            ax.set_ylabel('multiyear-drought part (% per decade)')
            ax.legend(frameon=False, fontsize=16)
            ax.set_title('c  Same with three MYD metrics', loc='left', fontweight='bold', fontsize=20)
            ax.spines[['top', 'right']].set_visible(False)
            ax = axs[3]
            data = [out.loc[out['group'] == g, 'observed'].dropna().values for g in gl]
            bp = ax.boxplot(data, positions=x, widths=0.6, showfliers=False, patch_artist=True, whis=(10, 90))
            for patch, g in zip(bp['boxes'], gl):
                patch.set_facecolor(self.group_colors[g])
                patch.set_alpha(0.7)
            for med in bp['medians']:
                med.set_color('k')
            ylim = ax.get_ylim()
            for xi, g in zip(x, gl):
                v = tab[(tab['group'] == g) & (tab['LAI_trend'] == 'all')]['area_slope_lt_-5_%'].values[0]
                ax.text(xi, ylim[1], f'{v:.0f}%', ha='center', va='bottom', fontsize=16)
            ax.axhline(0, color='k', lw=1)
            ax.axhline(-5, color='#B35806', lw=1.5, ls='--')
            ax.set_xticks(x)
            ax.set_xticklabels([l.replace(' ', '\n') for l in gl], fontsize=18)
            ax.set_ylabel('observed LAI trend (% per decade)')
            ax.set_title('d  Observed trend (above: % < −5)', loc='left', fontweight='bold', fontsize=20)
            ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir2 + 'Fig_veg_trend_parts.png', dpi=250, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Fig_veg_trend_parts.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_veg_trend_parts')


class Veg_trend_event(Veg_trend_decomposition):
    ## 2026-12-03: drought as a trend (own best-scale SPEI) and as events (multiyear droughts): which one does each
    ##   vegetation group respond to? panel of Veg_panel_drought (megadrought area, 2000-2024, burned + unburned)
    ## predictors (per pixel-year):
    ##   SPEI03            current year
    ##   SPEI_best_trend   trend part of the pixel's own best-scale GS SPEI: b_i x (year - 2012), b_i = OLS slope
    ##                     2000-2024 (persistent drying the vegetation actually follows)
    ##   event             multiyear-drought events before t (GS SPEI12 <= -1, as Chen et al. 2025), one per model:
    ##                     dur_prev (duration), sev_prev (severity), freq_prev10 (frequency, last 10 yr)
    ##   fire periods      as in Veg_panel_drought
    ## models per group: two-way fixed effects (pixel and year, demeaned by alternating projections), area-weighted,
    ##   SE clustered by 1 deg block; sequential: M1 SPEI03 + fire, M2 + SPEI_best_trend, M3_x + event x
    ##   within R2 of each step -> does the trend add to the current year, do the events add to the trend?
    ## trend link: slope 2000-2024 of each fitted part (M3_dur, M3_sev, M3_freq) per pixel, % per decade
    ## output: {R2}\03_response\forest_browning\
    ##   veg_trend_event_models.csv, veg_trend_event_parts.csv, Fig_veg_trend_event.png / .pdf
    ##   a SPEI03, b SPEI_best_trend, c events (3 metrics) coefficients by group, d within R2 gain of the trend and
    ##   of the events, e parts of the LAI trend (M3 with duration) by group and for browning forest
    def __init__(self):
        super().__init__()
        self.events = [('dur_prev', 'duration', 'o'), ('sev_prev', 'severity', 's'), ('freq_prev10', 'frequency', '^')]

    def add_best_trend(self, P):
        from decoupling_regions import Decoupling_regions_best
        R = Decoupling_regions_best()
        pixs = P['pix'].unique()
        bs = T.load_df(R.best_dff)['best_scale'].reindex(pixs)
        sp = T.load_df(R.spei_dff)
        sp = sp[(sp['year'] >= self.years2[0]) & (sp['year'] <= self.years2[-1]) & sp['pix'].isin(set(pixs))]
        x = self.years2.astype(float) - self.years2.mean()
        slope = pd.Series(np.nan, index=pixs)
        for sc in R.scales:
            m = bs.index[bs.values == sc]
            if len(m) == 0:
                continue
            Y = sp.pivot_table(index='pix', columns='year', values=f'growing_{sc}').reindex(index=m, columns=self.years2).values
            slope[m] = (Y - Y.mean(axis=1)[:, None]) @ x / np.sum(x ** 2)
        P['best_slope'] = slope.reindex(P['pix']).values
        P['SPEI_best_trend'] = P['best_slope'] * (P['year'] - self.years2.mean())
        return P

    def twfe(self, d, xcols, n_iter=15):
        ## two-way fixed effects (pixel, year) by alternating demeaning; weighted OLS; SE clustered by 1 deg block
        cols = ['LAI_anom'] + xcols
        Z = d[cols].astype(float).copy()
        for _ in range(n_iter):
            Z = Z - Z.groupby(d['pix'].values).transform('mean')
            Z = Z - Z.groupby(d['year'].values).transform('mean')
        y, X = Z['LAI_anom'].values, Z[xcols].values
        w = d['area_weight'].values.astype(float)
        XtWX = (X * w[:, None]).T @ X
        beta = np.linalg.solve(XtWX, (X * w[:, None]).T @ y)
        e = y - X @ beta
        r2 = 1 - np.sum(w * e ** 2) / np.sum(w * y ** 2)
        g = (np.floor(d['lon'].values) * 1000 + np.floor(d['lat'].values)).astype(int)
        U = pd.DataFrame(X * (w * e)[:, None]).groupby(g).sum().values
        inv = np.linalg.inv(XtWX)
        se = np.sqrt(np.diag(inv @ (U.T @ U) @ inv))
        return beta, se, r2

    def run(self):
        P = T.load_df(self.outdir2 + self.panel_name + '.df')
        P = self.add_best_trend(P)
        fire = [n for n, _, _ in self.fire_periods]
        rows, parts = [], []
        for g in self.groups_sel:
            d = P[P['group'] == g].dropna(subset=['LAI_anom', 'SPEI03', 'SPEI_best_trend', 'dur_prev', 'sev_prev', 'freq_prev10']).copy()
            fg = [f for f in fire if d[f].sum() >= 30]
            for f in fg:
                d[f] = d[f].astype(float)
            specs = [('M1', ['SPEI03'] + fg), ('M2', ['SPEI03', 'SPEI_best_trend'] + fg)] + \
                    [(f'M3_{lab}', ['SPEI03', 'SPEI_best_trend', ev] + fg) for ev, lab, _ in self.events]
            for name, xc in specs:
                b, se, r2 = self.twfe(d, xc)
                for t, bb, ss in zip(xc, b, se):
                    rows.append([g, name, t, bb, ss, bb - 1.96 * ss, bb + 1.96 * ss, r2, len(d)])
                if name.startswith('M3'):
                    c = dict(zip(xc, b))
                    ev = xc[2]
                    tmp = d[['pix', 'year']].copy()
                    tmp['current year'] = c['SPEI03'] * d['SPEI03'].values
                    tmp['long-scale trend'] = c['SPEI_best_trend'] * d['SPEI_best_trend'].values
                    tmp['events'] = c[ev] * d[ev].values
                    tmp['fire'] = sum(c[f] * d[f].values for f in fg) if fg else 0.0
                    tmp['observed'] = d['LAI_anom'].values
                    sl = pd.DataFrame({k: self.slopes(tmp, k) for k in ['observed', 'current year', 'long-scale trend', 'events', 'fire']})
                    sl['residual'] = sl['observed'] - sl[['current year', 'long-scale trend', 'events', 'fire']].sum(axis=1)
                    info = d.groupby('pix')[['area_weight', 'lai_cls']].first().reindex(sl.index)
                    for sub, msk in [('all', np.ones(len(sl), bool)), ('browning', (info['lai_cls'] == 'browning').values)]:
                        if sub == 'browning' and g != 'Forest':
                            continue
                        ww = info['area_weight'].values[msk]
                        row = [g, sub, name, int(msk.sum())]
                        for k in ['observed', 'current year', 'long-scale trend', 'events', 'fire', 'residual']:
                            v = sl[k].values[msk]; ok = np.isfinite(v)
                            row.append(np.sum(v[ok] * ww[ok]) / np.sum(ww[ok]))
                        parts.append(row)
        res = pd.DataFrame(rows, columns=['group', 'model', 'term', 'coef', 'se', 'lo', 'hi', 'R2_within', 'n'])
        res.to_csv(self.outdir2 + 'veg_trend_event_models.csv', index=False)
        parts = pd.DataFrame(parts, columns=['group', 'pixels', 'model', 'n_pix', 'observed', 'current year',
                                             'long-scale trend', 'events', 'fire', 'residual'])
        parts.to_csv(self.outdir2 + 'veg_trend_event_parts.csv', index=False)
        print(res[~res['term'].isin(fire)].round(3).to_string())
        print(parts.round(2).to_string())
        ## figure
        gl = self.groups_sel
        y = np.arange(len(gl))[::-1]
        part_cols = {'current year': '#4393C3', 'long-scale trend': '#6A51A3', 'events': '#B2182B', 'fire': '#FF7F00',
                     'residual': '#BDBDBD'}
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(1, 5, figsize=(36, 7.5), gridspec_kw={'width_ratios': [1, 1, 1, 1, 1.6], 'wspace': 0.25})
            for ax, (term, title, L) in zip(axs[:2], [('SPEI03', 'Current year (per SPEI unit)', 'a'),
                                                      ('SPEI_best_trend', 'Long-scale trend (per SPEI unit)', 'b')]):
                for yi, g in zip(y, gl):
                    r = res[(res['group'] == g) & (res['model'] == 'M3_duration') & (res['term'] == term)].iloc[0]
                    ax.errorbar(r['coef'], yi, xerr=[[r['coef'] - r['lo']], [r['hi'] - r['coef']]], fmt='o',
                                color=self.group_colors[g], ms=11, lw=3, capsize=5)
                ax.axvline(0, color='k', lw=1)
                ax.set_yticks(y); ax.set_yticklabels(gl if L == 'a' else [], fontsize=19)
                ax.set_xlabel('Effect on LAI (%)')
                ax.set_title(f'{L}  {title}', loc='left', fontweight='bold', fontsize=18)
                ax.spines[['top', 'right']].set_visible(False)
            ax = axs[2]
            for k, (ev, lab, mk) in enumerate(self.events):
                for yi, g in zip(y, gl):
                    r = res[(res['group'] == g) & (res['model'] == f'M3_{lab}') & (res['term'] == ev)].iloc[0]
                    ax.errorbar(r['coef'], yi + (1 - k) * 0.22, xerr=[[r['coef'] - r['lo']], [r['hi'] - r['coef']]], fmt=mk,
                                color=self.group_colors[g], ms=10, lw=2.5, capsize=4, label=lab if yi == y[0] else None)
            ax.axvline(0, color='k', lw=1)
            ax.set_yticks(y); ax.set_yticklabels([])
            ax.set_xlabel('Effect on LAI (%)')
            ax.legend(frameon=False, fontsize=15, loc='lower right')
            ax.set_title('c  Multiyear-drought events', loc='left', fontweight='bold', fontsize=18)
            ax.spines[['top', 'right']].set_visible(False)
            ax = axs[3]
            for yi, g in zip(y, gl):
                r2 = res[res['group'] == g].groupby('model')['R2_within'].first()
                gain_t = (r2['M2'] - r2['M1']) * 100
                gain_e = (r2['M3_duration'] - r2['M2']) * 100
                ax.barh(yi + 0.18, gain_t, height=0.34, color='#6A51A3', label='+ long-scale trend' if yi == y[0] else None)
                ax.barh(yi - 0.18, gain_e, height=0.34, color='#B2182B', label='+ events (duration)' if yi == y[0] else None)
            ax.set_yticks(y); ax.set_yticklabels([])
            ax.set_xlabel('gain in within R² (% points)')
            ax.legend(frameon=False, fontsize=15, loc='lower right')
            ax.set_title('d  What each step adds', loc='left', fontweight='bold', fontsize=18)
            ax.spines[['top', 'right']].set_visible(False)
            ax = axs[4]
            keys = [(g, 'all') for g in gl] + [('Forest', 'browning')]
            labs = gl + ['Forest\nbrowning']
            x = np.arange(len(keys))
            pl = ['current year', 'long-scale trend', 'events', 'fire', 'residual']
            wd = 0.8 / len(pl)
            for k, p in enumerate(pl):
                v = [parts[(parts['group'] == g) & (parts['pixels'] == s_) & (parts['model'] == 'M3_duration')][p].values[0] for g, s_ in keys]
                ax.bar(x - 0.4 + wd * (k + 0.5), v, width=wd, color=part_cols[p], label=p)
            obs = [parts[(parts['group'] == g) & (parts['pixels'] == s_) & (parts['model'] == 'M3_duration')]['observed'].values[0] for g, s_ in keys]
            ax.scatter(x, obs, marker='D', s=160, color='k', zorder=5, label='observed')
            ax.axhline(0, color='k', lw=1)
            ax.set_xticks(x); ax.set_xticklabels([l.replace(' ', '\n') if '\n' not in l else l for l in labs], fontsize=16)
            ax.set_ylabel('LAI trend 2000–2024 (% per decade)')
            ax.legend(frameon=False, fontsize=14, loc='lower left', ncol=2)
            ax.set_title('e  Parts of the LAI trend', loc='left', fontweight='bold', fontsize=18)
            ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir2 + 'Fig_veg_trend_event.png', dpi=220, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Fig_veg_trend_event.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_veg_trend_event')


class Veg_GAMM(Veg_trend_decomposition):
    ## 2026-12-03 (SI): additive model per pixel-year, megadrought area, 2000-2024, burned + unburned:
    ##   LAI'_it = a_i + b t + f1(SPEI03_it) + f2(drought history_i,t-1) + f3(years since fire_it) + e_it
    ##   a_i       pixel effect (fixed, by demeaning within pixel; with ~1000+ pixels per group this matches a random
    ##             intercept closely)
    ##   b t       linear time trend (t = year - 2012), reported per decade
    ##   f1        current-year GS SPEI at the pixel's own best scale (self.water_var = 'SPEI_best'; 'SPEI03' possible)
    ##   f2        drought history before t: self.history = 'sev_prev' (accumulated deficit of the drought run just
    ##             before t, GS SPEI12 <= -1) or 'dur_prev' (its length)
    ##   f3        years since fire (single-year burned fraction >= 0.1), 0 for never burned / before the fire
    ##   f1-f3     cubic B-splines (6 basis functions, knots at quantiles), unpenalised; curves relative to SPEI03 = 0,
    ##             no prior drought, no fire; 95% CI from SE clustered by 1 deg block; area-weighted
    ## groups: self.groups_fit (Forest only, or all five)
    ## trend decomposition: per pixel-year LAI_hat = C_water (f1, best-scale SPEI) + C_single + C_multi (drought before t) + C_fire (f3) [+ C_other (b t) if time_trend];
    ##   OLS slope 2000-2024 of each part per pixel (% per decade), residual = observed - sum of parts;
    ##   area-weighted mean per group and for browning forest
    ## output: {R2}\03_response\forest_browning\GAMM_curves.csv, GAMM_trend.csv, GAMM_trend_parts.csv,
    ##   Fig_GAMM_SI.png / .pdf (a-c curves, d remaining linear trend, e trend decomposition)
    def __init__(self):
        super().__init__()
        self.groups_fit = ['Forest', 'Savanna', 'Shrub', 'Grass perennial', 'Grass annual']   ## ['Forest'] = forest only
        self.history = 'sev_prev'
        ## 2026-12-03: f2 as the type of the drought just before t: 'type' = none (reference) / single-year (run of 1)
        ##   / multiyear (run >= 2), from dur_prev; 'spline' = smooth function of self.history
        self.history_mode = 'type'
        ## 2026-12-03: no linear time term by default: LAI' = a_i + f1(best-scale SPEI, accumulated water deficit)
        ##   + single-year + multiyear drought before t + f3(fire); the time term shares the trend with the drying
        self.time_trend = False
        self.water_var = 'SPEI_best'   ## 2026-12-03: current-year GS SPEI at the pixel's own best scale ('SPEI03' = fixed 3 months)
        self.n_basis = 6
        ## 2026-12-05: two more terms for the unexplained forest browning
        ##   f4  GS VPD of the year (TerraClimate, mean over the pixel's growing-season months), smooth: atmospheric
        ##       dryness beyond what the SPEI holds (SPEI already uses PET, so f4 is the VPD effect at a given SPEI)
        ##   f5  years since bark beetle damage (USFS IDS, IDS_processing.py: first year with >= 10% of the pixel inside
        ##       bark beetle mortality polygons), smooth, as f3 for fire; only if IDS_beetle.df exists
        self.use_vpd = False   ## 2026-12-05 (Wen): VPD left out (no effect beyond the SPEI, n.s.); True = with f4
        self.nofire_max = 0.01   ## 2026-12-05: 'no mapped fire' = < 1% of the pixel inside MTBS perimeters 1984-2024
        self.beetle_dff = result_root + rf'\Dataframe\IDS\IDS_beetle.df'
        self.use_beetle = os.path.isfile(self.beetle_dff)

    def bspline(self, x, lo, hi, n):
        from scipy.interpolate import BSpline
        k = 3
        inner = np.linspace(lo, hi, n - k + 1)
        t = np.r_[[lo] * k, inner, [hi] * k]
        xx = np.clip(x, lo, hi - 1e-9)
        return np.column_stack([BSpline(t, np.eye(n)[j], k, extrapolate=False)(xx) for j in range(n)])

    def fit_group(self, d):
        d = d.dropna(subset=['LAI_anom', self.water_var, self.history] + (['VPD_gs'] if self.use_vpd else [])).copy()
        ranges = {self.water_var: tuple(np.nanpercentile(d[self.water_var], [1, 99])),
                  self.history: (0.0, max(np.nanpercentile(d[self.history], 99), 1e-3))}
        B1 = self.bspline(d[self.water_var].values, *ranges[self.water_var], self.n_basis)[:, 1:]
        if self.history_mode == 'type':
            B2 = np.column_stack([(d['dur_prev'].values == 1), (d['dur_prev'].values >= 2)]).astype(float)
        else:
            B2 = self.bspline(d[self.history].values, *ranges[self.history], self.n_basis)[:, 1:]
        post = d['t_fire'].between(0, 30).values
        tsf = np.where(post, d['t_fire'].values, 0.0)
        fire_on = post.sum() >= 200
        B3 = self.bspline(tsf, 0, 24, self.n_basis) * post[:, None] if fire_on else np.zeros((len(d), 0))
        ## 2026-12-05: f4 VPD, f5 years since bark beetle damage
        if self.use_vpd:
            ranges['VPD_gs'] = tuple(np.nanpercentile(d['VPD_gs'], [1, 99]))
            vref = float(np.nanmedian(d['VPD_gs']))
            B4 = self.bspline(d['VPD_gs'].values, *ranges['VPD_gs'], self.n_basis)[:, 1:]
            r4 = self.bspline(np.array([vref]), *ranges['VPD_gs'], self.n_basis)[:, 1:]
        else:
            B4 = np.zeros((len(d), 0)); r4 = np.zeros((1, 0)); vref = np.nan
        post_b = d['t_beetle'].between(0, 30).values if (self.use_beetle and 't_beetle' in d.columns) else np.zeros(len(d), bool)
        beetle_on = post_b.sum() >= 200
        tsb = np.where(post_b, d['t_beetle'].values, 0.0) if beetle_on else np.zeros(len(d))
        B5 = self.bspline(tsb, 0, 24, self.n_basis) * post_b[:, None] if beetle_on else np.zeros((len(d), 0))
        T_ = (d['year'].values - 2012.0)[:, None]
        nt = 1 if self.time_trend else 0
        X = np.column_stack(([T_] if nt else []) + [B1, B2, B3, B4, B5])
        y = d['LAI_anom'].values.astype(float)
        g = d['pix'].values
        Xd = X - pd.DataFrame(X).groupby(g).transform('mean').values
        yd = y - pd.Series(y).groupby(g).transform('mean').values
        w = d['area_weight'].values.astype(float)
        XtWX = (Xd * w[:, None]).T @ Xd
        beta = np.linalg.lstsq(XtWX, (Xd * w[:, None]).T @ yd, rcond=None)[0]
        e = yd - Xd @ beta
        r2 = 1 - np.sum(w * e ** 2) / np.sum(w * yd ** 2)
        blk = (np.floor(d['lon'].values) * 1000 + np.floor(d['lat'].values)).astype(int)
        U = pd.DataFrame(Xd * (w * e)[:, None]).groupby(blk).sum().values
        inv = np.linalg.pinv(XtWX)
        V = inv @ (U.T @ U) @ inv
        n1, n2 = B1.shape[1], B2.shape[1]
        n3, n4 = B3.shape[1], B4.shape[1]
        k3 = nt + n1 + n2; k4 = k3 + n3; k5 = k4 + n4
        sl = {'t': slice(0, nt), 'f1': slice(nt, nt + n1), 'f2': slice(nt + n1, k3), 'f3': slice(k3, k4),
              'f4': slice(k4, k5), 'f5': slice(k5, X.shape[1])}
        curves = []
        if self.history_mode == 'type':   ## f2 as two contrasts against no drought just before t
            b, Vb = beta[sl['f2']], V[sl['f2'], sl['f2']]
            for k_, lab_ in enumerate(['single-year', 'multiyear']):
                se_ = np.sqrt(Vb[k_, k_])
                curves.append(['f2', 'drought type before t', k_, b[k_], b[k_] - 1.96 * se_, b[k_] + 1.96 * se_])
        for key, var, lo, hi, ref in [('f1', self.water_var, *ranges[self.water_var], 0.0)] + \
                ([('f2', self.history, *ranges[self.history], 0.0)] if self.history_mode != 'type' else []):
            xs = np.linspace(lo, hi, 60)
            G = self.bspline(xs, lo, hi, self.n_basis)[:, 1:] - self.bspline(np.array([ref]), lo, hi, self.n_basis)[:, 1:]
            b, Vb = beta[sl[key]], V[sl[key], sl[key]]
            fx = G @ b; se = np.sqrt(np.einsum('ij,jk,ik->i', G, Vb, G))
            curves += [[key, var, x_, f_, f_ - 1.96 * s_, f_ + 1.96 * s_] for x_, f_, s_ in zip(xs, fx, se)]
        if fire_on:
            xs = np.linspace(0, 24, 49)
            G = self.bspline(xs, 0, 24, self.n_basis)
            b, Vb = beta[sl['f3']], V[sl['f3'], sl['f3']]
            fx = G @ b; se = np.sqrt(np.einsum('ij,jk,ik->i', G, Vb, G))
            curves += [['f3', 'years since fire', x_, f_, f_ - 1.96 * s_, f_ + 1.96 * s_] for x_, f_, s_ in zip(xs, fx, se)]
        if self.use_vpd:   ## 2026-12-05: relative to the median VPD of the group
            lo, hi = ranges['VPD_gs']
            xs = np.linspace(lo, hi, 60)
            G = self.bspline(xs, lo, hi, self.n_basis)[:, 1:] - r4
            b, Vb = beta[sl['f4']], V[sl['f4'], sl['f4']]
            fx = G @ b; se = np.sqrt(np.einsum('ij,jk,ik->i', G, Vb, G))
            curves += [['f4', 'GS VPD', x_, f_, f_ - 1.96 * s_, f_ + 1.96 * s_] for x_, f_, s_ in zip(xs, fx, se)]
        if beetle_on:
            xs = np.linspace(0, 24, 49)
            G = self.bspline(xs, 0, 24, self.n_basis)
            b, Vb = beta[sl['f5']], V[sl['f5'], sl['f5']]
            fx = G @ b; se = np.sqrt(np.einsum('ij,jk,ik->i', G, Vb, G))
            curves += [['f5', 'years since bark beetle', x_, f_, f_ - 1.96 * s_, f_ + 1.96 * s_] for x_, f_, s_ in zip(xs, fx, se)]
        trend = [beta[0] * 10 if nt else np.nan, np.sqrt(V[0, 0]) * 10 if nt else np.nan, r2, len(d), d['pix'].nunique(),
                 int(post.sum())]
        ## parts per pixel-year (relative to SPEI03 = 0 / no prior drought / no fire)
        r1 = self.bspline(np.array([0.0]), *ranges[self.water_var], self.n_basis)[:, 1:]
        r2_ = 0.0 if self.history_mode == 'type' else self.bspline(np.array([0.0]), *ranges[self.history], self.n_basis)[:, 1:]
        tmp = d[['pix', 'year']].copy()
        tmp['C_water'] = (B1 - r1) @ beta[sl['f1']]
        tmp['C_history'] = (B2 - r2_) @ beta[sl['f2']]
        if self.history_mode == 'type':   ## 2026-12-03: the two drought types separately
            tmp['C_single'] = B2[:, 0] * beta[sl['f2']][0]
            tmp['C_multi'] = B2[:, 1] * beta[sl['f2']][1]
        else:
            tmp['C_single'] = 0.0
            tmp['C_multi'] = tmp['C_history']
        tmp['C_fire'] = B3 @ beta[sl['f3']] if fire_on else 0.0
        tmp['C_vpd'] = (B4 - r4) @ beta[sl['f4']] if self.use_vpd else 0.0   ## 2026-12-05
        tmp['C_beetle'] = B5 @ beta[sl['f5']] if beetle_on else 0.0
        tmp['C_other'] = beta[0] * T_[:, 0] if nt else 0.0
        tmp['observed'] = y
        sl_ = pd.DataFrame({k: self.slopes(tmp, k) for k in ['observed', 'C_water', 'C_history', 'C_single', 'C_multi', 'C_fire',
                                                             'C_vpd', 'C_beetle', 'C_other']})
        sl_['residual'] = sl_['observed'] - sl_[['C_water', 'C_history', 'C_fire', 'C_vpd', 'C_beetle', 'C_other']].sum(axis=1)
        icols = ['area_weight', 'lai_cls', 'lon', 'lat'] + (['burn_frac_all'] if 'burn_frac_all' in d.columns else [])
        info = d.groupby('pix')[icols].first().reindex(sl_.index)
        sl_['area_weight'] = info['area_weight'].values
        sl_['lai_cls'] = info['lai_cls'].values
        ## 2026-12-05: no mapped fire = MTBS perimeters 1984-2024 cover < 1% of the pixel
        sl_['nofire'] = (info['burn_frac_all'].values < self.nofire_max) if 'burn_frac_all' in info.columns else False
        sl_['block'] = (np.floor(info['lon'].values) * 1000 + np.floor(info['lat'].values)).astype(int)
        ## 2026-12-03: per-pixel trend of every model column (same order as beta), so each part's trend = Zs @ beta;
        ##   used to carry the coefficient uncertainty into the CI of the contributions
        Z = np.column_stack(([T_] if nt else []) + [B1 - r1, B2, B3, B4 - r4, B5])
        zt = d[['pix', 'year']].copy()
        Zs = np.column_stack([self.slopes(zt.assign(z=Z[:, j]), 'z').reindex(sl_.index).values for j in range(Z.shape[1])])
        self._boot = {'Zs': Zs, 'beta': beta, 'V': V, 'sl': sl}
        return curves, trend, sl_

    def block_boot(self, S, cols, n_boot=1000, seed=0, m=None):
        ## 2026-12-03: 95% CI and p of the area-weighted mean trend of each part, with both sources of uncertainty:
        ##   (1) where the pixels are: 1 deg blocks resampled with replacement; (2) the model coefficients: beta drawn
        ##   from N(beta, V) (V clustered by 1 deg block); each part = Zs @ beta, residual = observed - sum of parts
        rng = np.random.default_rng(seed)
        Zs, beta, V, sl = self._boot['Zs'], self._boot['beta'], self._boot['V'], self._boot['sl']
        if m is not None:   ## 2026-12-05: Zs of the subset only (S = sl_[m])
            Zs = Zs[m]
        ub, inv = np.unique(S['block'].values, return_inverse=True)
        w = S['area_weight'].values.astype(float)
        obs = S['observed'].values.astype(float)
        ok = np.isfinite(obs) & np.isfinite(Zs).all(axis=1)
        wz = np.where(ok, w, 0.0)
        num_z = np.column_stack([np.bincount(inv, wz * np.where(ok, Zs[:, j], 0), len(ub)) for j in range(Zs.shape[1])])
        num_o = np.bincount(inv, wz * np.where(ok, obs, 0), len(ub))
        den = np.bincount(inv, wz, len(ub))
        draws = rng.integers(0, len(ub), size=(n_boot, len(ub)))
        cnt = np.stack([np.bincount(d_, minlength=len(ub)) for d_ in draws]).astype(float)   ## n_boot x blocks
        Zm = (cnt @ num_z) / (cnt @ den)[:, None]          ## n_boot x columns
        Om = (cnt @ num_o) / (cnt @ den)
        Bd = rng.multivariate_normal(beta, (V + V.T) / 2, size=n_boot, method='svd')
        part = {'C_water': sl['f1'], 'C_history': sl['f2'], 'C_fire': sl['f3'], 'C_other': sl['t'],
                'C_vpd': sl.get('f4', slice(0, 0)), 'C_beetle': sl.get('f5', slice(0, 0))}   ## 2026-12-05: + VPD, beetle
        nf2 = sl['f2'].stop - sl['f2'].start
        if self.history_mode == 'type' and nf2 == 2:
            part['C_single'] = slice(sl['f2'].start, sl['f2'].start + 1)
            part['C_multi'] = slice(sl['f2'].start + 1, sl['f2'].stop)
        else:
            part['C_single'] = slice(0, 0); part['C_multi'] = sl['f2']
        B = {k: np.einsum('ij,ij->i', Zm[:, v], Bd[:, v]) if v.stop > v.start else np.zeros(n_boot) for k, v in part.items()}
        B['observed'] = Om
        B['residual'] = Om - (B['C_water'] + B['C_history'] + B['C_fire'] + B['C_vpd'] + B['C_beetle'] + B['C_other'])
        B['other_single'] = B['residual'] + B['C_single']
        out = []
        for k in cols:
            b = B[k]
            lo, hi = np.nanpercentile(b, [2.5, 97.5])
            p = min(1.0, 2 * min(np.mean(b <= 0), np.mean(b >= 0)))
            out += [lo, hi, p]
        return out

    def add_best_spei(self, P):
        ## 2026-12-03: current-year GS SPEI at each pixel's best scale (best_scale_LAI_detrended.df)
        from decoupling_regions import Decoupling_regions_best
        R = Decoupling_regions_best()
        pixs = P['pix'].unique()
        bs = T.load_df(R.best_dff)['best_scale'].reindex(pd.Index(list(pixs), tupleize_cols=False))
        sp = T.load_df(R.spei_dff)
        sp = sp[(sp['year'] >= self.years2[0]) & (sp['year'] <= self.years2[-1]) & sp['pix'].isin(set(pixs))]
        val = pd.DataFrame(np.nan, index=pd.Index(list(pixs), tupleize_cols=False), columns=self.years2)
        for sc in R.scales:
            m = bs.index[bs.values == sc]
            if len(m):
                val.loc[m] = sp.pivot_table(index='pix', columns='year', values=f'growing_{sc}').reindex(index=m, columns=self.years2).values
        rows = pd.Index(list(pixs), tupleize_cols=False).get_indexer(pd.Index(list(P['pix'].values), tupleize_cols=False))
        cols = (P['year'].values - self.years2[0]).astype(int)
        P['SPEI_best'] = val.values[rows, cols]
        print('SPEI_best NaN:', int(P['SPEI_best'].isna().sum()), 'of', len(P))
        return P

    def add_vpd(self, P):
        ## 2026-12-05: GS VPD per pixel-year = mean of the TerraClimate monthly VPD over the pixel's growing-season
        ##   months (gs_start - gs_end, as the GS LAI and SPEI); kPa
        from decoupling_drivers import Decoupling_drivers
        Dd = Decoupling_drivers()
        pixs = pd.Index(list(pd.unique(P['pix'])), tupleize_cols=False)
        lai = Dd.load()
        gs = lai.groupby('pix')[['gs_start', 'gs_end']].first()
        gs = gs.reindex(pd.Index(list(gs.index), tupleize_cols=False)).reindex(pixs)
        mon = np.arange(12)[None, :]
        in_win = (mon >= gs['gs_start'].values[:, None] - 1) & (mon <= gs['gs_end'].values[:, None] - 1)
        v = Dd.gs_mean(Dd.monthly('vpd', list(pixs)), in_win)   ## pixel x year (Dd.years)
        yrs = np.asarray(Dd.years)
        rows = pixs.get_indexer(pd.Index(list(P['pix'].values), tupleize_cols=False))
        cols = np.searchsorted(yrs, P['year'].values)
        P['VPD_gs'] = v[rows, cols]
        print('VPD_gs NaN:', int(P['VPD_gs'].isna().sum()), 'of', len(P), '| median', round(float(np.nanmedian(P['VPD_gs'])), 3))
        return P

    def add_beetle(self, P):
        ## 2026-12-05: years since the first bark beetle year of the pixel (IDS_processing.py), NaN if never
        B = T.load_df(self.beetle_dff)
        by = B['beetle_year'].reindex(pd.Index(list(P['pix'].values), tupleize_cols=False)).values
        P['beetle_year'] = by
        P['t_beetle'] = P['year'].values - by
        print('pixels with bark beetle damage:', P.loc[np.isfinite(by), 'pix'].nunique(), 'of', P['pix'].nunique())
        return P

    def run(self):
        P = T.load_df(self.outdir2 + 'veg_panel_drought.df')
        if self.water_var == 'SPEI_best':
            P = self.add_best_spei(P)
        fire_all = T.load_df(self.mtbs_dir + 'MTBS_fire.df')['burn_frac_1984_2024']   ## 2026-12-05
        P['burn_frac_all'] = fire_all.reindex(pd.Index(list(P['pix'].values), tupleize_cols=False)).fillna(0).values
        if self.use_vpd:
            P = self.add_vpd(P)
        if self.use_beetle:
            P = self.add_beetle(P)
        else:
            print('no IDS_beetle.df: model without bark beetles (run IDS_processing.py first)')
        cur, tr, parts = [], [], []
        pl = ['observed', 'C_water', 'C_history', 'C_single', 'C_multi', 'C_fire', 'C_vpd', 'C_beetle', 'C_other', 'residual',
              'other_single']
        for g in self.groups_fit:
            c, t, sl_ = self.fit_group(P[P['group'] == g])
            sl_['other_single'] = sl_['residual'] + sl_['C_single']   ## 2026-12-03: slide attribution, single-year in 'other'
            ## 2026-12-05: + 'browning' = the same fitted model, contributions averaged over the pixels whose LAI
            ##   trend 2000-2024 is significantly negative (lai_cls); the model is not refitted on them
            ## 2026-12-05: + forest without mapped fire (all / browning): how much can drying explain without fire?
            brown = (sl_['lai_cls'] == 'browning').values
            nof = np.asarray(sl_['nofire'], bool) if 'nofire' in sl_.columns else np.zeros(len(sl_), bool)
            for sub, m in [('all', np.ones(len(sl_), bool)), ('browning', brown), ('nofire', nof),
                           ('browning_nofire', brown & nof)]:
                if m.sum() < 20:
                    continue
                ww = sl_['area_weight'].values[m]
                row = [g, sub, int(m.sum())]
                for k in pl:
                    v = sl_[k].values[m]; ok = np.isfinite(v)
                    row.append(np.sum(v[ok] * ww[ok]) / np.sum(ww[ok]))
                ## 2026-12-03: 95% CI and p of each part by 1 deg block bootstrap (1000 draws of blocks with replacement)
                row += self.block_boot(sl_[m], pl, m=m)   ## 2026-12-05: m = rows of the subset in Zs
                parts.append(row)
            cur += [[g] + r for r in c]
            tr.append([g] + t)
            print(g, '| trend %.2f %%/decade | within R2 %.3f | n %d' % (t[0], t[2], t[3]))
        cur = pd.DataFrame(cur, columns=['group', 'term', 'x_name', 'x', 'f', 'lo', 'hi'])
        cur.to_csv(self.outdir2 + 'GAMM_curves.csv', index=False)
        tr = pd.DataFrame(tr, columns=['group', 'trend_per_decade', 'se', 'R2_within', 'n', 'n_pix', 'n_post_fire'])
        tr.to_csv(self.outdir2 + 'GAMM_trend.csv', index=False)
        parts = pd.DataFrame(parts, columns=['group', 'pixels', 'n_pix'] + pl +
                             [f'{k}_{q}' for k in pl for q in ['lo', 'hi', 'p']])
        parts.to_csv(self.outdir2 + 'GAMM_trend_parts.csv', index=False)
        print(parts.round(2).to_string())
        hist_lab = 'Accumulated deficit of the drought before t' if self.history == 'sev_prev' else 'Drought years just before t'
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(1, 5, figsize=(38, 7), gridspec_kw={'width_ratios': [1, 1, 1, 0.7, 1.4], 'wspace': 0.28})
            for ax, (term, xl, L, title) in zip(axs[:3], [('f1', 'Current-year SPEI, own best scale (wetter →)' if self.water_var == 'SPEI_best' else 'Current-year GS SPEI03 (wetter →)', 'a', 'f₁  water'),
                                                          ('f2', hist_lab, 'b', 'f₂  drought history'),
                                                          ('f3', 'Years since fire', 'c', 'f₃  fire history')]):
                if term == 'f2' and self.history_mode == 'type':   ## points: single-year vs multiyear, one per group
                    ng = len(self.groups_fit)
                    for gi, g in enumerate(self.groups_fit):
                        c = cur[(cur['group'] == g) & (cur['term'] == 'f2')].sort_values('x')
                        xs_ = c['x'].values + (gi - (ng - 1) / 2) * 0.12
                        ax.errorbar(xs_, c['f'], yerr=[c['f'] - c['lo'], c['hi'] - c['f']], fmt='o', color=self.group_colors[g],
                                    ms=12 if g == 'Forest' else 9, lw=3, capsize=5)
                    ax.set_xticks([0, 1])
                    ax.set_xticklabels(['single-year\ndrought before', 'multiyear\ndrought before'], fontsize=19)
                    ax.set_xlim(-0.5, 1.5)
                    ax.axhline(0, color='k', lw=1)
                    ax.set_title(f'{L}  {title}', loc='left', fontweight='bold', fontsize=20)
                    ax.set_ylabel('Effect vs no drought before (%)')
                    ax.spines[['top', 'right']].set_visible(False)
                    continue
                for g in self.groups_fit:
                    c = cur[(cur['group'] == g) & (cur['term'] == term)]
                    if len(c) == 0:
                        continue
                    col = self.group_colors[g]
                    ax.fill_between(c['x'], c['lo'], c['hi'], color=col, alpha=0.18, lw=0)
                    ax.plot(c['x'], c['f'], color=col, lw=4 if g == 'Forest' else 2.5, label=g)
                ax.axhline(0, color='k', lw=1)
                ax.set_xlabel(xl)
                if L == 'a':
                    ax.set_ylabel('Partial effect on LAI (%)')
                    ax.legend(frameon=False, fontsize=15)
                ax.set_title(f'{L}  {title}', loc='left', fontweight='bold', fontsize=20)
                ax.spines[['top', 'right']].set_visible(False)
            ax = axs[3]
            yy = np.arange(len(self.groups_fit))[::-1]
            for yi, g in zip(yy, self.groups_fit):
                r = tr[tr['group'] == g].iloc[0]
                if np.isfinite(r['trend_per_decade']):
                    ax.errorbar(r['trend_per_decade'], yi, xerr=1.96 * r['se'], fmt='o', color=self.group_colors[g], ms=11, lw=3, capsize=5)
                else:   ## no time term: within R2 instead
                    ax.barh(yi, r['R2_within'], color=self.group_colors[g], height=0.6)
            ax.axvline(0, color='k', lw=1)
            ax.set_yticks(yy)
            ax.set_yticklabels(self.groups_fit, fontsize=17)
            ax.tick_params(axis='y', pad=8)
            if self.time_trend:
                ax.set_xlabel('β t (% per decade)')
                ax.set_title('d  Remaining linear trend', loc='left', fontweight='bold', fontsize=20)
            else:
                ax.set_xlabel('Within-pixel R²')
                ax.set_title('d  Model fit', loc='left', fontweight='bold', fontsize=20)
            ax.spines[['top', 'right']].set_visible(False)
            ## e: trend decomposition
            ax = axs[4]
            keys = [(g, 'all') for g in self.groups_fit]
            labs = [g.replace(' ', '\n') for g in self.groups_fit]
            x = np.arange(len(keys))
            comp = [('C_water', 'water deficit (f₁)', '#4393C3'), ('C_single', 'single-year drought', '#F4A582'),
                    ('C_multi', 'multiyear drought', '#B2182B'), ('C_fire', 'fire (f₃)', '#FF7F00')] + \
                   ([('C_vpd', 'VPD (f₄)', '#8E44AD')] if self.use_vpd else []) + \
                   ([('C_beetle', 'bark beetle (f₅)', '#5D4037')] if self.use_beetle else []) + [('residual', 'residual', '#BDBDBD')] + ([('C_other', 'linear trend (βt)', '#6A51A3')] if self.time_trend else [])
            wd = 0.8 / len(comp)
            for k, (col, lab, c) in enumerate(comp):
                v = [parts[(parts['group'] == g) & (parts['pixels'] == s_)][col].values[0] for g, s_ in keys]
                ax.bar(x - 0.4 + wd * (k + 0.5), v, width=wd, color=c, label=lab)
            obs = [parts[(parts['group'] == g) & (parts['pixels'] == s_)]['observed'].values[0] for g, s_ in keys]
            ax.scatter(x, obs, marker='D', s=160, color='k', zorder=5, label='observed')
            ax.axhline(0, color='k', lw=1)
            ax.set_xticks(x)
            ax.set_xticklabels(labs, fontsize=16)
            ax.set_ylabel('LAI trend 2000–2024 (% per decade)')
            ax.legend(frameon=False, fontsize=14, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3)   ## below the axes, clear of the forest diamond
            ax.set_title('e  Trend decomposition', loc='left', fontweight='bold', fontsize=20)
            ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir2 + 'Fig_GAMM_SI.png', dpi=250, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Fig_GAMM_SI.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_GAMM_SI')


class Veg_driver_trends(Veg_GAMM):
    ## 2026-12-03 (slide): why forests? drivers by vegetation group, then the model contributions
    ##   a  persistent drying: OLS trend 2000-2024 of the GS SPEI at each pixel's own best scale (SPEI_slope of the
    ##      trend df, per decade); bar = area-weighted mean, whisker = 25-75%
    ##   b  deepening droughts: trend 2000-2024 of the accumulated deficit of the ongoing drought (GS SPEI12 <= -1,
    ##      runs from 1958; MYD_timeseries.series per group), per decade, exact p
    ##   c  fire: trend 2000-2024 of the yearly burned area (MTBS, % of the group's area, per decade), exact p;
    ##      text = % of area burned 2000-2024 (union)
    ##   d  model contributions to the LAI trend 2000-2024 (GAMM_trend_parts.csv of Veg_GAMM): drought (f1 + f2),
    ##      fire (f3), other (b t + residual); diamond = observed
    ## output: {R2}\03_response\forest_browning\Slide_forest_drivers.png / .pdf, veg_driver_trends.csv
    def run(self):
        from scipy import stats
        from multiyear_drought import MYD_timeseries
        D = T.load_df(self.trend_dff)
        D = D[D['class'].isin(['decoupled', 'resistant', 'coupled']) & D['group'].isin(self.groups_sel)]
        M = MYD_timeseries()
        sp = T.load_df(M.spei_dff)
        sp = sp[sp['pix'].isin(set(D.index))]
        A = sp.pivot_table(index='pix', columns='year', values='growing_SPEI12').reindex(index=D.index, columns=M.years_all).values
        show = np.isin(M.years_all, self.years2)
        frac = np.load(self.mtbs_dir + 'burn_frac_1984_2024.npy')
        fy = np.arange(1984, 2025)
        rr = np.array([p[0] for p in D.index]); cc = np.array([p[1] for p in D.index])
        burn = frac[np.isin(fy, self.years2)][:, rr, cc].T   ## pixel x year 2000-2024
        fire_all = T.load_df(self.mtbs_dir + 'MTBS_fire.df')['burn_frac_2000_2024'].reindex(D.index).fillna(0).values
        rows, dtype_rows, dtype_series = [], [], []
        for g in self.groups_sel:
            m = (D['group'] == g).values
            w = D['area_weight'].values[m].astype(float)
            v = D['SPEI_slope'].values[m].astype(float); ok = np.isfinite(v)
            a_mean = np.sum(v[ok] * w[ok]) / np.sum(w[ok]); a_q = np.nanpercentile(v, [25, 75])
            Ag = A[m]; okp = np.isfinite(Ag[:, show]).all(axis=1)
            Ag = np.where(np.isfinite(Ag[okp]), Ag[okp], 0.0)
            dry = Ag <= M.dry_thr
            ## 2026-12-03: length of the dry run (GS SPEI12 <= -1) each year belongs to (forward + backward count over
            ##   all years); single-year drought = run of 1 year, multiyear = run >= 2; % of the group's area per year
            fwd = np.zeros(dry.shape, int); bwd = np.zeros(dry.shape, int)
            for k in range(dry.shape[1]):
                fwd[:, k] = np.where(dry[:, k], (fwd[:, k - 1] if k else 0) + 1, 0)
            for k in range(dry.shape[1] - 1, -1, -1):
                bwd[:, k] = np.where(dry[:, k], (bwd[:, k + 1] if k < dry.shape[1] - 1 else 0) + 1, 0)
            run = np.where(dry, fwd + bwd - 1, 0)[:, show]
            wp = w[okp]
            for typ, msk in [('single', run == 1), ('multi', run >= 2)]:
                share = (msk * wp[:, None]).sum(axis=0) / wp.sum() * 100
                lr_t = stats.linregress(self.years2, share)
                dtype_rows.append([g, typ, share.mean(), lr_t.slope * 10, lr_t.pvalue])
                dtype_series.append([g, typ] + list(share))
            sev = M.series(dry, np.where(dry, M.dry_thr - Ag, 0), w[okp])['severity'][show]
            ok2 = np.isfinite(sev)
            lr_s = stats.linregress(self.years2[ok2], sev[ok2])
            ba = (burn[m] * w[:, None]).sum(axis=0) / w.sum() * 100
            lr_f = stats.linregress(self.years2, ba)
            rows.append([g, a_mean, a_q[0], a_q[1], lr_s.slope * 10, lr_s.pvalue, lr_f.slope * 10, lr_f.pvalue,
                         np.sum(fire_all[m] * w) / w.sum() * 100])
        tab = pd.DataFrame(rows, columns=['group', 'SPEI_best_trend', 'q25', 'q75', 'deficit_trend', 'deficit_p',
                                          'burned_trend', 'burned_p', 'burned_area_2000_2024_%'])
        ## 2026-12-03: b, c = % of the group's area in a single-year / multiyear drought each year, OLS trend 2000-2024
        ##   (% points per decade); yearly series -> veg_drought_type_area.csv
        fq = pd.DataFrame(dtype_rows, columns=['group', 'type', 'share_mean_%', 'share_trend', 'share_p'])
        pd.DataFrame(dtype_series, columns=['group', 'type'] + [int(v) for v in self.years2]).to_csv(
            self.outdir2 + 'veg_drought_type_area.csv', index=False)
        for typ in ['single', 'multi']:
            t_ = fq[fq['type'] == typ].set_index('group').reindex(tab['group'])
            for k in ['share_mean_%', 'share_trend', 'share_p']:
                tab[f'{typ}_{k}'] = t_[k].values
        tab.to_csv(self.outdir2 + 'veg_driver_trends.csv', index=False)
        print(tab.round(3).to_string())
        parts_full = pd.read_csv(self.outdir2 + 'GAMM_trend_parts.csv')
        ## 2026-12-05: Veg_GAMM now also writes 'browning' rows (contributions over the browning pixels only)
        parts = parts_full[parts_full['pixels'] == 'all'] if 'pixels' in parts_full.columns else parts_full
        gl = self.groups_sel
        cols = [self.group_colors[g] for g in gl]
        y = np.arange(len(gl))[::-1]
        from matplotlib.lines import Line2D
        def bars(ax, vals, ps, xlabel, title, labels=False, note=None, err=None):
            ax.barh(y, vals, color=cols, height=0.62)
            if err is not None:   ## a: 25-75% of the pixel trends instead of p
                ax.errorbar(vals, y, xerr=err, fmt='none', ecolor='0.3', lw=2, capsize=5)
            span = max(np.nanmax(np.abs(vals)), 1e-6)
            if ps is not None:   ## 2026-12-03 (slide): stars instead of p, right of the bar end or of 0
                for i, (yi, v, p) in enumerate(zip(y, vals, ps)):
                    st = '**' if p < 0.01 else ('*' if p < 0.05 else 'n.s.')
                    txt = st + (f'  ({note[i]})' if note is not None else '')
                    ax.text(max(v, 0) + 0.04 * span, yi, txt, va='center', ha='left',
                            fontsize=20 if st != 'n.s.' else 15, color='0.25')
            lo_ = min(0, np.nanmin(vals)); hi_ = max(0, np.nanmax(vals)); rg = hi_ - lo_
            if ps is not None:
                ax.set_xlim(lo_ - 0.1 * rg * (lo_ < 0), hi_ + (0.9 if note is not None else 0.35) * rg)   ## room for the stars
            ax.set_yticks(y); ax.set_yticklabels(gl if labels else [], fontsize=21)
            ax.set_xlabel(xlabel)
            ax.set_title(title, loc='left', fontweight='bold', fontsize=19)
            ax.axvline(0, color='k', lw=1)
            ax.spines[['top', 'right']].set_visible(False)
        with plt.rc_context(self.font):
            ## 2026-12-03 figure 1: four trends 2000-2024 by vegetation group
            fig, axs = plt.subplots(1, 4, figsize=(30, 7.2), gridspec_kw={'wspace': 0.12})
            bars(axs[0], tab['SPEI_best_trend'].values, None, 'SPEI trend (per decade)',
                 'a  Water deficit (best-scale SPEI)', labels=True,
                 err=[tab['SPEI_best_trend'] - tab['q25'], tab['q75'] - tab['SPEI_best_trend']])
            bars(axs[1], tab['single_share_trend'].values, tab['single_share_p'].values, 'Trend (% of area per decade)',
                 'b  Area in single-year drought')
            bars(axs[2], tab['multi_share_trend'].values, tab['multi_share_p'].values, 'Trend (% of area per decade)',
                 'c  Area in multiyear drought')
            xl = np.array([axs[1].get_xlim(), axs[2].get_xlim()])
            for ax in axs[1:3]:   ## same scale for single-year and multiyear
                ax.set_xlim(xl[:, 0].min(), xl[:, 1].max())
            bars(axs[3], tab['burned_trend'].values, tab['burned_p'].values, 'Burned area, % of area per decade',
                 'd  Fire', note=[f'{v:.0f}% burned' for v in tab['burned_area_2000_2024_%']])
            plt.savefig(self.outdir2 + 'Slide_forest_trends.png', dpi=250, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Slide_forest_trends.pdf', bbox_inches='tight')
            plt.close()
            ## figure 2 (2026-12-03): one column per vegetation group;
            ##   a (top)    response: effect on LAI (% of mean) of SPEI = -1 (f1 at -1 vs 0), the year after a single-year /
            ##              multiyear drought (f2), the first 10 years after fire (mean f3); 95% CI; * = CI excludes 0
            ##   b (bottom) attribution of the LAI trend 2000-2024 (% per decade): observed | water deficit, single-year,
            ##              multiyear drought, fire, other (residual); 95% CI by 1 deg block bootstrap + coefficient
            ##              draws; ** p<0.01, * p<0.05
            cur = pd.read_csv(self.outdir2 + 'GAMM_curves.csv')
            fac = [('SPEI', '#4393C3'), ('Single', '#F4A582'), ('Multi', '#B2182B'), ('Fire', '#FF7F00')]
            resp = []
            for g in gl:
                c1 = cur[(cur['group'] == g) & (cur['term'] == 'f1')].sort_values('x')
                c2 = cur[(cur['group'] == g) & (cur['term'] == 'f2')].sort_values('x')
                c3 = cur[(cur['group'] == g) & (cur['term'] == 'f3')].sort_values('x')
                f0 = np.interp(0.0, c1['x'], c1['f'])
                e1 = [np.interp(-1.0, c1['x'], c1[k]) - f0 for k in ['f', 'lo', 'hi']]
                c3_ = c3[c3['x'].between(0, 10)]
                e3 = [c3_[k].mean() for k in ['f', 'lo', 'hi']] if len(c3_) else [np.nan] * 3
                for (lab, _), e in zip(fac, [e1, list(c2.iloc[0][['f', 'lo', 'hi']]), list(c2.iloc[1][['f', 'lo', 'hi']]), e3]):
                    resp.append([g, lab] + list(e))
            resp = pd.DataFrame(resp, columns=['group', 'factor', 'effect_%', 'lo', 'hi'])
            resp.to_csv(self.outdir2 + 'veg_driver_response.csv', index=False)

            def stars(p):
                return '**' if p < 0.01 else ('*' if p < 0.05 else 'n.s.')

            def label(ax, xi, v, lo, hi, txt):
                top = v >= 0
                yy = (max(hi, v) if top else min(lo, v))
                span = np.diff(ax.get_ylim())[0]
                ax.text(xi, yy + (0.03 if top else -0.03) * span, txt, ha='center', va='bottom' if top else 'top',
                        fontsize=15 if txt != 'n.s.' else 13, color='0.3')

            ## 2026-12-03: two figures - response (SI_forest_response) and attribution (slide, Slide_forest_attribution)
            ng = len(gl)
            fig_a, axa = plt.subplots(1, ng, figsize=(5.2 * ng, 5.6), gridspec_kw={'wspace': 0.12})
            fig_b, axb = plt.subplots(1, ng, figsize=(5.2 * ng, 6.4), gridspec_kw={'wspace': 0.12})
            axa = np.atleast_1d(axa); axb = np.atleast_1d(axb)
            ## a: response
            lo_t = np.nanmin(resp['lo']); hi_t = np.nanmax(resp['hi']); pad = 0.18 * (hi_t - lo_t)
            for j, g in enumerate(gl):
                ax = axa[j]
                r = resp[resp['group'] == g]
                xs = np.arange(len(fac))
                ax.set_ylim(min(lo_t, 0) - pad, max(hi_t, 0) + pad)
                ax.bar(xs, r['effect_%'], color=[c for _, c in fac], width=0.65,
                       yerr=[np.clip(r['effect_%'] - r['lo'], 0, None), np.clip(r['hi'] - r['effect_%'], 0, None)],
                       error_kw={'ecolor': '0.25', 'lw': 1.8, 'capsize': 5})
                for xi, (_, q) in zip(xs, r.iterrows()):
                    sig = (q['lo'] > 0) or (q['hi'] < 0)
                    label(ax, xi, q['effect_%'], q['lo'], q['hi'], '*' if sig else 'n.s.')
                ax.set_xticks(xs); ax.set_xticklabels([l for l, _ in fac], fontsize=16)
                ax.set_title(g, fontsize=20, fontweight='bold', color=self.group_colors[g])
                if j == 0:
                    ax.set_ylabel('Effect on LAI (%)')
                else:
                    ax.set_yticklabels([])
            axa[0].text(-0.32, 1.16, 'Response of LAI to each factor  (SPEI: best scale, at −1)', transform=axa[0].transAxes,
                        fontsize=21, fontweight='bold')
            for ax in axa:
                ax.axhline(0, color='0.5', lw=1.3)
                ax.spines[['top', 'right']].set_visible(False)
            fig_a.savefig(self.outdir2 + 'SI_forest_response.png', dpi=250, bbox_inches='tight')
            fig_a.savefig(self.outdir2 + 'SI_forest_response.pdf', bbox_inches='tight')
            plt.close(fig_a)
            ## b: attribution
            ## 2026-12-03: single-year drought (contribution ~0, no trend in its frequency) is merged into 'Other'
            comp = [('observed', 'Observed', '0.35'), ('C_water', 'Long-term drying', '#4393C3'),
                    ('C_multi', 'Multiyear drought', '#B2182B'), ('C_fire', 'Fire', '#FF7F00')]   ## 2026-12-05 (Wen): labels
            ## 2026-12-05: + VPD and bark beetle bars when the GAMM has them (columns of GAMM_trend_parts.csv)
            if 'C_vpd' in parts.columns and np.nanmax(np.abs(parts['C_vpd'].values)) > 0:
                comp.append(('C_vpd', 'VPD', '#8E44AD'))
            if 'C_beetle' in parts.columns and np.nanmax(np.abs(parts['C_beetle'].values)) > 0:
                comp.append(('C_beetle', 'Beetle', '#5D4037'))
            comp.append(('other_single', 'Unexplained', '#BDBDBD'))   ## 2026-12-05: was 'Other' (residual + single-year drought)
            vals = np.array([[parts.loc[parts['group'] == g, c].values[0] for c, _, _ in comp] for g in gl])
            los = np.array([[parts.loc[parts['group'] == g, c + '_lo'].values[0] for c, _, _ in comp] for g in gl])
            his = np.array([[parts.loc[parts['group'] == g, c + '_hi'].values[0] for c, _, _ in comp] for g in gl])
            lo_b = np.nanmin(los); hi_b = np.nanmax(his); pad = 0.18 * (hi_b - lo_b)
            xs = np.r_[0, 1.6 + np.arange(len(comp) - 1)]   ## gap after observed (2026-12-05: any number of parts)
            for j, g in enumerate(gl):
                ax = axb[j]
                ax.set_ylim(min(lo_b, 0) - pad, max(hi_b, 0) + pad)
                ax.bar(xs, vals[j], color=[c for _, _, c in comp], width=0.75,
                       yerr=[np.clip(vals[j] - los[j], 0, None), np.clip(his[j] - vals[j], 0, None)],
                       error_kw={'ecolor': '0.25', 'lw': 1.8, 'capsize': 5})
                ax.axvline(0.8, color='0.4', ls='--', lw=1.3)
                for k, (c, _, _) in enumerate(comp):
                    p = parts.loc[parts['group'] == g, c + '_p'].values[0]
                    label(ax, xs[k], vals[j, k], los[j, k], his[j, k], stars(p))
                ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _ in comp], fontsize=18, rotation=35, ha='right')   ## slide: larger
                ax.set_title(g, fontsize=20, fontweight='bold', color=self.group_colors[g])
                if j == 0:
                    ax.set_ylabel('LAI trend 2000–2024\n(% per decade)')
                else:
                    ax.set_yticklabels([])
            for ax in axb:
                ax.axhline(0, color='0.5', lw=1.3)
                ax.spines[['top', 'right']].set_visible(False)
            plt.figure(fig_b.number)
            plt.savefig(self.outdir2 + 'Slide_forest_attribution.png', dpi=250, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Slide_forest_attribution.pdf', bbox_inches='tight')
            plt.close()
            ## 2026-12-03 (slide 11): Forest (wider) + perennial and annual grass only, same bars, shared y axis;
            ##   share of the observed trend explained (1 - Other / Observed) written in each panel
            ##   output: Slide_forest_attribution_3.png / .pdf (the 5-group figure stays for the SI)
            g3 = [g for g in ['Forest', 'Grass perennial', 'Grass annual'] if g in gl]
            show3 = {'Forest': 'Forest', 'Grass perennial': 'Perennial grass', 'Grass annual': 'Annual grass'}
            fig3, ax3 = plt.subplots(1, len(g3), figsize=(16, 6.6),
                                     gridspec_kw={'width_ratios': [1.55] + [1] * (len(g3) - 1), 'wspace': 0.12})
            ax3 = np.atleast_1d(ax3)
            sel = [gl.index(g) for g in g3]
            lo3 = np.nanmin(los[sel]); hi3 = np.nanmax(his[sel]); pad3 = 0.2 * (hi3 - lo3)
            for j, g in enumerate(g3):
                i = gl.index(g)
                ax = ax3[j]
                ax.set_ylim(min(lo3, 0) - pad3, max(hi3, 0) + pad3)
                ax.bar(xs, vals[i], color=[c for _, _, c in comp], width=0.75,
                       yerr=[np.clip(vals[i] - los[i], 0, None), np.clip(his[i] - vals[i], 0, None)],
                       error_kw={'ecolor': '0.25', 'lw': 1.8, 'capsize': 5})
                ax.axvline(0.8, color='0.4', ls='--', lw=1.3)
                for k, (c, _, _) in enumerate(comp):
                    p = parts.loc[parts['group'] == g, c + '_p'].values[0]
                    label(ax, xs[k], vals[i, k], los[i, k], his[i, k], stars(p))
                obs_ = vals[i, 0]; oth_ = vals[i, -1]
                expl = (1 - oth_ / obs_) * 100 if obs_ != 0 else np.nan
                txt = f'{expl:.0f}% explained' if expl >= 50 else f'{100 - expl:.0f}% unexplained'
                ax.text(0.97, 0.04 if obs_ < 0 else 0.96, txt, transform=ax.transAxes, ha='right',
                        va='bottom' if obs_ < 0 else 'top', fontsize=19, fontweight='bold',
                        color=self.group_colors[g])
                ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _ in comp], fontsize=18, rotation=35, ha='right')
                ax.set_title(show3[g], fontsize=22 if g == 'Forest' else 20, fontweight='bold', color=self.group_colors[g])
                if j == 0:
                    ax.set_ylabel('LAI trend 2000–2024\n(% per decade)')
                else:
                    ax.set_yticklabels([])
                ax.axhline(0, color='0.5', lw=1.3)
                ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir2 + 'Slide_forest_attribution_3.png', dpi=250, bbox_inches='tight')
            plt.savefig(self.outdir2 + 'Slide_forest_attribution_3.pdf', bbox_inches='tight')
            plt.close()
            ## 2026-12-05 (slide 11): forest only: all megadrought forest | browning forest pixels (LAI trend
            ##   2000-2024 significantly negative); same fitted model, contributions averaged over each set
            ##   output: Slide_forest_attribution_forest.png / .pdf
            if 'pixels' in parts_full.columns and ((parts_full['group'] == 'Forest') & (parts_full['pixels'] == 'browning')).any():
                pf = parts_full[parts_full['group'] == 'Forest'].set_index('pixels')
                ## 2026-12-05 (Wen): slide = all forests vs forests with no mapped fire (how much can long-term
                ##   drying explain without fire?); the browning rows stay in GAMM_trend_parts.csv
                sets = [('all', 'All forests'), ('nofire', 'Forests with no mapped fire')]
                sets = [(k, t) for k, t in sets if k in pf.index]
                vf = np.array([[pf.loc[s_, c] for c, _, _ in comp] for s_, _ in sets])
                lf = np.array([[pf.loc[s_, c + '_lo'] for c, _, _ in comp] for s_, _ in sets])
                hf = np.array([[pf.loc[s_, c + '_hi'] for c, _, _ in comp] for s_, _ in sets])
                lo4 = np.nanmin(lf); hi4 = np.nanmax(hf); pad4 = 0.2 * (hi4 - lo4)
                fig4, ax4 = plt.subplots(1, len(sets), figsize=(len(sets) * (7 + 0.8 * (len(comp) - 5)), 6.6),
                                         gridspec_kw={"wspace": 0.12})   ## 2026-12-05: one panel per pixel set, wider with more parts
                ax4 = np.atleast_1d(ax4)
                for j, (s_, title) in enumerate(sets):
                    ax = ax4[j]
                    ax.set_ylim(min(lo4, 0) - pad4, max(hi4, 0) + pad4)
                    ax.bar(xs, vf[j], color=[c for _, _, c in comp], width=0.75,
                           yerr=[np.clip(vf[j] - lf[j], 0, None), np.clip(hf[j] - vf[j], 0, None)],
                           error_kw={'ecolor': '0.25', 'lw': 1.8, 'capsize': 5})
                    ax.axvline(0.8, color='0.4', ls='--', lw=1.3)
                    for k, (c, _, _) in enumerate(comp):
                        if c == 'C_fire' and s_ in ('nofire', 'browning_nofire'):   ## 2026-12-05: no fire in these pixels
                            ax.text(xs[k], 0, '—', ha='center', va='bottom', fontsize=18, color='0.4')
                            continue
                        label(ax, xs[k], vf[j, k], lf[j, k], hf[j, k], stars(pf.loc[s_, c + '_p']))
                    obs_ = vf[j, 0]; oth_ = vf[j, -1]
                    expl = (1 - oth_ / obs_) * 100 if obs_ != 0 else np.nan
                    txt_e = f'{expl:.0f}% explained' if pf.loc[s_, 'observed_p'] < 0.05 else 'no significant trend'   ## 2026-12-05
                    ax.text(0.97, 0.04 if obs_ < 0 else 0.96, txt_e, transform=ax.transAxes,
                            ha='right', va='bottom' if obs_ < 0 else 'top', fontsize=19, fontweight='bold',
                            color=self.group_colors['Forest'])
                    ax.set_xticks(xs); ax.set_xticklabels([l for _, l, _ in comp], fontsize=18, rotation=35, ha='right')
                    ax.set_title(f"{title} (n = {int(pf.loc[s_, 'n_pix'])})", fontsize=20, fontweight='bold',
                                 color=self.group_colors['Forest'])
                    if j == 0:
                        ax.set_ylabel('LAI trend 2000–2024\n(% per decade)')
                    else:
                        ax.set_yticklabels([])
                    ax.axhline(0, color='0.5', lw=1.3)
                    ax.spines[['top', 'right']].set_visible(False)
                plt.savefig(self.outdir2 + 'Slide_forest_attribution_forest.png', dpi=250, bbox_inches='tight')
                plt.savefig(self.outdir2 + 'Slide_forest_attribution_forest.pdf', bbox_inches='tight')
                plt.close()
                print(pf[[c for c, _, _ in comp] + [c + '_p' for c, _, _ in comp]].round(3).to_string())
                for s_, title in sets:   ## 2026-12-05: share of the observed trend from each part (drying without fire?)
                    o_ = pf.loc[s_, 'observed']
                    print(f'{title}: observed {o_:.2f} %/decade | ' + ' | '.join(
                        f'{lab} {pf.loc[s_, c] / o_ * 100:.0f}%' for c, lab, _ in comp[1:]))
                print('saved Slide_forest_attribution_forest')
            else:
                print('no browning rows in GAMM_trend_parts.csv: run Veg_GAMM first')
        print('saved Slide_forest_trends, Slide_forest_attribution, Slide_forest_attribution_3')

    def slope_rows(self, Y, x):
        ## OLS slope of every row of Y against x (rows with NaN: slope on finite values)
        ok = np.isfinite(Y)
        xm = np.where(ok, x[None, :], np.nan)
        xc = xm - np.nanmean(xm, axis=1)[:, None]
        yc = Y - np.nanmean(np.where(ok, Y, np.nan), axis=1)[:, None]
        return np.nansum(xc * yc, axis=1) / np.nansum(xc ** 2, axis=1)

    def p_fmt(self, p):
        return f'p = {p:.3f}' if p >= 0.001 else f'p = {p:.1e}'


def main():
    # Forest_fire().run()   ## 2026-12-01: step 1 of the forest browning analysis
    # Forest_fire_bins().run()   ## 2026-12-02: browning share by burned fraction (all megadrought forest) (done)
    # Forest_panel().run()   ## 2026-12-03: pixel x year panel: drought now / before, fire event study (done)
    # Forest_panel_drought().run()   ## 2026-12-03: 2000-2024, burned + unburned: duration / severity / frequency / recovery, FE models (done)
    # Veg_panel_drought().run()   ## 2026-12-03: same panel for all five vegetation groups + LAI AR1 (done)
    # Veg_trend_decomposition().run()   ## 2026-12-03: LAI trend 2000-2024 split into current year / multiyear drought / fire / residual (done)
    # Veg_trend_event().run()   ## 2026-12-03: drought as trend (own best-scale SPEI) and as events (duration / severity / frequency) (done)
    # Veg_GAMM().run()   ## (done, no VPD) 2026-12-05: + f4 VPD (+ f5 bark beetle once IDS_beetle.df exists)   ## (done) 2026-12-05: rerun, + contributions over the browning pixels only ('browning' rows)   ## (done) 2026-12-03 (rerun: + other_single): a_i + f1(best-scale SPEI) + single-year + multiyear drought before t + f3(years since fire), no time term
    Veg_driver_trends().run()   ## 2026-12-05: + Slide_forest_attribution_forest (all forest | browning forest)   ## 2026-12-03 (slide): drying, deepening droughts, fire by vegetation group + model contributions


if __name__ == '__main__':
    main()
