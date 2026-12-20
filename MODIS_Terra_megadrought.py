# coding='utf-8'
from slides import *


def landcover_2001_2005(index):
    ## 2026-12-20: broad land cover of each pixel from MCD12C1 2001-2005 (the first five years of MCD12C1; the record
    ##   starts in 2001), instead of the multi-year majority (MCD12C1_IGBP_majority_mode_tmpl.tif):
    ##   1. the IGBP majority class of every year is merged into the broad types first (Forest 1-5, Shrub 6-7,
    ##      Savanna 8-9, Grass 10, Cropland 12 / 14, else Other; same rules as growing_season_extraction.py)
    ##   2. the type of the pixel = the mode of the five yearly types; ties broken by the larger 2001-2005 mean % cover
    ##      of the type (sum of the IGBP classes of that type)
    ##   (merging first: e.g. 1, 4, 5, 8, 8 is Forest, not Savanna)
    ## input: Data\basedata\MCD12\MCD12C1_IGBP_majority_2001_2005_tmpl.tif, MCD12C1_IGBP_percent_mean_2001_2005_tmpl.tif
    ##   (MCD12C1_download.py); the GEE grid has one extra row on top (origin 49.029 vs 48.979 of the template)
    ## returns: type (Series), number of the five years with that type (Series)
    from osgeo import gdal
    mdir = data_root + rf'basedata\MCD12\\'
    ds = gdal.Open(mdir + 'MCD12C1_IGBP_majority_2001_2005_tmpl.tif')
    row0 = int(round((ds.GetGeoTransform()[3] - 48.97916666666667) / 0.05))
    maj = ds.ReadAsArray().astype(int)   ## year x row x col
    pct = gdal.Open(mdir + 'MCD12C1_IGBP_percent_mean_2001_2005_tmpl.tif').ReadAsArray().astype(float)
    rr = np.array([p[0] for p in index]) + row0
    cc = np.array([p[1] for p in index])
    types = ['Forest', 'Shrub', 'Savanna', 'Grass', 'Cropland', 'Other']
    igbp2t = np.full(256, 5)   ## Other
    for k in range(1, 6):
        igbp2t[k] = 0
    igbp2t[[6, 7]] = 1
    igbp2t[[8, 9]] = 2
    igbp2t[10] = 3
    igbp2t[[12, 14]] = 4
    t_year = igbp2t[maj[:, rr, cc]]   ## year x pixel, broad type index
    p = pct[:, rr, cc]   ## IGBP class x pixel, mean % cover 2001-2005
    p_type = np.stack([p[np.where(igbp2t[:17] == k)[0]].sum(axis=0) for k in range(len(types))])   ## type x pixel
    out, n_years = [], []
    for i in range(t_year.shape[1]):
        cnt = np.bincount(t_year[:, i], minlength=len(types))
        best = np.where(cnt == cnt.max())[0]
        k = int(best[np.argmax(p_type[best, i])]) if len(best) > 1 else int(best[0])
        out.append(types[k])
        n_years.append(int(cnt[k]))
    return pd.Series(out, index=index), pd.Series(n_years, index=index)


class MODIS_Terra_megadrought(Slide_figure):
    ## Megadrought region (SPEI24) and the MODIS Terra LAI trend on top of it, 2000-2024 (2026-12-15)
    ## megadrought: mean SPEI24 2000-2024 (all months, TerraClimate, NOAA) < -0.5; tiers
    ##   moderate -1 ~ -0.5, severe -1.5 ~ -1, extreme < -1.5; >= -0.5 = not megadrought
    ## LAI trend: relative Sen's slope of the main-season GS LAI (% / yr), MK p < 0.05 (MODIS_Terra_GS_extraction.py)
    ## figure (slide size): a megadrought tiers; b LAI trend in the megadrought region (dots p < 0.05, every 3rd pixel),
    ##   other pixels grey; c area % of sig. browning / non-sig. / sig. greening per tier, area-weighted mean trend
    ## input : Result2\02_vegetation\MODIS_Terra_GS\growing_season_MODIS_Terra.df
    ## output: Result2\01_drought\MODIS_Terra_megadrought\
    ##   megadrought_SPEI24.df (pixel: SPEI24 mean, tier, LAI trend, group5), Fig_megadrought_SPEI24_LAI_trend.png / .pdf,
    ##   megadrought_SPEI24_LAI_trend_by_tier.csv (tier), megadrought_SPEI24_LAI_trend_by_tier_group.csv (tier x group)
    def __init__(self):
        super().__init__()
        self.gs_dff = this_root + rf'Result2\02_vegetation\MODIS_Terra_GS\growing_season_MODIS_Terra.df'
        self.outdir = this_root + rf'Result2\01_drought\MODIS_Terra_megadrought\\'
        ## 2026-12-20: annual / perennial split of the shrub and grass pixels from the pre-drought RAP mean
        ##   (AFG > PFG over 1986-1999), not the 2003-2024 mean of Model 2 (avoids classifying by the outcome period)
        self.herb_years = (1986, 1999)
        self._herb_dic = None
        T.mk_dir(self.outdir, force=True)
        self.spei_col = 'SPEI24_mean_2000_2024'
        self.tiers = ['Not megadrought', 'Moderate', 'Severe', 'Extreme']
        self.tier_bounds = [(-0.5, np.inf), (-1, -0.5), (-1.5, -1), (-np.inf, -1.5)]   ## [low, high)
        self.tier_colors = ['#D9D9D9', '#FDDBC7', '#EF8A62', '#B2182B']
        self.tier_labels = ['≥ −0.5', '−1 to −0.5', '−1.5 to −1', '< −1.5']
        self.trend_bounds = [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2]
        self.groups5 = ['Forest', 'Shrub', 'Grass annual', 'Grass perennial', 'Savanna']
        self.alpha = 0.05
        self.stride = 3
        pass

    def run(self):
        d = self.table()   ## 2026-12-20: group5 now from the RAP 1986-1999 split (self.herb_years)
        self.summary(d)
        self.plot(d)
        # self.herb_split_check()   ## 2026-12-20: done (45 % of the old annual grassland was perennial before 2000)
        pass

    def herb_split_check(self, years=(1986, 1999)):
        ## 2026-12-20: how many pixels change vegetation type if the annual / perennial split of the MODIS grass pixels
        ##   uses the pre-drought RAP mean (AFG > PFG over years, default 1986-1999) instead of the current split (RAP
        ##   2003-2024 mean, Model 2); Forest / Savanna / Shrub unchanged (Shrub is not split in group5)
        ## output: group5_sensitivity.df (pix: group5 current, group5_pre), group5_sensitivity.csv (old x new,
        ##   pixels and area %, for all pixels, megadrought pixels and megadrought greening pixels)
        d = T.load_df(self.outdir + 'megadrought_SPEI24.df')
        rap = T.load_df(result_root + rf'\Dataframe\RAP\RAP_cover.df')
        rap = rap[(rap['year'] >= years[0]) & (rap['year'] <= years[1])]
        print('RAP years used', int(rap['year'].min()), '-', int(rap['year'].max()))
        m = rap.groupby('pix')[['RAP_AFG', 'RAP_PFG']].mean().reindex(d.index)
        herb = np.where(m.isna().any(axis=1), '', np.where(m['RAP_AFG'] > m['RAP_PFG'], 'annual', 'perennial'))
        d['group5_pre'] = d['group5']
        grass = (d['landcover_type'] == 'Grass').values
        d.loc[grass & (herb == 'annual'), 'group5_pre'] = 'Grass annual'
        d.loc[grass & (herb == 'perennial'), 'group5_pre'] = 'Grass perennial'
        d.loc[grass & (herb == ''), 'group5_pre'] = 'no RAP'
        d.loc[d['group5'] == '', 'group5'] = 'none'   ## Other land cover (not in the five types)
        d.loc[d['group5_pre'] == '', 'group5_pre'] = 'none'
        T.save_df(d[['group5', 'group5_pre', 'megadrought', 'LAI_GS_trend_rel', 'area_weight']],
                  self.outdir + 'group5_sensitivity.df')
        rows = []
        for name, s_ in [('All', d), ('Megadrought', d[d['megadrought']]),
                         ('Megadrought greening', d[d['megadrought'] & (d['LAI_GS_trend_rel'] > 0.5)])]:
            w = s_['area_weight']
            ct_n = pd.crosstab(s_['group5'], s_['group5_pre'])
            ct_a = pd.crosstab(s_['group5'], s_['group5_pre'], values=w, aggfunc='sum').fillna(0) / w.sum() * 100
            print(name, '| pixels (rows = current, columns = RAP', years, ')')
            print(ct_n.to_string())
            print('area %')
            print(ct_a.round(2).to_string())
            same = (s_['group5'] == s_['group5_pre'])
            print('unchanged:', round(w[same].sum() / w.sum() * 100, 2), '% of the area')
            for g in ['Grass annual', 'Grass perennial']:
                sg = s_[s_['group5'] == g]
                if len(sg):
                    ch = (sg['group5_pre'] != g)
                    rows.append({'set': name, 'group_current': g, 'n_pix': len(sg), 'n_changed': int(ch.sum()),
                                 'changed_area_%': sg['area_weight'][ch].sum() / sg['area_weight'].sum() * 100})
            for a_ in ct_n.index:
                for b_ in ct_n.columns:
                    rows.append({'set': name, 'group_current': a_, 'group_pre': b_, 'n_pix': int(ct_n.loc[a_, b_]),
                                 'area_%': ct_a.loc[a_, b_] if a_ in ct_a.index and b_ in ct_a.columns else 0})
        tab = pd.DataFrame(rows)
        tab.to_csv(self.outdir + 'group5_sensitivity.csv', index=False)
        print(tab[tab['group_pre'].isna()].round(2).to_string())

    def table(self):
        gs = T.load_df(self.gs_dff)
        d = gs[['lon', 'lat', 'area_weight', 'landcover_type', self.spei_col, 'LAI_GS_trend_rel',
                'LAI_GS_p_MK']].copy()
        ## 2026-12-20: land cover from the MCD12C1 2001-2005 mode (the multi-year majority kept as landcover_type_multi)
        d['landcover_type_multi'] = d['landcover_type']
        d['landcover_type'], d['lc_n_years_2001_2005'] = landcover_2001_2005(d.index)
        print('land cover 2001-2005 vs multi-year majority, same type:',
              round((d['landcover_type'] == d['landcover_type_multi']).mean() * 100, 1), '% of pixels')
        d['tier'] = ''
        for name, (lo, hi) in zip(self.tiers, self.tier_bounds):
            d.loc[(d[self.spei_col] >= lo) & (d[self.spei_col] < hi), 'tier'] = name
        d = d[d['tier'] != '']
        d['megadrought'] = d['tier'] != 'Not megadrought'
        sig = d['LAI_GS_p_MK'] < self.alpha
        d['LAI_class'] = 'Non-sig.'
        d.loc[sig & (d['LAI_GS_trend_rel'] > 0), 'LAI_class'] = 'Sig. greening'
        d.loc[sig & (d['LAI_GS_trend_rel'] < 0), 'LAI_class'] = 'Sig. browning'
        m7 = self.group_masks(d)
        d['group5'] = ''
        for g, m in [('Forest', m7['Forest']), ('Shrub', m7['Shrub annual'] | m7['Shrub perennial']),
                     ('Grass annual', m7['Grass annual']), ('Grass perennial', m7['Grass perennial']),
                     ('Savanna', m7['Savanna'])]:
            d.loc[m, 'group5'] = g
        T.save_df(d, self.outdir + 'megadrought_SPEI24.df')
        return d

    def shares(self, d):
        w = d['area_weight'].values
        v = d['LAI_GS_trend_rel'].values
        ok = np.isfinite(v)
        out = {'n_pix': len(d), 'area_%_of_all': np.nan,
               'mean_LAI_trend_%yr': np.sum(v[ok] * w[ok]) / np.sum(w[ok]) if ok.any() else np.nan}
        for c in ['Sig. browning', 'Non-sig.', 'Sig. greening']:
            out[c + ' area_%'] = np.sum(w[d['LAI_class'].values == c]) / np.sum(w) * 100
        return out

    def summary(self, d):
        w_all = d['area_weight'].sum()
        rows = []
        sets = [('All', d), ('Megadrought (< -0.5)', d[d['megadrought']])] + [(t, d[d['tier'] == t]) for t in self.tiers]
        for name, s in sets:
            r = self.shares(s)
            r['area_%_of_all'] = s['area_weight'].sum() / w_all * 100
            rows.append({'set': name, **r})
        tab = pd.DataFrame(rows)
        tab.to_csv(self.outdir + 'megadrought_SPEI24_LAI_trend_by_tier.csv', index=False)
        print(tab.round(2).to_string())
        rows = []
        for t in ['Megadrought (< -0.5)'] + self.tiers:
            s0 = d[d['megadrought']] if t.startswith('Megadrought') else d[d['tier'] == t]
            for g in self.groups5:
                s = s0[s0['group5'] == g]
                if len(s) == 0:
                    continue
                r = self.shares(s)
                r['area_%_of_all'] = s['area_weight'].sum() / s0['area_weight'].sum() * 100   ## % of the tier
                rows.append({'tier': t, 'group': g, **r})
        tab_g = pd.DataFrame(rows).rename(columns={'area_%_of_all': 'area_%_of_tier'})
        tab_g.to_csv(self.outdir + 'megadrought_SPEI24_LAI_trend_by_tier_group.csv', index=False)
        print(tab_g.round(2).to_string())
        self.tab = tab

    def plot(self, d):
        import cartopy.crs as ccrs
        from matplotlib.colors import BoundaryNorm, ListedColormap
        import matplotlib.patches as mpatches
        rows = np.array([q[0] for q in d.index])
        cols = np.array([q[1] for q in d.index])
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(self.figsize[0] * 1.35, self.figsize[1]))
            gsp = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.9], wspace=0.55)
            ## a: megadrought tiers
            ax = fig.add_subplot(gsp[0], projection=ccrs.PlateCarree())
            code = pd.Series(range(len(self.tiers)), index=self.tiers).loc[d['tier'].values].values.astype(float)
            im = ax.imshow(self.pix_map(d.assign(code=code), 'code'), cmap=ListedColormap(self.tier_colors),
                           norm=BoundaryNorm(np.arange(-0.5, len(self.tiers)), len(self.tiers)),
                           extent=self.extent, transform=ccrs.PlateCarree(), interpolation='nearest')
            self.map_axes(ax, 'Mean SPEI24, 2000-2024', 'a')
            cb = fig.colorbar(im, ax=ax, orientation='horizontal', shrink=0.9, pad=0.08,
                              ticks=range(len(self.tiers)))
            cb.ax.set_xticklabels(self.tier_labels, fontsize=self.map_fs - 2, rotation=25)
            ## b: LAI trend in the megadrought region
            ax = fig.add_subplot(gsp[1], projection=ccrs.PlateCarree())
            md = d['megadrought'].values
            grey = np.where(~md, 1., np.nan)
            ax.imshow(self.pix_map(d.assign(g=grey), 'g'), cmap=ListedColormap(['#E6E6E6']), extent=self.extent,
                      transform=ccrs.PlateCarree(), interpolation='nearest')
            cmap_obj = plt.get_cmap('RdBu', len(self.trend_bounds) - 1)
            rgba = cmap_obj(np.arange(cmap_obj.N))
            rgba[:, :3] = rgba[:, :3] * 0.85 + 0.15   ## lighter so the dots stay visible
            cmap_l = ListedColormap(rgba)
            cmap_l.set_under(rgba[0])
            cmap_l.set_over(rgba[-1])
            tr = np.where(md, d['LAI_GS_trend_rel'].values, np.nan)
            im = ax.imshow(self.pix_map(d.assign(t=tr), 't'), cmap=cmap_l,
                           norm=BoundaryNorm(self.trend_bounds, cmap_l.N), extent=self.extent,
                           transform=ccrs.PlateCarree(), interpolation='nearest')
            sig = md & (d['LAI_GS_p_MK'].values < self.alpha) & (rows % self.stride == 0) & (cols % self.stride == 0)
            ax.scatter(d['lon'].values[sig], d['lat'].values[sig], s=2, c='k', marker='.', lw=0,
                       transform=ccrs.PlateCarree(), zorder=5)
            self.map_axes(ax, 'LAI trend, megadrought region', 'b')
            cb = fig.colorbar(im, ax=ax, orientation='horizontal', shrink=0.9, pad=0.08, ticks=self.trend_bounds,
                              extend='both')
            cb.ax.tick_params(labelsize=self.map_fs - 2)
            cb.set_ticklabels([f'{b:g}' if b % 1 == 0 else '' for b in self.trend_bounds])
            cb.set_label('% / yr, dots p < 0.05', fontsize=self.map_fs - 1)
            ## c: LAI trend classes per tier
            ax = fig.add_subplot(gsp[2])
            t = self.tab.set_index('set')
            sets = ['Megadrought (< -0.5)', 'Moderate', 'Severe', 'Extreme', 'Not megadrought']
            show = ['Megadrought', 'Moderate', 'Severe', 'Extreme', 'Not\nmegadrought']
            cls = [('Sig. browning', rgba[0]), ('Non-sig.', '#BDBDBD'), ('Sig. greening', rgba[-1])]
            y = np.arange(len(sets))[::-1]
            left = np.zeros(len(sets))
            for c, col in cls:
                v = t.loc[sets, c + ' area_%'].values
                ax.barh(y, v, left=left, color=col, height=0.7, edgecolor='white', linewidth=0.5)
                for yy, l0, vv in zip(y, left, v):
                    if vv >= 8:
                        ax.text(l0 + vv / 2, yy, f'{vv:.0f}', ha='center', va='center', fontsize=self.map_fs - 1)
                left += v
            for yy, s in zip(y, sets):
                ax.text(102, yy, f"{t.loc[s, 'mean_LAI_trend_%yr']:+.2f}", va='center', fontsize=self.map_fs - 1)
            ax.text(102, y[0] + 0.5, 'Mean\n%/yr', va='bottom', fontsize=self.map_fs - 2)
            ax.set_yticks(y)
            ax.set_yticklabels(show, fontsize=self.map_fs)
            ax.set_xlim(0, 100)
            ax.set_xlabel('Area (%)')
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(handles=[mpatches.Patch(color=col, label=c) for c, col in cls], fontsize=self.map_fs - 3,
                      loc='upper center', bbox_to_anchor=(0.45, -0.22), ncol=3, frameon=False)
            ax.set_title('LAI trend by tier', loc='left', fontsize=self.trend_fs)
            self.letter(ax, 'c')
            plt.savefig(self.outdir + 'Fig_megadrought_SPEI24_LAI_trend.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Fig_megadrought_SPEI24_LAI_trend.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_megadrought_SPEI24_LAI_trend')


def main():
    MODIS_Terra_megadrought().run()
    pass


if __name__ == '__main__':
    main()
