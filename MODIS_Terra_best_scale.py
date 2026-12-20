# coding='utf-8'
from slides import *


class MODIS_Terra_best_scale(Figure3):
    ## Best SPEI scale for the MODIS Terra growing-season LAI, 2000-2024 (2026-12-15)
    ## same method and figure as slides.Figure3 (SNU, 1982-2024), on the MODIS Terra main season:
    ##   per pixel, GS_LAI and GS_SPEIxx (MODIS_Terra_GS_extraction.py) both linearly detrended over the years where
    ##   both exist (>= 15 years); Pearson r with each scale; best scale = scale with the largest r; pixels whose r is
    ##   <= 0 at every scale: 'no positive r'
    ##   two scale sets: all 16 scales (3, 6, 9 ... 48) and the 6 scales of slides.Figure3 (3, 6, 12, 24, 36, 48)
    ## figure: a map of the best scale; b area % of each best scale per vegetation group (Forest, Shrub, Grass annual,
    ##   Grass perennial, Savanna; annual / perennial from RAP as in Time_series_plotting.group_masks)
    ## input : Result2\02_vegetation\MODIS_Terra_GS\GS_MODIS_Terra.df, growing_season_MODIS_Terra.df
    ## output: Result2\03_response\MODIS_Terra_best_scale\
    ##   best_scale_MODIS_Terra_{set}.df (pixel: r of every scale, r_max, p_max, best_scale, group5)
    ##   best_scale_area_{set}.csv, Fig_best_scale_MODIS_Terra_{set}.png / .pdf      ({set} = 16scales / 6scales)
    def __init__(self):
        super().__init__()
        self.gs_dir = this_root + rf'Result2\02_vegetation\MODIS_Terra_GS\\'
        self.outdir = this_root + rf'Result2\03_response\MODIS_Terra_best_scale\\'
        T.mk_dir(self.outdir, force=True)
        self.table_dir = self.outdir
        self.years = np.arange(2000, 2025)
        self.min_year = 15
        ## 2026-12-20: annual / perennial split from the pre-drought RAP mean (AFG > PFG over 1986-1999), same as
        ##   MODIS_Terra_megadrought.py
        self.herb_years = (1986, 1999)
        self._herb_dic = None
        self.scale_set_dic = {
            '16scales': [f'SPEI{s:02d}' for s in range(3, 49, 3)],
            '6scales': ['SPEI03', 'SPEI06', 'SPEI12', 'SPEI24', 'SPEI36', 'SPEI48'],
        }
        pass

    def run(self):
        df = T.load_df(self.gs_dir + 'GS_MODIS_Terra.df')
        info = T.load_df(self.gs_dir + 'growing_season_MODIS_Terra.df')[['lon', 'lat', 'area_weight',
                                                                         'landcover_type']]
        ## 2026-12-20: land cover from the MCD12C1 2001-2005 mode, as MODIS_Terra_megadrought.py
        from MODIS_Terra_megadrought import landcover_2001_2005
        info['landcover_type'] = landcover_2001_2005(info.index)[0]
        R16, n_pair = self.correlation(df, info, self.scale_set_dic['16scales'])
        for set_name, scales in self.scale_set_dic.items():
            self.scales = scales
            if set_name == '16scales':
                self.scale_colors = [mpl.colors.rgb2hex(c) for c in plt.get_cmap('viridis_r', len(scales)).colors]
            else:
                self.scale_colors = ['#FDE725', '#7AD151', '#22A884', '#2A788E', '#414487', '#440154']
            k_list = [self.scale_set_dic['16scales'].index(s) for s in scales]
            d = self.best_scale_table(info, R16[:, k_list], n_pair[:, k_list], set_name)
            self.plot(d, set_name)
        pass

    def detrend_nan(self, v):
        ## linear detrend of each row over its finite years
        x = self.years.astype(float)[None, :]
        w = np.isfinite(v)
        n = w.sum(axis=1, keepdims=True)
        with np.errstate(invalid='ignore', divide='ignore'):
            xm = np.where(w, x, 0).sum(axis=1, keepdims=True) / n
            vm = np.where(w, v, 0).sum(axis=1, keepdims=True) / n
            xc = np.where(w, x - xm, 0)
            vc = np.where(w, v - vm, 0)
            b = (xc * vc).sum(axis=1, keepdims=True) / (xc ** 2).sum(axis=1, keepdims=True)
        return np.where(w, vc - b * xc, np.nan)

    def correlation(self, df, info, scales):
        n_year = len(self.years)
        lai = df.pivot_table(index='pix', columns='year', values='GS_LAI').reindex(index=info.index,
                                                                                columns=self.years).values
        R = np.full((len(info), len(scales)), np.nan)
        n_pair = np.zeros((len(info), len(scales)), dtype=int)
        for k, sc in enumerate(tqdm(scales, desc='r per scale')):
            v = df.pivot_table(index='pix', columns='year', values=f'GS_{sc}').reindex(index=info.index,
                                                                                    columns=self.years).values
            both = np.isfinite(lai) & np.isfinite(v)
            a = self.detrend_nan(np.where(both, lai, np.nan))
            b = self.detrend_nan(np.where(both, v, np.nan))
            a0, b0 = np.where(both, a, 0), np.where(both, b, 0)
            with np.errstate(invalid='ignore', divide='ignore'):
                r = (a0 * b0).sum(axis=1) / np.sqrt((a0 ** 2).sum(axis=1) * (b0 ** 2).sum(axis=1))
            n_pair[:, k] = both.sum(axis=1)
            r[n_pair[:, k] < self.min_year] = np.nan
            R[:, k] = r
        return R, n_pair

    def best_scale_table(self, info, R, n_pair, set_name):
        has = np.isfinite(R).any(axis=1)
        k_best = np.zeros(len(info), dtype=int)
        k_best[has] = np.nanargmax(np.where(np.isfinite(R[has]), R[has], -np.inf), axis=1)
        r_max = np.full(len(info), np.nan)
        r_max[has] = R[has, k_best[has]]
        n = n_pair[np.arange(len(info)), k_best].astype(float)
        with np.errstate(invalid='ignore', divide='ignore'):
            t = r_max * np.sqrt((n - 2) / (1 - r_max ** 2))
        out = info.copy()
        m7 = self.group_masks(out)
        out['group5'] = ''
        for g, m in [('Forest', m7['Forest']), ('Shrub', m7['Shrub annual'] | m7['Shrub perennial']),
                     ('Grass annual', m7['Grass annual']), ('Grass perennial', m7['Grass perennial']),
                     ('Savanna', m7['Savanna'])]:
            out.loc[m, 'group5'] = g
        for k, sc in enumerate(self.scales):
            out[f'r_{sc}'] = R[:, k]
        out['r_max'] = r_max
        out['p_max'] = 2 * stats.t.sf(np.abs(t), n - 2)
        out['best_scale'] = np.where(r_max > 0, np.array(self.scales)[k_best], 'no positive r')
        out = out[has]
        T.save_df(out, self.outdir + f'best_scale_MODIS_Terra_{set_name}.df')
        print(set_name, '| pixels:', len(out), '| r > 0 and p < 0.05:',
              round(((out['r_max'] > 0) & (out['p_max'] < 0.05)).mean() * 100, 1), '%',
              '| no group5 (Other / no RAP group):', (out['group5'] == '').sum())
        return out

    def plot(self, d, set_name):
        import cartopy.crs as ccrs
        from matplotlib.colors import BoundaryNorm, ListedColormap
        g_tab = self.shares(d, 'group5', self.groups5)
        a_tab = self.shares(d.assign(all='All'), 'all', ['All'])
        tab = pd.concat([a_tab, g_tab])
        tab.to_csv(self.outdir + f'best_scale_area_{set_name}.csv', index=False)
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
            self.map_axes(ax, 'best SPEI scale (months), MODIS 2000-2024', 'a')
            cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.03, ticks=range(len(names)))
            labels = [n.replace('SPEI', '') for n in self.scales] + ['r ≤ 0']
            if len(self.scales) > 8:   ## 16 scales: label every other scale
                labels = [l if (i % 3 == 0 or i == len(self.scales) - 1 or i == len(self.scales)) else ''
                          for i, l in enumerate(labels)]
            cb.ax.set_yticklabels(labels, fontsize=self.map_fs)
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
            fig.canvas.draw()
            pm = ax_a.get_position()
            pc = cb.ax.get_position()
            cb.ax.set_position([pc.x0, pm.y0, pc.width, pm.height])
            pb = ax.get_position()
            ax.set_position([pb.x0, pm.y0, pb.width, pm.height])
            plt.savefig(self.outdir + f'Fig_best_scale_MODIS_Terra_{set_name}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_best_scale_MODIS_Terra_{set_name}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', set_name)


def main():
    MODIS_Terra_best_scale().run()
    pass


if __name__ == '__main__':
    main()
