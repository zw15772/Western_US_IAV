# coding='utf-8'
## 2026-11-30: splice check of the decoupling classes. Do independent products give the same decoupled / resistant /
##   coupled pixels as SNU LAI?
## pixels: the drought-affected pixels of the best-scale decoupling (definition C, decoupling_regions_best.df); the
##   drought mask is kept, only the vegetation side is redone with each product:
##   dX = mean 2000-end - mean before 2000 (% of the pixel / cell mean), Welch t test p < 0.05:
##   higher = decoupled, lower = coupled, no difference = resistant
## products:
##   SNU_2024   SNU LAI 1982-2024 (the main classes, recomputed here as a check)
##   SNU_2020   SNU LAI 1982-2020 (same years as GIMMS)
##   GIMMS      GIMMS LAI4g 1982-2020 (separate AVHRR record)
##   VOD        VODCA CXKu VOD 1988-2021, 0.25 deg; each pixel takes its cell
## output: {R2}\00_overview\slides\consistency_check\
##   classes_by_product.df          per pixel: class and dX, p for every product, group, area weight
##   agreement.csv                  per pair x group: area % with the same class, Cohen's kappa (area weighted),
##                                  Spearman r of dX, n
##   confusion_<pair>.csv           area % (of all drought-affected area), rows = SNU_2024, columns = other product
##   Fig_consistency_check.png / .pdf   a-c class maps (SNU_2024, GIMMS, VOD), d same class % by group
from slides import *
from scipy import stats
import warnings


class Consistency_check(Slide_figure):
    def __init__(self):
        super().__init__()
        self.regions_dff = self.result2w + rf'03_response\decoupling_regions\best_scale\decoupling_regions_best.df'
        self.vod_cell_csv = self.result2w + rf'04_water_carbon\VODCA_CXKu\VOD_GS_by_year.csv'
        self.vod_lookup = self.result2w + rf'04_water_carbon\VODCA_CXKu\lookup_0.25deg.csv'
        self.outdir4 = self.outdir + rf'consistency_check\\'
        T.mk_dir(self.outdir4, force=True)
        self.classes = ['decoupled', 'resistant', 'coupled']
        self.cls_colors = ['#4DAC26', '#E6AB02', '#A6611A']
        self.groups5 = ['Forest', 'Shrub', 'Grass annual', 'Grass perennial', 'Savanna']
        self.alpha = 0.05

    def run(self):
        reg = T.load_df(self.regions_dff)
        reg = reg[reg['class'].isin(self.classes)]
        out = reg[['lon', 'lat', 'area_weight', 'group', 'class']].rename(columns={'class': 'class_main'})
        for name, prod, y0, y1 in [('SNU_2024', 'SNU', 1982, 2024), ('SNU_2020', 'SNU', 1982, 2020),
                                   ('GIMMS', 'GIMMS', 1982, 2020)]:
            d, p = self.lai_change(prod, y0, y1, out.index)
            out[f'd_{name}'], out[f'p_{name}'] = d, p
            out[f'class_{name}'] = self.classify(d, p)
            print(name, '| pixels with a class:', int(pd.notna(out[f'class_{name}']).sum()), 'of', len(out))
        d, p = self.vod_change(out)
        out['d_VOD'], out['p_VOD'] = d, p
        out['class_VOD'] = self.classify(d, p)
        print('VOD | pixels with a class:', int(pd.notna(out['class_VOD']).sum()), 'of', len(out))
        T.save_df(out, self.outdir4 + 'classes_by_product.df')
        print('SNU_2024 recomputed = main classes:',
              round(np.mean(out['class_SNU_2024'].values == out['class_main'].values) * 100, 1), '% of pixels')
        agr = self.agreement(out)
        self.figure(out, agr)

    def lai_change(self, prod, y0, y1, idx):
        obj = Long_LAI_time_series(prod, y0, y1)
        df = obj.load()
        yrs = np.arange(y0, y1 + 1)
        arr = df.pivot_table(index='pix', columns='year', values='growing_LAI_rel').reindex(index=idx, columns=yrs)
        del df
        v = arr.values
        pre, post = yrs < self.split, yrs >= self.split
        ok = np.isfinite(v).sum(axis=1) >= 0.8 * len(yrs)
        d = np.full(len(v), np.nan)
        p = np.full(len(v), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            d[ok] = np.nanmean(v[ok][:, post], axis=1) - np.nanmean(v[ok][:, pre], axis=1)
            p[ok] = stats.ttest_ind(v[ok][:, post], v[ok][:, pre], axis=1, equal_var=False,
                                    nan_policy='omit').pvalue
        return d, p

    def vod_change(self, out):
        vod = pd.read_csv(self.vod_cell_csv)
        look = pd.read_csv(self.vod_lookup)[['r', 'c', 'lat', 'lon']]
        ycols = [c for c in vod.columns if c.isdigit()]
        yrs = np.array([int(c) for c in ycols])
        v = vod[ycols].values.astype(float)
        pre, post = yrs < self.split, yrs >= self.split
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            v = (v / np.nanmean(v, axis=1)[:, None] - 1) * 100
            ok = (np.isfinite(v[:, pre]).sum(axis=1) >= 10) & (np.isfinite(v[:, post]).sum(axis=1) >= 0.8 * post.sum())
            dc = np.where(ok, np.nanmean(v[:, post], axis=1) - np.nanmean(v[:, pre], axis=1), np.nan)
            pc = np.full(len(v), np.nan)
            pc[ok] = stats.ttest_ind(v[ok][:, post], v[ok][:, pre], axis=1, equal_var=False,
                                     nan_policy='omit').pvalue
        cell = look.merge(vod[['r', 'c']].assign(d=dc, p=pc), on=['r', 'c'])
        cell['i'] = np.floor((cell['lat'].values - 25.5) / 0.25).astype(int)
        cell['j'] = np.floor((cell['lon'].values + 125) / 0.25).astype(int)
        cell = cell.drop_duplicates(['i', 'j']).set_index(['i', 'j'])
        key = pd.MultiIndex.from_arrays([np.floor((out['lat'].values - 25.5) / 0.25).astype(int),
                                         np.floor((out['lon'].values + 125) / 0.25).astype(int)])
        c2 = cell[['d', 'p']].reindex(key)
        return c2['d'].values, c2['p'].values

    def classify(self, d, p):
        cls = np.where(~np.isfinite(d) | ~np.isfinite(p), None,
                       np.where((d > 0) & (p < self.alpha), 'decoupled',
                                np.where((d < 0) & (p < self.alpha), 'coupled', 'resistant')))
        return cls

    def kappa(self, a, b, w):
        po = np.sum(w[a == b]) / np.sum(w)
        pe = sum((np.sum(w[a == c]) / np.sum(w)) * (np.sum(w[b == c]) / np.sum(w)) for c in self.classes)
        return (po - pe) / (1 - pe) if pe < 1 else np.nan

    def agreement(self, out):
        rows = []
        pairs = [('SNU_2024', 'SNU_2020'), ('SNU_2020', 'GIMMS'), ('SNU_2024', 'GIMMS'), ('SNU_2024', 'VOD'),
                 ('GIMMS', 'VOD')]
        for a_, b_ in pairs:
            for g in ['All'] + self.groups5:
                m = pd.notna(out[f'class_{a_}']).values & pd.notna(out[f'class_{b_}']).values
                if g != 'All':
                    m &= out['group'].values == g
                if m.sum() < 30:
                    continue
                a = out[f'class_{a_}'].values[m]
                b = out[f'class_{b_}'].values[m]
                w = out['area_weight'].values[m]
                r = pd.Series(out[f'd_{a_}'].values[m]).corr(pd.Series(out[f'd_{b_}'].values[m]), method='spearman')
                rows.append([f'{a_} vs {b_}', g, int(m.sum()), np.sum(w[a == b]) / np.sum(w) * 100,
                             self.kappa(a, b, w), r])
            ## confusion (All)
            m = pd.notna(out[f'class_{a_}']).values & pd.notna(out[f'class_{b_}']).values
            w = out['area_weight'].values[m]
            mat = pd.DataFrame(0., index=self.classes, columns=self.classes)
            for ca in self.classes:
                for cb in self.classes:
                    mat.loc[ca, cb] = np.sum(w[(out[f'class_{a_}'].values[m] == ca) &
                                               (out[f'class_{b_}'].values[m] == cb)]) / np.sum(w) * 100
            mat.index.name = a_
            mat.to_csv(self.outdir4 + f'confusion_{a_}_vs_{b_}.csv')
            print(f'\n{a_} (rows) vs {b_} (columns), area %:')
            print(mat.round(1).to_string())
        tab = pd.DataFrame(rows, columns=['pair', 'group', 'n', 'same_class_%', 'kappa', 'spearman_r_change'])
        tab.to_csv(self.outdir4 + 'agreement.csv', index=False)
        print()
        print(tab.round(2).to_string())
        return tab

    def figure(self, out, agr):
        import cartopy.crs as ccrs
        from matplotlib.colors import ListedColormap, BoundaryNorm
        import matplotlib.patches as mpatches
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(22, 11))
            gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.8], wspace=0.15, hspace=0.35)
            for k, (name, title) in enumerate([('SNU_2024', 'SNU LAI 1982-2024'), ('GIMMS', 'GIMMS LAI4g 1982-2020'),
                                               ('VOD', 'VODCA VOD 1988-2021')]):
                ax = fig.add_subplot(gs[0, k], projection=ccrs.PlateCarree())
                code = pd.Series(range(3), index=self.classes).reindex(out[f'class_{name}'].values).values.astype(float)
                ax.imshow(self.pix_map(out.assign(code=code), 'code'), cmap=ListedColormap(self.cls_colors),
                          norm=BoundaryNorm(np.arange(-0.5, 3), 3), extent=self.extent, transform=ccrs.PlateCarree(),
                          interpolation='nearest')
                self.map_axes(ax, title, 'abc'[k])
            fig.legend(handles=[mpatches.Patch(color=c, label=n) for c, n in zip(self.cls_colors, self.classes)],
                       loc='upper center', bbox_to_anchor=(0.5, 0.5), ncol=3, frameon=False, fontsize=18)
            ax = fig.add_subplot(gs[1, :])
            pairs = ['SNU_2020 vs GIMMS', 'SNU_2024 vs VOD', 'GIMMS vs VOD']
            cols = ['#5B9BD5', '#6D4C41', '#999999']
            groups = ['All'] + self.groups5
            x = np.arange(len(groups))
            for k, (pr, c) in enumerate(zip(pairs, cols)):
                t = agr[agr['pair'] == pr].set_index('group').reindex(groups)
                ax.bar(x + (k - 1) * 0.27, t['same_class_%'].values, width=0.27, color=c, label=pr)
            ax.axhline(100 / 3, color='grey', lw=1, ls=':')
            ax.set_xticks(x)
            ax.set_xticklabels(groups)
            ax.set_ylim(0, 100)
            ax.set_ylabel('same class (% of area)')
            ax.legend(frameon=False, fontsize=16, ncol=3, loc='upper left')
            ax.set_title('d  agreement of the classes', loc='left', fontweight='bold')
            ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir4 + 'Fig_consistency_check.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir4 + 'Fig_consistency_check.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_consistency_check')


## 2026-11-30 (2nd): fully product-specific decoupling classes. In Consistency_check the drought mask came from SNU
##   (best SPEI scale picked with SNU LAI, 'no response' by SNU). Here every product picks its own best scale and
##   builds its own drought mask, then its own classes:
##   1 best scale: per pixel, the SPEI scale (03-48) with the largest r between the detrended GS series of the
##     product and the detrended GS SPEI, over the product's years; r <= 0 at every scale = 'no response'
##   2 drought-affected (definition C): mean best-scale SPEI 2000-end < -0.5 and lower than before 2000 (Welch p < 0.05)
##   3 classes: change of the product (mean 2000-end - mean before 2000, % of the mean), Welch p < 0.05:
##     higher = decoupled, lower = coupled, no difference = resistant
## products: SNU LAI 1982-2024, GIMMS LAI4g 1982-2020, VODCA CXKu VOD 1988-2021 (each pixel takes its 0.25 deg cell)
## pixels: all study pixels of best_scale_LAI_detrended.df (5 vegetation groups, area weight)
## output: {R2}\00_overview\slides\consistency_check_bestscale\
##   classes_own_scale.df     per pixel and product: best scale, r_max, SPEI pre / post, p, class
##   class_shares.csv         per product: area % of decoupled / resistant / coupled / not dry / no response
##   agreement_own_scale.csv  per pair x group: same best scale %, same drought mask %, same class % and kappa among
##                            pixels drought-affected in both, n
##   Fig_consistency_check_bestscale.png / .pdf   a-c class maps, d class shares, e agreement
class Consistency_check_bestscale(Consistency_check):
    def __init__(self):
        super().__init__()
        self.best_dff = self.result2w + rf'03_response\best_scale\best_scale_LAI_detrended.df'
        self.spei_dff = result_root + rf'\Dataframe\SPEI_long_term\SPEI_GS_1958_2024{WIN}.df'
        self.scales = ['SPEI03', 'SPEI06', 'SPEI12', 'SPEI24', 'SPEI36', 'SPEI48']
        self.outdir5 = self.outdir + rf'consistency_check_bestscale\\'
        T.mk_dir(self.outdir5, force=True)
        self.products = [('SNU', 1982, 2024), ('GLOBMAP', 1982, 2023), ('GIMMS', 1982, 2020), ('VOD', 1988, 2021)]   ## 2026-12-03: + GLOBMAP V3
        self.all_classes = ['decoupled', 'resistant', 'coupled', 'not dry', 'no response']
        self.all_colors = ['#4DAC26', '#E6AB02', '#A6611A', '#D9D9D9', '#737373']

    def run(self):
        info = T.load_df(self.best_dff)[['lon', 'lat', 'area_weight', 'group5']].rename(columns={'group5': 'group'})
        spei = self.load_spei(info.index)
        out = info.copy()
        for name, y0, y1 in self.products:
            yrs = np.arange(y0, y1 + 1)
            v = self.vod_matrix(info, yrs) if name == 'VOD' else self.lai_matrix(name, y0, y1, info.index)
            res = self.classify_product(v, {sc: spei[sc][:, (self.spei_years >= y0) & (self.spei_years <= y1)]
                                            for sc in self.scales}, yrs)
            for k, col in res.items():
                out[f'{k}_{name}'] = col
            print(name, (out.groupby(f'class_{name}')['area_weight'].sum() / out['area_weight'].sum() * 100)
                  .round(1).to_dict())
        T.save_df(out, self.outdir5 + 'classes_own_scale.df')
        shares = self.shares_table(out)
        agr = self.agreement_own(out)
        self.figure_own(out, shares, agr)

    def load_spei(self, idx):
        sp = T.load_df(self.spei_dff)
        sp = sp[(sp['year'] >= 1982) & (sp['year'] <= 2024) & sp['pix'].isin(set(idx))]
        self.spei_years = np.arange(1982, 2025)
        out = {sc: sp.pivot_table(index='pix', columns='year', values=f'growing_{sc}').reindex(
            index=idx, columns=self.spei_years).values for sc in self.scales}
        del sp
        return out

    def lai_matrix(self, prod, y0, y1, idx):
        obj = Long_LAI_time_series(prod, y0, y1)
        df = obj.load()
        v = df.pivot_table(index='pix', columns='year', values='growing_LAI_rel').reindex(
            index=idx, columns=np.arange(y0, y1 + 1)).values
        del df
        return v

    def vod_matrix(self, info, yrs):
        vod = pd.read_csv(self.vod_cell_csv)
        look = pd.read_csv(self.vod_lookup)[['r', 'c', 'lat', 'lon']]
        ycols = [str(y) for y in yrs]
        v = vod[ycols].values.astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            v = (v / np.nanmean(v, axis=1)[:, None] - 1) * 100
        cell = look.merge(pd.concat([vod[['r', 'c']], pd.DataFrame(v, columns=ycols)], axis=1), on=['r', 'c'])
        cell['i'] = np.floor((cell['lat'].values - 25.5) / 0.25).astype(int)
        cell['j'] = np.floor((cell['lon'].values + 125) / 0.25).astype(int)
        cell = cell.drop_duplicates(['i', 'j']).set_index(['i', 'j'])
        key = pd.MultiIndex.from_arrays([np.floor((info['lat'].values - 25.5) / 0.25).astype(int),
                                         np.floor((info['lon'].values + 125) / 0.25).astype(int)])
        return cell[ycols].reindex(key).values

    def detrend(self, v, x):
        b = (v - v.mean(axis=1)[:, None]) @ x / np.sum(x ** 2)
        return v - v.mean(axis=1)[:, None] - b[:, None] * x[None, :]

    def classify_product(self, v, spei, yrs):
        ## complete rows only (all years of the product and of every SPEI scale)
        n = len(v)
        ok = np.isfinite(v).all(axis=1)
        for sc in self.scales:
            ok &= np.isfinite(spei[sc]).all(axis=1)
        x = yrs.astype(float) - yrs.mean()
        vd = self.detrend(v[ok], x)
        rs = []
        for sc in self.scales:
            sd = self.detrend(spei[sc][ok], x)
            rs.append(np.sum(vd * sd, axis=1) / np.sqrt(np.sum(vd ** 2, axis=1) * np.sum(sd ** 2, axis=1)))
        rs = np.array(rs).T
        k = np.argmax(rs, axis=1)
        rmax = rs[np.arange(len(k)), k]
        no_resp = rmax <= 0
        best = np.array(self.scales, dtype=object)[k]
        best[no_resp] = 'no positive r'
        ## 2026-11-30: one stack, then pick the best scale per row (was a copy of the whole array per pixel)
        stack = np.stack([spei[sc][ok] for sc in self.scales])
        s = stack[k, np.arange(len(k))]
        del stack
        pre, post = yrs < self.split, yrs >= self.split
        s_pre, s_post = s[:, pre].mean(axis=1), s[:, post].mean(axis=1)
        p_s = stats.ttest_ind(s[:, post], s[:, pre], axis=1, equal_var=False).pvalue
        dry = (s_post < -0.5) & (s_post < s_pre) & (p_s < self.alpha) & ~no_resp
        vv = v[ok]
        dv = vv[:, post].mean(axis=1) - vv[:, pre].mean(axis=1)
        pv = stats.ttest_ind(vv[:, post], vv[:, pre], axis=1, equal_var=False).pvalue
        cls = np.where(no_resp, 'no response', np.where(~dry, 'not dry',
                       np.where((dv > 0) & (pv < self.alpha), 'decoupled',
                                np.where((dv < 0) & (pv < self.alpha), 'coupled', 'resistant'))))
        res = {}
        for name, arr, dt in [('best', best, object), ('rmax', rmax, float), ('SPEI_post', s_post, float),
                              ('dSPEI_p', p_s, float), ('d', dv, float), ('p', pv, float), ('class', cls, object)]:
            col = np.full(n, None if dt is object else np.nan, dtype=dt)
            col[ok] = arr
            res[name] = col
        print('pixels with complete series:', int(ok.sum()), 'of', n)
        return res

    def shares_table(self, out):
        rows = []
        for name, _, _ in self.products:
            m = pd.notna(out[f'class_{name}']).values
            w = out['area_weight'].values[m]
            c = out[f'class_{name}'].values[m]
            row = [name, int(m.sum())] + [np.sum(w[c == k]) / np.sum(w) * 100 for k in self.all_classes]
            dm = np.isin(c, self.classes)
            row += [np.sum(w[dm & (c == k)]) / np.sum(w[dm]) * 100 for k in self.classes]
            rows.append(row)
        tab = pd.DataFrame(rows, columns=['product', 'n'] + [f'{k}_%_all' for k in self.all_classes] +
                                         [f'{k}_%_of_drought' for k in self.classes])
        tab.to_csv(self.outdir5 + 'class_shares.csv', index=False)
        print(tab.round(1).to_string())
        return tab

    def agreement_own(self, out):
        rows = []
        for a_, b_ in [('SNU', 'GLOBMAP'), ('SNU', 'GIMMS'), ('GLOBMAP', 'GIMMS'), ('SNU', 'VOD'), ('GIMMS', 'VOD')]:
            for g in ['All'] + self.groups5:
                m = pd.notna(out[f'class_{a_}']).values & pd.notna(out[f'class_{b_}']).values
                if g != 'All':
                    m &= out['group'].values == g
                w = out['area_weight'].values
                same_scale = np.sum(w[m & (out[f'best_{a_}'].values == out[f'best_{b_}'].values)]) / np.sum(w[m]) * 100
                da = np.isin(out[f'class_{a_}'].values, self.classes)
                db = np.isin(out[f'class_{b_}'].values, self.classes)
                same_mask = np.sum(w[m & (da == db)]) / np.sum(w[m]) * 100
                both = m & da & db
                if both.sum() < 30:
                    rows.append([f'{a_} vs {b_}', g, int(m.sum()), same_scale, same_mask, int(both.sum()), np.nan,
                                 np.nan])
                    continue
                a = out[f'class_{a_}'].values[both]
                b = out[f'class_{b_}'].values[both]
                wb = w[both]
                rows.append([f'{a_} vs {b_}', g, int(m.sum()), same_scale, same_mask, int(both.sum()),
                             np.sum(wb[a == b]) / np.sum(wb) * 100, self.kappa(a, b, wb)])
        tab = pd.DataFrame(rows, columns=['pair', 'group', 'n', 'same_best_scale_%', 'same_drought_mask_%',
                                          'n_drought_both', 'same_class_%', 'kappa'])
        tab.to_csv(self.outdir5 + 'agreement_own_scale.csv', index=False)
        print(tab.round(2).to_string())
        return tab

    def figure_own(self, out, shares, agr):
        import cartopy.crs as ccrs
        from matplotlib.colors import ListedColormap, BoundaryNorm
        import matplotlib.patches as mpatches
        with plt.rc_context(self.font):
            npd = len(self.products)   ## 2026-12-03: one map per product (4 with GLOBMAP)
            fig = plt.figure(figsize=(7.3 * npd, 11))
            gs = fig.add_gridspec(2, npd, height_ratios=[1, 0.8], wspace=0.15, hspace=0.35)
            for k, (name, y0, y1) in enumerate(self.products):
                ax = fig.add_subplot(gs[0, k], projection=ccrs.PlateCarree())
                code = pd.Series(range(5), index=self.all_classes).reindex(out[f'class_{name}'].values).values
                ax.imshow(self.pix_map(out.assign(code=code.astype(float)), 'code'),
                          cmap=ListedColormap(self.all_colors), norm=BoundaryNorm(np.arange(-0.5, 5), 5),
                          extent=self.extent, transform=ccrs.PlateCarree(), interpolation='nearest')
                self.map_axes(ax, f'{name} {y0}-{y1}, own best scale', 'abcd'[k])
            fig.legend(handles=[mpatches.Patch(color=c, label=n) for c, n in zip(self.all_colors, self.all_classes)],
                       loc='upper center', bbox_to_anchor=(0.5, 0.5), ncol=5, frameon=False, fontsize=18)
            ## d: class shares of the drought-affected area per product
            ax = fig.add_subplot(gs[1, 0:npd - 1])
            t = shares.set_index('product')
            y = np.arange(len(t))[::-1]
            left = np.zeros(len(t))
            for k, c in zip(self.classes, self.all_colors[:3]):
                vv = t[f'{k}_%_of_drought'].values
                ax.barh(y, vv, left=left, color=c, height=0.6, edgecolor='white')
                for yy, l0, x in zip(y, left, vv):
                    ax.text(l0 + x / 2, yy, f'{x:.0f}', ha='center', va='center', fontsize=17,
                            color='white' if k != 'resistant' else 'black')
                left += vv
            for yy, prod in zip(y, t.index):
                ax.text(101, yy, f'drought-affected {t.loc[prod, ["decoupled_%_all", "resistant_%_all", "coupled_%_all"]].sum():.0f}% of area',
                        va='center', fontsize=15, color='grey')
            ax.set_yticks(y)
            ax.set_yticklabels(list(t.index))
            ax.set_xlim(0, 100)
            ax.set_xlabel('area of the drought-affected land (%)')
            ax.set_title('d  classes per product (own best scale and drought mask)', loc='left', fontweight='bold')
            ax.spines[['top', 'right']].set_visible(False)
            ## e: agreement (All)
            ax = fig.add_subplot(gs[1, npd - 1])
            a = agr[agr['group'] == 'All'].set_index('pair')
            x = np.arange(len(a))
            ax.bar(x - 0.2, a['same_drought_mask_%'].values, width=0.4, color='#999999', label='same drought mask')
            ax.bar(x + 0.2, a['same_class_%'].values, width=0.4, color='#5B9BD5', label='same class')
            for xx, kk in zip(x, a['kappa'].values):
                ax.text(xx + 0.2, 2, f'κ {kk:.2f}', ha='center', va='bottom', fontsize=13, rotation=90, color='white')
            ax.set_xticks(x)
            ax.set_xticklabels([p.replace(' vs ', '\nvs\n') for p in a.index], fontsize=15)
            ax.set_ylim(0, 100)
            ax.set_ylabel('% of area')
            ax.legend(frameon=False, fontsize=14, loc='upper right')
            ax.set_title('e  agreement', loc='left', fontweight='bold')
            ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir5 + 'Fig_consistency_check_bestscale.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir5 + 'Fig_consistency_check_bestscale.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_consistency_check_bestscale')


def main():
    # Consistency_check().run()   ## 2026-11-30: drought mask from the SNU best scale (done)
    Consistency_check_bestscale().run()   ## 2026-11-30 (2nd): every product with its own best scale and mask


if __name__ == '__main__':
    main()
