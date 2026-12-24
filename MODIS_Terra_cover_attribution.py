# coding='utf-8'
## 2026-12-24 (Wen): main Fig. 5, which conditions and disturbances were associated with gains and losses of each plant
##   functional group during the megadrought?
## target : RAP cover trend 2000-2024 (OLS, % cover per decade, as Fig. 4b) of tree, shrub, annual grass and perennial
##          grass, one XGBoost model per plant group (fig5_cover_trends_5types.df: run MODIS_Terra_fig5.py
##          cover_trends_browning first)
## pixels : the five vegetation types of the megadrought region together (forest and savanna added 2026-12-24, Wen; same
##          pixels as the new Figs. 3 and 4); 'all' = every pixel (main),
##          'greening' = greening pixels only (SI)
## drivers: the 15 predictors of Fig. 3 (5 groups); initial cover in two versions, everything else identical:
##          'pre'   mean 1986-1999 (does not share years with the trend)
##          'early' mean 2000-2004 (as Fig. 3; these years are also part of the trend)
## model  : as MODIS_Terra_attribution_all (pooled), area weights, 1 x 1 deg block CV + random CV, SHAP
## output : Result2\04_attribution\MODIS_Terra_cover\
##          drivers_cover.df, cover_skill.csv, cover_importance.csv (all versions), cover_dependence.csv,
##          SHAP_{pixels}_{init}_{plant group}.df
##          Fig5_cover_attribution (all, pre) + SI FigS_cover_attribution_{pixels}_{init} .png / .pdf
##          (+ pdf in coworkplayground\figures)
from MODIS_Terra_attribution import *


class MODIS_Terra_cover_attribution(MODIS_Terra_attribution_all):
    def __init__(self):
        super().__init__()
        self.src_dff = self.drivers_dff   ## drivers of Fig. 3 (read only)
        self.trend_dff = this_root + rf'Result2\03_response\MODIS_Terra_fig5\fig5_cover_trends_5types.df'
        self.outdir = this_root + rf'Result2\04_attribution\MODIS_Terra_cover\\'
        T.mk_dir(self.outdir, force=True)
        self.cover_dff = self.outdir + 'drivers_cover.df'
        self.paper = this_root + rf'coworkplayground\figures\\'
        self.plants = {'TRE': 'Tree', 'SHR': 'Shrub', 'AFG': 'Annual grass', 'PFG': 'Perennial grass'}
        self.plant_colors = {'TRE': '#5E7D5B', 'SHR': '#A3B18A', 'AFG': '#E3B04B', 'PFG': '#B07A4F'}   ## as Fig. 4
        self.versions = [('all', 'pre'), ('all', 'early'), ('greening', 'pre'), ('greening', 'early')]
        self.main = ('all', 'pre')
        self.pre_years = (1986, 1999)
        self.min_pre = 10   ## valid years needed for the 1986-1999 mean
        self.lab = {'TRE_init': 'Initial tree cover', 'SHR_init': 'Initial shrub cover',
                    'AFG_init': 'Initial annual grass cover', 'PFG_init': 'Initial perennial grass cover',
                    'AI': 'Aridity index', 'monsoon_frac': 'Monsoon dependence', 'elevation': 'Elevation',
                    'VPD_trend': 'VPD trend', 'SPEI_best_trend': 'SPEI trend',
                    'SWE_pre_trend': 'Pre-season peak SWE trend', 'SPEI24_mean': 'Mean SPEI24',
                    'MYD_max_duration': 'Maximum drought duration', 'MYD_n_events': 'Multi-year drought frequency',
                    'burn_frac': 'Burned fraction', 'burn_sev_high': 'High-severity burned fraction'}
        self.unit = {'TRE_init': ' (%)', 'VPD_trend': ' (kPa per decade)', 'SPEI_best_trend': ' (per decade)',
                     'SWE_pre_trend': ' (mm per decade)', 'MYD_max_duration': ' (yr)', 'elevation': ' (m)'}
        self.feats = sum(self.cat_dic.values(), [])
        pass

    def run(self):
        d = self.build_cover()
        skill, imp, dep = [], [], []
        for pix, init in self.versions:
            for c in self.plants:
                s_, i_, p_ = self.fit_cover(d, pix, init, c)
                skill.append(s_)
                imp.append(i_)
                dep.append(p_)
        skill = pd.DataFrame(skill)
        skill.to_csv(self.outdir + 'cover_skill.csv', index=False)
        pd.concat(imp).to_csv(self.outdir + 'cover_importance.csv', index=False)
        pd.concat(dep).to_csv(self.outdir + 'cover_dependence.csv', index=False)
        print(skill.round(2).to_string())
        self.redraw()
        pass

    def redraw(self):
        ## figures only, from the saved tables (no model fitting)
        for pix, init in self.versions:
            self.figure5(pix, init)

    def build_cover(self):
        ## Fig. 4 pixel set + Fig. 3 drivers + initial cover 1986-1999
        d = T.load_df(self.trend_dff)
        D = T.load_df(self.src_dff)
        d = d.join(D[self.feats].rename(columns={f'{c}_init': f'{c}_early' for c in self.plants}))
        rap = T.load_df(self.rap_dff)
        rap = rap[rap['pix'].isin(set(d.index)) & rap['year'].between(*self.pre_years)]
        for c in self.plants:
            g = rap.groupby('pix')[f'RAP_{c}']
            d[f'{c}_pre'] = g.mean().where(g.count() >= self.min_pre).reindex(d.index).values
        del rap
        cols = [f'tr_{c}' for c in self.plants] + [f'{c}_{v}' for c in self.plants for v in ['pre', 'early']]
        n0 = len(d)
        d = d[d[cols].notna().all(axis=1)]   ## the same pixels in every version
        print('pixels:', len(d), 'of', n0, '| greening:', int(d['greening'].sum()))
        T.save_df(d, self.cover_dff)
        return d

    def make_model(self, g):
        import xgboost as xgb
        return xgb.XGBRegressor(subsample=0.8, colsample_bytree=0.8, random_state=self.seed, n_jobs=-1,
                                **self.xgb_params[self.name])   ## settings of the pooled LAI model

    def fit_cover(self, d, pix, init, c):
        from sklearn.model_selection import GroupKFold, KFold
        import xgboost as xgb
        if pix == 'greening':
            d = d[d['greening']]
        cols = [f.replace('_init', f'_{init}') for f in self.feats]
        X = d[cols].values.astype(float)
        y = d[f'tr_{c}'].values * 10
        w = d['area_weight'].values.astype(float)
        blocks = np.floor(d['lon'].values).astype(int) * 1000 + np.floor(d['lat'].values).astype(int)
        pred_b = self.oof(c, X, y, w, GroupKFold(n_splits=self.n_fold).split(X, y, blocks))
        pred_r = self.oof(c, X, y, w, KFold(n_splits=self.n_fold, shuffle=True, random_state=self.seed).split(X))
        model = self.make_model(c)
        model.fit(X, y, sample_weight=w)
        sv = model.get_booster().predict(xgb.DMatrix(X, missing=np.nan), pred_contribs=True)[:, :-1]
        T.save_df(pd.DataFrame(sv, index=d.index, columns=self.feats), self.outdir + f'SHAP_{pix}_{init}_{c}.df')
        imp = np.average(np.abs(sv), axis=0, weights=w)
        key = {'pixels': pix, 'init': init, 'plant': c}
        rows, dep = [], []
        for k, f in enumerate(self.feats):
            x = X[:, k]
            ok = np.isfinite(x)
            r = pd.Series(x[ok]).corr(pd.Series(sv[ok, k]), method='spearman')
            rows.append({**key, 'driver': f, 'importance_%': imp[k] / imp.sum() * 100, 'mean_abs_SHAP': imp[k],
                         'direction': '+' if r >= 0 else '-', 'spearman_driver_SHAP': r})
            ## dependence: area-weighted mean SHAP in 20 equal-count bins of the driver (ties merged)
            q = pd.qcut(x[ok], 20, duplicates='drop', labels=False)
            t = pd.DataFrame({'q': q, 'x': x[ok] * w[ok], 's': sv[ok, k] * w[ok], 'w': w[ok]}).groupby('q').sum()
            for a, b in zip(t['x'] / t['w'], t['s'] / t['w']):
                dep.append({**key, 'driver': f, 'x': a, 'SHAP': b})
        skill = {**key, 'n_pix': len(d), 'R2_block_CV': self.wr2(y, pred_b, w), 'R2_random_CV': self.wr2(y, pred_r, w),
                 'R2_train': self.wr2(y, model.predict(X), w)}
        print({k: round(v, 2) if isinstance(v, float) else v for k, v in skill.items()})
        return skill, pd.DataFrame(rows), pd.DataFrame(dep)

    def figure5(self, pix, init):
        ## a relative importance summed by predictor group (100 % stacked bars, same colours as the LAI attribution figure)
        ## b heat map as the LAI attribution figure: rows = plant groups, columns = predictors; number = relative importance (%), sign = sign
        ##   of the Spearman correlation driver vs SHAP (+: higher driver, larger cover gain); top 5 coloured
        ## c-f SHAP dependence: c-e the three conditions with the highest mean importance over the four plant groups
        ##   (initial cover left out), f initial tree cover; lines = area-weighted mean SHAP per bin (0 = the model's
        ##   mean prediction, not zero cover trend), one colour per plant group (as Fig. 4)
        from matplotlib.patches import Rectangle
        from matplotlib.colors import LinearSegmentedColormap, Normalize
        from matplotlib.cm import ScalarMappable
        sel = lambda t: t[(t['pixels'] == pix) & (t['init'] == init)]
        imp = sel(pd.read_csv(self.outdir + 'cover_importance.csv'))
        dep = sel(pd.read_csv(self.outdir + 'cover_dependence.csv'))
        sk = sel(pd.read_csv(self.outdir + 'cover_skill.csv')).set_index('plant')['R2_block_CV']
        rows, cols = list(self.plants), self.feats
        V = imp.pivot(index='plant', columns='driver', values='importance_%').loc[rows, cols]
        D = imp.pivot(index='plant', columns='driver', values='direction').loc[rows, cols]
        top = V.rank(axis=1, ascending=False, method='first') <= 5
        cat_of = {f: c for c, fs_ in self.cat_dic.items() for f in fs_}
        name = 'Fig5_cover_attribution' if (pix, init) == self.main else f'FigS_cover_attribution_{pix}_{init}'
        fs = self.fs + 2
        vmax = 25.
        cmap = LinearSegmentedColormap.from_list('div', ['#A0461F', '#D9A88C', '#F7F2EE', '#8CC5BF', '#2F8C84'])
        norm = Normalize(-vmax, vmax)
        nr, nc = len(rows), len(cols)
        fig = plt.figure(figsize=(17, 16))
        ## a
        ax = fig.add_axes([0.12, 0.815, 0.80, 0.135])
        G = pd.DataFrame({c: V[fs_].sum(axis=1) for c, fs_ in self.cat_dic.items()})
        G.to_csv(self.outdir + f'cover_category_{pix}_{init}.csv')
        left = np.zeros(nr)
        for c in G.columns:
            x = G[c].values
            ax.barh(range(nr), x, left=left, color=self.cat_colors[c], edgecolor='white', lw=1.2, height=0.72, label=c)
            for i in range(nr):
                if x[i] >= 5:
                    ax.text(left[i] + x[i] / 2, i, f'{x[i]:.0f}', ha='center', va='center', fontsize=fs)
            left += x
        ax.set_yticks(range(nr))
        ax.set_yticklabels([self.plants[c] for c in rows], fontsize=fs)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.tick_params(axis='x', labelsize=fs)
        ax.tick_params(axis='y', length=0)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_xlabel('Relative importance (%)', fontsize=fs)
        ax.legend(frameon=False, fontsize=fs, ncol=5, loc='lower left', bbox_to_anchor=(-0.01, 1.0), handlelength=1.2,
                  columnspacing=1.2)
        ax.text(-0.01, 1.04, 'a', transform=ax.transAxes, fontsize=fs + 6, fontweight='bold', ha='right', va='bottom')
        ## b
        ax = fig.add_axes([0.12, 0.40, 0.80, 0.187])
        for i, c in enumerate(rows):
            for j, f in enumerate(cols):
                v, pos = V.loc[c, f], D.loc[c, f] == '+'
                col = cmap(norm(v if pos else -v)) if top.loc[c, f] else '#F4F5F7'
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=col, ec='white', lw=2.5))
                ax.text(j, i, ('+' if pos else '\u2212') + f'{v:.0f}', ha='center', va='center', fontsize=fs,
                        color='white' if top.loc[c, f] and v >= 15 else 'black')
            ax.text(nc - 0.35, i, f'{sk[c]:.2f}', ha='left', va='center', fontsize=fs)
        for j in range(1, nc):   ## wider white gap between predictor groups
            if cat_of[cols[j]] != cat_of[cols[j - 1]]:
                ax.plot([j - 0.5, j - 0.5], [-0.5, nr - 0.5], color='white', lw=7, zorder=4, solid_capstyle='butt')
        ax.set_xlim(-0.5, nc - 0.5)
        ax.set_ylim(nr - 0.5, -0.5)
        ax.xaxis.tick_top()
        ax.set_xticks(range(nc))
        ax.set_xticklabels([self.lab[f] for f in cols], fontsize=fs, rotation=45, ha='left', rotation_mode='anchor')
        for t, f in zip(ax.get_xticklabels(), cols):
            t.set_color(self.cat_label_colors[cat_of[f]])   ## predictor names coloured by group, as Fig. 3b
        ax.set_yticks(range(nr))
        ax.set_yticklabels([self.plants[c] for c in rows], fontsize=fs)
        ax.tick_params(length=0)
        ax.text(nc - 0.35, -0.62, 'Block-CV R$^2$', ha='left', va='bottom', fontsize=fs)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(-0.01, 1.02, 'b', transform=ax.transAxes, fontsize=fs + 6, fontweight='bold', ha='right', va='bottom')
        cax = fig.add_axes([0.62, 0.368, 0.30, 0.013])
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal',
                          ticks=[-25, -15, -5, 5, 15, 25])
        cb.ax.set_xticklabels(['\u221225', '\u221215', '\u22125', '+5', '+15', '+25'])
        cb.ax.tick_params(labelsize=fs, length=2)
        cb.set_label('Relative importance (%)', fontsize=fs)
        cb.outline.set_visible(False)
        env = [f for f in cols if not f.endswith('_init')]
        best = list(V[env].mean().sort_values(ascending=False).index[:3]) + ['TRE_init']   ## f = initial tree cover (Wen)
        lim = dep[dep['driver'].isin(best)]['SHAP'].abs().max() * 1.08
        for k, f in enumerate(best):
            ax = fig.add_axes([0.12 + k * 0.207, 0.06, 0.179, 0.2])
            ax.axhline(0, color='0.5', lw=1)
            for c in rows:
                t = dep[(dep['driver'] == f) & (dep['plant'] == c)]
                ax.plot(t['x'], t['SHAP'], color=self.plant_colors[c], lw=3, marker='o', ms=4, label=self.plants[c])
            ax.set_ylim(-lim, lim)
            ax.set_xlabel(self.lab[f] + self.unit.get(f, ''), fontsize=fs)
            ax.tick_params(labelsize=fs)
            ax.spines[['top', 'right']].set_visible(False)
            if k:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel('SHAP value for cover trend\n(% cover per decade)', fontsize=fs)
                ax.legend(frameon=False, fontsize=fs, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.02),
                          handlelength=1.4, columnspacing=1.4)
            ax.text(0.02, 0.99, 'cdef'[k], transform=ax.transAxes, fontsize=fs + 6, fontweight='bold', va='top')
        min_font(fig)
        plt.savefig(self.outdir + f'{name}.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.outdir + f'{name}.pdf', bbox_inches='tight')
        plt.savefig(self.paper + f'{name}.pdf', bbox_inches='tight')
        plt.close()
        print('saved', name)


def main():
    MODIS_Terra_cover_attribution().run()
    # MODIS_Terra_cover_attribution().redraw()   ## figures only
    pass


if __name__ == '__main__':
    main()
