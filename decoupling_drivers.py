# coding='utf-8'
## Why are LAI and SPEI decoupled in some places? Step 2: driver model (2026-11-27)
## question: among the pixels dry after 2000 (decoupled + resistant + coupled of decoupling_regions.py), why does LAI rise
##   in some places and fall in others? (spatial question; a driver that is the same everywhere, e.g. CO2, is not seen)
## target : dLAI = mean 2000-2024 - mean 1982-1999 of GS LAI (% of the pixel's mean), from decoupling_regions_{scale}.df
## drivers (per pixel; pre = 1982-1999, post = 2000-2024; GS = the pixel's SNU growing-season months):
##   background (pre-period state)
##     P_pre          annual P (mm/yr), TerraClimate ppt
##     AI_pre         annual P / annual PET
##     T_pre          annual mean Tmax (deg C) (TerraClimate tmin only from 2003)
##     summerP_share  Jul-Sep P / annual P (monsoon)
##     snow_share     share of the annual P falling in months with Tmax < 5 deg C (snow proxy; no SWE, no tmin before 2003)
##     soil_pre       GS root-zone soil moisture 0-100 cm (m3 m-3), ERA5-Land swvl1-3 weighted by depth (7, 21, 72 cm)
##                    (TerraClimate soil only from 2003)
##     LAI_pre        GS LAI (m2 m-2), SNU
##     AFG/PFG/SHR/TRE_pre  RAP cover 1986-1999 (%), annual forbs and grasses / perennial / shrub / tree
##   change (post - pre)
##     dSPEI12        drought dose (dSPEI at the scale of decoupling_regions)
##     dP             annual P (% of pre);  dT  annual T (deg C);  dVPD  GS VPD (kPa);  dSoil  GS root-zone soil moisture (m3 m-3)
##     dAFG/dPFG/dSHR/dTRE  RAP cover (% points; post 2000-2024 - pre 1986-1999)
##     burn_frac      MTBS burned fraction 1984-2024
## two driver sets:
##   'climate': background + climate change + burn_frac (no cover change: cover change may be part of the response)
##   'full'   : + RAP cover change
## models (per driver set):
##   A  RF regression of dLAI (area-weighted), 1 x 1 deg spatial block CV (GroupKFold 5): out-of-fold R2; random-CV R2
##      printed beside it (the gap = optimism from spatial autocorrelation); SHAP (TreeExplainer) on a random subsample:
##      mean |SHAP| importance and dependence of the top 6 drivers
##   check  standardised linear regression (z-scores, area-weighted), 95% CI by 1 deg block bootstrap, VIF
##   B  RF classification decoupled (1) vs coupled (0), block-CV AUC and mean |SHAP| (csv only)
## also: Spearman correlation of the drivers (collinearity), driver means per class
## no lon / lat as drivers; associations, not causes
## needs shap (pip install shap)
## output : {R2}\03_response\decoupling_drivers\
##   decoupling_drivers_{scale}.df            per pixel: class, dLAI, all drivers (cache; delete to rebuild)
##   decoupling_driver_class_means_{scale}.csv  area-weighted mean / median of each driver per class
##   decoupling_driver_corr_{scale}.csv, Fig_decoupling_driver_corr_{scale}
##   decoupling_RF_{set}_{scale}.csv          per driver: mean |SHAP| (%), direction, std. linear coef + CI, VIF
##   decoupling_RF_skill_{scale}.csv          R2 (block CV, random CV, train), AUC of model B, n
##   decoupling_RF_B_{set}_{scale}.csv        model B mean |SHAP| (%)
##   Fig_decoupling_RF_{set}_{scale}          a importance, b linear check, c observed vs predicted, d-i dependence
from decoupling_regions import *
import warnings
import time


class Decoupling_drivers(Decoupling_regions):
    def __init__(self):
        super().__init__()
        self.outdir = self.result2w + rf'03_response\decoupling_drivers\\'
        T.mk_dir(self.outdir, force=True)
        self.rap_dff = result_root + rf'\Dataframe\RAP\RAP_cover.df'
        self.fire_dff = result_root + rf'\Dataframe\MTBS\MTBS_fire.df'
        self.regions_dff = self.result2w + rf'03_response\decoupling_regions\decoupling_regions_{self.scale}.df'
        self.drivers_dff = self.outdir + f'decoupling_drivers_{self.scale}.df'
        self.rap_pre_years = (1986, 1999)   ## RAP starts in 1986
        self.rap_min_pre, self.rap_min_post = 8, 18
        self.snow_tmax = 5   ## snow proxy: P of the months with mean Tmax < 5 deg C (about Tmean < 0; no tmin before 2003)
        self.dry_classes = ['decoupled', 'resistant', 'coupled']
        self.background = ['P_pre', 'AI_pre', 'T_pre', 'summerP_share', 'snow_share', 'soil_pre', 'LAI_pre',
                           'AFG_pre', 'PFG_pre', 'SHR_pre', 'TRE_pre']
        self.change_clim = [f'd{self.scale}', 'dP', 'dT', 'dVPD', 'dSoil', 'burn_frac']
        self.change_cover = ['dAFG', 'dPFG', 'dSHR', 'dTRE']
        self.set_dic = {'climate': self.background + self.change_clim,
                        'full': self.background + self.change_clim + self.change_cover}
        self.label_dic = {'P_pre': 'P pre (mm/yr)', 'AI_pre': 'P/PET pre', 'T_pre': 'Tmax pre (°C)',
                          'summerP_share': 'Jul-Sep P share', 'snow_share': 'snow share of P',
                          'soil_pre': 'GS soil moisture pre (m³ m⁻³)', 'LAI_pre': 'LAI pre (m² m⁻²)',
                          'AFG_pre': 'annual herb cover pre (%)', 'PFG_pre': 'perennial herb cover pre (%)',
                          'SHR_pre': 'shrub cover pre (%)', 'TRE_pre': 'tree cover pre (%)',
                          f'd{self.scale}': f'Δ{self.scale}', 'dP': 'ΔP (%)', 'dT': 'ΔTmax (°C)',
                          'dVPD': 'ΔGS VPD (kPa)', 'dSoil': 'ΔGS soil moisture (m³ m⁻³)', 'burn_frac': 'burned fraction',
                          'dAFG': 'Δannual herb cover (%)', 'dPFG': 'Δperennial herb cover (%)',
                          'dSHR': 'Δshrub cover (%)', 'dTRE': 'Δtree cover (%)'}
        self.kind_colors = {'background': '#8C6D31', 'climate change': '#3182BD', 'fire': '#E6550D',
                            'cover change': '#31A354'}
        self.rf_params = dict(n_estimators=300, min_samples_leaf=20, max_features=0.33, n_jobs=-1, random_state=0)
        self.n_fold = 5
        self.n_shap = 4000
        self.n_boot = 200
        self.font = {'font.size': 20, 'axes.titlesize': 22, 'axes.labelsize': 20, 'xtick.labelsize': 18,
                     'ytick.labelsize': 18}

    def run(self):
        if not os.path.isfile(self.drivers_dff):
            self.build_drivers()
        df = T.load_df(self.drivers_dff)
        df = df[df['class'].isin(self.dry_classes)]
        self.class_means(df)
        self.driver_corr(df)
        skill = []
        for name, feats in self.set_dic.items():
            d = self.complete(df, feats, name)
            res, sk = self.model_A(d, feats, name)
            skill.append(sk + [self.model_B(d, feats, name)])
        skill = pd.DataFrame(skill, columns=['set', 'n_pix', 'R2_block_cv', 'R2_random_cv', 'R2_train', 'AUC_B_block_cv'])
        skill.to_csv(self.outdir + f'decoupling_RF_skill_{self.scale}.csv', index=False)
        print(skill.round(3).to_string())

    ## ---------- drivers ----------
    def build_drivers(self):
        reg = T.load_df(self.regions_dff)
        reg = reg[reg['class'].isin(self.dry_classes)]
        pix_list = list(reg.index)
        lai = self.load()
        lai = lai[lai['pix'].isin(set(pix_list))]
        gs = lai.groupby('pix')[['gs_start', 'gs_end']].first().reindex(pix_list)
        mon = np.arange(12)[None, :]
        in_win = (mon >= gs['gs_start'].values[:, None] - 1) & (mon <= gs['gs_end'].values[:, None] - 1)
        pre, post = self.years < self.split, self.years >= self.split
        out = reg[['lon', 'lat', 'area_weight', 'landcover_type', 'group', 'class', 'dLAI', 'dLAI_p', 'SPEI_pre',
                   'SPEI_post']].copy()
        out[f'd{self.scale}'] = reg['dSPEI'].values
        ## LAI pre (absolute)
        lai_pre = lai[lai['year'] < self.split].groupby('pix')['growing_LAI'].mean()
        out['LAI_pre'] = lai_pre.reindex(pix_list).values
        ## precipitation and PET (annual sums)
        ppt = self.monthly('ppt', pix_list)
        p_ann = ppt.sum(axis=2)
        out['P_pre'] = p_ann[:, pre].mean(axis=1)
        out['dP'] = (p_ann[:, post].mean(axis=1) / out['P_pre'].values - 1) * 100
        out['summerP_share'] = ppt[:, pre, 6:9].sum(axis=(1, 2)) / p_ann[:, pre].sum(axis=1)
        pet = self.monthly('pet', pix_list)
        out['AI_pre'] = out['P_pre'].values / pet.sum(axis=2)[:, pre].mean(axis=1)
        del pet
        ## temperature, snow share (2026-11-27: TerraClimate tmin is only downloaded from 2003 -> Tmax only)
        tmax = self.monthly('tmax', pix_list)
        t_ann = tmax.mean(axis=2)
        out['T_pre'] = t_ann[:, pre].mean(axis=1)
        out['dT'] = t_ann[:, post].mean(axis=1) - out['T_pre'].values
        out['snow_share'] = np.where(tmax[:, pre] < self.snow_tmax, ppt[:, pre], 0).sum(axis=(1, 2)) / \
                            p_ann[:, pre].sum(axis=1)
        del ppt, tmax
        ## GS VPD
        gs_v = self.gs_mean(self.monthly('vpd', pix_list), in_win)
        out['dVPD'] = gs_v[:, post].mean(axis=1) - gs_v[:, pre].mean(axis=1)
        ## GS root-zone soil moisture, ERA5-Land 0-100 cm (2026-11-27: TerraClimate soil only from 2003)
        sm = sum(self.monthly(f'swvl{k}', pix_list, data_root + rf'SM\L{k}\dic\\') * d
                 for k, d in [(1, 7), (2, 21), (3, 72)]) / 100 / 1000   ## dic values are m3 m-3 x 1000
        gs_v = self.gs_mean(sm, in_win)
        out['soil_pre'] = gs_v[:, pre].mean(axis=1)
        out['dSoil'] = gs_v[:, post].mean(axis=1) - out['soil_pre'].values
        del sm, gs_v
        ## RAP cover
        rap = T.load_df(self.rap_dff)
        rap = rap[rap['pix'].isin(set(pix_list))]
        ry = np.arange(self.rap_pre_years[0], self.years[-1] + 1)
        r_pre, r_post = ry <= self.rap_pre_years[1], ry >= self.split
        for c in ['AFG', 'PFG', 'SHR', 'TRE']:
            arr = rap.pivot_table(index='pix', columns='year', values=f'RAP_{c}').reindex(index=pix_list, columns=ry).values
            ok = (np.isfinite(arr[:, r_pre]).sum(axis=1) >= self.rap_min_pre) & \
                 (np.isfinite(arr[:, r_post]).sum(axis=1) >= self.rap_min_post)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', category=RuntimeWarning)
                m_pre, m_post = np.nanmean(arr[:, r_pre], axis=1), np.nanmean(arr[:, r_post], axis=1)
            out[f'{c}_pre'] = np.where(ok, m_pre, np.nan)
            out[f'd{c}'] = np.where(ok, m_post - m_pre, np.nan)
        del rap
        ## fire (no MTBS record = not burned)
        fire = T.load_df(self.fire_dff)
        out['burn_frac'] = fire['burn_frac_1984_2024'].reindex(pix_list).fillna(0).values
        T.save_df(out, self.drivers_dff)
        T.df_to_excel(out.head(2000), self.drivers_dff.replace('.df', '_head'))
        print('drivers saved:', len(out), 'pixels')

    def monthly(self, var, pix_list, fdir=None, y0=None):
        ## pixel x year x month, 1982-2024, TerraClimate dic (or the dic folder fdir)
        ## y0: first year of the output (default 1982; 2026-11-28: 1981 for the antecedent months)
        y0 = self.years[0] if y0 is None else y0
        spatial_dic = T.load_npy_dir(fdir if fdir else data_root + rf'TerraClimate\{var}\dic\\')
        n = max(len(v) for v in list(spatial_dic.values())[:1000])
        first_year = 2025 - n // 12
        k0 = (y0 - first_year) * 12
        nm = (self.years[-1] - y0 + 1) * 12
        if k0 < 0 or k0 + nm > n:
            raise ValueError(f'{var}: dic covers {first_year}-2024 only, {y0}-{self.years[-1]} needed')
        out = np.full((len(pix_list), nm), np.nan, dtype=np.float32)
        for i, pix in enumerate(pix_list):
            if pix in spatial_dic and len(spatial_dic[pix]) == n:
                out[i] = np.array(spatial_dic[pix], dtype=float)[k0:k0 + nm]
        del spatial_dic
        out[out < (-100 if var in ['tmax', 'tmin'] or var.startswith('SPEI') else 0)] = np.nan   ## fill values
        if var.startswith('SPEI'):   ## 2026-11-28: SPEI can be negative; +-inf / extreme values -> NaN
            out[np.abs(out) > 10] = np.nan
        print(var, '| first year', first_year, '| months', n, '| pixels with data:', int(np.isfinite(out).all(axis=1).sum()),
              'of', len(pix_list))
        return out.reshape(len(pix_list), self.years[-1] - y0 + 1, 12)

    def gs_mean(self, arr, in_win):
        ## pixel x year mean over the GS months; NaN if a month is missing
        v = np.where(in_win[:, None, :], arr, np.nan)
        complete = np.all(np.isfinite(v) | ~in_win[:, None, :], axis=2)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            return np.where(complete, np.nanmean(v, axis=2), np.nan)

    def complete(self, df, feats, name):
        ok = np.isfinite(df[feats + ['dLAI']].values.astype(float)).all(axis=1)
        print(f'[{name}] pixels: {len(df)} | complete drivers: {int(ok.sum())}')
        for f in feats:
            n_bad = int((~np.isfinite(df[f].values.astype(float))).sum())
            if n_bad:
                print(f'   missing {f}: {n_bad}')
        return df[ok]

    def kind(self, f):
        if f in self.background:
            return 'background'
        if f == 'burn_frac':
            return 'fire'
        return 'cover change' if f in self.change_cover else 'climate change'

    ## ---------- description ----------
    def class_means(self, df, feats=None):
        feats = (self.set_dic['full'] if feats is None else feats) + ['dLAI', 'SPEI_post']
        rows = []
        for c in self.dry_classes:
            d = df[df['class'] == c]
            w = d['area_weight'].values
            for f in feats:
                v = d[f].values.astype(float)
                ok = np.isfinite(v)
                rows.append([c, f, int(ok.sum()), np.sum(v[ok] * w[ok]) / np.sum(w[ok]), np.median(v[ok])])
        tab = pd.DataFrame(rows, columns=['class', 'driver', 'n', 'mean', 'median'])
        tab = tab.pivot_table(index='driver', columns='class', values=['mean', 'median']).reindex(feats)
        tab.to_csv(self.outdir + f'decoupling_driver_class_means_{self.scale}.csv')
        print(tab.round(3).to_string())

    def driver_corr(self, df, feats=None):
        from matplotlib.colors import BoundaryNorm
        feats = self.set_dic['full'] if feats is None else feats
        r = df[feats].astype(float).corr(method='spearman')
        r.to_csv(self.outdir + f'decoupling_driver_corr_{self.scale}.csv')
        hi = [(a, b, r.loc[a, b]) for i, a in enumerate(feats) for b in feats[i + 1:] if abs(r.loc[a, b]) >= 0.7]
        print('driver pairs with |Spearman r| >= 0.7:', [(a, b, round(v, 2)) for a, b, v in hi])
        bounds = np.arange(-1, 1.01, 0.2)
        with plt.rc_context(self.font):
            fig, ax = plt.subplots(figsize=(18, 16))
            im = ax.imshow(r.values, cmap='RdBu_r', norm=BoundaryNorm(bounds, 256))
            for i in range(len(feats)):
                for j in range(len(feats)):
                    if i != j:
                        ax.text(j, i, f'{r.values[i, j]:.1f}', ha='center', va='center', fontsize=12,
                                color='white' if abs(r.values[i, j]) >= 0.7 else 'black')
            labels = [self.label_dic[f] for f in feats]
            ax.set_xticks(range(len(feats)))
            ax.set_xticklabels(labels, rotation=90, fontsize=16)
            ax.set_yticks(range(len(feats)))
            ax.set_yticklabels(labels, fontsize=16)
            plt.colorbar(im, ax=ax, shrink=0.8, ticks=bounds, label='Spearman r')
            ax.set_title(f'Drivers, pixels dry after 2000 (n = {len(df)})', loc='left')
            plt.savefig(self.outdir + f'Fig_decoupling_driver_corr_{self.scale}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_decoupling_driver_corr_{self.scale}.pdf', bbox_inches='tight')
            plt.close()

    ## ---------- models ----------
    def blocks(self, d):
        return (np.floor(d['lon'].values) * 1000 + np.floor(d['lat'].values)).astype(int)

    def wr2(self, y, yhat, w):
        return 1 - np.sum(w * (y - yhat) ** 2) / np.sum(w * (y - np.sum(w * y) / np.sum(w)) ** 2)

    def oof(self, est, X, y, w, groups, proba=False):
        ## out-of-fold predictions; groups None = random folds
        from sklearn.model_selection import GroupKFold, KFold
        from sklearn.base import clone
        pred = np.full(len(y), np.nan)
        split = GroupKFold(self.n_fold).split(X, y, groups) if groups is not None else \
            KFold(self.n_fold, shuffle=True, random_state=0).split(X)
        for tr, te in split:
            m = clone(est).fit(X[tr], y[tr], sample_weight=w[tr])
            pred[te] = m.predict_proba(X[te])[:, 1] if proba else m.predict(X[te])
        return pred

    def shap_values(self, model, X, classifier=False):
        import shap
        rng = np.random.default_rng(0)
        pick = rng.choice(len(X), size=min(self.n_shap, len(X)), replace=False)
        sv = shap.TreeExplainer(model).shap_values(X[pick])
        if classifier:
            sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
        return pick, np.asarray(sv)

    def model_A(self, d, feats, name):
        X = d[feats].values.astype(float)
        y = d['dLAI'].values.astype(float)
        w = d['area_weight'].values.astype(float)
        rf = RandomForestRegressor(**self.rf_params)
        pred = self.oof(rf, X, y, w, self.blocks(d))
        r2_block = self.wr2(y, pred, w)
        r2_rand = self.wr2(y, self.oof(rf, X, y, w, None), w)
        rf.fit(X, y, sample_weight=w)
        r2_train = self.wr2(y, rf.predict(X), w)
        print(f'[{name}] model A R2: block CV {r2_block:.3f} | random CV {r2_rand:.3f} | train {r2_train:.3f}')
        pick, sv = self.shap_values(rf, X)
        imp = np.abs(sv).mean(axis=0)
        res = pd.DataFrame({'driver': feats, 'label': [self.label_dic[f] for f in feats],
                            'kind': [self.kind(f) for f in feats],
                            'mean_abs_SHAP': imp, 'SHAP_%': imp / imp.sum() * 100,
                            'direction_r': [stats.spearmanr(X[pick, j], sv[:, j])[0] for j in range(len(feats))]})
        lin = self.linear_check(d, feats)
        res = res.merge(lin, on='driver').sort_values('SHAP_%', ascending=False).reset_index(drop=True)
        res.to_csv(self.outdir + f'decoupling_RF_{name}_{self.scale}.csv', index=False)
        print(res.drop(columns=['label']).round(3).to_string())
        self.figure(d, res, X[pick], sv, feats, y, pred, w, r2_block, r2_rand, name)
        return res, [name, len(d), r2_block, r2_rand, r2_train]

    def linear_check(self, d, feats):
        ## standardised area-weighted linear regression, 1 deg block bootstrap CI, VIF
        X = d[feats].values.astype(float)
        y = d['dLAI'].values.astype(float)
        w = d['area_weight'].values.astype(float)
        Z = (X - X.mean(axis=0)) / X.std(axis=0)
        yz = (y - y.mean()) / y.std()

        def fit(Zs, ys, ws):
            Z1 = np.column_stack([np.ones(len(ys)), Zs])
            sw = np.sqrt(ws)
            b, *_ = np.linalg.lstsq(Z1 * sw[:, None], ys * sw, rcond=None)
            return b[1:]

        b = fit(Z, yz, w)
        r2 = self.wr2(yz, Z @ b + np.sum(w * (yz - Z @ b)) / np.sum(w), w)
        block = self.blocks(d)
        ids = np.unique(block)
        idx = {k: np.where(block == k)[0] for k in ids}
        rng = np.random.default_rng(0)
        boot = []
        for _ in range(self.n_boot):
            pk = np.concatenate([idx[k] for k in rng.choice(ids, size=len(ids))])
            boot.append(fit(Z[pk], yz[pk], w[pk]))
        lo, hi = np.percentile(boot, 2.5, axis=0), np.percentile(boot, 97.5, axis=0)
        vif = []
        for j in range(len(feats)):
            others = np.column_stack([np.ones(len(Z)), np.delete(Z, j, axis=1)])
            g, *_ = np.linalg.lstsq(others, Z[:, j], rcond=None)
            vif.append(1 / (1 - (1 - np.sum((Z[:, j] - others @ g) ** 2) / np.sum((Z[:, j] - Z[:, j].mean()) ** 2))))
        print(f'   linear check R2 = {r2:.3f}')
        return pd.DataFrame({'driver': feats, 'lin_coef': b, 'lin_ci_low': lo, 'lin_ci_high': hi, 'VIF': vif,
                             'lin_R2': r2})

    def model_B(self, d, feats, name):
        ## decoupled (1) vs coupled (0)
        d = d[d['class'].isin(['decoupled', 'coupled'])]
        from sklearn.metrics import roc_auc_score
        X = d[feats].values.astype(float)
        y = (d['class'].values == 'decoupled').astype(int)
        w = d['area_weight'].values.astype(float)
        rf = RandomForestClassifier(class_weight='balanced', **self.rf_params)
        prob = self.oof(rf, X, y, w, self.blocks(d), proba=True)
        auc = roc_auc_score(y, prob, sample_weight=w)
        rf.fit(X, y, sample_weight=w)
        _, sv = self.shap_values(rf, X, classifier=True)
        imp = np.abs(sv).mean(axis=0)
        res = pd.DataFrame({'driver': feats, 'kind': [self.kind(f) for f in feats], 'SHAP_%': imp / imp.sum() * 100})
        res = res.sort_values('SHAP_%', ascending=False)
        res.to_csv(self.outdir + f'decoupling_RF_B_{name}_{self.scale}.csv', index=False)
        print(f'[{name}] model B decoupled vs coupled: n = {len(d)} ({int(y.sum())} decoupled) | block-CV AUC {auc:.3f}')
        print(res.round(1).head(8).to_string())
        return auc

    ## ---------- figure ----------
    def figure(self, d, res, Xs, sv, feats, y, pred, w, r2_block, r2_rand, name):
        import matplotlib.patches as mpatches
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(26, 24))
            gsp = fig.add_gridspec(3, 3, hspace=0.55, wspace=0.42, height_ratios=[1.5, 1, 1])
            n = len(res)
            yy = np.arange(n)[::-1]
            ## a: mean |SHAP|
            ax = fig.add_subplot(gsp[0, 0])
            ax.barh(yy, res['SHAP_%'], color=[self.kind_colors[k] for k in res['kind']], height=0.75)
            for yi, v, r in zip(yy, res['SHAP_%'], res['direction_r']):
                ax.text(v + 0.3, yi, '+' if r > 0.3 else ('−' if r < -0.3 else '±'), va='center', fontsize=18)
            ax.set_yticks(yy)
            ax.set_yticklabels(res['label'], fontsize=16)
            ax.set_xlabel('mean |SHAP| (% of total)')
            ax.set_title('a  RF importance', loc='left', fontweight='bold')
            ax.spines[['top', 'right']].set_visible(False)
            handles = [mpatches.Patch(color=c, label=k) for k, c in self.kind_colors.items()
                       if k in set(res['kind'])]
            ax.legend(handles=handles, loc='lower right', frameon=False, fontsize=16)
            ## b: linear check, same order
            ax = fig.add_subplot(gsp[0, 1])
            err = np.array([res['lin_coef'] - res['lin_ci_low'], res['lin_ci_high'] - res['lin_coef']])
            ax.barh(yy, res['lin_coef'], xerr=err, color=[self.kind_colors[k] for k in res['kind']], height=0.75,
                    error_kw={'lw': 1.2, 'capsize': 3})
            ax.axvline(0, color='k', lw=0.8)
            ax.set_yticks(yy)
            ax.set_yticklabels([])
            ax.set_xlabel('standardised coefficient')
            ax.set_title(f'b  linear check (R² = {res["lin_R2"].iloc[0]:.2f})', loc='left', fontweight='bold')
            ax.spines[['top', 'right']].set_visible(False)
            ## c: observed vs predicted (block CV)
            ax = fig.add_subplot(gsp[0, 2])
            lim = np.nanpercentile(np.abs(np.concatenate([y, pred])), 99)
            ax.hexbin(pred, y, C=w, reduce_C_function=np.sum, gridsize=45, cmap='Greys', bins='log', mincnt=1,
                      extent=[-lim, lim, -lim, lim])
            ax.plot([-lim, lim], [-lim, lim], color='#C0392B', lw=1.2)
            ax.axhline(0, color='k', lw=0.5)
            ax.axvline(0, color='k', lw=0.5)
            ax.set_xlabel('predicted ΔLAI (%)')
            ax.set_ylabel('observed ΔLAI (%)')
            ax.set_title('c  1° block CV', loc='left', fontweight='bold')
            ax.text(0.03, 0.97, f'R² = {r2_block:.2f}\nrandom CV R² = {r2_rand:.2f}\nn = {len(d)}',
                    transform=ax.transAxes, ha='left', va='top', fontsize=18)
            ax.set_aspect('equal')
            ## d-i: dependence of the top 6 drivers
            for k in range(6):
                ax = fig.add_subplot(gsp[1 + k // 3, k % 3])
                f = res['driver'].iloc[k]
                j = feats.index(f)
                x, s = Xs[:, j], sv[:, j]
                lo, hi = np.percentile(x, [1, 99])
                m = (x >= lo) & (x <= hi)
                ax.scatter(x[m], s[m], s=6, color=self.kind_colors[self.kind(f)], alpha=0.25, lw=0)
                edges = np.unique(np.percentile(x[m], np.linspace(0, 100, 11)))
                if len(edges) > 2:
                    b = np.clip(np.digitize(x[m], edges[1:-1]), 0, len(edges) - 2)
                    xc = [np.median(x[m][b == i]) for i in range(len(edges) - 1) if np.any(b == i)]
                    yc = [np.median(s[m][b == i]) for i in range(len(edges) - 1) if np.any(b == i)]
                    ax.plot(xc, yc, color='k', lw=2.5, marker='o', ms=6)
                ax.axhline(0, color='k', lw=0.6)
                ax.set_xlabel(self.label_dic[f])
                if k % 3 == 0:
                    ax.set_ylabel('SHAP (ΔLAI, %)')
                ax.set_title(f'{"defghi"[k]}', loc='left', fontweight='bold')
                ax.spines[['top', 'right']].set_visible(False)
            fig.suptitle(f'Drivers of ΔLAI (2000-2024 − 1982-1999), pixels dry after 2000, driver set: {name}',
                         x=0.08, ha='left', y=0.94, fontsize=24)
            plt.savefig(self.outdir + f'Fig_decoupling_RF_{name}_{self.scale}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_decoupling_RF_{name}_{self.scale}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', f'Fig_decoupling_RF_{name}_{self.scale}')


class Decoupling_drivers_selected(Decoupling_drivers):
    ## 2026-11-28: drivers selected one by one (one per mechanism, |r| < 0.7), same models as Decoupling_drivers
    ## main set (11):
    ##   water background      AI_pre
    ##   seasonality           summerP_share, snow_share
    ##   vegetation structure  TRE_pre, SHR_pre, PFG_pre, AFG_pre (RAP 1986-1999; replaces LAI_pre)
    ##   drought change        dP_GS, dP_ant (% of 1982-1999), dT (Tmax)
    ##   fire                  burn_frac
    ##   dP_GS : P summed over the GS months; dP_ant : P of the 8 months before the GS (as GS_P_antecedent in GS.df)
    ##   left out: P_pre, soil_pre, LAI_pre, T_pre, dSPEI12, dP, dVPD, dSoil, cover change
    ##   2026-11-28: + AWC (SoilGrids, Saxton & Rawls, 0-100 cm, mm; soil_processing.py) in every set; slope later
    ## checks (one swap each): snow_share -> T_pre;  dT -> dVPD;  dP_GS + dP_ant + dT -> dSPEI12
    ## target: relative dLAI (% of mean), as before
    ## grouped SHAP: sum of SHAP_% per mechanism (collinear members are read together)
    ## output : {R2}\03_response\decoupling_drivers\selected\  (same file names as Decoupling_drivers, + groups csv)
    ##   the driver cache decoupling_drivers_{scale}.df (parent folder) gets the columns dP_GS and dP_ant
    def __init__(self):
        super().__init__()
        self.outdir = self.outdir + rf'selected\\'
        T.mk_dir(self.outdir, force=True)
        self.n_ant = 8
        self.soil_dff = result_root + rf'\Dataframe\Soil\soil_AWC.df'
        main = ['AI_pre', 'summerP_share', 'snow_share', 'TRE_pre', 'SHR_pre', 'PFG_pre', 'AFG_pre', 'LAI_pre', 'AWC',
                'dP_GS', 'dP_ant', 'dT', 'burn_frac']   ## 2026-11-28: + LAI_pre (split check: real, not shared noise)
        self.set_dic = {'main': main,
                        'check_Tpre': [('T_pre' if f == 'snow_share' else f) for f in main],
                        'check_VPD': [('dVPD' if f == 'dT' else f) for f in main],
                        'check_SPEI': [f for f in main if f not in ['dP_GS', 'dP_ant', 'dT']] + ['dSPEI_GS', 'dSPEI_ant']}
        ## 2026-11-28: check_SPEI as the main set: water balance in the GS and before it
        ##   dSPEI_GS  = change of the GS mean SPEI03 (growing_SPEI03 of SPEI_GS_1958_2024{WIN}.df)
        ##   dSPEI_ant = change of SPEI09 in the month before the GS starts (about the 8 antecedent months of dP_ant)
        self.group_dic = {'AI_pre': 'water background', 'summerP_share': 'seasonality', 'snow_share': 'seasonality',
                          'T_pre': 'seasonality', 'TRE_pre': 'vegetation structure', 'SHR_pre': 'vegetation structure',
                          'PFG_pre': 'vegetation structure', 'AFG_pre': 'vegetation structure',
                          'dP_GS': 'drought change', 'dP_ant': 'drought change', 'dT': 'drought change',
                          'dVPD': 'drought change', f'd{self.scale}': 'drought change', 'burn_frac': 'fire',
                          'AWC': 'soil', 'dSPEI_GS': 'drought change', 'dSPEI_ant': 'drought change',
                          'dsnow_share': 'drought change', 'dsummerP_share': 'drought change',
                          'CV_P_pre': 'water background', 'dGS_heavy_frac': 'drought change',
                          'dGS_CDD': 'drought change', 'dant_heavy_frac': 'drought change',
                          'dant_CDD': 'drought change'}
        self.kind_colors = {'water background': '#2166AC', 'seasonality': '#6A51A3', 'vegetation structure': '#4DAC26',
                            'drought change': '#B2182B', 'fire': '#FF7F00', 'soil': '#8C510A'}
        self.label_dic['dP_GS'] = 'ΔGS P (%)'
        self.label_dic['dP_ant'] = 'Δantecedent P (%)'
        self.label_dic['AWC'] = 'soil AWC 0-100 cm (mm)'
        ## 2026-11-28: sets run with SHAP, figure and model B (the checks are run later)
        self.run_sets = ['check_VPD', 'check_SPEI']   ## 2026-11-28: main done (tuned RF); check_Tpre dropped (Wen)
        self.do_ablation = False   ## 3 ablation runs done (2026-11-28)
        ## 2026-11-28: tuned RF (RF_tuning_by_group: min_samples_leaf 1, max_features 0.6 -> random CV 0.606,
        ##   block CV 0.445; default 20 / 0.33 -> 0.519 / 0.413); deeper trees make SHAP slower -> 1500 pixels
        self.rf_params.update(min_samples_leaf=1, max_features=0.6)
        self.n_shap = 1500
        ## 2026-11-28: add back one left-out driver at a time to the main set; R2 only (random CV, block CV, train),
        ##   all on the same pixels -> decoupling_RF_ablation_{scale}.csv
        ## 2026-11-28 (3rd run): main now has LAI_pre; candidates added one at a time
        new = ['dsnow_share', 'dsummerP_share', 'CV_P_pre', 'dGS_heavy_frac', 'dGS_CDD', 'dant_heavy_frac', 'dant_CDD']
        self.ablation_dic = {'+dsnow_share': ['dsnow_share'], '+dsummerP_share': ['dsummerP_share'],
                             '+CV_P_pre': ['CV_P_pre'], '+GS rain intensity (heavy_frac, CDD)': ['dGS_heavy_frac', 'dGS_CDD'],
                             '+ant rain intensity (heavy_frac, CDD)': ['dant_heavy_frac', 'dant_CDD'], '+all new': new}
        ## 2nd run: '+LAI_pre' 0.523, '+VOD_pre' 0.354 (main 0.337, random CV)
        ## new drivers (add_more):
        ##   dsnow_share     post - pre snow share (P of months with Tmax < 5 deg C / annual P)
        ##   dsummerP_share  post - pre Jul-Sep P share
        ##   CV_P_pre        coefficient of variation of annual P 1982-1999
        ##   dGS_ / dant_heavy_frac, dGS_ / dant_CDD: change of the share of P from days >= 10 mm (% points) and of
        ##     the longest dry spell (days), GS and 8 months before; Daymet, pre = 1983-1999 (daymet_long_term.py)
        self.daymet_dff = result_root + rf'\Dataframe\Daymet\Daymet_GS_metrics_SNU_1983_2024.df'
        self.label_dic.update({'dsnow_share': 'Δsnow share', 'dsummerP_share': 'ΔJul-Sep P share',
                               'CV_P_pre': 'CV of annual P pre', 'dGS_heavy_frac': 'ΔGS heavy-rain share (%)',
                               'dGS_CDD': 'ΔGS longest dry spell (d)', 'dant_heavy_frac': 'Δant heavy-rain share (%)',
                               'dant_CDD': 'Δant longest dry spell (d)', 'dSPEI_GS': 'ΔSPEI03 GS',
                               'dSPEI_ant': 'ΔSPEI09 before GS'})
        ## 2026-11-28: done in the first ablation run (R2 random CV +0.01 each): '+dP (annual)': ['dP'],
        ##   '+P_pre': ['P_pre'], '+soil_pre (ERA5)': ['soil_pre']
        ## VOD_pre: GS VODCA CXKu 1988-1999 mean of the 0.25 deg cell holding the pixel (VOD_processing.VOD_analysis,
        ##   VOD_GS_by_year.csv; >= 10 of 12 years) -- vegetation density from microwaves, independent of the SNU LAI
        ##   errors (LAI_pre shares the 1982-1999 noise with dLAI)
        self.vod_csv = self.result2w + rf'04_water_carbon\VODCA_CXKu\VOD_GS_by_year.csv'
        self.vod_lookup = self.result2w + rf'04_water_carbon\VODCA_CXKu\lookup_0.25deg.csv'
        self.vod_min_year = 10
        self.label_dic['VOD_pre'] = 'VOD pre (1988-1999)'
        self.group_dic['VOD_pre'] = 'vegetation structure'
        self.group_dic['LAI_pre'] = 'vegetation structure'

    def kind(self, f):
        return self.group_dic[f]

    def run(self):
        df = T.load_df(self.drivers_dff)
        if 'dP_GS' not in df.columns:
            df = self.add_gs_precip(df)
        if 'AWC' not in df.columns:
            df['AWC'] = T.load_df(self.soil_dff)['AWC_0_100'].reindex(df.index).values
            print('AWC added | NaN:', int(df['AWC'].isna().sum()))
            T.save_df(df, self.drivers_dff)
        if 'VOD_pre' not in df.columns:
            df = self.add_vod(df)
        if 'dsnow_share' not in df.columns:
            df = self.add_more(df)
        df = df[df['class'].isin(self.dry_classes)]
        if self.do_ablation:
            self.ablation(df)
        all_feats = list(dict.fromkeys(sum(self.set_dic.values(), [])))
        self.class_means(df, all_feats)
        self.driver_corr(df, all_feats)
        skill, groups = [], []
        for name in self.run_sets:
            feats = self.set_dic[name]
            d = self.complete(df, feats, name)
            res, sk = self.model_A(d, feats, name)
            skill.append(sk + [self.model_B(d, feats, name)])
            g = res.groupby('kind')['SHAP_%'].sum()
            groups += [[name, k, g.get(k, np.nan)] for k in self.kind_colors]
        skill = pd.DataFrame(skill, columns=['set', 'n_pix', 'R2_block_cv', 'R2_random_cv', 'R2_train', 'AUC_B_block_cv'])
        skill.to_csv(self.outdir + f'decoupling_RF_skill_{self.scale}.csv', index=False)
        groups = pd.DataFrame(groups, columns=['set', 'group', 'SHAP_%']).pivot(index='group', columns='set',
                                                                                 values='SHAP_%')
        groups.to_csv(self.outdir + f'decoupling_RF_groups_{self.scale}.csv')
        print(skill.round(3).to_string())
        print(groups.round(1).to_string())

    def ablation(self, df):
        ## R2 of the main set and of the main set + one left-out driver, same pixels for all
        main = self.set_dic['main']
        extra = sum(self.ablation_dic.values(), [])
        d = self.complete(df, main + extra, 'ablation')
        y = d['dLAI'].values.astype(float)
        w = d['area_weight'].values.astype(float)
        rows = []
        for name, add in [('main', [])] + list(self.ablation_dic.items()):
            X = d[main + add].values.astype(float)
            rf = RandomForestRegressor(**self.rf_params)
            r2_rand = self.wr2(y, self.oof(rf, X, y, w, None), w)
            r2_block = self.wr2(y, self.oof(rf, X, y, w, self.blocks(d)), w)
            r2_train = self.wr2(y, rf.fit(X, y, sample_weight=w).predict(X), w)
            rows.append([name, len(d), r2_rand, r2_block, r2_train])
            print(f'[ablation] {name}: R2 random CV {r2_rand:.3f} | block CV {r2_block:.3f} | train {r2_train:.3f}')
        tab = pd.DataFrame(rows, columns=['set', 'n_pix', 'R2_random_cv', 'R2_block_cv', 'R2_train'])
        tab['dR2_random_vs_main'] = tab['R2_random_cv'] - tab['R2_random_cv'].iloc[0]
        tab.to_csv(self.outdir + f'decoupling_RF_ablation_{self.scale}.csv', index=False)
        print(tab.round(3).to_string())

    def add_more(self, df):
        ## 2026-11-28: dsnow_share, dsummerP_share, CV_P_pre (TerraClimate), dSPEI_GS, dSPEI_ant, Daymet rain intensity
        pix_list = list(df.index)
        pre, post = self.years < self.split, self.years >= self.split
        ppt = self.monthly('ppt', pix_list)
        tmax = self.monthly('tmax', pix_list)
        p_ann = ppt.sum(axis=2)
        snow = np.where(tmax < self.snow_tmax, ppt, 0).sum(axis=2)
        summer = ppt[:, :, 6:9].sum(axis=2)
        df['dsnow_share'] = snow[:, post].sum(axis=1) / p_ann[:, post].sum(axis=1) - \
                            snow[:, pre].sum(axis=1) / p_ann[:, pre].sum(axis=1)
        df['dsummerP_share'] = summer[:, post].sum(axis=1) / p_ann[:, post].sum(axis=1) - \
                               summer[:, pre].sum(axis=1) / p_ann[:, pre].sum(axis=1)
        df['CV_P_pre'] = p_ann[:, pre].std(axis=1) / p_ann[:, pre].mean(axis=1)
        del ppt, tmax
        ## SPEI03 GS mean
        sp = T.load_df(self.spei_dff)
        sp = sp[(sp['year'] >= self.years[0]) & (sp['year'] <= self.years[-1]) & sp['pix'].isin(set(pix_list))]
        arr = sp.pivot_table(index='pix', columns='year', values='growing_SPEI03').reindex(index=pix_list,
                                                                                          columns=self.years).values
        df['dSPEI_GS'] = np.nanmean(arr[:, post], axis=1) - np.nanmean(arr[:, pre], axis=1)
        del sp
        ## SPEI09 of the month before the GS start
        gs = T.load_df(result_root + rf'\Dataframe\growing_season\{GS_TABLE}')[['gs_start']].reindex(pix_list)
        s9 = self.monthly('SPEI09', pix_list, data_root + rf'TerraClimate\SPEI\SPEI_9_NOAA\dic\\',
                          y0=self.years[0] - 1).reshape(len(pix_list), -1)   ## index 0 = Jan 1981
        idx = (np.arange(len(self.years))[None, :] + 1) * 12 + gs['gs_start'].values.astype(int)[:, None] - 2
        v = np.take_along_axis(s9, idx, axis=1)
        df['dSPEI_ant'] = np.nanmean(v[:, post], axis=1) - np.nanmean(v[:, pre], axis=1)
        del s9
        ## Daymet rain intensity (pre = 1983-1999)
        dm = T.load_df(self.daymet_dff)
        dm = dm[dm['pix'].isin(set(pix_list))]
        for col in ['GS_heavy_frac', 'GS_CDD', 'ant_heavy_frac', 'ant_CDD']:
            a = dm.pivot_table(index='pix', columns='year', values=col).reindex(index=pix_list)
            yrs = a.columns.values
            a = a.values
            df[f'd{col}'] = np.nanmean(a[:, yrs >= self.split], axis=1) - np.nanmean(a[:, yrs < self.split], axis=1)
        del dm
        for c in ['dsnow_share', 'dsummerP_share', 'CV_P_pre', 'dSPEI_GS', 'dSPEI_ant', 'dGS_heavy_frac', 'dGS_CDD',
                  'dant_heavy_frac', 'dant_CDD']:
            print(c, '| median:', np.round(np.nanmedian(df[c].values), 3), '| NaN:', int(np.isnan(df[c].values).sum()))
        T.save_df(df, self.drivers_dff)
        return df

    def add_vod(self, df):
        ## VOD_pre per 0.05 deg pixel = 1988-1999 GS VOD mean of its 0.25 deg cell
        vod = pd.read_csv(self.vod_csv)
        look = pd.read_csv(self.vod_lookup)[['r', 'c', 'lat', 'lon']]
        years = [str(y) for y in range(1988, 2000)]
        vod['VOD_pre'] = np.where(vod[years].notna().sum(axis=1) >= self.vod_min_year, vod[years].mean(axis=1), np.nan)
        cell = look.merge(vod[['r', 'c', 'VOD_pre']], on=['r', 'c'])
        cell['key'] = list(zip(np.round(cell['lon'].values, 3), np.round(cell['lat'].values, 3)))
        val = dict(zip(cell['key'], cell['VOD_pre']))
        ## centre of the 0.25 deg cell holding each pixel (grid edges at -125 + k x 0.25, 25.5 + k x 0.25)
        clon = np.floor((df['lon'].values + 125) / 0.25) * 0.25 - 125 + 0.125
        clat = np.floor((df['lat'].values - 25.5) / 0.25) * 0.25 + 25.5 + 0.125
        df['VOD_pre'] = [val.get((round(x, 3), round(y, 3)), np.nan) for x, y in zip(clon, clat)]
        print('VOD_pre added | pixels with a value:', int(df['VOD_pre'].notna().sum()), 'of', len(df))
        T.save_df(df, self.drivers_dff)
        return df

    def add_gs_precip(self, df):
        ## dP_GS, dP_ant (% of the 1982-1999 mean) from TerraClimate ppt (1981 needed for the antecedent months)
        pix_list = list(df.index)
        gs = T.load_df(result_root + rf'\Dataframe\growing_season\{GS_TABLE}')[['gs_start', 'gs_end']].reindex(pix_list)
        ppt = self.monthly('ppt', pix_list, y0=self.years[0] - 1).reshape(len(pix_list), -1)   ## index 0 = Jan 1981
        start = gs['gs_start'].values.astype(int) - 1
        length = (gs['gs_end'].values - gs['gs_start'].values).astype(int) + 1
        base = (np.arange(len(self.years))[None, :] + 1) * 12 + start[:, None]   ## pixel x year, first GS month
        k = np.arange(12)[None, None, :]
        idx = np.clip(base[:, :, None] + k, 0, ppt.shape[1] - 1)
        v = np.take_along_axis(ppt, idx.reshape(len(ppt), -1), axis=1).reshape(idx.shape)
        p_gs = np.where(k < length[:, None, None], v, 0).sum(axis=2)
        ka = np.arange(-self.n_ant, 0)[None, None, :]
        idx = base[:, :, None] + ka
        p_ant = np.take_along_axis(ppt, idx.reshape(len(ppt), -1), axis=1).reshape(idx.shape).sum(axis=2)
        pre, post = self.years < self.split, self.years >= self.split
        for name, arr in [('dP_GS', p_gs), ('dP_ant', p_ant)]:
            m_pre = arr[:, pre].mean(axis=1)
            df[name] = np.where(m_pre >= 1, (arr[:, post].mean(axis=1) / m_pre - 1) * 100, np.nan)
            print(name, '| median %:', np.nanmedian(df[name].values).round(1), '| NaN:', int(np.isnan(df[name].values).sum()))
        T.save_df(df, self.drivers_dff)
        return df


class LAI_pre_split_check(Decoupling_drivers_selected):
    ## SI robustness (2026-11-28): is the R2 gain from LAI_pre real, or noise shared with dLAI?
    ##   LAI_pre and dLAI both use the 1982-1999 SNU LAI, so an error in those years raises LAI_pre and lowers dLAI
    ## split the pre years: target from the even years, LAI baseline from the odd years (no year in common)
    ##   dLAI_even    = (mean 2000-2024 - mean of the even years 1982-1998) / mean of those years x 100 (GS LAI, %)
    ##   LAI_pre_odd  = mean GS LAI of the odd years 1983-1999 (m2 m-2)   -> independent of the target's errors
    ##   LAI_pre_even = mean GS LAI of the even years                       -> shares them (positive control)
    ## sets (same pixels, target dLAI_even): main | main + LAI_pre_odd | main + LAI_pre_even
    ##   gain with LAI_pre_odd close to the gain with LAI_pre_even -> real vegetation-density effect
    ##   gain with LAI_pre_odd small -> the LAI_pre gain is shared noise
    ## self.swap = True also runs the mirror (target from the odd years)
    ## output : {R2}\03_response\decoupling_drivers\SI_LAI_pre_split\
    ##   LAI_pre_split_check_{scale}.csv, Fig_SI_LAI_pre_split_check_{scale}
    def __init__(self):
        super().__init__()
        self.outdir = self.result2w + rf'03_response\decoupling_drivers\SI_LAI_pre_split\\'
        T.mk_dir(self.outdir, force=True)
        self.swap = False

    def run(self):
        df = T.load_df(self.drivers_dff)
        df = df[df['class'].isin(self.dry_classes)]
        df = self.add_split(df)
        main = self.set_dic['main']
        cases = [('even', 'odd')] + ([('odd', 'even')] if self.swap else [])
        rows = []
        for tgt_years, base_years in cases:
            tgt = f'dLAI_{tgt_years}'
            d = self.complete(df, main + ['LAI_pre_odd', 'LAI_pre_even', tgt], f'split, target {tgt_years} years')
            y = d[tgt].values.astype(float)
            w = d['area_weight'].values.astype(float)
            for name, add in [('main', []), (f'+LAI_pre, {base_years} years (independent)', [f'LAI_pre_{base_years}']),
                              (f'+LAI_pre, {tgt_years} years (same years as target)', [f'LAI_pre_{tgt_years}'])]:
                X = d[main + add].values.astype(float)
                rf = RandomForestRegressor(**self.rf_params)
                r2_rand = self.wr2(y, self.oof(rf, X, y, w, None), w)
                r2_block = self.wr2(y, self.oof(rf, X, y, w, self.blocks(d)), w)
                rows.append([f'target {tgt_years} years', name, len(d), r2_rand, r2_block])
                print(f'[split, target {tgt_years}] {name}: R2 random CV {r2_rand:.3f} | block CV {r2_block:.3f}')
        tab = pd.DataFrame(rows, columns=['target', 'set', 'n_pix', 'R2_random_cv', 'R2_block_cv'])
        tab.to_csv(self.outdir + f'LAI_pre_split_check_{self.scale}.csv', index=False)
        print(tab.round(3).to_string())
        self.figure_split(tab)

    def add_split(self, df):
        lai = self.load()
        lai = lai[lai['pix'].isin(set(df.index))]
        arr = lai.pivot_table(index='pix', columns='year', values='growing_LAI').reindex(index=df.index,
                                                                                         columns=self.years).values
        pre, post = self.years < self.split, self.years >= self.split
        for name, m in [('even', pre & (self.years % 2 == 0)), ('odd', pre & (self.years % 2 == 1))]:
            df[f'LAI_pre_{name}'] = arr[:, m].mean(axis=1)
            ref = arr[:, m | post].mean(axis=1)
            df[f'dLAI_{name}'] = (arr[:, post].mean(axis=1) - arr[:, m].mean(axis=1)) / ref * 100
        print('split: r(dLAI_even, dLAI) =', round(np.corrcoef(df['dLAI_even'], df['dLAI'])[0, 1], 3))
        return df

    def figure_split(self, tab):
        font = {'font.size': 22, 'axes.titlesize': 22, 'axes.labelsize': 22, 'xtick.labelsize': 18, 'ytick.labelsize': 20}
        with plt.rc_context(font):
            fig, axs = plt.subplots(1, tab['target'].nunique(), figsize=(12 * tab['target'].nunique(), 8), squeeze=False)
            for ax, (tgt, t) in zip(axs[0], tab.groupby('target', sort=False)):
                x = np.arange(len(t))
                for k, (col, lab, c) in enumerate([('R2_random_cv', 'random CV', '#2166AC'),
                                                   ('R2_block_cv', '1° block CV', '#92C5DE')]):
                    ax.bar(x + (k - 0.5) * 0.38, t[col], width=0.38, color=c, label=lab)
                    for xx, v in zip(x, t[col]):
                        ax.text(xx + (k - 0.5) * 0.38, v + 0.01, f'{v:.2f}', ha='center', va='bottom', fontsize=18)
                ax.set_xticks(x)
                ax.set_xticklabels([sname.replace(' (', '\n(') for sname in t['set']])
                ax.set_ylabel('R²')
                ax.set_ylim(0, max(0.7, tab[['R2_random_cv', 'R2_block_cv']].values.max() + 0.08))
                ax.set_title(f'dLAI from the {tgt.split()[1]} pre years', loc='left')
                ax.legend(frameon=False, loc='upper left')
                ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir + f'Fig_SI_LAI_pre_split_check_{self.scale}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_SI_LAI_pre_split_check_{self.scale}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', f'Fig_SI_LAI_pre_split_check_{self.scale}')


class RF_tuning_by_group(Decoupling_drivers_selected):
    ## 2026-11-28: towards R2 >= 0.65 (random CV), main set of Decoupling_drivers_selected (13 drivers)
    ## step 1 tuning: RF with min_samples_leaf x max_features (n_estimators 300); random CV R2 for every combination,
    ##   block CV R2 for the best one (and the default 20 / 0.33)
    ## step 2 by group: one RF per vegetation group (Forest, Shrub, Grass annual, Grass perennial, Savanna), default
    ##   and best parameters; R2 within each group and pooled (out-of-fold predictions of all groups together, so it
    ##   can be compared with the single model)
    ## output : {R2}\03_response\decoupling_drivers\selected\tuning\
    ##   RF_tuning_{scale}.csv, RF_by_group_{scale}.csv
    def __init__(self):
        super().__init__()
        self.outdir = self.outdir + rf'tuning\\'
        T.mk_dir(self.outdir, force=True)
        self.leaf_list = [20, 10, 5, 1]
        self.feat_list = [0.33, 0.6]
        self.groups5 = ['Forest', 'Shrub', 'Grass annual', 'Grass perennial', 'Savanna']

    def run(self):
        df = T.load_df(self.drivers_dff)
        df = df[df['class'].isin(self.dry_classes)]
        df['group5'] = df['group'].replace({'Shrub annual': 'Shrub', 'Shrub perennial': 'Shrub'})
        d = self.complete(df, self.set_dic['main'], 'tuning')
        best = self.tune(d)
        self.by_group(d, best)

    def params(self, leaf, feat):
        p = dict(self.rf_params)
        p.update(min_samples_leaf=leaf, max_features=feat)
        return p

    def tune(self, d):
        X = d[self.set_dic['main']].values.astype(float)
        y = d['dLAI'].values.astype(float)
        w = d['area_weight'].values.astype(float)
        rows = []
        for leaf in self.leaf_list:
            for feat in self.feat_list:
                t0 = time.time()
                r2 = self.wr2(y, self.oof(RandomForestRegressor(**self.params(leaf, feat)), X, y, w, None), w)
                rows.append([leaf, feat, r2, np.nan])
                print(f'[tuning] min_samples_leaf {leaf}, max_features {feat}: R2 random CV {r2:.3f} '
                      f'({time.time() - t0:.0f} s)')
        tab = pd.DataFrame(rows, columns=['min_samples_leaf', 'max_features', 'R2_random_cv', 'R2_block_cv'])
        k = int(tab['R2_random_cv'].idxmax())
        best = (int(tab.loc[k, 'min_samples_leaf']), float(tab.loc[k, 'max_features']))
        for leaf, feat in {best, (20, 0.33)}:
            m = (tab['min_samples_leaf'] == leaf) & (tab['max_features'] == feat)
            tab.loc[m, 'R2_block_cv'] = self.wr2(y, self.oof(RandomForestRegressor(**self.params(leaf, feat)), X, y, w,
                                                             self.blocks(d)), w)
        tab.to_csv(self.outdir + f'RF_tuning_{self.scale}.csv', index=False)
        print(tab.round(3).to_string())
        print('best:', best)
        return best

    def by_group(self, d, best):
        feats = self.set_dic['main']
        rows = []
        for label, (leaf, feat) in [('default', (20, 0.33)), ('best', best)]:
            y_all = d['dLAI'].values.astype(float)
            w_all = d['area_weight'].values.astype(float)
            pred_r, pred_b = np.full(len(d), np.nan), np.full(len(d), np.nan)
            for g in self.groups5:
                m = (d['group5'] == g).values
                if m.sum() < 200:
                    print(g, 'skipped: n =', int(m.sum()))
                    continue
                dg = d[m]
                X, y, w = dg[feats].values.astype(float), y_all[m], w_all[m]
                rf = RandomForestRegressor(**self.params(leaf, feat))
                pred_r[m] = self.oof(rf, X, y, w, None)
                pred_b[m] = self.oof(rf, X, y, w, self.blocks(dg))
                rows.append([label, leaf, feat, g, int(m.sum()), self.wr2(y, pred_r[m], w), self.wr2(y, pred_b[m], w)])
                print(f'[by group, {label}] {g} (n={int(m.sum())}): R2 random CV {rows[-1][5]:.3f} | '
                      f'block CV {rows[-1][6]:.3f}')
            ok = np.isfinite(pred_r)
            rows.append([label, leaf, feat, 'pooled', int(ok.sum()), self.wr2(y_all[ok], pred_r[ok], w_all[ok]),
                         self.wr2(y_all[ok], pred_b[ok], w_all[ok])])
            print(f'[by group, {label}] pooled: R2 random CV {rows[-1][5]:.3f} | block CV {rows[-1][6]:.3f}')
        tab = pd.DataFrame(rows, columns=['params', 'min_samples_leaf', 'max_features', 'group', 'n_pix',
                                          'R2_random_cv', 'R2_block_cv'])
        tab.to_csv(self.outdir + f'RF_by_group_{self.scale}.csv', index=False)
        print(tab.round(3).to_string())


class Decoupling_drivers_best(Decoupling_drivers_selected):
    ## 2026-11-28: RF on the main decoupling classes (decoupling_regions.Decoupling_regions_best: best SPEI scale,
    ##   dry after 2000 = definition C: mean SPEI 2000-2024 < -0.5 and SPEI lower than 1982-1999, Welch p < 0.05)
    ## pixels: decoupled + resistant + coupled of decoupling_regions_best.df (no 'no response', no 'not dry')
    ## drivers: the 13 of the main set + SPEI_trend = OLS slope of the best-scale GS SPEI on year 2000-2024 (per decade):
    ##   is the drought still intensifying after the step of 2000?
    ## targets (same drivers, same pixels):
    ##   main    dLAI (% of mean), as before
    ##   main_t  Welch t of the GS LAI 2000-2024 vs 1982-1999 (size of the change relative to its year-to-year noise;
    ##           the same test that defines the classes)
    ## RF tuned as Decoupling_drivers_selected (min_samples_leaf 1, max_features 0.6); model B decoupled vs coupled
    ## output : {R2}\03_response\decoupling_drivers\selected\best_scale\  (file names *_best)
    ##   decoupling_drivers_best.df   driver cache of the best-scale pixels (built once; delete to rebuild)
    def __init__(self):
        super().__init__()
        self.regions_dff = self.result2w + rf'03_response\decoupling_regions\best_scale\decoupling_regions_best.df'
        self.drivers_dff = self.outdir + rf'best_scale\decoupling_drivers_best.df'
        self.outdir = self.outdir + rf'best_scale\\'
        T.mk_dir(self.outdir, force=True)
        self.scale = 'best'   ## used in the output file names
        main = self.set_dic['main'] + ['SPEI_trend']
        self.set_dic = {'main': main, 'main_t': main}
        self.run_sets = ['main', 'main_t']
        self.targets = {'main': 'dLAI', 'main_t': 'dLAI_t'}
        self.group_dic['SPEI_trend'] = 'drought change'
        self.label_dic['SPEI_trend'] = 'SPEI trend 2000-2024 (/decade)'
        self.n_shap = 4000   ## 2026-11-28: SHAP sample 1500 -> 4000 pixels (more stable importance; slower)
        ## 2026-12-01: fire split in time: burn_frac (union 1984-2024) -> burn_pre (MTBS union 1984-1999) and burn_post
        ##   (2000-2024): a burn before 2000 lowers the pre-period LAI (dLAI up), a burn after 2000 lowers the post LAI
        ##   (needs MTBS_processing.py rerun with the two periods); False = old burn_frac
        self.fire_split = True
        if self.fire_split:
            main = [f for f in main if f != 'burn_frac'] + ['burn_pre', 'burn_post']
            self.set_dic = {'main': main, 'main_t': main}
            for f, lab in [('burn_pre', 'burned fraction 1984-1999'), ('burn_post', 'burned fraction 2000-2024')]:
                self.group_dic[f] = 'fire'
                self.label_dic[f] = lab
        ## 2026-12-03: driver names for the talk: baseline (before the megadrought) with its period, changes with Δ
        self.label_dic.update({
            'LAI_pre': 'Mean LAI (1982–1999)', 'AI_pre': 'Mean P/PET (1982–1999)',
            'summerP_share': 'Monsoon dependence (1982–1999)', 'snow_share': 'Snow dependence (1982–1999)',
            'TRE_pre': 'Tree cover (1986–1999, %)', 'SHR_pre': 'Shrub cover (1986–1999, %)',
            'PFG_pre': 'Perennial herb cover (1986–1999, %)', 'AFG_pre': 'Annual herb cover (1986–1999, %)',
            'dP_GS': 'ΔP in GS (%)', 'dP_ant': 'ΔP before GS (%)',   ## GS = growing season (defined on the slide)
            'dT': 'ΔTmax (°C)', 'SPEI_trend': 'SPEI trend 2000–2024 (/decade)', 'AWC': 'Soil AWC 0–100 cm (mm)',
            'burn_pre': 'Burned fraction (1984–1999)', 'burn_post': 'Burned fraction (2000–2024)'})
        ## 2026-12-03: monsoon and snow dependence as climatology of all years (1982-2024), not 1982-1999 only
        self.seasonality_all = True
        if self.seasonality_all:
            sw = {'summerP_share': 'summerP_share_all', 'snow_share': 'snow_share_all'}
            for k in list(self.set_dic):
                self.set_dic[k] = [sw.get(f, f) for f in self.set_dic[k]]
            self.group_dic.update({'summerP_share_all': 'seasonality', 'snow_share_all': 'seasonality'})
            self.label_dic.update({'summerP_share_all': 'Jul–Sep P share',   ## 2026-12-03: no period (all years); back to the original name
                                   'snow_share_all': 'Snow dependence'})
        ## 2026-12-03: model B classifier: 'xgb' (XGBoost, fast; SHAP = log-odds from pred_contribs) or 'rf'
        self.model = 'xgb'   ## 2026-12-03: XGBoost for slide 9 (RF run kept for comparison: model = 'rf')
        self.xgb_params = dict(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                               min_child_weight=5, tree_method='hist', n_jobs=-1, random_state=0)
        self.B_tag = '_xgb' if self.model == 'xgb' else ''   ## output names of model B

    def run(self):
        if not os.path.isfile(self.drivers_dff):
            self.build_drivers()
        df = T.load_df(self.drivers_dff)
        if 'dP_GS' not in df.columns:
            df = self.add_gs_precip(df)
        if 'AWC' not in df.columns:
            df['AWC'] = T.load_df(self.soil_dff)['AWC_0_100'].reindex(df.index).values
            print('AWC added | NaN:', int(df['AWC'].isna().sum()))
            T.save_df(df, self.drivers_dff)
        if 'SPEI_trend' not in df.columns or 'dLAI_t' not in df.columns:
            df = self.add_trend_t(df)
        if self.fire_split and 'burn_post' not in df.columns:
            df = self.add_fire_split(df)
        df = df[df['class'].isin(self.dry_classes)]
        feats_all = self.set_dic['main']
        self.class_means(df, feats_all + ['dLAI_t'])
        self.driver_corr(df, feats_all)
        skill, groups = [], []
        for name in self.run_sets:
            feats = self.set_dic[name]
            d = df.copy()
            d['dLAI'] = d[self.targets[name]].values   ## the models read the column dLAI
            d = self.complete(d, feats, name)
            res, sk = self.model_A(d, feats, name)
            skill.append(sk + [self.model_B(d, feats, name) if name == 'main' else np.nan])   ## B does not use the target
            g = res.groupby('kind')['SHAP_%'].sum()
            groups += [[name, k, g.get(k, np.nan)] for k in self.kind_colors]
        skill = pd.DataFrame(skill, columns=['set', 'n_pix', 'R2_block_cv', 'R2_random_cv', 'R2_train', 'AUC_B_block_cv'])
        skill['target'] = [self.targets[n] for n in self.run_sets]
        skill.to_csv(self.outdir + f'decoupling_RF_skill_{self.scale}.csv', index=False)
        groups = pd.DataFrame(groups, columns=['set', 'group', 'SHAP_%']).pivot(index='group', columns='set',
                                                                                 values='SHAP_%')
        groups.to_csv(self.outdir + f'decoupling_RF_groups_{self.scale}.csv')
        print(skill.round(3).to_string())
        print(groups.round(1).to_string())

    def add_fire_split(self, df):
        ## 2026-12-01: burn_pre / burn_post from MTBS_fire.df (no MTBS record = not burned), saved to the driver cache
        fire = T.load_df(self.fire_dff)
        for f, col in [('burn_pre', 'burn_frac_1984_1999'), ('burn_post', 'burn_frac_2000_2024')]:
            if col not in fire.columns:
                raise KeyError(f'{col} not in MTBS_fire.df: rerun MTBS_processing.py with the 1984_1999 / 2000_2024 periods')
            df[f] = fire[col].reindex(df.index).fillna(0).values
        T.save_df(df, self.drivers_dff)
        print('burn_pre / burn_post added | burned > 0.1:', int((df['burn_pre'] > 0.1).sum()), '/',
              int((df['burn_post'] > 0.1).sum()), 'pixels')
        return df

    def complete(self, df, feats, name):
        ## 2026-12-03: add the all-years monsoon / snow dependence when a driver set asks for them
        need = [f for f in ['summerP_share_all', 'snow_share_all'] if f in feats and f not in df.columns]
        if need:
            cache = T.load_df(self.drivers_dff)
            if any(f not in cache.columns for f in need):
                cache = self.add_seasonality_all(cache)
            df = df.copy()
            for f in need:
                df[f] = cache[f].reindex(df.index).values
        return super().complete(df, feats, name)

    def add_seasonality_all(self, df):
        ## 2026-12-03: Jul-Sep share of P and snow share of P (months with Tmax < snow_tmax) over 1982-2024,
        ##   TerraClimate ppt / tmax, saved to the driver cache
        pix_list = list(df.index)
        ppt = self.monthly('ppt', pix_list)
        tmax = self.monthly('tmax', pix_list)
        p_tot = ppt.sum(axis=(1, 2))
        df['summerP_share_all'] = ppt[:, :, 6:9].sum(axis=(1, 2)) / p_tot
        df['snow_share_all'] = np.where(tmax < self.snow_tmax, ppt, 0).sum(axis=(1, 2)) / p_tot
        for a, b in [('summerP_share', 'summerP_share_all'), ('snow_share', 'snow_share_all')]:
            print(b, '| Spearman r with the 1982-1999 version:',
                  np.round(pd.Series(df[a].values).corr(pd.Series(df[b].values), method='spearman'), 3))
        T.save_df(df, self.drivers_dff)
        return df

    def run_B(self):
        ## 2026-12-01: model B (decoupled vs coupled) as the main driver figure: classifier on all decoupled + coupled
        ##   pixels (same RF settings as run(); drivers with the fire split), block-CV AUC (1 deg blocks, 5 folds),
        ##   SHAP of the decoupled class on n_shap pixels
        ## output: decoupling_RF_B_shap_best.npz (X, SHAP, drivers of the SHAP sample), decoupling_RF_B_main_best.csv
        ##   (rewritten, same numbers up to the SHAP sample), Fig_decoupling_RF_B_best.png / .pdf:
        ##   a mean |SHAP| (%) of the top 10 drivers, coloured by group; b-d SHAP dependence of the top 3 drivers
        ##   (SHAP > 0: towards decoupled), grey dots = pixels, line = median SHAP in 12 equal-count bins
        df = T.load_df(self.drivers_dff)
        if self.fire_split and 'burn_post' not in df.columns:
            df = self.add_fire_split(df)
        df = df[df['class'].isin(self.dry_classes)]
        feats = self.set_dic['main']
        d = df.copy()
        d = self.complete(d, feats, 'main')
        d = d[d['class'].isin(['decoupled', 'coupled'])]
        X = d[feats].values.astype(float)
        y = (d['class'].values == 'decoupled').astype(int)
        w = d['area_weight'].values.astype(float)
        ## 2026-12-03: XGBoost or RF; XGBoost balances the classes with the sample weights (RF: class_weight)
        if self.model == 'xgb':
            from xgboost import XGBClassifier
            rf = XGBClassifier(eval_metric='logloss', **self.xgb_params)
            w_fit = w * np.where(y == 1, w.sum() / (2 * w[y == 1].sum()), w.sum() / (2 * w[y == 0].sum()))
        else:
            rf = RandomForestClassifier(class_weight='balanced', **self.rf_params)
            w_fit = w
        ## 2026-12-01: block-CV AUC recomputed here (drivers changed: fire split)
        from sklearn.metrics import roc_auc_score
        t0 = time.time()
        auc = roc_auc_score(y, self.oof(rf, X, y, w_fit, self.blocks(d), proba=True), sample_weight=w)
        rf.fit(X, y, sample_weight=w_fit)
        if self.model == 'xgb':
            import xgboost
            pick = np.random.default_rng(0).choice(len(X), size=min(self.n_shap, len(X)), replace=False)
            sv = rf.get_booster().predict(xgboost.DMatrix(X[pick]), pred_contribs=True)[:, :-1]
        else:
            pick, sv = self.shap_values(rf, X, classifier=True)
        print(f'model B ({self.model}): fit + SHAP {time.time() - t0:.0f} s')
        np.savez(self.outdir + f'decoupling_RF_B_shap_{self.scale}{self.B_tag}.npz', X=X[pick], sv=sv, feats=np.array(feats),
                 y=y[pick])
        imp = np.abs(sv).mean(axis=0)
        res = pd.DataFrame({'driver': feats, 'kind': [self.kind(f) for f in feats], 'SHAP_%': imp / imp.sum() * 100})
        res = res.sort_values('SHAP_%', ascending=False).reset_index(drop=True)
        res.to_csv(self.outdir + f'decoupling_RF_B_main_{self.scale}{self.B_tag}.csv', index=False)
        print(f'model B: n = {len(d)} ({int(y.sum())} decoupled, {int((1 - y).sum())} coupled) | block-CV AUC {auc:.3f}')
        pd.DataFrame({'n_pix': [len(d)], 'n_decoupled': [int(y.sum())], 'AUC_block_cv': [auc]}).to_csv(
            self.outdir + f'decoupling_RF_B_skill_{self.scale}{self.B_tag}.csv', index=False)   ## 2026-12-01: for replot_B
        print(res.round(1).to_string())
        self.figure_B(res, X[pick], sv, feats, auc, len(d))

    def replot_B(self, auc=None):
        ## 2026-12-01: redraw the model B figure from the saved SHAP sample (no refit): all drivers in panel a
        z = np.load(self.outdir + f'decoupling_RF_B_shap_{self.scale}{self.B_tag}.npz', allow_pickle=True)
        feats = [str(f) for f in z['feats']]
        sv, Xs = z['sv'], z['X']
        imp = np.abs(sv).mean(axis=0)
        res = pd.DataFrame({'driver': feats, 'kind': [self.kind(f) for f in feats], 'SHAP_%': imp / imp.sum() * 100})
        res = res.sort_values('SHAP_%', ascending=False).reset_index(drop=True)
        f_sk = self.outdir + f'decoupling_RF_B_skill_{self.scale}{self.B_tag}.csv'
        if auc is None and os.path.isfile(f_sk):
            auc = pd.read_csv(f_sk)['AUC_block_cv'].iloc[0]
        self.figure_B(res, Xs, sv, feats, auc, len(Xs), n_top=None)

    def figure_B(self, res, Xs, sv, feats, auc, n, n_top=10):
        ## 2026-12-01: n_top=None -> every driver in panel a; AUC inside panel a; SHAP axis labelled both ways
        import matplotlib.patches as mpatches
        top = (res if n_top is None else res.head(n_top)).iloc[::-1]
        with plt.rc_context({'font.size': 24, 'axes.titlesize': 26, 'axes.labelsize': 26, 'xtick.labelsize': 22,
                             'ytick.labelsize': 22}):   ## 2026-12-03: larger fonts for the talk
            fig, axs = plt.subplots(1, 5, figsize=(27, 8), gridspec_kw={'width_ratios': [1.4, 1, 1, 1, 1]})   ## 2026-12-03: top 4 drivers
            plt.subplots_adjust(wspace=0.5)   ## 2026-12-03: smaller canvas = larger text on the slide; room for the titles
            ax = axs[0]
            ax.barh(range(len(top)), top['SHAP_%'], color=[self.kind_colors[k] for k in top['kind']], height=0.75)
            ax.set_yticks(range(len(top)))
            ax.set_yticklabels([self.label_dic.get(f, f) for f in top['driver']], fontsize=22)
            ax.set_xlabel('mean |SHAP| (%)' + (f'\nAUC {auc:.2f} (block CV)' if auc is not None else ''))   ## 2026-12-03: AUC under the axis
            kinds = [k for k in self.kind_colors if k in set(top['kind'])]
            ax.legend(handles=[mpatches.Patch(color=self.kind_colors[k], label=k) for k in kinds], frameon=False,
                      fontsize=20, loc='upper center', bbox_to_anchor=(0.35, -0.3), ncol=2)   ## 2026-12-03: legend below the bars
            ax.set_title('a  Decoupled vs Coupled', loc='left',
                         fontweight='bold', fontsize=26)   ## 2026-12-03: AUC moved to the x label (title hit panel b)
            ax.spines[['top', 'right']].set_visible(False)
            for ax, f, L in zip(axs[1:], res['driver'].head(4), 'bcde'):   ## 2026-12-03: top 4 (was 3)
                j = feats.index(f)
                x, s = Xs[:, j], sv[:, j]
                ax.scatter(x, s, s=6, color=self.kind_colors[self.kind(f)], alpha=0.2, lw=0)
                q = np.unique(np.nanquantile(x, np.linspace(0, 1, 13)))
                b = np.clip(np.digitize(x, q[1:-1]), 0, len(q) - 2)
                xm = [np.median(x[b == k]) for k in range(len(q) - 1)]
                sm = [np.median(s[b == k]) for k in range(len(q) - 1)]
                ax.plot(xm, sm, color='k', lw=3)
                ax.axhline(0, color='grey', lw=1)
                ## 2026-12-03: what a larger value means, under the x label
                direction = {'LAI_pre': 'denser canopy →', 'summerP_share_all': 'more monsoon rain →',
                             'summerP_share': 'more monsoon rain →', 'PFG_pre': 'more perennial herbs →',
                             'dP_ant': 'less drying →', 'dP_GS': 'less drying →', 'AI_pre': 'wetter →',
                             'TRE_pre': 'more trees →', 'snow_share_all': 'more snow →', 'SPEI_trend': 'wetting →'}
                ax.set_xlabel(self.label_dic.get(f, f).replace(' (', '\n(') +
                              (f'\n{direction[f]}' if f in direction else ''))   ## 2026-12-03: period on a 2nd line
                if L == 'b':
                    ax.set_ylabel('SHAP (log-odds)' if self.model == 'xgb' else 'SHAP')
                ax.text(0.98, 0.98, '↑ Decoupled', transform=ax.transAxes, ha='right', va='top', fontsize=20,
                        color='#4DAC26', fontweight='bold')
                ax.text(0.98, 0.02, '↓ Coupled', transform=ax.transAxes, ha='right', va='bottom', fontsize=20,
                        color='#A6611A', fontweight='bold')
                ax.set_title(f'{L}', loc='left', fontweight='bold', fontsize=26)
                ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir + f'Fig_decoupling_RF_B_{self.scale}{self.B_tag}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_decoupling_RF_B_{self.scale}{self.B_tag}.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_decoupling_RF_B', self.scale, '| n =', n)

    def figure_B_slide(self, n_top=5):
        ## 2026-12-03: slide 9 version of model B (decoupled vs coupled, from the saved SHAP sample, no refit)
        ##   left : top n_top drivers, mean |SHAP| (%), simplified labels
        ##   right: SHAP dependence of canopy density (LAI_pre) only, larger; x ranges where the binned median SHAP
        ##          is > 0 shaded green (more likely to decouple), < 0 brown (more likely to couple); the LAI where
        ##          the median curve crosses 0 is marked
        ## output: Fig_decoupling_B_slide9{B_tag}.png / .pdf
        import matplotlib.patches as mpatches
        z = np.load(self.outdir + f'decoupling_RF_B_shap_{self.scale}{self.B_tag}.npz', allow_pickle=True)
        feats = [str(f) for f in z['feats']]
        sv, Xs = z['sv'], z['X']
        imp = np.abs(sv).mean(axis=0)
        res = pd.DataFrame({'driver': feats, 'kind': [self.kind(f) for f in feats], 'SHAP_%': imp / imp.sum() * 100})
        res = res.sort_values('SHAP_%', ascending=False).reset_index(drop=True)
        f_sk = self.outdir + f'decoupling_RF_B_skill_{self.scale}{self.B_tag}.csv'
        auc = pd.read_csv(f_sk)['AUC_block_cv'].iloc[0] if os.path.isfile(f_sk) else None
        short = {'LAI_pre': 'Canopy density (LAI) before 2000', 'summerP_share_all': 'Monsoon rainfall fraction\n(Jul–Sep, % of annual)',
                 'summerP_share': 'Monsoon rainfall fraction\n(Jul–Sep, % of annual)', 'PFG_pre': 'Perennial herb cover',   ## 2026-12-04: was 'Summer rainfall share'
                 'dP_ant': 'Less pre-season rainfall losses', 'AI_pre': 'Background aridity',
                 'TRE_pre': 'Tree cover', 'SPEI_trend': 'SPEI trend 2000-2024', 'dT': 'Warming',
                 'SHR_pre': 'Shrub cover', 'snow_share_all': 'Snow share'}
        top = res.head(n_top).iloc[::-1]
        green, brown = '#4DAC26', '#A6611A'
        with plt.rc_context({'font.size': 24, 'axes.titlesize': 26, 'axes.labelsize': 26, 'xtick.labelsize': 22,
                             'ytick.labelsize': 22}):
            fig, axs = plt.subplots(1, 2, figsize=(20, 7.5), gridspec_kw={'width_ratios': [1, 1.15], 'wspace': 0.32})
            ax = axs[0]
            ax.barh(range(len(top)), top['SHAP_%'], color=[self.kind_colors[k] for k in top['kind']], height=0.7)
            for yi, v in enumerate(top['SHAP_%']):
                ax.text(v + 0.6, yi, f'{v:.0f}%', va='center', fontsize=21)
            ax.set_yticks(range(len(top)))
            ax.set_yticklabels([short.get(f, self.label_dic.get(f, f)) for f in top['driver']], fontsize=23)
            ax.set_xlim(0, top['SHAP_%'].max() * 1.18)
            ax.set_xlabel('Importance, mean |SHAP| (%)' + (f'\nAUC {auc:.2f} (block CV)' if auc is not None else ''))
            # ax.set_title('What mattered most?', loc='left', fontweight='bold', fontsize=27)   ## 2026-12-05: no panel titles
            ax.spines[['top', 'right']].set_visible(False)
            ## right: canopy density
            ax = axs[1]
            j = feats.index('LAI_pre')
            x, sh = Xs[:, j], sv[:, j]
            lo, hi = np.nanquantile(x, [0.005, 0.99])
            q = np.unique(np.nanquantile(x, np.linspace(0, 1, 25)))
            b = np.clip(np.digitize(x, q[1:-1]), 0, len(q) - 2)
            xm = np.array([np.median(x[b == k]) for k in range(len(q) - 1)])
            sm = np.array([np.median(sh[b == k]) for k in range(len(q) - 1)])
            k0 = np.where((sm[:-1] > 0) & (sm[1:] <= 0))[0]
            x0 = xm[k0[0]] + (xm[k0[0] + 1] - xm[k0[0]]) * sm[k0[0]] / (sm[k0[0]] - sm[k0[0] + 1]) if len(k0) else np.nan
            ax.axvspan(lo, x0, color=green, alpha=0.13, lw=0)
            ax.axvspan(x0, hi, color=brown, alpha=0.13, lw=0)
            ax.scatter(x, sh, s=7, color='0.55', alpha=0.25, lw=0)
            ax.plot(xm, sm, color='k', lw=3.5)
            ax.axhline(0, color='grey', lw=1.2)
            ax.axvline(x0, color='k', lw=1.5, ls='--')
            ax.text(x0, 0.55, f'  LAI ≈ {x0:.1f}', transform=ax.get_xaxis_transform(), ha='left', va='center', fontsize=22)
            ax.text(0.03, 0.04, 'Leaf area gain', transform=ax.transAxes, ha='left', va='bottom', fontsize=23,   ## 2026-12-05: was 'More likely to decouple'
                    color=green, fontweight='bold')
            ax.text(0.97, 0.95, 'Leaf area loss', transform=ax.transAxes, ha='right', va='top', fontsize=23,   ## 2026-12-05: was 'More likely to couple'
                    color=brown, fontweight='bold')
            ax.set_xlim(lo, hi)
            ax.set_xlabel('Canopy density (LAI) before 2000')   ## 2026-12-04
            ax.set_ylabel('SHAP (log-odds)' if self.model == 'xgb' else 'SHAP')
            # ax.set_title('Where was decoupling more likely?', loc='left', fontweight='bold', fontsize=27)   ## 2026-12-05: no panel titles
            ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir + f'Fig_decoupling_B_slide9{self.B_tag}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_decoupling_B_slide9{self.B_tag}.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_decoupling_B_slide9 | LAI_pre where the median SHAP crosses 0:', np.round(x0, 2))
        print(res.head(n_top).round(1).to_string())

    def add_trend_t(self, df):
        ## SPEI_trend (best-scale GS SPEI, OLS 2000-2024, per decade) and dLAI_t (Welch t, GS LAI % of mean)
        info, lai, spei = Decoupling_regions_best().load_best()
        keep = info.index.isin(df.index)
        info, lai, spei = info[keep], lai[keep], spei[keep]
        pre, post = self.years < self.split, self.years >= self.split
        yrs = self.years[post].astype(float)
        x = yrs - yrs.mean()
        v = spei[:, post]
        b = (v - v.mean(axis=1)[:, None]) @ x / np.sum(x ** 2)
        tr = pd.Series(b * 10, index=info.index)
        t = pd.Series(stats.ttest_ind(lai[:, post], lai[:, pre], axis=1, equal_var=False).statistic, index=info.index)
        df['SPEI_trend'] = tr.reindex(df.index).values
        df['dLAI_t'] = t.reindex(df.index).values
        for c in ['SPEI_trend', 'dLAI_t']:
            print(c, '| median:', np.round(np.nanmedian(df[c].values), 3), '| NaN:', int(np.isnan(df[c].values).sum()))
        print('r(dLAI, dLAI_t) =', np.round(pd.Series(df['dLAI'].values).corr(pd.Series(df['dLAI_t'].values)), 3))
        T.save_df(df, self.drivers_dff)
        return df


## 2026-12-02: what separates no decline (Higher + Unchanged = decoupled + resistant, 1) from Lower (coupled, 0)?
##   does multiyear drought add to it? classifier on all megadrought pixels (best scale, definition C), classes
##   balanced in the fit (area weight x class weight), AUC (block CV, random CV) with the area weight only
## sets (same pixels): B_reduced   9 drivers of slide 9 with SHAP >= 2.5%: LAI_pre, summerP_share, dP_ant, TRE_pre,
##                                 AI_pre, PFG_pre, snow_share, dT, dP_GS
##                     B_MYD       + 4 multiyear-drought metrics (GS SPEI12 2000-2024, drought year = SPEI12 <= -1):
##                                 MYD_n_years (drought years), MYD_duration (longest run), MYD_severity
##                                 (sum of -1 - SPEI12 over drought years), MYD_last_end (last drought year, 1999 if none)
##                     B_MYD_trend + SPEI_trend (best-scale SPEI trend 2000-2024)
## output : {R2}\03_response\decoupling_drivers\selected\best_scale\
##   nodecline_lower_skill_{model}.csv, nodecline_lower_SHAP_{set}_{model}.csv,
##   Fig_nodecline_lower_{set}_{model}.png / .pdf (a importance, b-d SHAP dependence of the top 3)
class Nodecline_lower_drivers(Decoupling_drivers_best):
    def __init__(self):
        super().__init__()
        ## model switch: 'xgb' (XGBoost, SHAP from pred_contribs) or 'rf' (tuned RF as slide 9)
        self.model = 'xgb'
        self.xgb_params = dict(n_estimators=600, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                               min_child_weight=5, tree_method='hist', n_jobs=-1, random_state=0)
        if self.model == 'xgb':
            self.n_shap = 10000
        ## multiyear-drought metrics: GS SPEI12 2000-2024, drought year = SPEI12 <= -1, event = run of drought years
        self.myd_scale = 'SPEI12'
        self.myd_thr = -1
        self.myd_feats = ['MYD_n_years', 'MYD_duration', 'MYD_n_events', 'MYD_severity', 'MYD_peak', 'MYD_recovery',
                          'MYD_last_end']
        self.label_dic.update({'MYD_n_years': 'drought years (SPEI12 ≤ −1)', 'MYD_duration': 'longest drought (yr)',
                               'MYD_n_events': 'multiyear droughts (n)', 'MYD_severity': 'drought severity (Σ)',
                               'MYD_peak': 'lowest SPEI12', 'MYD_recovery': 'shortest recovery (yr)',
                               'MYD_last_end': 'last drought year'})
        for f in self.myd_feats:
            self.group_dic[f] = 'multiyear drought'
        self.kind_colors['multiyear drought'] = '#E7298A'
        base = ['LAI_pre', 'summerP_share_all', 'dP_ant', 'TRE_pre', 'AI_pre', 'PFG_pre', 'snow_share_all', 'dT', 'dP_GS']   ## 2026-12-03: all-years seasonality
        self.set_dic['B_reduced'] = base
        self.set_dic['B_MYD'] = base + ['MYD_n_years', 'MYD_duration', 'MYD_severity', 'MYD_last_end']
        self.set_dic['B_MYD_trend'] = self.set_dic['B_MYD'] + ['SPEI_trend']   ## + SPEI trend 2000-2024
        self.run_sets = ['B_reduced', 'B_MYD', 'B_MYD_trend']
        self.pos_classes = ['decoupled', 'resistant']   ## no decline = 1, coupled (Lower) = 0

    def make_classifier(self):
        if self.model == 'xgb':
            from xgboost import XGBClassifier
            return XGBClassifier(eval_metric='logloss', **self.xgb_params)
        return RandomForestClassifier(**self.rf_params)

    def shap_values(self, model, X, classifier=False):
        ## XGBoost: exact TreeSHAP from pred_contribs (log-odds of no decline; last column = bias); RF: shap of class 1
        if self.model != 'xgb':
            return super().shap_values(model, X, classifier=True)
        import xgboost
        rng = np.random.default_rng(0)
        pick = rng.choice(len(X), size=min(self.n_shap, len(X)), replace=False)
        sv = model.get_booster().predict(xgboost.DMatrix(X[pick]), pred_contribs=True)[:, :-1]
        return pick, np.asarray(sv)

    def run(self):
        from sklearn.metrics import roc_auc_score
        df = T.load_df(self.drivers_dff)
        if self.fire_split and 'burn_post' not in df.columns:
            df = self.add_fire_split(df)
        df = df[df['class'].isin(self.dry_classes)].copy()
        df = self.add_drought_events(df)
        skill = []
        for name in self.run_sets:
            feats = self.set_dic[name]
            d = self.complete(df.copy(), feats, name)
            X = d[feats].values.astype(float)
            y = d['class'].isin(self.pos_classes).values.astype(int)
            w = d['area_weight'].values.astype(float)
            ## balance the two classes by area in the fit
            wb = w * np.where(y == 1, w.sum() / (2 * w[y == 1].sum()), w.sum() / (2 * w[y == 0].sum()))
            est = self.make_classifier()
            t0 = time.time()
            auc_block = roc_auc_score(y, self.oof(est, X, y, wb, self.blocks(d), proba=True), sample_weight=w)
            auc_rand = roc_auc_score(y, self.oof(est, X, y, wb, None, proba=True), sample_weight=w)
            est.fit(X, y, sample_weight=wb)
            print(f'[{name}, {self.model}] n = {len(d)} ({int(y.sum())} resistant + decoupled, {int((1 - y).sum())} coupled) | '
                  f'AUC block CV {auc_block:.3f} | random CV {auc_rand:.3f} | {time.time() - t0:.0f} s')
            pick, sv = self.shap_values(est, X)
            imp = np.abs(sv).mean(axis=0)
            res = pd.DataFrame({'driver': feats, 'kind': [self.kind(f) for f in feats], 'SHAP_%': imp / imp.sum() * 100,
                                'direction_r': [stats.spearmanr(X[pick, j], sv[:, j])[0] for j in range(len(feats))]})
            res = res.sort_values('SHAP_%', ascending=False).reset_index(drop=True)
            res.to_csv(self.outdir + f'nodecline_lower_SHAP_{name}_{self.model}.csv', index=False)
            print(res.round(2).to_string())
            skill.append([name, len(d), int(y.sum()), int((1 - y).sum()), auc_block, auc_rand])
            self.figure_cls(res, X[pick], sv, feats, auc_block, name)
        skill = pd.DataFrame(skill, columns=['set', 'n_pix', 'n_no_decline', 'n_lower', 'AUC_block_cv', 'AUC_random_cv'])
        skill.to_csv(self.outdir + f'nodecline_lower_skill_{self.model}.csv', index=False)
        print(skill.round(3).to_string())

    def add_drought_events(self, df):
        ## multiyear-drought metrics per pixel from the GS SPEI12 2000-2024 (not saved to the driver cache)
        yrs = np.arange(self.split, self.years[-1] + 1)
        sp = T.load_df(self.spei_dff)
        sp = sp[(sp['year'] >= yrs[0]) & (sp['year'] <= yrs[-1])]
        arr = sp.pivot_table(index='pix', columns='year', values=f'growing_{self.myd_scale}').reindex(
            index=df.index, columns=yrs).values
        out = np.full((len(df), len(self.myd_feats)), np.nan)
        for i, v in enumerate(arr):
            if not np.isfinite(v).all():
                continue
            dry = v <= self.myd_thr
            runs, k = [], 0   ## (start, length) of every run of drought years
            while k < len(v):
                if dry[k]:
                    k0 = k
                    while k < len(v) and dry[k]:
                        k += 1
                    runs.append((k0, k - k0))
                else:
                    k += 1
            gaps = [runs[j + 1][0] - (runs[j][0] + runs[j][1]) for j in range(len(runs) - 1)]
            out[i] = [dry.sum(), max([r[1] for r in runs], default=0), sum(r[1] >= 2 for r in runs),
                      np.sum(self.myd_thr - v[dry]), v.min(), min(gaps) if gaps else len(yrs),
                      yrs[np.where(dry)[0][-1]] if dry.any() else self.split - 1]
        for j, f in enumerate(self.myd_feats):
            df[f] = out[:, j]
        print(f'MYD metrics ({self.myd_scale} <= {self.myd_thr}, {yrs[0]}-{yrs[-1]}) | pixels without SPEI:',
              int(np.isnan(out[:, 0]).sum()))
        print(df[self.myd_feats + ['SPEI_trend']].astype(float).corr(method='spearman').round(2).to_string())
        return df

    def figure_cls(self, res, Xs, sv, feats, auc, name):
        import matplotlib.patches as mpatches
        top = res.iloc[::-1]
        with plt.rc_context({'font.size': 24, 'axes.titlesize': 26, 'axes.labelsize': 26, 'xtick.labelsize': 22,
                             'ytick.labelsize': 22}):   ## 2026-12-03: larger fonts for the talk
            fig, axs = plt.subplots(1, 4, figsize=(28, 8.5), gridspec_kw={'width_ratios': [1.5, 1, 1, 1]})
            plt.subplots_adjust(wspace=0.45)   ## 2026-12-03: room for the longer title
            ax = axs[0]
            ax.barh(range(len(top)), top['SHAP_%'], color=[self.kind_colors[k] for k in top['kind']], height=0.75)
            ax.set_yticks(range(len(top)))
            ax.set_yticklabels([self.label_dic.get(f, f) for f in top['driver']], fontsize=22)
            ax.set_xlabel('mean |SHAP| (%)')
            kinds = [k for k in self.kind_colors if k in set(top['kind'])]
            ax.legend(handles=[mpatches.Patch(color=self.kind_colors[k], label=k) for k in kinds], frameon=False,
                      fontsize=22, loc='lower right')
            ax.set_title(f'a  Resistant + Decoupled vs Coupled  (AUC {auc:.2f}, block CV)', loc='left', fontweight='bold',
                         fontsize=24)
            ax.spines[['top', 'right']].set_visible(False)
            for ax, f, L in zip(axs[1:], res['driver'].head(3), 'bcd'):
                j = feats.index(f)
                x, s = Xs[:, j], sv[:, j]
                ax.scatter(x, s, s=6, color=self.kind_colors[self.kind(f)], alpha=0.2, lw=0)
                q = np.unique(np.nanquantile(x, np.linspace(0, 1, 13)))
                b = np.clip(np.digitize(x, q[1:-1]), 0, len(q) - 2)
                ax.plot([np.median(x[b == k]) for k in range(len(q) - 1)],
                        [np.median(s[b == k]) for k in range(len(q) - 1)], color='k', lw=3)
                ax.axhline(0, color='grey', lw=1)
                ax.set_xlabel(self.label_dic.get(f, f))
                if L == 'b':
                    ax.set_ylabel('SHAP (log-odds)' if self.model == 'xgb' else 'SHAP')
                ax.text(0.98, 0.98, '↑ towards Resistant + Decoupled', transform=ax.transAxes, ha='right', va='top', fontsize=21,
                        color='#4DAC26', fontweight='bold')
                ax.text(0.98, 0.02, '↓ towards Coupled', transform=ax.transAxes, ha='right', va='bottom', fontsize=21,
                        color='#A6611A', fontweight='bold')
                ax.set_title(L, loc='left', fontweight='bold', fontsize=26)
                ax.spines[['top', 'right']].set_visible(False)
            plt.savefig(self.outdir + f'Fig_nodecline_lower_{name}_{self.model}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Fig_nodecline_lower_{name}_{self.model}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', f'Fig_nodecline_lower_{name}_{self.model}')


def main():
    # Decoupling_drivers().run()
    # Decoupling_drivers_selected().run()   ## 2026-11-28: tuned RF, main set with LAI_pre (checks done)
    # Decoupling_drivers_best().run()   ## 2026-11-28: best-scale classes (definition C), + SPEI_trend, targets dLAI / t (done)
    # Decoupling_drivers_best().run_B()   ## 2026-12-01: model B (decoupled vs coupled) figure for the main deck (done)
    # Decoupling_drivers_best().replot_B(auc=0.98)   ## 2026-12-03: redraw with the new class names and larger fonts
    # Decoupling_drivers_best().run_B()   ## 2026-12-03: refit with all-years monsoon / snow dependence (slide 9) (xgb and rf done)
    # Decoupling_drivers_best().replot_B()   ## 2026-12-03: xgb figure with the new names, top 4 drivers (done)
    Decoupling_drivers_best().figure_B_slide(n_top=4)   ## 2026-12-04: top 4   ## 2026-12-03: slide 9, top 5 importance + canopy density SHAP
    # Nodecline_lower_drivers().run()   ## 2026-12-02: no decline (Higher + Unchanged) vs Lower, + MYD, + SPEI trend (done)
    # LAI_pre_split_check().run()   ## 2026-11-28, SI (done)
    # RF_tuning_by_group().run()   ## 2026-11-28 (done)


if __name__ == '__main__':
    main()
