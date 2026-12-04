# coding='utf-8'
## GFED5.1 fire carbon emissions of the study area and their share of the GCB inversion NEE trend (2026-11-26)
## why  : the inversions (GCB2026) show weaker net uptake since 2000 while LAI is "fine". Inversion NEE is the total
##        land flux seen by the atmosphere, fire included. How much of the NEE rise is fire?
## data : Data\GFED5\GFED5.1_monthly\GFED5.1_monthly_{year}.nc, variable C (g C per month per grid cell, total of the
##        cell, not per m2); 2001-2022 at 0.25 deg (1997-2000 files are 1 deg, not used); GFED5.1 ends in 2022
## region: the study area itself, as CAMS / GCB: each GFED cell counts with the share of its area covered by the
##        0.05 deg LAI pixels (Coarse_lookup().pixel_table()), so fire C of the study area = C of the cell x share
## steps : 1 annual and monthly fire C of the study area (Tg C)
##         2 vs GCB NEE (members covering >= 90 % of 2001-2022 and their median), 2001-2022:
##           trend of NEE, of fire C, share = fire trend / NEE trend, trend of NEE - fire;
##           r (raw, detrended) and partial r controlling GS SPEI12 (Drought_analysis, group All)
## output: {R2}\04_water_carbon\GFED5_fire\
##   GFED_fire_C_monthly.csv, GFED_fire_C_annual.csv, GFED_vs_GCB.csv
##   Fig_GFED_fire_vs_NEE.png / .pdf  a: fire C (bars) and NEE anomaly with / without fire; b: NEE trend per member
##                                    with and without fire (talk size, large fonts)
from __Global__ import *
from ET_analysis import *   ## Coarse_lookup (LAI pixels), R2
from scipy import stats


class GFED_fire(Coarse_lookup):
    def __init__(self):
        super().__init__()
        self.datadir = data_root + r'GFED5\GFED5.1_monthly\\'
        self.outdir = this_root + rf'\{R2}\04_water_carbon\GFED5_fire\\'
        T.mk_dir(self.outdir, force=True)
        self.year_list = list(range(2001, 2023))
        self.gcb_csv = this_root + rf'\{R2}\04_water_carbon\GCB_inversions\GCB_NEE_members.csv'
        self.area_csv = this_root + rf'\{R2}\01_drought\drought_analysis\drought_area_by_year.csv'
        self.spei_scale = 'SPEI12'
        self.box = (24, 51, -128, -99)   ## lat0, lat1, lon0, lon1: read only the western box
        self.font = {'font.size': 16, 'axes.labelsize': 17, 'xtick.labelsize': 15, 'ytick.labelsize': 15,
                     'legend.fontsize': 14}

    def run(self):
        ann = self.fire_series()
        tab = self.vs_gcb(ann)
        self.fig_fire_vs_nee(ann, tab)

    def share_grid(self, lat, lon):
        ## share of each GFED cell covered by the study area (0.05 deg LAI pixels)
        info = self.pixel_table()
        dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
        i = np.floor((info['lat'].values - (lat.min() - dlat / 2)) / dlat).astype(int)
        j = np.floor((info['lon'].values - (lon.min() - dlon / 2)) / dlon).astype(int)
        ok = (i >= 0) & (i < len(lat)) & (j >= 0) & (j < len(lon))
        px = (0.05 * 111.32e3) ** 2 * np.cos(np.deg2rad(info['lat'].values))   ## pixel area, m2
        w = np.zeros((len(lat), len(lon)))
        np.add.at(w, (i[ok], j[ok]), px[ok])
        la = np.deg2rad(np.sort(lat))[:, None]
        cell = 6371e3 ** 2 * np.deg2rad(dlon) * (np.sin(la + np.deg2rad(dlat) / 2) - np.sin(la - np.deg2rad(dlat) / 2))
        share = np.clip(w / cell, 0, 1)   ## lat sorted ascending, as in the GFED files
        print(f'study pixels: {ok.sum()} | GFED cells touched: {int((share > 0).sum())} | study area '
              f'{w.sum() / 1e12:.2f} million km2')
        return share

    def fire_series(self):
        rows = []
        share = None
        for y in tqdm(self.year_list, desc='GFED years'):
            f = self.datadir + f'GFED5.1_monthly_{y}.nc'
            ds = xarray.open_dataset(f)
            lat0, lat1, lon0, lon1 = self.box
            c = ds['C'].sortby('lat').sel(lat=slice(lat0, lat1), lon=slice(lon0, lon1))
            if share is None:
                share = self.share_grid(c['lat'].values, c['lon'].values)
                print('GFED C units:', c.attrs.get('units', ''), '| grid', c.sizes['lat'], 'x', c.sizes['lon'])
            x = np.nan_to_num(np.array(c.values, dtype=float))          ## (month, lat, lon), g C per month per cell
            tot = (x * share[None]).sum(axis=(1, 2)) / 1e12               ## Tg C per month in the study area
            for m, v in enumerate(tot):
                rows.append([y, m + 1, v])
            ds.close()
        mon = pd.DataFrame(rows, columns=['year', 'month', 'fire_C_Tg'])
        mon.to_csv(self.outdir + 'GFED_fire_C_monthly.csv', index=False)
        ann = mon.groupby('year')['fire_C_Tg'].sum()
        jjaso = mon[mon['month'].between(6, 10)].groupby('year')['fire_C_Tg'].sum()
        out = pd.DataFrame({'fire_C_Tg': ann, 'fire_C_Jun_Oct_Tg': jjaso})
        out.to_csv(self.outdir + 'GFED_fire_C_annual.csv')
        print(out.round(2).to_string())
        return out['fire_C_Tg']

    def partial_r(self, x, y, z):
        ## r of x and y after removing the linear effect of z from both
        rx = x - np.polyval(np.polyfit(z, x, 1), z)
        ry = y - np.polyval(np.polyfit(z, y, 1), z)
        return stats.pearsonr(rx, ry)

    def detrend(self, v, t):
        return v - np.polyval(np.polyfit(t, v, 1), t)

    def vs_gcb(self, fire):
        t0, t1 = self.year_list[0], self.year_list[-1]
        g = pd.read_csv(self.gcb_csv, index_col=0).loc[t0:t1]
        g.columns = [str(c).replace('\x00', '').strip() for c in g.columns]
        members = [m for m in g.columns if g[m].notna().sum() >= 0.9 * (t1 - t0 + 1)]
        g = g[members]
        g['median'] = g.median(axis=1)
        a = pd.read_csv(self.area_csv)
        spei = a[(a['group'] == 'All') & (a['scale'] == self.spei_scale)].set_index('year')['mean_SPEI']
        rows = []
        for m in members + ['median']:
            d = pd.concat([g[m].rename('nee'), fire.rename('fire'), spei.rename('spei')], axis=1).loc[t0:t1].dropna()
            t = d.index.values.astype(float)
            s_nee = stats.linregress(t, d['nee'])
            s_fire = stats.linregress(t, d['fire'])
            s_rest = stats.linregress(t, d['nee'] - d['fire'])
            r, p = stats.pearsonr(d['nee'], d['fire'])
            r_dt, p_dt = stats.pearsonr(self.detrend(d['nee'].values, t), self.detrend(d['fire'].values, t))
            r_pc, p_pc = self.partial_r(d['fire'].values, d['nee'].values, d['spei'].values)
            rows.append([m, len(d), s_nee.slope * 10, s_nee.pvalue, s_fire.slope * 10, s_fire.pvalue,
                         s_fire.slope / s_nee.slope * 100 if s_nee.slope != 0 else np.nan,
                         s_rest.slope * 10, s_rest.pvalue, r, p, r_dt, p_dt, r_pc, p_pc])
        tab = pd.DataFrame(rows, columns=['member', 'n_years', 'NEE_trend_TgC_dec', 'NEE_p', 'fire_trend_TgC_dec',
                                          'fire_p', 'fire_share_of_NEE_trend_%', 'NEE_minus_fire_trend_TgC_dec',
                                          'NEE_minus_fire_p', 'r', 'r_p', 'r_detrended', 'r_detrended_p',
                                          f'partial_r_{self.spei_scale}', f'partial_r_{self.spei_scale}_p'])
        tab.to_csv(self.outdir + 'GFED_vs_GCB.csv', index=False)
        print(f'{t0}-{t1}, members covering >= 90 % of the years: {members}')
        print(tab.round(3).to_string())
        self.gcb = g
        return tab

    def fig_fire_vs_nee(self, fire, tab):
        g = self.gcb
        yrs = fire.index.values
        med = g['median'].reindex(yrs)
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(1, 2, figsize=(13, 7), gridspec_kw={'width_ratios': [1.6, 1]})
            ax = axs[0]
            ax.bar(yrs, fire.values, color='#D9480F', alpha=0.8, label='GFED5.1 fire C')
            ax.plot(yrs, med - med.mean(), color='#1B7837', lw=3, label='GCB NEE anomaly (median)')
            rest = med - fire.reindex(yrs)
            ax.plot(yrs, rest - rest.mean(), color='#1B7837', lw=2.5, ls='--', label='NEE minus fire, anomaly')
            ax.axhline(0, color='grey', lw=0.8)
            ax.set_ylabel('Tg C per year')
            ax.legend(frameon=False, loc='upper left')
            ax.spines[['top', 'right']].set_visible(False)
            ## 2026-11-27: trends and p values above the panel
            m = tab.set_index('member').loc['median']
            txt = [(f'fire C: {m["fire_trend_TgC_dec"]:+.1f} ({self.p_text(m["fire_p"])}),  '
                    f'{m["fire_share_of_NEE_trend_%"]:.0f}% of the NEE trend', '#D9480F'),
                   (f'NEE median: {m["NEE_trend_TgC_dec"]:+.1f} ({self.p_text(m["NEE_p"])})   NEE minus fire: '
                    f'{m["NEE_minus_fire_trend_TgC_dec"]:+.1f} ({self.p_text(m["NEE_minus_fire_p"])})', '#1B7837'),
                   (f'fire vs NEE: r={m["r"]:.2f} ({self.p_text(m["r_p"])}), partial r ({self.spei_scale})='
                    f'{m[f"partial_r_{self.spei_scale}"]:.2f} ({self.p_text(m[f"partial_r_{self.spei_scale}_p"])})', '#444444')]
            for k, (t, c) in enumerate(txt):
                ax.annotate(t, (0, 1), xycoords='axes fraction', xytext=(0, 4 + 19 * (len(txt) - 1 - k)),
                            textcoords='offset points', fontsize=14, color=c, va='bottom')
            ax.annotate('a', (-0.1, 1), xycoords='axes fraction', xytext=(0, 4 + 19 * len(txt)),
                        textcoords='offset points', fontsize=20, fontweight='bold', va='bottom')
            ax.annotate(f'trends {yrs[0]}-{yrs[-1]} in Tg C per decade', (0.12, 1), xycoords='axes fraction',
                        xytext=(0, 4 + 19 * len(txt)), textcoords='offset points', fontsize=13, color='#666666',
                        va='bottom')
            ax = axs[1]
            d = tab.set_index('member')
            yy = np.arange(len(d))
            ax.barh(yy + 0.2, d['NEE_trend_TgC_dec'], height=0.38, color='#1B7837', label='NEE')
            ax.barh(yy - 0.2, d['NEE_minus_fire_trend_TgC_dec'], height=0.38, color='#A1D99B', label='NEE minus fire')
            for i, (v1, p1, v2, p2) in enumerate(zip(d['NEE_trend_TgC_dec'], d['NEE_p'], d['NEE_minus_fire_trend_TgC_dec'],
                                                     d['NEE_minus_fire_p'])):   ## 2026-11-27: p value of each bar
                ax.text(max(v1, 0) + 1, i + 0.2, self.p_text(p1), va='center', fontsize=12)
                ax.text(max(v2, 0) + 1, i - 0.2, self.p_text(p2), va='center', fontsize=12)
            ax.set_xlim(right=d[['NEE_trend_TgC_dec', 'NEE_minus_fire_trend_TgC_dec']].values.max() * 1.35)
            ax.set_yticks(yy)
            ax.set_yticklabels(d.index)
            ax.axvline(0, color='k', lw=0.8)
            ax.set_xlabel('Trend (Tg C per decade)')
            ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
            ax.spines[['top', 'right']].set_visible(False)
            ax.annotate(f'b   {yrs[0]}-{yrs[-1]}', (-0.1, 1), xycoords='axes fraction', xytext=(0, 4 + 19 * 3),
                        textcoords='offset points', fontsize=20, fontweight='bold', va='bottom')
            plt.tight_layout()
            plt.savefig(self.outdir + 'Fig_GFED_fire_vs_NEE.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Fig_GFED_fire_vs_NEE.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_GFED_fire_vs_NEE')


    def p_text(self, p):
        return 'p<0.001' if p < 0.001 else f'p={p:.3f}' if p < 0.01 else f'p={p:.2f}'


def main():
    GFED_fire().run()


if __name__ == '__main__':
    main()
