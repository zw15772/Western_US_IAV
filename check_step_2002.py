# coding='utf-8'
## 2026-11-30: is the step down of the coupled class in 2002-03 (Slide_Figure4 f, SNU LAI) real, or an artefact of
##   the AVHRR -> MODIS splice in SNU LAI? same class series from data independent of the SNU splice:
##   SNU LAI 1982-2024 (as Slide_Figure4 f), GIMMS LAI4g 1982-2020 (separate AVHRR record, own processing),
##   VODCA CXKu VOD 1988-2021 (microwave, 0.25 deg; every pixel takes the VOD of its 0.25 deg cell)
## classes: decoupled / resistant / coupled of the best-scale decoupling (definition C), from the RF driver table
## each series: area-weighted mean over the pixels of a class, % of each pixel's (cell's) own mean
## output: {R2}\00_overview\slides\check_step_2002\
##   Fig_check_step_2002.png / .pdf   a SNU, b GIMMS, c VOD; shaded = 6 years with the largest severe-drought area
##   class_series_SNU_GIMMS_VOD.csv   the series
##   step_table.csv                   per product x class: mean 1982(88)-1999, mean 2004-end, mean 2000-2001,
##                                    mean 2002-2003, highest value after 2003, wet-year means before / after 2000
from slides import *


class Check_step_2002(Figure4):
    def __init__(self):
        super().__init__()
        self.outdir3 = self.outdir + rf'check_step_2002\\'
        T.mk_dir(self.outdir3, force=True)
        self.vod_cell_csv = self.result2w + rf'04_water_carbon\VODCA_CXKu\VOD_GS_by_year.csv'
        self.vod_lookup = self.result2w + rf'04_water_carbon\VODCA_CXKu\lookup_0.25deg.csv'

    def run(self):
        D = T.load_df(self.drivers_dff)
        D = D[D['class'].isin(list(self.cls_colors))]
        series = {}
        for name, y0, y1 in [('SNU', 1982, 2024), ('GIMMS', 1982, 2020)]:
            obj = Long_LAI_time_series(name, y0, y1)
            df = obj.load()
            yrs = np.arange(y0, y1 + 1)
            df = df[df['pix'].isin(set(D.index))].copy()
            print(name, '| pixels with data:', df['pix'].nunique(), 'of', len(D))
            df['class'] = D['class'].reindex(df['pix'].values).values
            for c in self.cls_colors:
                series[(name, c)] = pd.Series(obj.wmean(df[df['class'] == c], 'growing_LAI_rel', yrs), index=yrs)
        vs = self.vod_by_class(D)
        for c in self.cls_colors:
            series[('VOD', c)] = vs[c]
        tab = pd.DataFrame(series)
        tab.columns = [f'{a}_{b}' for a, b in tab.columns]
        tab.to_csv(self.outdir3 + 'class_series_SNU_GIMMS_VOD.csv')
        severe = self.severe_years()
        self.step_table(series, severe)
        self.figure(series, severe)

    def vod_by_class(self, D):
        ## VOD of the 0.25 deg cell of every pixel, % of the cell mean; area-weighted class means
        vod = pd.read_csv(self.vod_cell_csv)
        look = pd.read_csv(self.vod_lookup)[['r', 'c', 'lat', 'lon']]
        ycols = [c for c in vod.columns if c.isdigit()]
        yrs = np.array([int(c) for c in ycols])
        v = vod[ycols].values.astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            v = (v / np.nanmean(v, axis=1)[:, None] - 1) * 100
        cell = look.merge(pd.concat([vod[['r', 'c']], pd.DataFrame(v, columns=ycols)], axis=1), on=['r', 'c'])
        cell['i'] = np.floor((cell['lat'].values - 25.5) / 0.25).astype(int)
        cell['j'] = np.floor((cell['lon'].values + 125) / 0.25).astype(int)
        cell = cell.drop_duplicates(['i', 'j']).set_index(['i', 'j'])
        pi = np.floor((D['lat'].values - 25.5) / 0.25).astype(int)
        pj = np.floor((D['lon'].values + 125) / 0.25).astype(int)
        key = pd.MultiIndex.from_arrays([pi, pj])
        pv = cell[ycols].reindex(key).values
        w = D['area_weight'].values
        out = {}
        for c in self.cls_colors:
            m = D['class'].values == c
            vals = []
            for k in range(len(ycols)):
                x = pv[m, k]
                ok = np.isfinite(x)
                vals.append(np.sum(x[ok] * w[m][ok]) / np.sum(w[m][ok]) if ok.any() else np.nan)
            out[c] = pd.Series(vals, index=yrs)
        print('VOD | pixels with a cell:', int(np.isfinite(pv[:, 0]).sum()), 'of', len(D))
        return out

    def severe_years(self):
        area = pd.read_csv(self.area_csv)
        area = area[(area['group'] == 'All') & (area['scale'] == 'SPEI12')].set_index('year')
        col = [c for c in area.columns if c.startswith('D2')][0]
        wcol = [c for c in area.columns if c.startswith('W1')][0]
        self.wet = area[wcol].reindex(self.years)
        return area[col].reindex(self.years).nlargest(6).index.values

    def step_table(self, series, severe):
        ## wet years: the 5 years with the largest area of SPEI12 > 1 before and after 2000
        wet_pre = self.wet[self.wet.index < self.split].nlargest(5).index.values
        wet_post = self.wet[self.wet.index >= self.split].nlargest(5).index.values
        rows = []
        for (prod, c), s in series.items():
            s = s.dropna()
            rows.append([prod, c, s[s.index < self.split].mean(), s[(s.index >= 2000) & (s.index <= 2001)].mean(),
                         s[(s.index >= 2002) & (s.index <= 2003)].mean(), s[s.index >= 2004].mean(),
                         s[s.index >= 2004].max(), s.reindex(wet_pre).mean(), s.reindex(wet_post).mean()])
        tab = pd.DataFrame(rows, columns=['product', 'class', 'mean_pre2000', 'mean_2000_01', 'mean_2002_03',
                                          'mean_2004_end', 'max_2004_end', 'wet_years_pre', 'wet_years_post'])
        tab.to_csv(self.outdir3 + 'step_table.csv', index=False)
        print('wet years before / after 2000:', sorted(wet_pre), sorted(wet_post))
        print('severe drought years:', sorted(severe))
        print(tab.round(1).to_string())

    def figure(self, series, severe):
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(3, 1, figsize=(13, 13), sharex=True)
            plt.subplots_adjust(hspace=0.3)
            for ax, (prod, lab) in zip(axs, [('SNU', 'a  SNU LAI (%)'), ('GIMMS', 'b  GIMMS LAI4g (%)'),
                                              ('VOD', 'c  VODCA CXKu VOD (%)')]):
                for y in severe:
                    ax.axvspan(y - 0.5, y + 0.5, color='#F4A259', alpha=0.25, lw=0)
                for c in self.cls_colors:
                    s = series[(prod, c)].dropna()
                    ax.plot(s.index, s.values, color=self.cls_colors[c], lw=2.8, label=c)
                ax.axhline(0, color='grey', lw=0.8)
                ax.axvline(self.split, color='grey', lw=1.2, ls=':')
                ax.set_title(lab, loc='left', fontweight='bold')
                ax.spines[['top', 'right']].set_visible(False)
            axs[0].legend(frameon=False, ncol=3, loc='upper left', fontsize=16)
            axs[-1].set_xlim(self.years[0], self.years[-1])
            plt.savefig(self.outdir3 + 'Fig_check_step_2002.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir3 + 'Fig_check_step_2002.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_check_step_2002')


def main():
    Check_step_2002().run()


if __name__ == '__main__':
    main()
