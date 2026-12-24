# coding='utf-8'
from slides import *
import warnings


class MODIS_Terra_slides(Slide_figure):
    ## PPT figures of the MODIS Terra 2000-2024 analysis (2026-12-15), slide size, large fonts
    ##   time_series                SPEI 1958-2024 and MODIS LAI 2000-2024 time series
    ##   bivariate_megadrought_LAI  megadrought tier x LAI trend map + LAI trend by vegetation group and tier
    ## megadrought: mean SPEI24 2000-2024 < -0.5 (moderate -1 ~ -0.5, severe -1.5 ~ -1, extreme < -1.5)
    ## growing-season window: each pixel's MODIS main-season months (half rule), same months every year (also pre-2000)
    ## input : Result2\01_drought\MODIS_Terra_megadrought\megadrought_SPEI24.df, Result2\02_vegetation\MODIS_Terra_GS\
    ## output: Result2\01_drought\MODIS_Terra_megadrought\Slide_MODIS_*.png / .pdf (+ csv)
    def __init__(self):
        super().__init__()
        self.outdir = this_root + rf'Result2\01_drought\MODIS_Terra_megadrought\\'
        self.gs_dir = this_root + rf'Result2\02_vegetation\MODIS_Terra_GS\\'
        self.md_dff = self.outdir + 'megadrought_SPEI24.df'
        self.groups5 = ['Forest', 'Shrub', 'Grass annual', 'Grass perennial', 'Savanna']
        ## time series
        self.spei_years = np.arange(1958, 2025)
        self.lai_years = np.arange(2000, 2025)
        self.scales = [3, 12, 24, 48]
        self.scale_colors = {3: '#FDB863', 12: '#E08214', 24: '#7F3B08', 48: '#542788'}
        self.group_colors = {'Forest': '#1B5E20', 'Shrub': '#C0892A', 'Grass annual': '#9CCC65',
                             'Grass perennial': '#558B2F', 'Savanna': '#8D6E63'}
        ## bivariate map
        self.md_tiers = ['Moderate', 'Severe', 'Extreme']
        self.lai_classes = ['Sig. browning', 'Non-sig.', 'Sig. greening']
        self.lai_show = ['Browning', 'n.s.', 'Greening']
        self.biv_colors = [['#F4A582', '#D6604D', '#8B1A1A'],
                           ['#F6EBD3', '#E3C998', '#C49A55'],
                           ['#92C5DE', '#4393C3', '#1F4E79']]
        self.cls_colors = {'Sig. browning': '#B2182B', 'Non-sig.': '#E3C998', 'Sig. greening': '#2166AC'}
        ## 2026-12-16: long LAI records for time_series_long (monthly dic, first year, last year)
        self.lai_long_dic = {'SNU': (data_root + rf'SNU_LAI\dic\\', 1982, 2024),
                             'GIMMS': (data_root + rf'GIMMS4g\dic\\', 1982, 2020),
                             'GLOBMAP': (data_root + rf'GLOBMAP\dic\\', 1982, 2023)}
        self.lai_datasets = ['SNU', 'GIMMS', 'GLOBMAP', 'MODIS']
        self.lai_colors = {'SNU': '#2E7D32', 'GIMMS': '#86B47F', 'GLOBMAP': '#4DB6AC', 'MODIS': '#1F4E79',
                           'SIF': '#D95F02', 'VOD': '#7570B3'}   ## 2026-12-17: + SIF, VOD
        self.lai_lw = {'SNU': 3.0, 'GIMMS': 1.4, 'GLOBMAP': 1.4, 'MODIS': 3.0, 'SIF': 2.6, 'VOD': 2.6}
        ## 2026-12-20 (Wen): Figure 1 e, f = SIF (LHSIF, GOME-2B, GOME-2C), g, h = VOD (VODCA, LPDR); display names
        self.lai_colors.update({'GOME-2B': '#B23A7A', 'GOME-2C': '#E6A1C6', 'LPDR': '#1B9E77'})
        self.lai_lw.update({'GOME-2B': 2.4, 'GOME-2C': 2.2, 'LPDR': 2.4})
        self.lai_label = {'SIF': 'LHSIF', 'VOD': 'VODCA'}
        self.lai_ls = {'GOME-2C': '--'}
        ## 2026-12-17: SIF and VOD for time_series_long
        self.sif_dic_dir = data_root + rf'LHSIF\dic\\'
        self.sif_years = (1996, 2024)
        self.vod_tif_dir = data_root + rf'VODCA_v2\VODCA_CXKu\CXKu_monthly_tif\VOD\\'   ## grid + month order of the dic
        self.vod_dic_dir = data_root + rf'VODCA_v2\VODCA_CXKu\dic\\'
        self.vod_years = (1988, 2021)
        pass

    def run(self):
        # self.time_series()   ## (done) 2026-12-15: + panel b, SPEI trend 2000-2024 per scale
        # self.bivariate_megadrought_LAI()   ## (done) 2026-12-15
        # self.bivariate_bestscale_SPEI_LAI()   ## (done) 2026-12-16: 'Weak change', a map + b LAI response per SPEI trend class, SPEI class bars -> SI
        # self.bivariate_severity_SPEItrend()   ## (done) 2026-12-16: megadrought severity x best-scale SPEI trend
        # self.severity_SPEItrend_LAI_response()   ## (done) 2026-12-16: greening / browning fraction per severity x SPEI trend
        # self.lai_spei_overview()   ## (done) 2026-12-18: Figure 2 relaid out (a, b / c, d bars / e, f); 2026-12-17: Figure 2 (+ paper PDF Fig2_LAI_SPEI_overview.pdf); a severity, b SPEI trend, c LAI trend maps + d/e greening / browning matrices
        # self.fig4_cover_trends()   ## (done, replaced by fig4_composition) 2026-12-23: Fig. 4, RAP cover trends 2000-2024 (run MODIS_Terra_fig5.py cover_trends first)
        # self.fig4_cover_trends(thr=0.5)   ## (done, replaced by fig4_composition) 2026-12-23: SI, threshold 0.5 % cover per decade
        # self.fig4_cover_trends(thr=2.0)   ## (done, replaced by fig4_composition) 2026-12-23: SI, threshold 2 % cover per decade
        self.fig3_cover_change()   ## 2026-12-24: new Fig. 3 (run MODIS_Terra_fig5.py cover_vs_within first)
        self.fig4_composition()   ## 2026-12-24: new Fig. 4 (run MODIS_Terra_fig5.py cover_vs_within first)
        self.fig4_composition(thr=0.5)   ## 2026-12-24: SI
        self.fig4_composition(thr=2.0)   ## 2026-12-24: SI
        self.fig_composition_by_type_SI()   ## 2026-12-24: SI, Fig. 4d for each vegetation type
        self.fig_browning_cover_SI()   ## 2026-12-24: SI, cover change of browning pixels (run MODIS_Terra_fig5.py cover_trends_browning first)
        # self.fig4_reorganization()   ## (done) 2026-12-23: SI, the same vs 1986-1999 (was Fig. 4 on 2026-12-22)
        # self.fig4_reorganization('early')   ## (done) 2026-12-23: SI, vs 2000-2004
        # self.time_series_long('megadrought')   ## (done) 2026-12-25 (Wen): SI, megadrought region only (the former Fig. 1)
        # self.time_series_long()   ## (done) 2026-12-25 (Wen): Fig. 1 over the whole study area; run last, so the trend csvs are Fig. 1's
        ## 2026-12-23: redraw (paper figure standard); 2026-12-20: Figure 1, e SIF (LHSIF, GOME-2B, GOME-2C); f VOD (VODCA, LPDR)
        # self.fig_sif_check_lpdr()   ## (done) 2026-12-23: redraw; 2026-12-20 (SI): + GOME-2B / 2C SIF check of the LHSIF drop
        # self.fig5()   ## 2026-12-19: Fig. 5, greening pixels (a cover share, b cover heatmap, c initial / net cover change, d trajectory classes)
        # self.fig_cover_timeseries_SI()   ## (done) 2026-12-23: redraw; 2026-12-20: SI, RAP cover anomaly time series (former Fig. 5c)
        # self.fig_trajectory_SI()   ## (done) 2026-12-23: redraw; 2026-12-20: SI, trajectory classes for delta 0.25 / 0.5 / 1 SD, greening vs all pixels
        # self.fig_trajectory_heatmap_SI()   ## (done) 2026-12-23: redraw; 2026-12-20: SI, trajectory heat maps (LAI vs cover), formerly Fig. 5d
        # self.fig_lai_products_SI()   ## (done) 2026-12-23: redraw; 2026-12-20: SI, LAI changes of SNU / GLOBMAP / GIMMS, common windows
        # self.fig_greening_attribution()   ## 2026-12-19: greening attribution (run MODIS_Terra_fig5.py first)
        # self.lai_spei_overview()   ## (done) 2026-12-23: redraw; 2026-12-19: Fig. 2, area % as bar charts inside the maps (no % in the legends)
        # self.fig_gs_timing_SI()   ## (done) 2026-12-23: Fig. S1, growing-season start / end month (paper figure standard)
        # self.lai_spei_overview(sig=True)   ## (done) 2026-12-23: redraw; 2026-12-19: SI version, classes by significance (p < 0.05)
        # self.fig5_mechanisms_SI()   ## 2026-12-18: 3 x 2 version (expected vs observed ... attribution), on hold, how grasslands / shrublands kept leaf area; run MODIS_Terra_fig5.py first
        pass

    def time_series(self):
        ## a growing-season SPEI 1958-2024 (SPEI03 / 12 / 48 thin, SPEI24 bold, SPEI24 means 1958-1999 and 2000-2024,
        ##   Welch t test); b MODIS LAI 2000-2024, % of each pixel mean, all pixels, Sen + MK (2026-12-15: no
        ##   vegetation groups; b under a, only 2000-2024, its x axis lined up with the years of a)
        ## 2026-12-15: three panels: a SPEI time series; b SPEI trend 2000-2024 per scale (Sen per decade, Hamed-Rao
        ##   p, bottom left under the pre-2000 years of a); c MODIS LAI (bottom right, lined up with 2000-2024 of a)
        d = T.load_df(self.md_dff)
        sp = self.spei_series(d)
        lai = self.lai_series(d)
        rows = []
        for c in sp.columns:
            a, b = sp.loc[1958:1999, c], sp.loc[2000:2024, c]
            p = stats.ttest_ind(a, b, equal_var=False, nan_policy='omit').pvalue   ## SPEI48 starts 1961
            rows.append([c, 'mean 1958-1999', a.mean(), np.nan])
            rows.append([c, 'mean 2000-2024', b.mean(), p])
        for c in lai.columns:
            s, p = self.sen_mk(lai[c])
            rows.append([f'LAI {c}', 'Sen slope 2000-2024 (% / yr)', s, p])
        tab = pd.DataFrame(rows, columns=['series', 'stat', 'value', 'p_value'])
        tab.to_csv(self.outdir + 'Slide_MODIS_time_series_trends.csv', index=False)
        print(tab.round(4).to_string())
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(2, 1, figsize=self.figsize,
                                    gridspec_kw={'height_ratios': [1, 1], 'hspace': 0.5})
            ## a: SPEI
            ax = axs[0]
            ax.axhline(0, color='grey', lw=0.8)
            for sc in self.scales:
                c = f'SPEI{sc:02d}'
                ax.plot(sp.index, sp[c], color=self.scale_colors[sc], lw=3.2 if sc == 24 else 1.4,
                        label=f'SPEI{sc}', zorder=3 if sc == 24 else 2)
            m1, m2 = sp.loc[1958:1999, 'SPEI24'].mean(), sp.loc[2000:2024, 'SPEI24'].mean()
            p = tab[(tab['series'] == 'SPEI24') & (tab['stat'] == 'mean 2000-2024')]['p_value'].values[0]
            ## 2026-12-15: no dashed period-mean lines (means in Slide_MODIS_time_series_trends.csv)
            ax.axvline(1999.5, color='grey', ls=':', lw=1.5)
            ## 2026-12-15: no text line above a (period means and p in Slide_MODIS_time_series_trends.csv)
            ax.set_ylabel('SPEI')
            ax.legend(loc='upper left', ncol=4, frameon=False, fontsize=self.map_fs)
            ax.spines[['top', 'right']].set_visible(False)
            self.letter(ax, 'a', n_lines=0)
            ## b: LAI
            ax = axs[1]
            ax.axhline(0, color='grey', lw=0.8)
            ax.plot(lai.index, lai['All'], color='#2E7D32', lw=3.2, zorder=3)
            s, p = self.sen_mk(lai['All'])
            x = lai.index.values.astype(float)
            ic = np.nanmedian(lai['All'].values - s * x)
            ax.plot(x, s * x + ic, color='#2E7D32', lw=2, ls='--')
            ax.text(0.0, 1.03, f'MODIS LAI: {s:+.2f} %/yr ({self.p_text(p)})',
                    transform=ax.transAxes, fontsize=self.trend_fs, va='bottom')
            ax.set_ylabel('LAI relative\nchange (%)', fontsize=self.map_fs + 2)   ## (LAI - 2000-2024 mean) / 2000-2024 mean x 100, per pixel
            ax.set_xlim(1999, 2025)
            ax.set_xticks([2000, 2010, 2020])
            ## line b up with the same years of a
            x0, x1 = 1957, 2025
            axs[0].set_xlim(x0, x1)
            pa, pb = axs[0].get_position(), ax.get_position()
            left = pa.x0 + (1999 - x0) / (x1 - x0) * pa.width
            ax.set_position([left, pb.y0, (2025 - 1999) / (x1 - x0) * pa.width, pb.height])
            ax.spines[['top', 'right']].set_visible(False)
            self.letter(ax, 'c', n_lines=0)
            ## b: SPEI trend 2000-2024 per scale, bottom left
            tr, p_use = self.spei_trend_table(sp)
            ax_b = fig.add_axes([pa.x0, pb.y0, left - 0.16 - pa.x0, pb.height])
            self.draw_trend_bars(ax_b, tr, p_use)
            self.letter(ax_b, 'b', n_lines=0)
            plt.savefig(self.outdir + 'Slide_MODIS_time_series.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Slide_MODIS_time_series.pdf', bbox_inches='tight')
            plt.close()
        print('saved Slide_MODIS_time_series')


    def bivariate_megadrought_LAI(self):
        ## a bivariate map: megadrought tier (mean SPEI24 2000-2024) x LAI trend class (Sen + MK p < 0.05), 3 x 3
        ##   legend under the map with the area % of the megadrought region, not megadrought hatched;
        ## b area % of sig. browning / non-sig. / sig. greening per vegetation group and tier

        import cartopy.crs as ccrs
        from matplotlib.colors import ListedColormap, BoundaryNorm
        import matplotlib.patches as mpatches
        d = T.load_df(self.md_dff)
        md = d[d['megadrought']]
        code = np.full(len(md), np.nan)
        flat_colors, area = [], []
        w_md = md['area_weight'].sum()
        for i, c in enumerate(self.lai_classes):
            for j, t in enumerate(self.md_tiers):
                m = ((md['LAI_class'] == c) & (md['tier'] == t)).values
                code[m] = len(flat_colors)
                flat_colors.append(self.biv_colors[i][j])
                area.append(md['area_weight'].values[m].sum() / w_md * 100)
        not_md = np.where(~d['megadrought'].values, 1., np.nan)
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=self.figsize)
            gsp = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.3)
            ## a: bivariate map
            ax = fig.add_subplot(gsp[0], projection=ccrs.PlateCarree())
            arr_nm = self.pix_map(d.assign(nm=not_md), 'nm')
            ax.imshow(arr_nm, cmap=ListedColormap(['#F2F2F2']), extent=self.extent, transform=ccrs.PlateCarree(),
                      interpolation='nearest')
            lon = np.linspace(self.extent[0] + 0.025, self.extent[1] - 0.025, 449)
            lat = np.linspace(self.extent[3] - 0.025, self.extent[2] + 0.025, 468)
            ax.contourf(lon, lat, np.nan_to_num(arr_nm), levels=[0.5, 1.5], colors='none', hatches=['//////'],
                        transform=ccrs.PlateCarree())
            ax.imshow(self.pix_map(md.assign(code=code), 'code'), cmap=ListedColormap(flat_colors),
                      norm=BoundaryNorm(np.arange(-0.5, 9), 9), extent=self.extent, transform=ccrs.PlateCarree(),
                      interpolation='nearest')
            self.map_axes(ax, '', 'a')   ## 2026-12-15: no panel titles (slide title says it)
            ## legend: 3 x 3 squares with the area % of the megadrought region, under the map
            lg = ax.inset_axes([0.3, -0.58, 0.24, 0.38])
            for i in range(3):
                for j in range(3):
                    lg.add_patch(plt.Rectangle((j, i), 1, 1, color=self.biv_colors[i][j], ec='white', lw=1))
                    lg.text(j + 0.5, i + 0.5, f'{area[i * 3 + j]:.0f}', ha='center', va='center',
                            fontsize=self.map_fs - 3, color='white' if j == 2 and i != 1 else 'black')
            lg.set_xlim(0, 3)
            lg.set_ylim(0, 3)
            lg.set_aspect('equal')
            lg.set_xticks([0.5, 1.5, 2.5])
            lg.set_xticklabels(['Mod.', 'Sev.', 'Ext.'], fontsize=self.map_fs - 4)
            lg.set_yticks([0.5, 1.5, 2.5])
            lg.set_yticklabels(self.lai_show, fontsize=self.map_fs - 4)
            lg.set_xlabel('drier →', fontsize=self.map_fs - 4, labelpad=1)
            lg.tick_params(length=0, pad=2)
            for s in lg.spines.values():
                s.set_visible(False)
            lg.set_title('% of megadrought area', fontsize=self.map_fs - 3, pad=3)
            lg.patch.set_alpha(0)
            lg.add_patch(plt.Rectangle((3.6, 1.1), 0.8, 0.8, facecolor='#F2F2F2', hatch='//////', ec='k', lw=0.5,
                                       clip_on=False))
            lg.text(4.6, 1.5, 'not megadrought\n(SPEI24 ≥ −0.5)', va='center', fontsize=self.map_fs - 3)
            ## b: per vegetation group and tier
            ax = fig.add_subplot(gsp[1])
            s_list, labels, y, ticks_g, yy0 = [], [], [], [], 0.
            for g in self.groups5:
                ys = []
                for t in self.md_tiers:
                    s_list.append(md[(md['group5'] == g) & (md['tier'] == t)])
                    labels.append(t[:3] + '.')
                    y.append(-yy0)
                    ys.append(-yy0)
                    yy0 += 1
                ticks_g.append((g, ys[0] + 0.8))
                yy0 += 1.1
            y = np.array(y)
            left = np.zeros(len(y))
            for c in self.lai_classes:
                v = np.array([self.area_pct(s, c) for s in s_list])
                ax.barh(y, v, left=left, color=self.cls_colors[c], height=0.8, edgecolor='white', linewidth=0.5,
                        label=c)
                for yy, l0, vv in zip(y, left, v):
                    if vv >= 12:
                        ax.text(l0 + vv / 2, yy, f'{vv:.0f}', ha='center', va='center', fontsize=self.map_fs - 3,
                                color='white' if c != 'Non-sig.' else 'black')
                left += np.nan_to_num(v)
            for g, yg in ticks_g:
                ax.text(0, yg, g, ha='left', va='center', fontsize=self.map_fs, fontweight='bold')
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=self.map_fs - 3)
            ax.set_ylim(y.min() - 0.6, ticks_g[0][1] + 0.6)
            ax.set_xlim(0, 100)
            ax.set_xlabel('Area (%)', fontsize=self.map_fs + 1)
            ax.tick_params(axis='x', labelsize=self.map_fs)
            ax.spines[['top', 'right']].set_visible(False)
            ax.text(-0.17, 1.02, 'b', transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom')
            ax.legend(handles=[mpatches.Patch(color=self.cls_colors[c], label=c) for c in self.lai_classes],
                      loc='upper center', bbox_to_anchor=(0.45, -0.13), ncol=3, frameon=False,
                      fontsize=self.map_fs - 2, handlelength=1.2, columnspacing=0.8)
            plt.savefig(self.outdir + 'Slide_MODIS_bivariate_megadrought_LAI.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Slide_MODIS_bivariate_megadrought_LAI.pdf', bbox_inches='tight')
            plt.close()
        print('saved Slide_MODIS_bivariate_megadrought_LAI')


    def bivariate_bestscale_SPEI_LAI(self):
        ## 2026-12-16: a bivariate map of the 2000-2024 trend of each pixel's best-scale GS SPEI (Sen per decade,
        ##   classes with fixed thresholds: drying < -0.1, stable -0.1 ~ 0.1, wetting > 0.1; not significance, since
        ##   ~92% of the area has no significant best-scale trend) x LAI trend class (Sen + MK p < 0.05), 3 x 3 legend
        ##   under the map with the area % of the megadrought region; hatched: not megadrought or no positive r
        ## b area % of drying / weak change / wetting best-scale SPEI per vegetation group, with the area-weighted
        ##   mean trend: only forests (long best scales) were mostly drying (2026-12-16: moved to the SI figure)
        ## 2026-12-16: 'Stable' renamed 'Weak change' (|trend| <= 0.1 / decade); + b (first c) LAI response within each SPEI
        ##   trend class per vegetation group (as Fig. 2b): P(LAI class | SPEI class) = area of (LAI class and SPEI
        ##   class) / area of the SPEI class, within the group -> bestscale_LAI_given_SPEI_by_group.csv
        ## input : Result2\03_response\MODIS_Terra_best_scale\best_scale_MODIS_Terra_16scales.df (best scale),
        ##         GS_MODIS_Terra.df (GS SPEI), megadrought_SPEI24.df
        ## output: Slide_MODIS_bivariate_bestscale_SPEI_LAI.png / .pdf, bestscale_SPEI_trend.df,
        ##         bestscale_SPEI_trend_by_group.csv
        import cartopy.crs as ccrs
        from matplotlib.colors import ListedColormap, BoundaryNorm
        import matplotlib.patches as mpatches
        thr = 0.1
        spei_classes = ['Wetting', 'Weak change', 'Drying']
        spei_colors = {'Wetting': '#35978F', 'Weak change': '#E3C998', 'Drying': '#8C510A'}
        ## 2026-12-16: own palette, different from the megadrought slide (Fig. 2): hue = LAI class (purple browning,
        ##   grey n.s., green greening), lightness = best-scale SPEI trend (wet light -> dry dark); c uses the middle tones
        biv = [['#DADAEB', '#9E9AC8', '#54278F'],
               ['#F2F0EA', '#D9D4C7', '#A8A08C'],
               ['#C7E9C0', '#74C476', '#238B45']]
        cls_c = {'Sig. browning': '#7B6FB5', 'Non-sig.': '#D9D4C7', 'Sig. greening': '#41AB5D'}
        d = T.load_df(self.md_dff)
        outf = self.outdir + 'bestscale_SPEI_trend.df'
        if os.path.isfile(outf):
            bt = T.load_df(outf)
        else:
            bs = T.load_df(this_root + rf'Result2\03_response\MODIS_Terra_best_scale\best_scale_MODIS_Terra_16scales.df')
            df = T.load_df(self.gs_dir + 'GS_MODIS_Terra.df')
            years = np.arange(2000, 2025)
            rows = []
            spei_dic = {}
            for sc in sorted(set(bs['best_scale']) - {'no positive r'}):
                spei_dic[sc] = df.pivot_table(index='pix', columns='year', values=f'GS_{sc}').reindex(columns=years)
            for pix, sc in tqdm(zip(bs.index, bs['best_scale']), total=len(bs), desc='best-scale SPEI trend'):
                if sc == 'no positive r' or pix not in spei_dic[sc].index:
                    rows.append([np.nan, np.nan])
                    continue
                y = spei_dic[sc].loc[[pix]].values[0]
                ok = np.isfinite(y)
                if ok.sum() < 15:
                    rows.append([np.nan, np.nan])
                    continue
                rows.append([stats.theilslopes(y[ok], years[ok])[0] * 10, stats.kendalltau(years[ok], y[ok]).pvalue])
            bt = pd.DataFrame(rows, index=bs.index, columns=['spei_trend', 'spei_p'])
            bt['best_scale'] = bs['best_scale']
            T.save_df(bt, outf)
        d = d.join(bt, how='left')
        d['SPEI_class'] = ''
        d.loc[d['spei_trend'] < -thr, 'SPEI_class'] = 'Drying'
        d.loc[(d['spei_trend'] >= -thr) & (d['spei_trend'] <= thr), 'SPEI_class'] = 'Weak change'
        d.loc[d['spei_trend'] > thr, 'SPEI_class'] = 'Wetting'
        use = d['megadrought'] & (d['SPEI_class'] != '')
        md = d[use]
        code = np.full(len(md), np.nan)
        flat_colors, area = [], []
        w_md = md['area_weight'].sum()
        for i, c in enumerate(self.lai_classes):
            for j, t in enumerate(spei_classes):
                m = ((md['LAI_class'] == c) & (md['SPEI_class'] == t)).values
                code[m] = len(flat_colors)
                flat_colors.append(biv[i][j])
                area.append(md['area_weight'].values[m].sum() / w_md * 100)
        rows = []
        for g in ['All'] + self.groups5:
            s = md if g == 'All' else md[md['group5'] == g]
            w = s['area_weight'].values
            r = {'group': g, 'n_pix': len(s), 'mean_trend_per_decade': np.sum(s['spei_trend'].values * w) / np.sum(w)}
            for c in spei_classes:
                r[c + '_%'] = np.sum(w[(s['SPEI_class'] == c).values]) / np.sum(w) * 100
            rows.append(r)
        tab = pd.DataFrame(rows)
        tab.to_csv(self.outdir + 'bestscale_SPEI_trend_by_group.csv', index=False)
        print(tab.round(2).to_string())
        ## c: LAI class shares within each SPEI trend class (denominator = area of the SPEI class in the group)
        rows = []
        for g in ['All'] + self.groups5:
            for t in ['Drying', 'Weak change', 'Wetting']:
                s_ = md[(md['SPEI_class'] == t) & ((md['group5'] == g) if g != 'All' else True)]
                r = {'group': g, 'SPEI_class': t, 'n_pix': len(s_)}
                for c in self.lai_classes:
                    r[c + '_%'] = self.area_pct(s_, c)
                rows.append(r)
        cond = pd.DataFrame(rows)
        cond.to_csv(self.outdir + 'bestscale_LAI_given_SPEI_by_group.csv', index=False)
        print(cond.round(1).to_string())
        hatch = np.where(~use.values, 1., np.nan)
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=self.figsize)
            gsp = fig.add_gridspec(1, 2, width_ratios=[1.3, 0.9], wspace=0.45)
            ## a: bivariate map
            ax = fig.add_subplot(gsp[0], projection=ccrs.PlateCarree())
            arr_h = self.pix_map(d.assign(h=hatch), 'h')
            ax.imshow(arr_h, cmap=ListedColormap(['#F2F2F2']), extent=self.extent, transform=ccrs.PlateCarree(),
                      interpolation='nearest')
            lon = np.linspace(self.extent[0] + 0.025, self.extent[1] - 0.025, 449)
            lat = np.linspace(self.extent[3] - 0.025, self.extent[2] + 0.025, 468)
            ax.contourf(lon, lat, np.nan_to_num(arr_h), levels=[0.5, 1.5], colors='none', hatches=['//////'],
                        transform=ccrs.PlateCarree())
            ax.imshow(self.pix_map(md.assign(code=code), 'code'), cmap=ListedColormap(flat_colors),
                      norm=BoundaryNorm(np.arange(-0.5, 9), 9), extent=self.extent, transform=ccrs.PlateCarree(),
                      interpolation='nearest')
            self.map_axes(ax, '', 'a')
            lg = ax.inset_axes([0.3, -0.58, 0.24, 0.38])
            for i in range(3):
                for j in range(3):
                    lg.add_patch(plt.Rectangle((j, i), 1, 1, color=biv[i][j], ec='white', lw=1))
                    lg.text(j + 0.5, i + 0.5, f'{area[i * 3 + j]:.0f}', ha='center', va='center',
                            fontsize=self.map_fs - 3, color='white' if j == 2 and i != 1 else 'black')
            lg.set_xlim(0, 3)
            lg.set_ylim(0, 3)
            lg.set_aspect('equal')
            lg.set_xticks([0.5, 1.5, 2.5])
            lg.set_xticklabels(['Wet', 'Weak', 'Dry'], fontsize=self.map_fs - 5)
            lg.set_yticks([0.5, 1.5, 2.5])
            lg.set_yticklabels(self.lai_show, fontsize=self.map_fs - 4)
            lg.set_xlabel('best-scale SPEI trend', fontsize=self.map_fs - 4, labelpad=1)
            lg.tick_params(length=0, pad=2)
            for sp_ in lg.spines.values():
                sp_.set_visible(False)
            lg.set_title('% of megadrought area', fontsize=self.map_fs - 3, pad=3)
            lg.patch.set_alpha(0)
            lg.add_patch(plt.Rectangle((3.6, 1.1), 0.8, 0.8, facecolor='#F2F2F2', hatch='//////', ec='k', lw=0.5,
                                       clip_on=False))
            lg.text(4.6, 1.5, 'not megadrought\nor r \u2264 0', va='center', fontsize=self.map_fs - 3)
            ## b (2026-12-16: was c): LAI response within each SPEI trend class, per vegetation group (as Fig. 2b)
            ax = fig.add_subplot(gsp[1])
            y, labels, ticks_g, yy0, vals = [], [], [], 0., []
            for g in self.groups5:
                ys = []
                for t, lab in [('Wetting', 'Wet.'), ('Weak change', 'Weak'), ('Drying', 'Dry.')]:
                    r = cond[(cond['group'] == g) & (cond['SPEI_class'] == t)].iloc[0]
                    vals.append([r[c + '_%'] for c in self.lai_classes])
                    labels.append(lab)
                    y.append(-yy0)
                    ys.append(-yy0)
                    yy0 += 1
                ticks_g.append((g, ys[0] + 1.0))
                yy0 += 1.5
            y = np.array(y)
            vals = np.array(vals)
            left = np.zeros(len(y))
            for k, c in enumerate(self.lai_classes):
                v = vals[:, k]
                ax.barh(y, v, left=left, color=cls_c[c], height=0.8, edgecolor='white', linewidth=0.5)
                for yy, l0, vv in zip(y, left, v):
                    if vv >= 12:
                        ax.text(l0 + vv / 2, yy, f'{vv:.0f}', ha='center', va='center', fontsize=self.map_fs - 4,
                                color='white' if c != 'Non-sig.' else 'black')
                left += np.nan_to_num(v)
            for g, yg in ticks_g:
                ax.text(0, yg, g, ha='left', va='center', fontsize=self.map_fs - 1, fontweight='bold')
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=self.map_fs - 4)
            ax.set_ylim(y.min() - 0.6, ticks_g[0][1] + 0.5)
            ax.set_xlim(0, 100)
            ax.set_xlabel('Area within SPEI class (%)', fontsize=self.map_fs)
            ax.tick_params(axis='x', labelsize=self.map_fs - 1)
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(handles=[mpatches.Patch(color=cls_c[c], label=n) for c, n in
                               zip(self.lai_classes, ['Browning', 'n.s.', 'Greening'])],
                      loc='upper center', bbox_to_anchor=(0.45, -0.14), ncol=3, frameon=False,
                      fontsize=self.map_fs - 2, handlelength=1.2, columnspacing=0.8)
            ax.text(-0.3, 1.02, 'b', transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom')
            plt.savefig(self.outdir + 'Slide_MODIS_bivariate_bestscale_SPEI_LAI.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Slide_MODIS_bivariate_bestscale_SPEI_LAI.pdf', bbox_inches='tight')
            plt.close()
        print('saved Slide_MODIS_bivariate_bestscale_SPEI_LAI')
        ## 2026-12-16: SI figure: area % of drying / weak change / wetting best-scale SPEI per vegetation group
        ##   (the former panel b) -> Fig_SI_bestscale_SPEI_trend_by_group.png / .pdf
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(self.figsize[0] * 0.6, self.figsize[1]))
            gsp = [None, fig.add_gridspec(1, 1)[0]]
            ## b: best-scale SPEI trend classes per vegetation group
            ax = fig.add_subplot(gsp[1])
            t = tab.set_index('group').reindex(self.groups5)
            y = np.arange(len(t))[::-1]
            left = np.zeros(len(t))
            for c in ['Drying', 'Weak change', 'Wetting']:
                v = t[c + '_%'].values
                ax.barh(y, v, left=left, color=spei_colors[c], height=0.7, edgecolor='white', linewidth=0.5, label=c)
                for yy, l0, vv in zip(y, left, v):
                    if vv >= 10:
                        ax.text(l0 + vv / 2, yy, f'{vv:.0f}', ha='center', va='center', fontsize=self.map_fs - 2,
                                color='white' if c != 'Weak change' else 'black')
                left += v
            for yy, m_ in zip(y, t['mean_trend_per_decade'].values):
                ax.text(102, yy, f'{m_:+.2f}', va='center', fontsize=self.map_fs - 1)
            ax.text(102, y[0] + 0.5, 'Mean\n/decade', va='bottom', fontsize=self.map_fs - 3)
            ax.set_yticks(y)
            ax.set_yticklabels(self.groups5, fontsize=self.map_fs)
            ax.set_xlim(0, 100)
            ax.set_xlabel('Area (%)', fontsize=self.map_fs + 1)
            ax.spines[['top', 'right']].set_visible(False)
            ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.14), ncol=3, frameon=False,
                      fontsize=self.map_fs - 2, handlelength=1.2, columnspacing=0.8)
            self.min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + 'Fig_SI_bestscale_SPEI_trend_by_group.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Fig_SI_bestscale_SPEI_trend_by_group.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_SI_bestscale_SPEI_trend_by_group')

    def bivariate_severity_SPEItrend(self):
        ## 2026-12-16: megadrought severity (tier of mean SPEI24 2000-2024: moderate / severe / extreme) x best-scale
        ##   SPEI trend 2000-2024 (wetting > 0.1, weak change, drying < -0.1 per decade), megadrought pixels with a
        ##   best-scale trend; hatched: not megadrought or no positive r
        ## a bivariate map, 3 x 3 legend with the % of the megadrought area
        ## b one 3 x 3 matrix per vegetation group (and all): % of the group's megadrought area in each combination
        ## input : megadrought_SPEI24.df, bestscale_SPEI_trend.df (from bivariate_bestscale_SPEI_LAI)
        ## output: Slide_MODIS_bivariate_severity_SPEItrend.png / .pdf, severity_SPEItrend_by_group.csv
        import cartopy.crs as ccrs
        from matplotlib.colors import ListedColormap, BoundaryNorm
        thr = 0.1
        tiers = self.md_tiers   ## Moderate, Severe, Extreme
        trends = ['Wetting', 'Weak change', 'Drying']
        ## hue = trend (teal wet -> brown dry), darkness = severity
        biv = [['#C2E3DF', '#EFE6D2', '#E3C48F'],
               ['#7FBFB6', '#D8C29A', '#C98F45'],
               ['#3B8E85', '#A88A5E', '#7F4A12']]
        d = T.load_df(self.md_dff).join(T.load_df(self.outdir + 'bestscale_SPEI_trend.df'), how='left')
        d['SPEI_class'] = ''
        d.loc[d['spei_trend'] < -thr, 'SPEI_class'] = 'Drying'
        d.loc[(d['spei_trend'] >= -thr) & (d['spei_trend'] <= thr), 'SPEI_class'] = 'Weak change'
        d.loc[d['spei_trend'] > thr, 'SPEI_class'] = 'Wetting'
        use = d['megadrought'] & (d['SPEI_class'] != '')
        md = d[use]
        code = np.full(len(md), np.nan)
        flat_colors = []
        for i, t in enumerate(tiers):
            for j, c in enumerate(trends):
                m = ((md['tier'] == t) & (md['SPEI_class'] == c)).values
                code[m] = len(flat_colors)
                flat_colors.append(biv[i][j])
        rows = []
        mats = {}
        for g in ['All'] + self.groups5:
            s_ = md if g == 'All' else md[md['group5'] == g]
            w_all = s_['area_weight'].sum()
            M = np.zeros((3, 3))
            for i, t in enumerate(tiers):
                for j, c in enumerate(trends):
                    a = s_['area_weight'].values[((s_['tier'] == t) & (s_['SPEI_class'] == c)).values].sum()
                    M[i, j] = a / w_all * 100
                    rows.append({'group': g, 'tier': t, 'SPEI_class': c, 'area_%_of_group': M[i, j]})
            mats[g] = M
        tab = pd.DataFrame(rows)
        tab.to_csv(self.outdir + 'severity_SPEItrend_by_group.csv', index=False)
        print(tab.pivot_table(index=['group', 'tier'], columns='SPEI_class', values='area_%_of_group',
                              sort=False).round(1).to_string())
        hatch = np.where(~use.values, 1., np.nan)
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=self.figsize)
            gsp = fig.add_gridspec(1, 2, width_ratios=[1.3, 1.0], wspace=0.25)
            ## a map
            ax = fig.add_subplot(gsp[0], projection=ccrs.PlateCarree())
            arr_h = self.pix_map(d.assign(h=hatch), 'h')
            ax.imshow(arr_h, cmap=ListedColormap(['#F2F2F2']), extent=self.extent, transform=ccrs.PlateCarree(),
                      interpolation='nearest')
            lon = np.linspace(self.extent[0] + 0.025, self.extent[1] - 0.025, 449)
            lat = np.linspace(self.extent[3] - 0.025, self.extent[2] + 0.025, 468)
            ax.contourf(lon, lat, np.nan_to_num(arr_h), levels=[0.5, 1.5], colors='none', hatches=['//////'],
                        transform=ccrs.PlateCarree())
            ax.imshow(self.pix_map(md.assign(code=code), 'code'), cmap=ListedColormap(flat_colors),
                      norm=BoundaryNorm(np.arange(-0.5, 9), 9), extent=self.extent, transform=ccrs.PlateCarree(),
                      interpolation='nearest')
            self.map_axes(ax, '', 'a')
            lg = ax.inset_axes([0.3, -0.58, 0.24, 0.38])
            self.matrix_cells(lg, mats['All'], biv, self.map_fs - 3)
            lg.set_xticks([0.5, 1.5, 2.5])
            lg.set_xticklabels(['Wet', 'Weak', 'Dry'], fontsize=self.map_fs - 5)
            lg.set_yticks([0.5, 1.5, 2.5])
            lg.set_yticklabels(['Mod.', 'Sev.', 'Ext.'], fontsize=self.map_fs - 4)
            lg.set_xlabel('best-scale SPEI trend', fontsize=self.map_fs - 4, labelpad=1)
            lg.set_title('% of megadrought area', fontsize=self.map_fs - 3, pad=3)
            lg.add_patch(plt.Rectangle((3.6, 1.1), 0.8, 0.8, facecolor='#F2F2F2', hatch='//////', ec='k', lw=0.5,
                                       clip_on=False))
            lg.text(4.6, 1.5, 'not megadrought\nor r \u2264 0', va='center', fontsize=self.map_fs - 3)
            ## b one matrix per vegetation group
            sub = gsp[1].subgridspec(3, 3, wspace=0.35, hspace=0.3, height_ratios=[1, 1, 0.55])   ## third row empty: rows closer
            for k, g in enumerate(self.groups5 + ['All']):
                ax = fig.add_subplot(sub[k // 3, k % 3])
                self.matrix_cells(ax, mats[g], biv, self.map_fs - 4)
                ax.set_title('All megadrought' if g == 'All' else g, fontsize=self.map_fs - 2, pad=4)
                ax.set_xticks([0.5, 1.5, 2.5])
                ax.set_xticklabels(['Wet', 'Weak', 'Dry'] if k // 3 == 1 else [], fontsize=self.map_fs - 5)
                ax.set_yticks([0.5, 1.5, 2.5])
                ax.set_yticklabels(['Mod.', 'Sev.', 'Ext.'] if k % 3 == 0 else [], fontsize=self.map_fs - 5)
                if k == 0:
                    ax.text(-0.75, 1.25, 'b', transform=ax.transAxes, fontsize=24, fontweight='bold', va='bottom')
            plt.savefig(self.outdir + 'Slide_MODIS_bivariate_severity_SPEItrend.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Slide_MODIS_bivariate_severity_SPEItrend.pdf', bbox_inches='tight')
            plt.close()
        print('saved Slide_MODIS_bivariate_severity_SPEItrend')

    def severity_SPEItrend_LAI_response(self):
        ## 2026-12-16: same 3 x 3 structure as bivariate_severity_SPEItrend (rows: megadrought severity, columns:
        ##   best-scale SPEI trend), but each cell = LAI response inside that combination:
        ##   greening fraction P(G | S_i, T_j) = A(greening & S_i & T_j) / A(S_i & T_j) x 100 (area-weighted), and the
        ##   browning fraction the same way; one matrix per vegetation group (+ all); cells with < min_n pixels grey;
        ##   the Extreme x Drying cell outlined
        ## output: Slide_MODIS_severity_SPEItrend_LAI_response.png / .pdf, severity_SPEItrend_LAI_response.csv
        from matplotlib.colors import BoundaryNorm
        thr = 0.1
        min_n = 30
        tiers = self.md_tiers[::-1]   ## Extreme, Severe, Moderate (top to bottom)
        trends = ['Wetting', 'Weak change', 'Drying']
        d = T.load_df(self.md_dff).join(T.load_df(self.outdir + 'bestscale_SPEI_trend.df'), how='left')
        d['SPEI_class'] = ''
        d.loc[d['spei_trend'] < -thr, 'SPEI_class'] = 'Drying'
        d.loc[(d['spei_trend'] >= -thr) & (d['spei_trend'] <= thr), 'SPEI_class'] = 'Weak change'
        d.loc[d['spei_trend'] > thr, 'SPEI_class'] = 'Wetting'
        md = d[d['megadrought'] & (d['SPEI_class'] != '')]
        groups = self.groups5 + ['All']
        resp = [('Sig. greening', 'Greening fraction (%)', 'Greens'), ('Sig. browning', 'Browning fraction (%)', 'Purples')]
        rows, mats = [], {}
        for g in groups:
            s_ = md if g == 'All' else md[md['group5'] == g]
            for lab, _, _ in resp:
                M = np.full((3, 3), np.nan)
                N = np.zeros((3, 3), dtype=int)
                for i, t in enumerate(tiers):
                    for j, c in enumerate(trends):
                        x = s_[(s_['tier'] == t) & (s_['SPEI_class'] == c)]
                        N[i, j] = len(x)
                        if len(x) > 0:
                            M[i, j] = self.area_pct(x, lab)
                        rows.append({'group': g, 'response': lab, 'tier': t, 'SPEI_class': c, 'n_pix': len(x),
                                     'fraction_%': M[i, j]})
                mats[(g, lab)] = (M, N)
        tab = pd.DataFrame(rows)
        tab.to_csv(self.outdir + 'severity_SPEItrend_LAI_response.csv', index=False)
        print(tab.pivot_table(index=['response', 'group', 'tier'], columns='SPEI_class', values='fraction_%',
                              sort=False).round(1).to_string())
        levels = [0, 5, 10, 15, 20, 30, 40, 60]
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(2, len(groups), figsize=(self.figsize[0], self.figsize[1] * 0.95),
                                    gridspec_kw={'wspace': 0.12, 'hspace': 0.45})
            for r, (lab, cb_lab, cmap_name) in enumerate(resp):
                cmap = plt.get_cmap(cmap_name, len(levels) + 1)
                norm = BoundaryNorm(levels, cmap.N, extend='max')
                for k, g in enumerate(groups):
                    ax = axs[r, k]
                    M, N = mats[(g, lab)]
                    for i in range(3):
                        for j in range(3):
                            yy = 2 - i
                            if N[i, j] < min_n or not np.isfinite(M[i, j]):
                                ax.add_patch(plt.Rectangle((j, yy), 1, 1, color='#EDEDED', ec='white', lw=1))
                                ax.text(j + 0.5, yy + 0.5, '\u2013', ha='center', va='center', fontsize=self.map_fs - 4,
                                        color='#999999')
                                continue
                            col = cmap(norm(M[i, j]))
                            ax.add_patch(plt.Rectangle((j, yy), 1, 1, color=col, ec='white', lw=1))
                            ax.text(j + 0.5, yy + 0.5, f'{M[i, j]:.0f}', ha='center', va='center',
                                    fontsize=self.map_fs - 4, color='white' if M[i, j] >= 20 else 'black')
                    ax.add_patch(plt.Rectangle((2, 2), 1, 1, fill=False, ec='k', lw=2.2))   ## Extreme x Drying
                    ax.set_xlim(0, 3)
                    ax.set_ylim(0, 3)
                    ax.set_aspect('equal')
                    ax.tick_params(length=0, pad=2)
                    for sp_ in ax.spines.values():
                        sp_.set_visible(False)
                    ax.set_xticks([0.5, 1.5, 2.5])
                    ax.set_xticklabels(['Wet', 'Weak', 'Dry'] if r == 1 else [], fontsize=self.map_fs - 5)
                    ax.set_yticks([0.5, 1.5, 2.5])
                    ax.set_yticklabels(['Mod.', 'Sev.', 'Ext.'] if k == 0 else [], fontsize=self.map_fs - 5)
                    if r == 0:
                        ax.set_title('All megadrought' if g == 'All' else g, fontsize=self.map_fs - 3, pad=4)
                axs[r, 0].text(-0.75, 1.3, 'ab'[r], transform=axs[r, 0].transAxes, fontsize=24, fontweight='bold',
                               va='bottom')
                axs[r, 0].text(-0.75, 1.3, '      ' + cb_lab, transform=axs[r, 0].transAxes,
                               fontsize=self.map_fs - 2, va='bottom')
            fig.text(0.5, 0.02, 'best-scale SPEI trend 2000-2024 (columns), megadrought severity (rows); '
                                'boxed: Extreme \u00d7 Drying; \u2013: < 30 pixels', ha='center',
                     fontsize=self.map_fs - 5, color='black')
            plt.savefig(self.outdir + 'Slide_MODIS_severity_SPEItrend_LAI_response.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Slide_MODIS_severity_SPEItrend_LAI_response.pdf', bbox_inches='tight')
            plt.close()
        print('saved Slide_MODIS_severity_SPEItrend_LAI_response')

    def lai_spei_overview(self, sig=False):
        ## 2026-12-19: legends without the area %; the area % of each class as a small bar chart inside each map (a-c)
        ## 2026-12-19: sig=True -> SI version by significance (p < 0.05): LAI significant greening / browning (MK test,
        ##   LAI_GS_p_MK) and best-scale SPEI significant wetting / drying (spei_p), all other pixels 'No significant
        ##   trend'; same layout; output FigS_LAI_SPEI_overview_significance.pdf
        ## 2026-12-16: overview figure, MODIS 2000-2024
        ##   2026-12-17: order a severity, b SPEI trend, c LAI trend (conditions, then response); one colour scale
        ##     with colour bars for d, e; note with the filter and the Extreme x Drying sample per group
        ##   c LAI trend class by magnitude, as the SPEI trend (2026-12-16: no significance test): relative Sen's slope
        ##     > +0.5 %/yr greening, < -0.5 %/yr browning, otherwise weak change (colours as the earlier SNU slide)
        ##   a megadrought severity (mean SPEI24 2000-2024: moderate / severe / extreme; >= -0.5 hatched)
        ##   b best-scale SPEI trend class (wetting > 0.1 / weak change / drying < -0.1 per decade)
        ##   a-c: megadrought pixels with a best-scale trend (others hatched), legends with the area %
        ##   d greening fraction and e browning fraction inside each severity x SPEI trend combination,
        ##     P(G | S_i, T_j) = A(G & S_i & T_j) / A(S_i & T_j) x 100, one 3 x 3 matrix per vegetation type and all;
        ##     cells with < 30 pixels grey; Extreme x Drying outlined
        ## output: Slide_MODIS_LAI_SPEI_overview.png / .pdf, LAI_SPEI_overview_matrices.csv
        import cartopy.crs as ccrs
        from matplotlib.colors import ListedColormap, BoundaryNorm
        import matplotlib.patches as mpatches
        import matplotlib as mpl
        thr, min_n = 0.1, 30
        lai_thr = 0.5   ## %/yr, about +-12 % over 25 years
        tiers = ['Moderate', 'Severe', 'Extreme']
        trends = ['Wetting', 'Weak change', 'Drying']
        lai_cls = ['Browning', 'Weak change', 'Greening']
        lai_col = {'Browning': '#B35806', 'Weak change': '#F0ECD7', 'Greening': '#A6DBA0'}   ## 2026-12-17: weak change #F0ECD7
        lai_show = {'Browning': 'Browning', 'Weak change': 'Weak change', 'Greening': 'Greening'}   ## 2026-12-17: same case as b, c
        tier_col = {'Moderate': '#FDDBC7', 'Severe': '#EF8A62', 'Extreme': '#B2182B'}
        trend_col = {'Wetting': '#80CDC1', 'Weak change': '#F0ECD7', 'Drying': '#BF812D'}   ## 2026-12-17: weak change as in a; lighter wet / dry
        names = {'All': 'All', 'Forest': 'Forest', 'Savanna': 'Savanna', 'Shrub': 'Shrubland',
                 'Grass annual': 'Annual grassland', 'Grass perennial': 'Perennial grassland'}
        groups = ['Forest', 'Savanna', 'Shrub', 'Grass annual', 'Grass perennial', 'All']
        d = T.load_df(self.md_dff).join(T.load_df(self.outdir + 'bestscale_SPEI_trend.df'), how='left')
        d['SPEI_class'] = ''
        d.loc[d['spei_trend'] < -thr, 'SPEI_class'] = 'Drying'
        d.loc[(d['spei_trend'] >= -thr) & (d['spei_trend'] <= thr), 'SPEI_class'] = 'Weak change'
        d.loc[d['spei_trend'] > thr, 'SPEI_class'] = 'Wetting'
        d['LAI_mag'] = np.where(d['LAI_GS_trend_rel'] > lai_thr, 'Greening',
                                np.where(d['LAI_GS_trend_rel'] < -lai_thr, 'Browning', 'Weak change'))
        if sig:   ## 2026-12-19: SI, classes by significance (p < 0.05), 'Weak change' = no significant trend
            ok = d['spei_trend'].notna()
            d.loc[ok, 'SPEI_class'] = np.where((d.loc[ok, 'spei_p'] < 0.05) & (d.loc[ok, 'spei_trend'] < 0), 'Drying',
                                               np.where((d.loc[ok, 'spei_p'] < 0.05) & (d.loc[ok, 'spei_trend'] > 0),
                                                        'Wetting', 'Weak change'))
            sl = d['LAI_GS_p_MK'] < 0.05
            d['LAI_mag'] = np.where(sl & (d['LAI_GS_trend_rel'] > 0), 'Greening',
                                    np.where(sl & (d['LAI_GS_trend_rel'] < 0), 'Browning', 'Weak change'))
            lai_show = {'Browning': 'Sig. browning', 'Weak change': 'No sig. trend', 'Greening': 'Sig. greening'}
        use = d['megadrought'] & (d['SPEI_class'] != '') & d['LAI_GS_trend_rel'].notna()
        md = d[use]
        hatch = np.where(~use.values, 1., np.nan)
        ## matrices (rows top to bottom: Extreme, Severe, Moderate)
        rows, mats = [], {}
        for g in groups:
            s_ = md if g == 'All' else md[md['group5'] == g]
            for lab in ['Greening', 'Browning']:
                M = np.full((3, 3), np.nan)
                N = np.zeros((3, 3), dtype=int)
                for i, t in enumerate(tiers[::-1]):
                    for j, c in enumerate(trends):
                        x = s_[(s_['tier'] == t) & (s_['SPEI_class'] == c)]
                        N[i, j] = len(x)
                        if len(x) > 0:
                            M[i, j] = self.area_pct_col(x, 'LAI_mag', lab)
                        rows.append({'group': g, 'response': lab, 'tier': t, 'SPEI_class': c, 'n_pix': len(x),
                                     'fraction_%': M[i, j]})
                mats[(g, lab)] = (M, N)
        pd.DataFrame(rows).to_csv(self.outdir + ('LAI_SPEI_overview_matrices_significance.csv' if sig else
                                                 'LAI_SPEI_overview_matrices.csv'), index=False)
        lon = np.linspace(self.extent[0] + 0.025, self.extent[1] - 0.025, 449)
        lat = np.linspace(self.extent[3] - 0.025, self.extent[2] + 0.025, 468)
        arr_h = np.nan_to_num(self.pix_map(d.assign(h=hatch), 'h'))
        with plt.rc_context(self.font):
            ## 2026-12-18: layout: row 1 a severity, b SPEI trend; row 2 c LAI trend, d LAI trend classes by
            ##   vegetation type (area %, same classes as c); then the e / f matrices
            fig = plt.figure(figsize=(self.figsize[0] * 1.15, self.figsize[1] * 3.0))
            outer = fig.add_gridspec(2, 1, height_ratios=[2.5, 1.2], hspace=0.2)   ## 2026-12-24 (Wen): e moved up (was 0.28; 0.12 put the c legend on the e header)
            top = outer[0].subgridspec(2, 2, wspace=0.02, hspace=0.3)   ## 2026-12-24 (Wen): narrower gap between the columns (was 0.12)
            map_slots = [top[0, 0], top[0, 1], top[1, 0]]
            ## a-c maps
            ## 2026-12-17: order = conditions first, then response: a severity, b SPEI trend, c LAI trend
            map_list = [('a', 'tier', tiers, tier_col, {t: t for t in tiers}),
                        ('b', 'SPEI_class', trends, trend_col,
                         {'Wetting': 'Sig. wetting', 'Weak change': 'No sig. trend', 'Drying': 'Sig. drying'} if sig
                         else {t: t for t in trends}),
                        ('c', 'LAI_mag', lai_cls, lai_col, lai_show)]
            map_axs, bottom_axs, cb_axs = [], [], []   ## 2026-12-24: for aligning the panels after the fonts are set
            for k, (letter, colname, cats, cdic, sdic) in enumerate(map_list):
                ax = fig.add_subplot(map_slots[k], projection=ccrs.PlateCarree())
                ax.contourf(lon, lat, arr_h, levels=[0.5, 1.5], colors='none', hatches=['////'],
                            transform=ccrs.PlateCarree())
                code = md[colname].map({c: n for n, c in enumerate(cats)}).values.astype(float)
                ax.imshow(self.pix_map(md.assign(code=code), 'code'), cmap=ListedColormap([cdic[c] for c in cats]),
                          norm=BoundaryNorm(np.arange(-0.5, len(cats)), len(cats)), extent=self.extent,
                          transform=ccrs.PlateCarree(), interpolation='nearest')
                self.map_axes(ax, '', letter)
                map_axs.append(ax)
                ax.set_anchor('W' if k == 1 else 'E')   ## 2026-12-24 (Wen): maps pushed towards the middle, no gap
                if k == 1:   ## latitude labels on the left column only (a, c)
                    from cartopy.mpl.gridliner import Gridliner
                    for gl in list(getattr(ax, '_gridliners', [])) + [x for x in ax.get_children()
                                                                       if isinstance(x, Gridliner)]:
                        gl.left_labels = False
                order = cats if letter == 'a' else cats[::-1]   ## 2026-12-24 (Wen): a in the order Moderate, Severe, Extreme
                hs = [mpatches.Patch(color=cdic[c], label=sdic[c]) for c in order]   ## 2026-12-19: no % in the legend
                ## 2026-12-19: area % of each class as a small bar chart in the lower left (ocean) corner of the map
                iax = ax.inset_axes([0.035, 0.035, 0.25, 0.17])
                vals = [self.area_pct_col(md, colname, c) for c in order]
                iax.bar(range(len(vals)), vals, 0.75, color=[cdic[c] for c in order], edgecolor='#666666', lw=0.6)
                for xi, v in enumerate(vals):
                    iax.text(xi, v + 2, f'{v:.0f}', ha='center', va='bottom', fontsize=self.map_fs - 6)
                iax.set_ylim(0, max(vals) * 1.35)
                iax.set_xticks([])
                iax.set_yticks([])
                iax.patch.set_alpha(0)
                for sp_ in ['top', 'right', 'left']:
                    iax.spines[sp_].set_visible(False)
                iax.text(0.0, 1.0, '% area', transform=iax.transAxes, fontsize=self.map_fs - 6, va='bottom',
                         color='black')
                ax.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=len(hs), frameon=False,   ## 2026-12-24 (Wen): one row
                          fontsize=self.map_fs - 3, handlelength=1.2, labelspacing=0.3, columnspacing=0.8)
            ## d (2026-12-18): LAI trend classes by vegetation type, % of area (area-weighted), All on top
            ax = fig.add_subplot(top[1, 1])
            ax_d = ax
            bar_groups = ['All'] + groups[:-1]
            ypos = [0] + [k + 1.6 for k in range(len(bar_groups) - 1)]
            for yy, g in zip(ypos, bar_groups):
                s_ = md if g == 'All' else md[md['group5'] == g]
                left = 0
                for c in lai_cls:
                    v = self.area_pct_col(s_, 'LAI_mag', c)
                    ax.barh(yy, v, left=left, height=0.72, color=lai_col[c], edgecolor='white', lw=1)
                    if v >= 4:
                        ax.text(left + v / 2, yy, f'{v:.0f}', ha='center', va='center', fontsize=self.map_fs - 1,
                                color='white' if c == 'Browning' else 'black')   ## 2026-12-24 (Wen): not bold
                    left += v
            ax.set_yticks(ypos)
            ## 2026-12-23 (Wen): 'Annual grassland' / 'Perennial grassland' on two lines, as in Fig. 4
            ax.set_yticklabels([names[g].replace(' grassland', '\ngrassland') for g in bar_groups], fontsize=self.map_fs,
                               linespacing=0.95)
            ax.invert_yaxis()   ## 2026-12-24 (Wen): 'All' no longer bold
            ax.set_xlim(0, 100)
            ax.set_xlabel('Percentage of area (%)', fontsize=self.map_fs)
            ax.tick_params(axis='x', labelsize=self.map_fs - 1)
            ax.tick_params(axis='y', length=0)
            for sp_ in ['top', 'right']:
                ax.spines[sp_].set_visible(False)
            ## 2026-12-24 (Wen): no title on d
            pos = ax.get_position()
            ax.set_position([pos.x0 + 0.3 * pos.width, pos.y0 + 0.12 * pos.height, 0.7 * pos.width, 0.76 * pos.height])
            ax_d.text(-0.3, 1.02, 'd', transform=ax_d.transAxes, fontsize=24, fontweight='bold', va='bottom')   ## 2026-12-24: moves with d
            ## e, f matrices
            ## 2026-12-17: one colour scale (same levels) for every panel of d and e, colour bar per row
            bottom = outer[1].subgridspec(2, len(groups) + 1, wspace=0.15, hspace=0.12,   ## 2026-12-24 (Wen): e and f closer (was 0.4, then 0.22)
                                          width_ratios=[1] * len(groups) + [0.12])
            levels = [0, 5, 10, 15, 20, 30, 40, 60]
            for r, (lab, title, cmap_name) in enumerate([('Greening', 'Greening fraction (%)', 'Greens'),
                                                         ('Browning', 'Browning fraction (%)', 'Oranges')]):
                cmap = plt.get_cmap(cmap_name, len(levels) + 1)
                norm = BoundaryNorm(levels, cmap.N, extend='max')
                for k, g in enumerate(['All'] + groups[:-1]):   ## 2026-12-24 (Wen): All first, then the vegetation types
                    ax = fig.add_subplot(bottom[r, k])
                    bottom_axs.append(ax)
                    M, N = mats[(g, lab)]
                    for i in range(3):
                        for j in range(3):
                            yy = 2 - i
                            if N[i, j] < min_n or not np.isfinite(M[i, j]):
                                ax.add_patch(plt.Rectangle((j, yy), 1, 1, color='#EDEDED', ec='white', lw=1))
                                ax.text(j + 0.5, yy + 0.5, '\u2013', ha='center', va='center',
                                        fontsize=self.map_fs - 4, color='black')
                                continue
                            ax.add_patch(plt.Rectangle((j, yy), 1, 1, color=cmap(norm(M[i, j])), ec='white', lw=1))
                            ax.text(j + 0.5, yy + 0.5, f'{M[i, j]:.0f}', ha='center', va='center',
                                    fontsize=self.map_fs - 4, color='white' if M[i, j] >= 20 else 'black')
                    ax.add_patch(plt.Rectangle((2, 2), 1, 1, fill=False, ec='k', lw=2.2))
                    ax.set_xlim(0, 3)
                    ax.set_ylim(0, 3)
                    ax.set_aspect('equal')
                    ax.tick_params(length=0, pad=2)
                    for sp_ in ax.spines.values():
                        sp_.set_visible(False)
                    ax.set_xticks([0.5, 1.5, 2.5])
                    ax.set_xticklabels((['Wet', 'n.s.', 'Dry'] if sig else ['Wet', 'Weak', 'Dry']) if r == 1 else [], fontsize=self.map_fs - 5)
                    ax.set_yticks([0.5, 1.5, 2.5])
                    ax.set_yticklabels(['Mod.', 'Sev.', 'Ext.'] if k == 0 else [], fontsize=self.map_fs - 5)
                    if r == 0:
                        ax.set_title(names[g], fontsize=self.map_fs - 3, pad=4)   ## 2026-12-24 (Wen): 'All' not bold
                    if k == len(groups) - 1:
                        cax = fig.add_subplot(bottom[r, len(groups)])
                        cb_axs.append(cax)
                        cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, boundaries=levels + [80],
                                                       ticks=levels, extend='max', spacing='uniform')
                        cb.set_label(title, fontsize=self.map_fs - 4)
                        cb.ax.tick_params(labelsize=self.map_fs - 5)
                        pos = cax.get_position()
                        cax.set_position([pos.x0 + 0.01, pos.y0 + 0.1 * pos.height, pos.width, 0.8 * pos.height])
                    if k == 0:
                        ## 2026-12-24: row e header above the 'All' title (All is now the first column)
                        ax.text(-0.8, 1.3 if r == 0 else 1.05, 'ef'[r], transform=ax.transAxes, fontsize=24,
                                fontweight='bold', va='bottom')
                        ax.text(-0.8, 1.3 if r == 0 else 1.05, '      ' + title, transform=ax.transAxes,
                                fontsize=self.map_fs - 2, va='bottom')
            ## 2026-12-17: paper PDF without the note (the note goes in the caption)
            paper_dir = this_root + rf'coworkplayground\figures\\'
            T.mk_dir(paper_dir, force=True)
            self.min_font(plt.gcf(), uniform_pt=6.0)   ## 2026-12-24 (Wen): paper PDF, one text size as in Fig. 4
            self.align_overview(fig, map_axs, ax_d, bottom_axs, cb_axs)   ## 2026-12-24 (Wen): d next to c; e-f as wide as a-d
            plt.savefig(paper_dir + ('FigS_LAI_SPEI_overview_significance.pdf' if sig else 'Fig2_LAI_SPEI_overview.pdf'),
                        bbox_inches='tight')
            self.restore_font(plt.gcf())   ## 2026-12-24: slide versions keep their large fonts
            self.min_font(plt.gcf())
            ## 2026-12-17: note with the pixel filter and the sample of the boxed Extreme x Drying cell per group
            box = []
            for g in groups:
                s_ = md if g == 'All' else md[md['group5'] == g]
                x = s_[(s_['tier'] == 'Extreme') & (s_['SPEI_class'] == 'Drying')]
                box.append(f"{names[g]} {len(x)} ({x['area_weight'].sum() / s_['area_weight'].sum() * 100:.0f}%)")
            note = ('Pixels: megadrought (mean SPEI24 2000-2024 < -0.5) with a best SPEI scale (detrended LAI-SPEI '
                    'r > 0). ' + ('Classes by significance (p < 0.05; LAI Mann-Kendall, SPEI trend test).\n' if sig else
                    'LAI trend > +0.5 / < -0.5 %/yr; SPEI trend > +0.1 / < -0.1 per decade.\n') +
                    'e, f: rows = severity (a), columns = SPEI trend (b); same colour scale in all panels; '
                    '\u2013: < 30 pixels.\nBoxed Extreme \u00d7 Drying, pixels (% of the group\'s area): '
                    + '; '.join(box))
            fig.text(0.5, 0.045, note, ha='center', va='top', fontsize=self.map_fs - 5, color='black',
                     linespacing=1.4)
            sfx = '_significance' if sig else ''
            plt.savefig(self.outdir + f'Slide_MODIS_LAI_SPEI_overview{sfx}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'Slide_MODIS_LAI_SPEI_overview{sfx}.pdf', bbox_inches='tight')
            plt.close()
        print('saved Slide_MODIS_LAI_SPEI_overview')

    def area_pct_col(self, s, col, c):
        w = s['area_weight'].values
        return np.sum(w[s[col].values == c]) / np.sum(w) * 100 if len(s) > 0 else np.nan

    def matrix_cells(self, ax, M, colors, fs):
        ## 3 x 3 coloured cells (row 0 at the bottom) with the % in each cell
        for i in range(3):
            for j in range(3):
                ax.add_patch(plt.Rectangle((j, i), 1, 1, color=colors[i][j], ec='white', lw=1))
                ax.text(j + 0.5, i + 0.5, f'{M[i, j]:.0f}', ha='center', va='center', fontsize=fs,
                        color='white' if i == 2 and j != 1 else 'black')
        ax.set_xlim(0, 3)
        ax.set_ylim(0, 3)
        ax.set_aspect('equal')
        ax.tick_params(length=0, pad=2)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.patch.set_alpha(0)

    def time_series_long(self, region='all'):
        ## 2026-12-25 (Wen): region='all' = whole study area (125-105 W, 30-45 N), the paper Fig. 1;
        ##   region='megadrought' = megadrought pixels only, as before, kept as an SI figure
        ## 2026-12-16: new Figure 1 (replaces time_series for the slide)
        ## 2026-12-17: megadrought pixels only (mean SPEI24 2000-2024 < -0.5) for every series; + third row SIF / VOD
        ##   a growing-season SPEI 1982-2024 (SPEI03 / 12 / 48 thin, SPEI24 bold; area-weighted)
        ##   b SPEI trend 2000-2024 per scale (Sen per decade, Hamed-Rao p), as in time_series
        ##   c GS LAI relative change 1982-2024 of SNU (1982-2024), GIMMS LAI4g (1982-2020), GLOBMAP (1982-2023), and
        ##     MODIS Terra from 2000; relative change per pixel = (LAI - mean of the dataset's full record) / mean x 100
        ##     (MODIS: 2000-2024 mean), then area-weighted mean
        ##   d trend 2000-end of each dataset (Sen's slope of the regional relative change, % / yr, MK p)
        ##   e GS relative change of LHSIF SIF (1996-2024) and VODCA CXKu VOD (1988-2021, 0.25 deg, value of the cell
        ##     holding each pixel), same definition as c
        ##   f their trends 2000-end, as d
        ## growing season: each pixel's MODIS main-season months (half rule), same months every year
        ## output: Slide_MODIS_time_series_long.png / .pdf (+ paper PDF coworkplayground\figures\Fig1_SPEI_LAI_time_series.pdf),
        ##         *_megadrought.csv caches, Slide_MODIS_LAI_trend_4datasets.csv, Slide_MODIS_SIF_VOD_trend.csv
        d = T.load_df(self.md_dff)
        if region == 'megadrought':
            d = d[d['megadrought']]
            tag, slide_name, paper_name = '_megadrought', 'Slide_MODIS_time_series_long_megadrought', \
                'FigS_SPEI_LAI_time_series_megadrought.pdf'
        else:   ## whole study area; new caches (tag _all), the old untagged caches are from an earlier GS definition
            tag, slide_name, paper_name = '_all', 'Slide_MODIS_time_series_long', 'Fig1_SPEI_LAI_time_series.pdf'
        sp = self.spei_series(d, tag).loc[1982:2024]
        lai = self.long_lai_series(d, tag)
        tr_lai = self.lai_trend_table(lai)
        sv = self.sif_vod_series(d, tag)
        sif, tr_sif, vod, tr_vod = self.sif_vod_panels(sv)   ## 2026-12-20 (Wen): e, f SIF; g, h VOD
        tr_sp, p_use = self.spei_trend_table(sp)
        x0, x1 = 1981, 2025
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(self.figsize[0], self.figsize[1] * 1.85))   ## 2026-12-20: e, f side by side
            gsp = fig.add_gridspec(3, 2, width_ratios=[2.1, 1.2], height_ratios=[1, 1, 1], wspace=0.42, hspace=0.45)
            sub_ef = gsp[2, :].subgridspec(1, 2, wspace=0.28)   ## e SIF | f VOD, equal widths
            ## a SPEI
            ax = fig.add_subplot(gsp[0, 0])
            ax.axhline(0, color='grey', lw=0.8)
            for sc in self.scales:
                c = f'SPEI{sc:02d}'
                ax.plot(sp.index, sp[c], color=self.scale_colors[sc], lw=3.2 if sc == 24 else 1.4,
                        label=f'SPEI{sc}', zorder=3 if sc == 24 else 2)
            ax.axvline(1999.5, color='grey', ls=':', lw=1.5)
            ax.set_xlim(x0, x1)
            ax.set_ylabel('SPEI')
            ax.legend(loc='lower left', ncol=2, frameon=True, framealpha=0.9, facecolor='white', edgecolor='none',
                      fontsize=self.map_fs - 2, handlelength=1.5, columnspacing=1)   ## 2026-12-23: white box, the lines no longer show through the labels
            ax.spines[['top', 'right']].set_visible(False)
            self.letter(ax, 'a', n_lines=0)
            ## b SPEI trend per scale
            ax = fig.add_subplot(gsp[0, 1])
            self.draw_trend_bars(ax, tr_sp, p_use)
            self.letter(ax, 'b', n_lines=0)
            ## c relative change, d trends; 2026-12-20 (Wen): e SIF and f VOD time series side by side in the last row
            ##   (no trend bars, x axis 1986-2025), reference period shaded, trend since 2000 of the long record above
            ##   the panel (right)
            for row, (tab, tr, names, ylab, lc, lt, ref, pos) in enumerate([
                    (lai, tr_lai, self.lai_datasets, 'LAI relative\nchange (%)', 'c', 'd', None, gsp[1, 0]),
                    (sif, tr_sif, list(sif.columns), 'SIF relative\nchange (%)', 'e', None, (2013, 2019), sub_ef[0, 0]),
                    (vod, tr_vod, list(vod.columns), 'VOD relative\nchange (%)', 'f', None, (2003, 2021),
                     sub_ef[0, 1])], start=1):
                ax = fig.add_subplot(pos)
                ax.axhline(0, color='grey', lw=0.8)
                ## 2026-12-20 (Wen): no shading of the reference period (given in the caption)
                for name in names:
                    y = tab[name].dropna()
                    ax.plot(y.index, y.values, color=self.lai_colors[name], lw=self.lai_lw[name],
                            label=self.lai_label.get(name, name), ls=self.lai_ls.get(name, '-'),
                            zorder=3 if self.lai_lw[name] > 2 else 2)
                ax.axvline(1999.5, color='grey', ls=':', lw=1.5)
                ax.set_xlim(x0, x1) if lt is not None else ax.set_xlim(1986, 2025)
                ax.set_ylabel(ylab, fontsize=self.map_fs + 2)
                ax.legend(loc='lower left' if lc == 'e' else 'upper left', ncol=2 if lt is not None else 1,
                          frameon=False, fontsize=self.map_fs - 2, handlelength=1.5, columnspacing=1)   ## e: lower left, clear of LHSIF 1996-1999
                ax.spines[['top', 'right']].set_visible(False)
                self.letter(ax, lc, n_lines=0)
                if lt is None:   ## 2026-12-20: trend of the long record, above the panel (right), clear of the lines
                    tx, ty, ha, va = 1.0, 1.02, 'right', 'bottom'
                    for k, (_, r) in enumerate(tr.iterrows()):
                        per = '20' + r['period'].replace('-', '\u2013')   ## 00-24 -> 2000-24
                        name = self.lai_label.get(r['dataset'], r['dataset'])
                        ax.text(tx, ty + 0.11 * k, f"{name} {per}: {r['sen_slope_pct_per_yr']:+.2f} % / yr, "
                                f"{self.p_text(r['p_MK'])}", transform=ax.transAxes, ha=ha, va=va,
                                fontsize=self.map_fs - 3, color='black')   ## 2026-12-23: black text (paper figure standard)
                    continue
                ax = fig.add_subplot(gsp[row, 1])
                self.dataset_trend_bars(ax, tr, 'LAI trend\n(% / yr)' if row == 1 else 'Trend\n(% / yr)')
                self.letter(ax, lt, n_lines=0)
            self.min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + f'{slide_name}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'{slide_name}.pdf', bbox_inches='tight')
            paper_dir = this_root + rf'coworkplayground\figures\\'
            T.mk_dir(paper_dir, force=True)
            self.min_font(plt.gcf(), uniform_pt=6.0, axis_pt=7.0)   ## 2026-12-24 (Wen): one size as in Fig. 4; ticks and axis titles a bit larger (7 pt)
            plt.savefig(paper_dir + paper_name, bbox_inches='tight')
            plt.close()
        print('saved', slide_name, paper_name)

    def min_font(self, fig, width_mm=183, min_pt=6.0, letter_pt=8.0, uniform_pt=None, axis_pt=None):
        ## 2026-12-24 (Wen): axis_pt (with uniform_pt) = size of tick labels and axis titles (default uniform_pt)
        ## 2026-12-24 (Wen): uniform_pt = every other text set to this size (larger and smaller ones), as in Fig. 4;
        ##   the old sizes are kept in self._font_backup, restore_font(fig) puts them back (slide versions)
        ## 2026-12-23 (Wen, paper figure standard): every text of a paper figure at least min_pt once the figure is
        ##   printed width_mm wide (183 mm = full page width); the print scale comes from the saved (tight) width;
        ##   only raises sizes, never lowers them; call it just before the first savefig
        import matplotlib.text as mtext
        self._font_backup = []
        fig.canvas.draw()
        r_ = fig.canvas.get_renderer()
        w_in = fig.get_tightbbox(r_).width
        floor = min_pt * w_in / (width_mm / 25.4)
        ## 2026-12-23 (Wen): panel letters (single bold a-z) at letter_pt once printed, larger and smaller ones
        ##   both set to it (they were too large)
        scale = w_in / (width_mm / 25.4)
        axis_ids = set()
        for ax in fig.axes:
            for t in ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label]:
                axis_ids.add(id(t))
        for t in fig.findobj(mtext.Text):
            s_ = t.get_text().strip()
            if len(s_) == 1 and 'a' <= s_ <= 'z' and t.get_fontweight() in ('bold', 700):
                t.set_fontsize(letter_pt * scale)
            elif s_ and uniform_pt is not None:
                self._font_backup.append((t, t.get_fontsize()))
                t.set_fontsize((axis_pt if (axis_pt and id(t) in axis_ids) else uniform_pt) * scale)
            elif s_ and t.get_fontsize() < floor:
                t.set_fontsize(floor)
        for ax in fig.axes:   ## cartopy grid labels are redrawn from their style
            from cartopy.mpl.gridliner import Gridliner   ## 2026-12-24: gridliners are also children of the axes
            gls = list(getattr(ax, '_gridliners', [])) + [x for x in ax.get_children() if isinstance(x, Gridliner)]
            for gl in dict.fromkeys(gls):
                for st in (gl.xlabel_style, gl.ylabel_style):
                    if uniform_pt is not None:
                        self._font_backup.append((st, st.get('size')))
                        st['size'] = uniform_pt * scale
                        continue
                    if st.get('size', 0) < floor:
                        st['size'] = floor
        return floor

    def align_overview(self, fig, map_axs, ax_d, bottom_axs, cb_axs, gap=0.03):
        ## 2026-12-24 (Wen, Fig. 2): d (with its labels) spans from the left to the right edge of map b;
        ##   the e-f row is stretched so its left edge (row labels) is at the left of a (latitude labels) and its right
        ##   edge (colour-bar labels) at the right edge of b; two passes, because the text moves with the axes
        fig.canvas.draw()
        r_ = fig.canvas.get_renderer()
        inv = fig.transFigure.inverted()
        def tb(ax):
            b = ax.get_tightbbox(r_)
            return inv.transform([[b.x0, b.y0], [b.x1, b.y1]])
        ax_a, ax_b, ax_c = map_axs
        L = tb(ax_a)[0, 0]
        R = ax_b.get_position().x1
        ## d
        p = ax_d.get_position()
        ## 2026-12-24: width of the category labels only (the letter d is placed separately below)
        lab_x0 = min(inv.transform([[t.get_window_extent(r_).x0, 0]])[0, 0] for t in ax_d.get_yticklabels()
                     if t.get_text())
        lab_w = p.x0 - lab_x0
        x0 = ax_b.get_position().x0 + lab_w   ## 2026-12-24 (Wen): d (with its labels) aligned with b, left and right
        ## 2026-12-24 (Wen): d longer, as tall as map c (bars from the top of c, x axis labels ending at the bottom of c)
        pc = ax_c.get_position()
        y0 = pc.y0 + (p.y0 - tb(ax_d)[0, 1])
        ax_d.set_position([x0, y0, R - x0, pc.y1 - y0])
        ## letter d straight below the letter b
        let_b = [t for t in ax_b.texts if t.get_text() == 'b']
        let_d = [t for t in ax_d.texts if t.get_text() == 'd']
        if let_b and let_d:
            xb = inv.transform([[let_b[0].get_window_extent(r_).x0, 0]])[0, 0]
            fig.canvas.draw()
            yd = inv.transform([[0, let_d[0].get_window_extent(r_).y0]])[0, 1]
            let_d[0].set_transform(fig.transFigure)
            let_d[0].set_position((xb, yd))
            let_d[0].set_ha('left')
        ## e-f
        for _ in range(2):
            fig.canvas.draw()
            l = min(tb(ax)[0, 0] for ax in bottom_axs)
            r = max(tb(ax)[1, 0] for ax in cb_axs)
            k = (R - L) / (r - l)
            for ax in bottom_axs:
                p = ax.get_position(original=True)
                ax.set_position([L + (p.x0 - l) * k, p.y0, p.width * k, p.height])
            for ax in cb_axs:
                p = ax.get_position()
                ax.set_position([L + (p.x0 - l) * k, p.y0, p.width, p.height])

    def restore_font(self, fig):
        ## 2026-12-24: back to the sizes before min_font(uniform_pt=...), for the slide versions
        for t, size in getattr(self, '_font_backup', []):
            if isinstance(t, dict):   ## cartopy grid-label style
                t['size'] = size
            else:
                t.set_fontsize(size)
        self._font_backup = []

    def p_text(self, p):
        ## 2026-12-17: p values with two decimals everywhere in this file (p<0.01 below that)
        if not np.isfinite(p):
            return 'p=n.a.'
        return 'p<0.01' if p < 0.01 else f'p={p:.2f}'

    def dataset_trend_bars(self, ax, tr, ylab):
        ## bars of the trend 2000-end per dataset (colour of its line), p value above / below each bar
        xx = np.arange(len(tr))
        for k, r in tr.iterrows():
            ax.bar(k, r['sen_slope_pct_per_yr'], width=0.7, color=self.lai_colors[r['dataset']])
        span = np.nanmax(np.abs(tr['sen_slope_pct_per_yr'])) + 1e-9
        for k, r in tr.iterrows():
            v = r['sen_slope_pct_per_yr']
            ax.text(k, v + (0.05 * span if v >= 0 else -0.05 * span), self.p_text(r['p_MK']) + self.star(r['p_MK']),
                    ha='center', va='bottom' if v >= 0 else 'top', fontsize=self.map_fs - 4, color='black')
        ax.axhline(0, color='k', lw=1)
        ax.set_xticks(xx)
        ax.set_xticklabels([f"{self.lai_label.get(n, n)}\n{p}" for n, p in zip(tr['dataset'], tr['period'])],
                           fontsize=self.map_fs - 5)
        ax.set_ylabel(ylab, fontsize=self.map_fs + 1)
        ax.set_ylim(min(-0.35 * span, 1.35 * np.nanmin(tr['sen_slope_pct_per_yr'])),
                    max(0.35 * span, 1.35 * np.nanmax(tr['sen_slope_pct_per_yr'])))
        if len(tr) < 3:
            ax.set_xlim(-0.8, len(tr) - 0.2)
        ax.spines[['top', 'right']].set_visible(False)

    def sif_vod_panels(self, sv):
        ## 2026-12-20 (Wen): Figure 1 e-h
        ##   e SIF relative change (%), common reference 2013-2019 (before the LHSIF decline, LHSIF and GOME-2B both
        ##     available): value / mean 2013-2019 - 1; GOME-2C (from 2019) re-scaled to its 2019-2023 mean and then
        ##     to that of GOME-2B over the same years (overlap); GOME-2B / 2C = KNMI SIFTER v3 regional GS series
        ##     (LHSIF_processing.GOME2B_SIF.regional)
        ##   (2026-12-20, Wen: no trend bars) trend since 2000 of the long records only, written in the panels:
        ##     LHSIF 2000-2024 (e), VODCA 2000-2021 (f); Sen's slope (% / yr) and MK p of the plotted series
        ##   f VOD relative change, common reference 2003-2021 (both available): VODCA CXKu (1988-2021) and LPDR
        ##     (AMSR-E / AMSR2, 2003-2010 + 2013-2022; VOD_processing.LPDR_regional)
        ##   re-referencing: series r (% of a mean) -> (1 + r / 100) / (1 + mean_ref(r) / 100) - 1, x 100
        lp_dir = this_root + rf'Result2\04_water_carbon\LPDR\\'
        reref = lambda r, a, b: ((1 + r / 100) / (1 + r.loc[a:b].mean() / 100) - 1) * 100
        sif = pd.DataFrame(index=sv.index)
        sif['SIF'] = reref(sv['SIF'], 2013, 2019)
        for sat, nm in [('GOME2B', 'GOME-2B'), ('GOME2C', 'GOME-2C')]:
            f = lp_dir + f'{sat}_GS_regional_megadrought.csv'
            if os.path.isfile(f):
                sif[nm] = pd.read_csv(f, index_col=0)['rel'].reindex(sif.index)
        if 'GOME-2B' in sif:
            sif['GOME-2B'] = reref(sif['GOME-2B'], 2013, 2019)
        if 'GOME-2C' in sif:
            c = reref(sif['GOME-2C'], 2019, 2023)
            sif['GOME-2C'] = ((1 + c / 100) * (1 + sif['GOME-2B'].loc[2019:2023].mean() / 100) - 1) * 100
        vod = pd.DataFrame(index=sv.index)
        vod['VOD'] = reref(sv['VOD'], 2003, 2021)
        f = lp_dir + 'LPDR_GS_regional_megadrought.csv'
        if os.path.isfile(f):
            vod['LPDR'] = reref(pd.read_csv(f, index_col=0)['LPDR'].reindex(vod.index), 2003, 2021)

        def trend_tab(tab, items, outname):
            rows = []
            for name, a, b in items:
                if name not in tab:
                    continue
                y = tab.loc[a:b, name].dropna()
                sl, p = self.sen_mk(y)
                rows.append([name, f"{int(y.index[0]) % 100:02d}-{int(y.index[-1]) % 100:02d}", sl, p])
            out = pd.DataFrame(rows, columns=['dataset', 'period', 'sen_slope_pct_per_yr', 'p_MK'])
            out.to_csv(self.outdir + outname, index=False)
            print(out.round(4).to_string())
            return out

        ## 2026-12-20 (Wen): no trend bars; trend since 2000 of the long records only (LHSIF, VODCA), written in e, f
        tr_sif = trend_tab(sif, [('SIF', 2000, 2024)], 'Fig1_SIF_trend.csv')
        tr_vod = trend_tab(vod, [('VOD', 2000, 2021)], 'Fig1_VOD_trend.csv')
        sif.to_csv(self.outdir + 'Fig1_SIF_series.csv')
        vod.to_csv(self.outdir + 'Fig1_VOD_series.csv')
        return sif, tr_sif, vod, tr_vod

    def sif_vod_series(self, d, tag=''):
        ## 2026-12-17: regional GS relative change of LHSIF (dic, 0.05 deg, Jan 1996 - Dec 2024) and VODCA CXKu VOD
        ##   (monthly tifs, 0.25 deg, 1988-2021; each 0.05 deg pixel takes its 0.25 deg cell), rows = 1982-2024, cached
        outf = self.outdir + f'SIF_VOD_GS_1982_2024_regional{tag}.csv'
        if os.path.isfile(outf):
            return pd.read_csv(outf, index_col=0)
        from MODIS_Terra_GS_extraction import MODIS_Terra_GS_extraction
        from osgeo import gdal
        E = MODIS_Terra_GS_extraction()
        years = np.arange(1982, 2025)
        E.year_list = list(years)
        gs = T.load_df(self.gs_dir + 'growing_season_MODIS_Terra.df').loc[d.index]
        window_dic = E.monthly_window(gs)
        w = d['area_weight'].values
        out = pd.DataFrame(index=years)
        ## SIF
        y_first, y_last = self.sif_years
        spatial_dic = T.load_npy_dir(self.sif_dic_dir)
        n = (y_last - y_first + 1) * 12
        arr = np.full((len(d), n), np.nan, dtype=np.float32)
        for i, pix in enumerate(d.index):
            if pix in spatial_dic and len(spatial_dic[pix]) == n:
                arr[i] = np.array(spatial_dic[pix], dtype=float)
        del spatial_dic
        arr[arr < 0] = np.nan
        out['SIF'] = self.rel_change(E, arr, window_dic, d, y_first, y_last, years, w, 'SIF')
        ## VOD: 2026-12-17 read the 0.25 deg dic (Wen's VOD_processing tif_to_dic); key (r, c) = row/col of the
        ##   monthly tif grid, values in the order of the sorted tif names; each 0.05 deg pixel takes its 0.25 deg cell
        y_first, y_last = self.vod_years
        months = sorted(f.split('.')[0] for f in os.listdir(self.vod_tif_dir) if f.endswith('.tif'))
        ds = gdal.Open(self.vod_tif_dir + months[0] + '.tif')
        gt = ds.GetGeoTransform()
        nrow, ncol = ds.RasterYSize, ds.RasterXSize
        ds = None
        idx = {m: i for i, m in enumerate(months)}
        need = [f'{y}{m:02d}01' for y in range(y_first, y_last + 1) for m in range(1, 13)]
        sel = np.array([idx.get(m, -1) for m in need])
        print('VOD | dic values per cell:', len(months), f'({months[0]} .. {months[-1]})',
              '| months missing, left NaN:', [m for m in need if m not in idx])
        lon, lat = d['lon'].values, d['lat'].values
        rr = np.floor((lat - gt[3]) / gt[5]).astype(int)
        cc = np.floor((lon - gt[0]) / gt[1]).astype(int)
        ok = (rr >= 0) & (rr < nrow) & (cc >= 0) & (cc < ncol)
        vod_dic = T.load_npy_dir(self.vod_dic_dir)
        cell = {}
        for key in set(zip(rr[ok], cc[ok])):
            v = vod_dic.get((int(key[0]), int(key[1])))
            if v is None or len(v) != len(months):
                continue
            v = np.array(v, dtype=float)
            v = np.where(sel >= 0, v[np.maximum(sel, 0)], np.nan)
            v[(v <= 0) | (v > 5) | ~np.isfinite(v)] = np.nan
            cell[key] = v
        del vod_dic
        arr = np.full((len(d), len(need)), np.nan, dtype=np.float32)
        for i in np.where(ok)[0]:
            v = cell.get((rr[i], cc[i]))
            if v is not None:
                arr[i] = v
        print('VOD | 0.25 deg cells used:', len(cell))
        out['VOD'] = self.rel_change(E, arr, window_dic, d, y_first, y_last, years, w, 'VOD')
        out.to_csv(outf)
        return out

    def rel_change(self, E, arr, window_dic, d, y_first, y_last, years, w, name):
        ## GS mean per pixel and year -> (value - pixel mean of the record) / mean x 100 -> area-weighted mean
        v = E.window_mean(arr, window_dic, d.index, y_first)
        v[:, (years < y_first) | (years > y_last)] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            rel = (v / np.nanmean(v, axis=1)[:, None] - 1) * 100
        print(name, '| pixels with a GS value:', int(np.isfinite(v).any(axis=1).sum()), 'of', len(d))
        return self.wmean(rel, w)

    def long_lai_series(self, d, tag=''):
        ## regional GS LAI relative change per dataset (rows = 1982-2024), cached
        outf = self.outdir + f'LAI_GS_1982_2024_regional_4datasets{tag}.csv'
        if os.path.isfile(outf):
            return pd.read_csv(outf, index_col=0)
        from MODIS_Terra_GS_extraction import MODIS_Terra_GS_extraction
        E = MODIS_Terra_GS_extraction()
        years = np.arange(1982, 2025)
        E.year_list = list(years)
        gs = T.load_df(self.gs_dir + 'growing_season_MODIS_Terra.df').loc[d.index]
        window_dic = E.monthly_window(gs)
        w = d['area_weight'].values
        out = pd.DataFrame(index=years)
        for name, (fdir, y_first, y_last) in self.lai_long_dic.items():
            spatial_dic = T.load_npy_dir(fdir)
            n = (y_last - y_first + 1) * 12
            arr = np.full((len(d), n), np.nan, dtype=np.float32)
            n_bad = 0
            for i, pix in enumerate(d.index):
                if pix in spatial_dic:
                    v = np.array(spatial_dic[pix], dtype=float)
                    if len(v) == n:
                        arr[i] = v
                    else:
                        n_bad += 1
            del spatial_dic
            arr[arr < 0] = np.nan
            v = E.window_mean(arr, window_dic, d.index, y_first)
            v[:, years > y_last] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                rel = (v / np.nanmean(v, axis=1)[:, None] - 1) * 100
            out[name] = self.wmean(rel, w)
            print(name, '| pixels with a GS LAI:', int(np.isfinite(v).any(axis=1).sum()), 'of', len(d),
                  '| other series length:', n_bad)
            del arr, v, rel
        out['MODIS'] = self.lai_series(d, tag)['All'].reindex(years)
        out.to_csv(outf)
        return out

    def fig_sif_check_lpdr(self):
        ## 2026-12-17 (SI): is the 2020-2024 LHSIF drop real? series from VOD_processing.LPDR_regional (MODIS LAI,
        ##   LHSIF, VODCA, LPDR VOD; megadrought region, GS, departure from each series' 2003-2019 mean, %) + SPEI24
        ## output: Fig_SI_SIF_check_LPDR.png / .pdf
        lp_dir = this_root + rf'Result2\04_water_carbon\LPDR\\'
        ser = pd.read_csv(lp_dir + 'SIF_check_LPDR_series.csv', index_col=0)
        ## 2026-12-20: + GOME-2B / GOME-2C SIF (KNMI SIFTER v3, direct retrievals; LHSIF_processing.GOME2B_SIF.regional):
        ##   GOME-2B as departure from its own 2013-2019 mean (record starts 2013); GOME-2C (from 2019) shifted so its
        ##   2019-2023 mean equals that of GOME-2B (overlap), i.e. same reference, its own year-to-year shape
        g2 = {}
        for sat in ['GOME2B', 'GOME2C']:
            f = lp_dir + f'{sat}_GS_regional_megadrought.csv'
            if os.path.isfile(f):
                g2[sat] = pd.read_csv(f, index_col=0)['rel']
        if 'GOME2B' in g2:
            b = g2['GOME2B'] - g2['GOME2B'].loc[2013:2019].mean()
            ser['GOME-2B SIF'] = b.reindex(ser.index)
            if 'GOME2C' in g2:
                c = g2['GOME2C'] - g2['GOME2C'].loc[2019:2023].mean() + b.loc[2019:2023].mean()
                ser['GOME-2C SIF'] = c.reindex(ser.index)
            print(ser.loc[2013:2024].round(1).to_string())
        sp = self.spei_series(None, '_megadrought').loc[2000:2024]   ## cached by time_series_long
        cols = {'MODIS LAI': self.lai_colors['MODIS'], 'LHSIF': self.lai_colors['SIF'],
                'VODCA VOD': self.lai_colors['VOD'], 'LPDR VOD': '#1B9E77', 'GOME-2B SIF': '#B23A7A',
                'GOME-2C SIF': '#E6A1C6'}
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(2, 1, figsize=(self.figsize[0] * 0.75, self.figsize[1] * 1.1), sharex=True,
                                    gridspec_kw={'height_ratios': [2.2, 1], 'hspace': 0.12})
            ax = axs[0]
            ax.axhline(0, color='grey', lw=0.8)
            ax.axvspan(2019.5, 2024.5, color='#EEEEEE', zorder=0)
            for c in ser:
                ax.plot(ser.index, ser[c], color=cols[c], lw=2.4, marker='o', ms=3.5, label=c,
                        ls='--' if c == 'GOME-2C SIF' else '-')
            ax.set_ylabel('Relative change (%)', fontsize=self.map_fs + 1)   ## 2026-12-20 (Wen); reference periods in the caption
            ax.legend(frameon=False, ncol=3, fontsize=self.map_fs - 3)
            ax.spines[['top', 'right']].set_visible(False)
            ax.text(-0.08, 1.02, 'a', transform=ax.transAxes, fontsize=self.map_fs + 6, fontweight='bold')
            ax = axs[1]
            ax.axhline(0, color='grey', lw=0.8)
            ax.axvspan(2019.5, 2024.5, color='#EEEEEE', zorder=0)
            ax.plot(sp.index, sp['SPEI24'], color=self.scale_colors[24], lw=2.4)
            ax.set_ylabel('SPEI24', fontsize=self.map_fs + 1)
            ax.spines[['top', 'right']].set_visible(False)
            ax.text(-0.08, 1.02, 'b', transform=ax.transAxes, fontsize=self.map_fs + 6, fontweight='bold')
            ax.set_xlim(1999.5, 2024.5)
            self.min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + 'Fig_SI_SIF_check_LPDR.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Fig_SI_SIF_check_LPDR.pdf', bbox_inches='tight')
            plt.savefig(this_root + rf'coworkplayground\figures\FigS_SIF_check_LPDR.pdf', bbox_inches='tight')   ## paper SI
            plt.close()

    def fig5(self):
        ## 2026-12-18: Fig. 5, greening pixels only (MODIS GS LAI relative trend > +0.5 %/yr) of shrublands and
        ##   grasslands in the megadrought region (numbers: MODIS_Terra_fig5.py, fig5_summary.csv, set 'greening',
        ##   area-weighted means), MODIS 2000-2024; expected vs observed left out for now
        ## b ln(LAI) trend = cover expansion (RAP total cover) + within-cover greening (LAI per cover), OLS slopes as c
        ## b heatmap: RAP cover trend by plant group (rows) x vegetation type (columns), percentage points / yr
        ## 2026-12-19 (Wen): a = cover heatmap, b = cover share bars (swapped back, no panel titles), c = temporal attribution of the
        ##   cover expansion (model 2, MODIS_Terra_fig5.cover_attribution, fig5_cover_attribution.csv): observed ln F
        ##   trend = winter P (Oct-Mar) + monsoon P (Jul-Sep) + VPD + residual; the LAI attribution panel dropped
        ## output: Fig5_maintain_LAI.png / .pdf (+ coworkplayground\figures\Fig5_maintain_LAI.pdf)
        from matplotlib.colors import TwoSlopeNorm
        f5 = this_root + rf'Result2\03_response\MODIS_Terra_fig5\\'
        t = pd.read_csv(f5 + 'fig5_summary.csv')
        t = t[t['set'] == 'greening'].set_index('group')
        groups = ['Shrub', 'Grass annual', 'Grass perennial', 'All three']
        glab = ['Shrubland', 'Annual\ngrassland', 'Perennial\ngrassland', 'All']
        t = t.reindex(groups)
        x = np.arange(len(groups))
        fs = self.map_fs + 1

        def style(ax, ylab, letter, title, ncol):
            ax.axhline(0, color='k', lw=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(glab, fontsize=fs - 3)
            ax.set_ylabel(ylab, fontsize=fs - 1)
            ax.tick_params(axis='y', labelsize=fs - 4)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_title(title, fontsize=fs, loc='left', pad=12)
            ax.text(-0.22, 1.05, letter, transform=ax.transAxes, fontsize=fs + 6, fontweight='bold')
            ax.legend(frameon=False, fontsize=fs - 4, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=ncol,
                      handlelength=1.2, columnspacing=1.2)

        with plt.rc_context(self.font):
            ## 2026-12-19: row 1 a (cover heatmap), b (cover share bars); row 2 c (attribution of the LAI trend)
            ## 2026-12-19 (Wen): row 2 = c, RAP cover time series 1986-2024 per plant group (c, d of the attribution
            ##   dropped)
            ## 2026-12-20: row 3 = d, cover trajectory classes (recovery vs expansion beyond the pre-megadrought level)
            fig = plt.figure(figsize=(19, 17))
            gsp = fig.add_gridspec(3, 2, width_ratios=[1, 1.2], height_ratios=[0.8, 0.75, 0.55], wspace=0.45,
                                   hspace=0.55)
            ## b (2026-12-18, drawn second): share (%) of the LAI trend from cover expansion vs within-cover greening,
            ##   100% horizontal bars, rows as the heatmap
            ax = fig.add_subplot(gsp[0, 0])   ## 2026-12-19 (final): share bars = panel a
            rows_b = groups[:-1]
            rlab_b = ['Shrubland', 'Annual grassland', 'Perennial grassland']
            ## 2026-12-19: shares from the same OLS decomposition as c (fig5_greening_attribution.csv): cover expansion /
            ##   observed; > 100 % (within-cover term slightly negative, not significant) drawn as 100 % and labelled
            ##   '\u2248100%'
            ta_b = pd.read_csv(f5 + 'fig5_greening_attribution.csv').set_index(['group', 'term'])['mean']
            share_raw = np.array([ta_b[(g, 'h_cover')] / ta_b[(g, 'h_obs')] * 100 for g in rows_b])
            share = np.clip(share_raw, 0, 100)
            yb = np.arange(len(rows_b))
            ax.barh(yb, share, 0.5, color='#17765E', label='Cover expansion')
            ax.barh(yb, 100 - share, 0.5, left=share, color='#D5E6E0', label='Within-cover greening')
            for yi, sh, sr in zip(yb, share, share_raw):
                ax.text(sh - 2, yi, f'{sr:.0f}%' if sr <= 100 else '\u2248100%', ha='right', va='center',
                        fontsize=fs + 1, fontweight='bold', color='white')
            ax.set_yticks(yb)
            ax.set_yticklabels(rlab_b, fontsize=fs - 2, color='black')
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.tick_params(axis='x', labelsize=fs - 4, colors='black', length=0)
            ax.tick_params(axis='y', length=0)
            ax.grid(axis='x', color='#E4E7EB', lw=1)
            ax.set_axisbelow(True)
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            ax.set_xlabel('Share of the LAI trend (%)', fontsize=fs - 3, color='black')
            leg = ax.legend(frameon=False, fontsize=fs - 3, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2,
                            handlelength=1.0, columnspacing=2.0)
            for tx, c_ in zip(leg.get_texts(), ['#17765E', '#52606D']):
                tx.set_color(c_)
            ## 2026-12-19: no panel titles (Wen)
            ax.annotate('a', xy=(0, 1), xycoords='axes fraction', xytext=(-175, 30), textcoords='offset points',
                        fontsize=fs + 6, fontweight='bold', va='bottom')
            ## b heatmap of cover trends (2026-12-18: rows = vegetation types, columns = plant groups, labels on top,
            ##   white gaps, muted teal (+) / brown (-) scale, values in the cells, no colour bar)
            from matplotlib.colors import LinearSegmentedColormap
            from matplotlib.patches import Rectangle
            ax = fig.add_subplot(gsp[0, 1])   ## 2026-12-19 (final): heatmap = panel b
            comps = [c for c in ['TRE', 'SHR', 'PFG', 'AFG', 'BGR'] if f'f_{c}' in t.columns]
            clab = {'TRE': 'Trees', 'SHR': 'Shrubs', 'PFG': 'Perennial\ngrass', 'AFG': 'Annual\ngrass',
                    'BGR': 'Bare\nground'}
            rows_g = groups[:-1]
            rlab = ['Shrubland', 'Annual grassland', 'Perennial grassland']
            M = np.array([[t.loc[g, f'f_{c}'] for c in comps] for g in rows_g])
            vmax = np.nanmax(np.abs(M))
            cmap = LinearSegmentedColormap.from_list('cov', ['#A0561F', '#E9D6C4', '#F7F5F0', '#C9DDD4', '#127A5C'])
            norm = TwoSlopeNorm(0, -vmax, vmax)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    v = M[i, j]
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=cmap(norm(v)), ec='white', lw=3))
                    ax.text(j, i, f'{v:+.2f}', ha='center', va='center', fontsize=fs - 1,
                            color='white' if abs(v) > 0.55 * vmax else '#1F2933')
            ax.set_xlim(-0.5, M.shape[1] - 0.5)
            ax.set_ylim(M.shape[0] - 0.5, -0.5)
            ax.set_aspect('equal')
            ax.set_xticks(range(len(comps)))
            ax.set_xticklabels([clab[c] for c in comps], fontsize=fs - 3, color='black')
            ax.xaxis.tick_top()
            ax.set_yticks(range(len(rows_g)))
            ax.set_yticklabels(rlab, fontsize=fs - 2, color='black')
            ax.tick_params(length=0)
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            ax.annotate('Cover trend 2000\u20132024 (% cover per year)', xy=(0, 1), xycoords='axes fraction',
                        xytext=(0, 52), textcoords='offset points', fontsize=fs - 4, color='black', va='bottom')
            ax.annotate('b', xy=(0, 1), xycoords='axes fraction', xytext=(-175, 52), textcoords='offset points',
                        fontsize=fs + 6, fontweight='bold', va='bottom')
            ## c (2026-12-20, grouped bars instead of time series; the time series go to the SI) change in cover of the
            ##   greening pixels relative to 1986-1999 (% cover), one panel per vegetation type: for total cover and each
            ##   plant group the initial change (2000-2004 - 1986-1999) and the net change (2020-2024 - 1986-1999), the
            ##   two quantities classified in d; area-weighted means, error bars = 95 % CI of a 1 deg block bootstrap
            ##   (fig5_period_change.csv, MODIS_Terra_fig5.period_change_summary)
            pc = pd.read_csv(f5 + 'fig5_period_change.csv')
            pc = pc[pc['set'] == 'greening']
            vars_c = [('F', 'Total'), ('TRE', 'Tree'), ('SHR', 'Shrub'), ('AFG', 'Annual\ngrass'),
                      ('PFG', 'Perennial\ngrass'), ('BGR', 'Bare\nground')]
            vars_c = [v for v in vars_c if v[0] in set(pc['variable'])]
            mcol = {'ini': ('Initial change (2000\u20132004)', '#D7B98E'), 'net': ('Long-term change (2020\u20132024)', '#4F7F6A')}
            vlab = {'Shrub': 'Shrubland', 'Grass annual': 'Annual grassland', 'Grass perennial': 'Perennial grassland'}
            sub = gsp[1, :].subgridspec(1, len(groups[:-1]), wspace=0.22)
            xx = np.arange(len(vars_c))
            bw = 0.38
            for k, g in enumerate(groups[:-1]):
                ax = fig.add_subplot(sub[0, k])
                ax.axvspan(-0.5, 0.5, color='#EFEFEF', lw=0, zorder=0)   ## total cover, the variable of d
                ax.axhline(0, color='#555555', lw=1)
                for j, (m, (mlab, mc)) in enumerate(mcol.items()):
                    for i, (v, vl) in enumerate(vars_c):
                        r_ = pc[(pc['group'] == g) & (pc['variable'] == v) & (pc['metric'] == m)]
                        if not len(r_):
                            continue
                        mu, lo, hi = r_[['mean', 'lo95', 'hi95']].values[0]
                        xb = xx[i] + (j - 0.5) * bw
                        ax.bar(xb, mu, bw, color=mc, edgecolor='#1A1A1A' if v == 'F' else 'none', lw=1.2,
                               label=mlab if i == 0 else None, zorder=2)
                        ax.errorbar(xb, mu, yerr=[[mu - lo], [hi - mu]], color='#333333', capsize=3, lw=1.1, zorder=3)
                ax.set_xticks(xx)
                ax.set_xticklabels([vl for _, vl in vars_c], fontsize=fs - 5)
                ax.set_xlim(-0.6, len(vars_c) - 0.4)
                ax.tick_params(axis='x', length=0)
                ax.tick_params(axis='y', labelsize=fs - 4)
                ax.spines[['top', 'right']].set_visible(False)
                ax.set_title(vlab[g], fontsize=fs, loc='left', color='black', fontweight='bold')
                if k == 0:
                    ax.set_ylabel('Change in cover relative\nto 1986\u20131999 (% cover)', fontsize=fs - 1)
                    ax.annotate('c', xy=(0, 1), xycoords='axes fraction', xytext=(-110, 22), textcoords='offset points',
                                fontsize=fs + 6, fontweight='bold', va='bottom')
                if k == 1:
                    ax.legend(frameon=False, fontsize=fs, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2,
                              handlelength=1.4, columnspacing=2)
            ## d (2026-12-20, Wen: drawn like c) change in growing-season LAI of the greening pixels relative to
            ##   1986-1999 (% of the 1986-1999 mean), SNU LAI (1982-2024), one panel per vegetation type: initial change
            ##   (2000-2004) and net change (2020-2024); ratio of area-weighted means, error bars = 95 % CI of a 1 deg
            ##   block bootstrap (fig5_period_change.csv); the trajectory-class heat maps go to the SI
            ##   (fig_trajectory_heatmap_SI)
            sub = gsp[2, :].subgridspec(1, len(groups[:-1]), wspace=0.22)
            for k, g in enumerate(groups[:-1]):
                ax = fig.add_subplot(sub[0, k])
                ax.axhline(0, color='#555555', lw=1)
                for j, (m, (mlab, mc)) in enumerate(mcol.items()):
                    r_ = pc[(pc['group'] == g) & (pc['variable'] == 'LAI_SNU') & (pc['metric'] == m)]
                    if not len(r_):
                        continue
                    mu, lo, hi = r_[['mean', 'lo95', 'hi95']].values[0]
                    xb = (j - 0.5) * bw
                    ax.bar(xb, mu, bw, color=mc, edgecolor='#1A1A1A', lw=1.2, zorder=2)
                    ax.errorbar(xb, mu, yerr=[[mu - lo], [hi - mu]], color='#333333', capsize=3, lw=1.1, zorder=3)
                ax.set_xticks([0])
                ax.set_xticklabels(['Growing-season LAI'], fontsize=fs - 5)
                ax.set_xlim(-1.2, 1.2)
                ax.tick_params(axis='x', length=0)
                ax.tick_params(axis='y', labelsize=fs - 4)
                ax.spines[['top', 'right']].set_visible(False)
                ax.set_title(vlab[g], fontsize=fs, loc='left', color='black', fontweight='bold')
                if k == 0:
                    ax.set_ylabel('Change in LAI relative\nto 1986\u20131999 (%)', fontsize=fs - 1)
                    ax.annotate('d', xy=(0, 1), xycoords='axes fraction', xytext=(-110, 22), textcoords='offset points',
                                fontsize=fs + 6, fontweight='bold', va='bottom')
            paper = this_root + rf'coworkplayground\figures\\'
            plt.savefig(self.outdir + 'Fig5_maintain_LAI.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Fig5_maintain_LAI.pdf', bbox_inches='tight')
            plt.savefig(paper + 'Fig5_maintain_LAI.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig5_maintain_LAI')

    def fig4_cover_trends(self, thr=1.0):
        ## 2026-12-23 (Wen): main Fig. 4, greening expanded vegetation into bare ground, with a shift towards annual
        ##   grasses and trees; all on 2000-2024 (as Figs. 2, 3), greening pixels (MODIS GS LAI relative trend
        ##   2000-2024 > +0.5 %/yr) of shrublands and grasslands in the megadrought region; MODIS + RAP only
        ## a RAP cover trend 2000-2024 of total cover, tree, shrub, annual grass, perennial grass and bare ground per
        ##   vegetation type (% cover per decade, area-weighted mean, 95 % CI of a 1 deg block bootstrap;
        ##   fig5_cover_trends_regional.csv, set 'greening')
        ## 2026-12-23 (Wen): + panel a back (cover expansion vs within-cover greening of the LAI trend 2000-2024, now
        ##   on the same period as the other panels), the panels below move down one letter
        ## c map, what did greening turn into: the plant group with the largest cover trend among tree, shrub, annual
        ##   grass and perennial grass, counted only if >= thr (% cover per decade, 1 = about 2.5 % cover over
        ##   2000-2024, the same absolute rule for all groups; p-values not used, they favour the smooth tree series
        ##   over the noisy annual-grass series); no group >= thr -> 'No clear gain'
        ## d area % of each leading group per vegetation type (the split by a loss of another group >= thr is only in
        ##   the csv, with_loss)
        ## e (2026-12-23) the same as d for the largest loss (group with the most negative trend <= -thr)
        ## thr = 1 for the main figure, 0.5 and 2 for the SI (FigS_cover_trends_thr0.5 / thr2)
        ## the comparisons with 1986-1999 / 2000-2004 are in the SI (fig4_reorganization)
        ## input: MODIS_Terra_fig5.py cover_trends() -> fig5_cover_trends.df, fig5_cover_trends_regional.csv
        ## input: + fig5_greening_attribution.csv (panel a)
        ## output: Fig4_cover_trends.png / .pdf (+ coworkplayground\figures\Fig4_cover_trends.pdf), Fig4_cover_trends_d.csv,
        ##   Fig4_cover_trends_gain_x_loss.csv (area % of the greening area per largest gain x largest loss, for the text)
        import cartopy.crs as ccrs
        from matplotlib.colors import ListedColormap, BoundaryNorm
        import matplotlib.patches as mpatches
        f5 = this_root + rf'Result2\03_response\MODIS_Terra_fig5\\'
        groups = ['Shrub', 'Grass annual', 'Grass perennial']
        glab = {'Shrub': 'Shrubland', 'Grass annual': 'Annual grassland', 'Grass perennial': 'Perennial grassland'}
        fs = self.map_fs + 1
        name = 'Fig4_cover_trends' if thr == 1.0 else f'FigS_cover_trends_thr{thr:g}'
        X = T.load_df(f5 + 'fig5_cover_trends.df')
        comp = ['TRE', 'SHR', 'AFG', 'PFG']
        X = X[X[[f'tr_{c}' for c in comp]].notna().all(axis=1)].copy()
        tr = X[[f'tr_{c}' for c in comp]].values * 10   ## % cover per decade
        gain = tr >= thr
        X['lead'] = np.where(gain.any(axis=1), np.array(comp)[np.where(gain, tr, -np.inf).argmax(axis=1)], 'none')
        X['with_loss'] = (tr <= -thr).any(axis=1)
        leads = [('TRE', 'Tree', '#5E7D5B'), ('SHR', 'Shrub', '#A3B18A'), ('AFG', 'Annual grass', '#E3B04B'),
                 ('PFG', 'Perennial grass', '#B07A4F'), ('none', 'No clear gain', '#C9C3D9')]
        G = X[X['greening']]
        rows = []
        for g in groups:
            S = G[G['group5'] == g]
            w = S['area_weight']
            for k, lab, _ in leads:
                for wl in [False, True]:
                    m_ = ((S['lead'] == k) & (S['with_loss'] == wl)).values
                    r = {'group': g, 'leading_gain': lab, 'with_loss': wl, 'n_pix': int(m_.sum()),
                         'area_%': w[m_].sum() / w.sum() * 100}
                    for c in comp + ['BGR']:
                        if f'tr_{c}' in S.columns and m_.sum():
                            r[f'mean_trend_{c}_per_decade'] = np.average(S.loc[m_, f'tr_{c}'], weights=w[m_]) * 10
                    rows.append(r)
        dtab = pd.DataFrame(rows)
        dtab.to_csv(self.outdir + f'{name}_d.csv', index=False)
        print(dtab.groupby(['group', 'leading_gain'])['area_%'].sum().round(1).unstack().to_string())
        ## 2026-12-23 (Wen): the largest loss only for the text (no panel): group with the most negative trend <= -thr,
        ##   else 'No clear loss'; area % per vegetation type and the cross table largest gain x largest loss
        lname = {'TRE': 'Tree', 'SHR': 'Shrub', 'AFG': 'Annual grass', 'PFG': 'Perennial grass'}
        lossm = tr <= -thr
        X['lead_loss'] = np.where(lossm.any(axis=1), np.array(comp)[np.where(lossm, tr, np.inf).argmin(axis=1)],
                                  'none')
        G = X[X['greening']]
        xt = []
        for g in groups:
            S = G[G['group5'] == g]
            w = S['area_weight']
            ct = pd.crosstab(S['lead'].map(lname).fillna('No clear gain'),
                             S['lead_loss'].map(lname).fillna('No clear loss'), values=w, aggfunc='sum',
                             normalize=True) * 100
            ct = ct.stack().rename('area_%').reset_index()
            ct.columns = ['largest_gain', 'largest_loss', 'area_%']
            ct.insert(0, 'group', g)
            xt.append(ct)
        xt = pd.concat(xt)
        xt.to_csv(self.outdir + f'{name}_gain_x_loss.csv', index=False)
        print(xt.groupby(['group', 'largest_loss'])['area_%'].sum().round(1).unstack().to_string())
        ta = pd.read_csv(f5 + 'fig5_greening_attribution.csv').set_index(['group', 'term'])['mean']
        pc = pd.read_csv(f5 + 'fig5_cover_trends_regional.csv')
        pc = pc[pc['set'] == 'greening']
        xg = np.arange(len(groups))
        with plt.rc_context(self.font):
            ## 2026-12-24 (Wen): d = gain x loss matrices (replace the d / e bars), taller figure for three matrices
            fig = plt.figure(figsize=(22, 14))   ## 2026-12-24 (Wen): matrices in one row, smaller map
            gsp = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[0.52, 0.85], wspace=0.12,
                                   hspace=0.14)   ## 2026-12-23 (Wen): less gap between rows
            top = gsp[0, :].subgridspec(1, 2, width_ratios=[0.8, 1.28], wspace=0.17)   ## 2026-12-23: b wider; a wider to the right (Wen)
            ## a cover expansion vs within-cover greening, 100 % horizontal bars
            ax = fig.add_subplot(top[0, 0])
            ax_a = ax
            share_raw = np.array([ta[(g, 'h_cover')] / ta[(g, 'h_obs')] * 100 for g in groups])
            share = np.clip(share_raw, 0, 100)
            yb = np.arange(len(groups))
            ax.barh(yb, share, 0.55, color='#17765E', label='Cover expansion')
            ax.barh(yb, 100 - share, 0.55, left=share, color='#D5E6E0', label='Within-cover greening')
            for yi, sh, sr in zip(yb, share, share_raw):
                ax.text(sh - 2, yi, f'{sr:.0f}%' if sr <= 100 else '\u2248100%', ha='right', va='center',
                        fontsize=fs, fontweight='bold', color='white')
            ax.set_yticks(yb)
            ax.set_yticklabels([glab[g].replace(' ', '\n') for g in groups], fontsize=fs - 2)
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.tick_params(axis='x', labelsize=fs - 4, colors='black', length=0)
            ax.tick_params(axis='y', length=0)
            ax.grid(axis='x', color='#E4E7EB', lw=1)
            ax.set_axisbelow(True)
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            ax.set_xlabel('Percentage of the LAI trend 2000\u20132024 (%)', fontsize=fs - 3, color='black')
            ax.legend(frameon=False, fontsize=fs - 4, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2,
                      handlelength=1.0, columnspacing=1.2)
            ax.annotate('a', xy=(0, 1), xycoords='axes fraction', xytext=(-12, 4), textcoords='offset points',
                        fontsize=fs + 6, fontweight='bold', va='bottom', ha='right')   ## next to the legend (Wen)
            ## b cover trends by plant group
            ax = fig.add_subplot(top[0, 1])
            ax_b = ax
            comps = [('F', 'Total cover', '#4A4F55'), ('TRE', 'Tree', '#5E7D5B'), ('SHR', 'Shrub', '#A3B18A'),
                     ('AFG', 'Annual\ngrass', '#E3B04B'), ('PFG', 'Perennial\ngrass', '#B07A4F'),   ## two lines (Wen)
                     ('BGR', 'Bare ground', '#CFC6B8')]
            nb = len(comps)
            bw = 0.8 / nb
            ax.axhline(0, color='#555555', lw=1)
            for i, g in enumerate(groups):
                for j, (v, lab, col) in enumerate(comps):
                    r_ = pc[(pc['group'] == g) & (pc['variable'] == v)]
                    if not len(r_):
                        continue
                    mu, lo, hi = r_[['mean', 'lo95', 'hi95']].values[0]
                    xb = i + (j - (nb - 1) / 2) * bw
                    ax.bar(xb, mu, bw * 0.92, color=col, lw=0, label=lab if i == 0 else None, zorder=2)
                    ax.errorbar(xb, mu, yerr=[[mu - lo], [hi - mu]], color='#333333', capsize=2.5, lw=1, zorder=3)
            for xi in xg[:-1]:
                ax.axvline(xi + 0.5, color='#E4E7EB', lw=1, zorder=0)
            ax.set_xticks(xg)
            ax.set_xticklabels([glab[g].replace(' ', '\n') for g in groups], fontsize=fs - 3)
            ax.set_xlim(-0.55, len(groups) - 0.45)
            ax.tick_params(axis='x', length=0)
            ax.tick_params(axis='y', labelsize=fs - 4)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_ylabel('Cover trend, 2000\u20132024\n(% cover per decade)', fontsize=fs - 2)
            ax.legend(frameon=False, fontsize=fs - 4, loc='lower left', bbox_to_anchor=(-0.01, 1.0), ncol=6,
                      handlelength=0.9, handletextpad=0.4, columnspacing=0.9)   ## 2026-12-23: one row, b taller
            ax.annotate('b', xy=(0, 1), xycoords='axes fraction', xytext=(-12, 4), textcoords='offset points',
                        fontsize=fs + 6, fontweight='bold', va='bottom', ha='right')   ## next to the legend, as a
            ## c map, leading gain
            bot = gsp[1, :].subgridspec(1, 2, width_ratios=[0.8, 1.5], wspace=0.32)   ## c | d; 2026-12-24 (Wen): map smaller; wider gap for the row labels of d (was 0.12)
            right = bot[0, 1].subgridspec(1, 3, wspace=0.06)   ## 2026-12-24 (Wen): d, one gain x loss matrix per vegetation type, in one row
            ax = fig.add_subplot(bot[0, 0], projection=ccrs.PlateCarree())
            ax_c = ax
            ax.set_anchor('NW')   ## 2026-12-23 (Wen): map to the left / top of its cell, no white space
            lcode = {k: i + 1 for i, (k, _, _) in enumerate(leads)}
            code = np.where(~X['greening'], 0, X['lead'].map(lcode)).astype(float)
            cats = [('Not greening', '#EDEDED')] + [(lab.replace('No clear', 'No substantial'), col)   ## 2026-12-24 (Wen)
                                                    for k, lab, col in leads]
            ax.imshow(self.pix_map(X.assign(code=code), 'code'), cmap=ListedColormap([c for _, c in cats]),
                      norm=BoundaryNorm(np.arange(-0.5, len(cats)), len(cats)), extent=self.extent,
                      transform=ccrs.PlateCarree(), interpolation='nearest')
            self.map_axes(ax, '', '')
            ax.text(-0.06, 1.01, 'c', transform=ax.transAxes, fontsize=fs + 6, fontweight='bold', va='bottom',
                    ha='right')
            hs = [mpatches.Patch(color=c, label=l) for l, c in cats[1:] + [cats[0]]]
            ax.legend(handles=hs, loc='upper left', bbox_to_anchor=(0, -0.05), ncol=2, frameon=False,   ## 2026-12-24: 2 columns, the map is smaller
                      fontsize=fs - 3, handlelength=1.2, labelspacing=0.4, columnspacing=1.2,
                      title='Plant group with the largest gain', title_fontsize=fs - 3)
            ## d (2026-12-24, Wen: replaces the d / e bars) gain x loss matrix per vegetation type: area % of the
            ##   greening area with each largest gain (columns, >= thr) and largest loss (rows, <= -thr); the column
            ##   sums are the former d (largest gain), the row sums the former e (largest loss); a group cannot be the
            ##   largest gain and the largest loss of the same pixel (grey '-'); same table as {name}_gain_x_loss.csv
            gcols = ['Tree', 'Shrub', 'Annual grass', 'Perennial grass', 'No clear gain']
            lrows = ['Tree', 'Shrub', 'Annual grass', 'Perennial grass', 'No clear loss']
            tick = {'Tree': 'Tree', 'Shrub': 'Shrub', 'Annual grass': 'Annual\ngrass',
                    'Perennial grass': 'Perennial\ngrass', 'No clear gain': 'No substantial\ngain',
                    'No clear loss': 'No substantial\nloss'}   ## 2026-12-24 (Wen): 'No substantial', labels only (csv keeps 'No clear')
            mlev = [0, 1, 2, 5, 10, 15, 20, 30, 50]
            mcmap = ListedColormap(plt.get_cmap('Purples')(np.linspace(0.08, 0.95, len(mlev) - 1)))
            mnorm = BoundaryNorm(mlev, mcmap.N)
            ax_d = None
            mat_axs = []
            for j, g in enumerate(groups):
                ax = fig.add_subplot(right[0, j])
                mat_axs.append(ax)
                if j == 0:
                    ax_d = ax
                M = (xt[xt['group'] == g].pivot_table(index='largest_loss', columns='largest_gain', values='area_%',
                                                      aggfunc='sum').reindex(index=lrows, columns=gcols).fillna(0.)
                     .to_numpy(dtype=float, copy=True))
                for i in range(4):
                    M[i, i] = np.nan
                ax.imshow(np.ma.masked_invalid(M), cmap=mcmap, norm=mnorm, aspect='equal')
                for i in range(5):
                    for k in range(5):
                        v = M[i, k]
                        if np.isnan(v):
                            ax.add_patch(plt.Rectangle((k - 0.5, i - 0.5), 1, 1, color='#E6E6E6'))
                            ax.text(k, i, '\u2013', ha='center', va='center', fontsize=fs - 3)
                            continue
                        ax.text(k, i, f'{v:.0f}' if v >= 0.5 else ('<1' if v > 0 else '0'), ha='center',
                                va='center', fontsize=fs - 3, color='white' if v >= 20 else 'black')
                ax.set_xticks(np.arange(-0.5, 5), minor=True)
                ax.set_yticks(np.arange(-0.5, 5), minor=True)
                ax.grid(which='minor', color='white', lw=2)
                ax.tick_params(which='both', length=0)
                for sp_ in ax.spines.values():
                    sp_.set_visible(False)
                ax.set_yticks(range(5))
                ax.set_yticklabels([tick[x] for x in lrows] if j == 0 else [], fontsize=fs - 4, linespacing=0.9)   ## left matrix only (Wen)
                ax.set_xticks(range(5))
                ax.set_xticklabels([tick[x] for x in gcols], fontsize=fs - 4, linespacing=0.9, rotation=90)
                if j == 1:   ## one x title, under the middle matrix
                    ax.set_xlabel('Largest gain', fontsize=fs - 3)
                if j == 0:   ## y title on the left matrix only
                    ax.set_ylabel('Largest loss', fontsize=fs - 3)
                ax.set_title(glab[g], fontsize=fs - 3, loc='left')   ## vegetation type above its matrix
                ax.set_anchor('NW')
                if j == 0:
                    ax.annotate('d', xy=(0, 1), xycoords='axes fraction', xytext=(-8, 4), textcoords='offset points',
                                fontsize=fs + 6, fontweight='bold', va='bottom', ha='right')
            self.min_font(fig)   ## 2026-12-23: paper figure standard, >= 6 pt at 183 mm
            ## 2026-12-23 (Wen): b starts where the bars of d / e start (2026-12-24: where matrix d starts); a reaches up to b's y label
            ## 2026-12-24 (Wen): b frame from the left frame of the first matrix to the right frame of the last one
            fig.canvas.draw()
            pb_, pa_ = ax_b.get_position(), ax_a.get_position()
            m0, m1 = mat_axs[0].get_position(original=False), mat_axs[-1].get_position(original=False)
            ax_b.set_position([m0.x0, pb_.y0, m1.x1 - m0.x0, pb_.height])
            ## a: (Wen) same length as before, its left edge (category labels) aligned with the map's latitude labels
            fig.canvas.draw()
            r_ = fig.canvas.get_renderer()
            a_left = min(t.get_window_extent(r_).x0 for t in ax_a.get_yticklabels())
            c_left = ax_c.get_tightbbox(r_).x0
            shift = (c_left - a_left) / fig.bbox.width
            pc_ = ax_c.get_position(original=False)   ## map frame as drawn (anchored NW)
            ax_a.set_position([pa_.x0 + shift, pa_.y0, pc_.x1 - pa_.x0 - shift, pa_.height])   ## a right edge = map right edge
            paper = this_root + rf'coworkplayground\figures\\'
            plt.savefig(self.outdir + f'{name}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'{name}.pdf', bbox_inches='tight')
            plt.savefig(paper + f'{name}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', name)

    def fig3_cover_change(self):
        ## 2026-12-24 (Wen): new Fig. 3, changes in vegetation cover underlying greening and browning (2000-2024)
        ## a LAI trend (% per decade, ln scale) of greening and browning pixels = cover change + within-cover change
        ## b total vegetation cover and bare ground trends (% cover per decade) for the three LAI responses
        ## c the same as a (upper row) and b (lower row) for each vegetation type
        ## input: MODIS_Terra_fig5.py cover_vs_within() -> fig3_cover_change_regional.csv
        ## output: Fig3_cover_change.png / .pdf (+ coworkplayground\\figures)
        from matplotlib.patches import Patch
        t = pd.read_csv(this_root + rf'Result2\03_response\MODIS_Terra_fig5\\' + 'fig3_cover_change_regional.csv')
        t = t.set_index(['group', 'response', 'variable'])
        glab = {'Forest': 'Forest', 'Savanna': 'Savanna', 'Shrub': 'Shrubland', 'Grass annual': 'Annual grassland',
                'Grass perennial': 'Perennial grassland'}
        fs = self.map_fs + 1
        c_cov, c_in = '#17765E', '#A9CFC2'   ## cover change, within-cover change
        c_tot, c_bare = '#4A4F55', '#CFC6B8'   ## as Fig. 4b
        eb = dict(color='#333333', capsize=3, lw=1.1, zorder=4, ls='none')

        def decomp(ax, g):
            for i, r in enumerate(['Greening', 'Browning']):
                for k, (v, col) in enumerate([('h_cover', c_cov), ('h_within', c_in)]):
                    mu, lo, hi = t.loc[(g, r, v), ['mean', 'lo95', 'hi95']]
                    ax.bar(i + (k - 0.5) * 0.36, mu, 0.33, color=col, lw=0, zorder=2)
                    ax.errorbar(i + (k - 0.5) * 0.36, mu, yerr=[[mu - lo], [hi - mu]], **eb)
                ob = t.loc[(g, r, 'h_obs'), 'mean']
                ax.plot([i - 0.42, i + 0.42], [ob, ob], color='black', lw=2.2, zorder=5)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(['Greening', 'Browning'], fontsize=fs)
            ax.set_xlim(-0.6, 1.6)

        def cover(ax, g):
            for i, r in enumerate(['Greening', 'Weak change', 'Browning']):
                for k, (v, col) in enumerate([('cov', c_tot), ('bare', c_bare)]):
                    mu, lo, hi = t.loc[(g, r, v), ['mean', 'lo95', 'hi95']]
                    ax.bar(i + (k - 0.5) * 0.38, mu, 0.35, color=col, lw=0, zorder=2)
                    ax.errorbar(i + (k - 0.5) * 0.38, mu, yerr=[[mu - lo], [hi - mu]], **eb)
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(['Greening', 'Weak\nchange', 'Browning'], fontsize=fs)
            ax.set_xlim(-0.6, 2.6)

        def style(ax):
            ax.axhline(0, color='#555555', lw=1)
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(axis='x', length=0)
            ax.tick_params(axis='y', labelsize=fs)

        lim = lambda vs: (min(0, t[t.index.get_level_values(2).isin(vs)]['lo95'].min()) * 1.08,
                          t[t.index.get_level_values(2).isin(vs)]['hi95'].max() * 1.12)
        lab_h = 'LAI trend, 2000\u20132024\n(% per decade)'
        lab_c = 'Cover trend, 2000\u20132024\n(% cover per decade)'
        from matplotlib.lines import Line2D
        leg_h = [Patch(color=c_cov, label='Cover change'), Patch(color=c_in, label='Within-cover change'),
                 Line2D([], [], color='black', lw=2.2, label='Total LAI trend')]
        leg_c = [Patch(color=c_tot, label='Total vegetation cover'), Patch(color=c_bare, label='Bare ground')]
        dec = t[t.index.get_level_values(1) != 'Weak change']
        dec = dec[dec.index.get_level_values(2).isin(['h_cover', 'h_within', 'h_obs'])]
        ylim_h = (dec['lo95'].min() * 1.08, dec['hi95'].max() * 1.12)
        ylim_c = lim(['cov', 'bare'])
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(20, 16))
            gsp = fig.add_gridspec(2, 1, height_ratios=[1, 2.1], hspace=0.2)
            low = gsp[1].subgridspec(2, 1, hspace=0.14)
            top = gsp[0].subgridspec(1, 2, wspace=0.2)
            for k, (fn, yl, leg, let) in enumerate([(decomp, lab_h, leg_h, 'a'), (cover, lab_c, leg_c, 'b')]):
                ax = fig.add_subplot(top[0, k])
                fn(ax, 'All')
                style(ax)
                ax.set_ylabel(yl, fontsize=fs)
                ax.legend(handles=leg, frameon=False, fontsize=fs, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0),
                          handlelength=1.0, columnspacing=1.2)
                ax.annotate(let, xy=(0, 1), xycoords='axes fraction', xytext=(-12, 6), textcoords='offset points',
                            fontsize=fs + 6, fontweight='bold', va='bottom', ha='right')
            for row, (fn, yl, yli) in enumerate([(decomp, lab_h, ylim_h), (cover, lab_c, ylim_c)]):
                sub = low[row].subgridspec(1, 5, wspace=0.08)
                for j, g in enumerate(glab):
                    ax = fig.add_subplot(sub[0, j])
                    fn(ax, g)
                    style(ax)
                    ax.set_ylim(*yli)
                    if row == 0:
                        ax.set_title(glab[g], fontsize=fs, loc='left')
                    if j == 0:
                        ax.set_ylabel(yl, fontsize=fs)
                        if row == 0:
                            ax.annotate('c', xy=(0, 1), xycoords='axes fraction', xytext=(-12, 6),
                                        textcoords='offset points', fontsize=fs + 6, fontweight='bold', va='bottom',
                                        ha='right')
                    else:
                        ax.set_yticklabels([])
            self.min_font(fig)
            plt.savefig(self.outdir + 'Fig3_cover_change.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Fig3_cover_change.pdf', bbox_inches='tight')
            plt.savefig(this_root + rf'coworkplayground\figures\Fig3_cover_change.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig3_cover_change')

    def fig4_composition(self, thr=1.0):
        ## 2026-12-24 (Wen): new Fig. 4, shifts in plant composition under greening, weak change and browning (2000-2024),
        ##   all five vegetation types of the megadrought region; does composition also reorganize where LAI changed little?
        ## a RAP cover trend of total cover, each plant group and bare ground per LAI response (% cover per decade, 95 % CI, 1 deg block bootstrap)
        ## b area % per vegetation type and LAI response: gains only / gains and losses (reorganization: at least one group
        ##   >= thr and another <= -thr % cover per decade in the same pixel) / losses only / no substantial change
        ## c map of the same four classes
        ## d largest gain x largest loss per LAI response, area %, as the former Fig. 4d
        ## input: fig3_cover_change.df (MODIS_Terra_fig5.py cover_vs_within)
        ## output: Fig4_composition(_thr*).png / .pdf, _classes.csv (+ sig_both: gain and loss both also p < 0.05),
        ##   _trends.csv, _gain_x_loss.csv
        import cartopy.crs as ccrs
        from matplotlib.colors import ListedColormap, BoundaryNorm
        import matplotlib.patches as mpatches
        name = 'Fig4_composition' if thr == 1.0 else f'FigS_composition_thr{thr:g}'
        fs = self.map_fs + 1
        X = T.load_df(this_root + rf'Result2\03_response\MODIS_Terra_fig5\\' + 'fig3_cover_change.df')
        comp = ['TRE', 'SHR', 'AFG', 'PFG']
        cname = np.array(['Tree', 'Shrub', 'Annual grass', 'Perennial grass'])
        ccol = ['#5E7D5B', '#A3B18A', '#E3B04B', '#B07A4F']
        X = X[X[[f'tr_{c}' for c in comp]].notna().all(axis=1)].copy()
        tr = X[[f'tr_{c}' for c in comp]].values * 10
        p = X[[f'p_{c}' for c in comp]].values
        gain, loss = (tr >= thr).any(axis=1), (tr <= -thr).any(axis=1)
        X['code'] = np.select([gain & ~loss, gain & loss, loss & ~gain], [1, 2, 3], 4)
        X['sig_both'] = ((tr >= thr) & (p < 0.05)).any(axis=1) & ((tr <= -thr) & (p < 0.05)).any(axis=1)
        X['g'] = np.where(gain, cname[tr.argmax(axis=1)], 'none')
        X['l'] = np.where(loss, cname[tr.argmin(axis=1)], 'none')
        classes = [(1, 'Gains only', '#8DB6A3'), (2, 'Gains and losses', '#6A5A8C'), (3, 'Losses only', '#C98B6B'),
                   (4, 'No substantial change', '#DDDDDD')]
        resp = ['Greening', 'Weak change', 'Browning']
        glab = {'All': 'All', 'Forest': 'Forest', 'Savanna': 'Savanna', 'Shrub': 'Shrubland',
                'Grass annual': 'Annual grassland', 'Grass perennial': 'Perennial grassland'}
        rows = []
        for g in glab:
            for r in resp:
                S = X[(X['response'] == r) & ((X['group5'] == g) | (g == 'All'))]
                w = S['area_weight'].values
                rows.append({'group': g, 'response': r, 'n_pix': len(S),
                             **{lab: w[S['code'].values == k].sum() / w.sum() * 100 for k, lab, _ in classes},
                             'sig_both': w[S['sig_both'].values].sum() / w.sum() * 100})
        ct = pd.DataFrame(rows)
        ct.to_csv(self.outdir + f'{name}_classes.csv', index=False)
        print(ct.round(0).to_string())
        ct = ct.set_index(['group', 'response'])
        rng = np.random.default_rng(0)
        rows = []
        for r in resp:
            S = X[X['response'] == r]
            w = S['area_weight'].values
            blk = np.floor(S['lat'].values).astype(int) * 1000 + np.floor(S['lon'].values).astype(int)
            ub, inv = np.unique(blk, return_inverse=True)
            Cn = np.vstack([np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub)) for _ in range(1000)])
            den = np.bincount(inv, weights=w)
            for c in ['F'] + comp + ['BGR']:
                num = np.bincount(inv, weights=w * S[f'tr_{c}'].values * 10)
                bs = (Cn @ num) / (Cn @ den)
                rows.append({'response': r, 'plant': c, 'mean': num.sum() / den.sum(),
                             'lo95': np.percentile(bs, 2.5), 'hi95': np.percentile(bs, 97.5)})
        tt = pd.DataFrame(rows)
        tt.to_csv(self.outdir + f'{name}_trends.csv', index=False)
        tt = tt.set_index(['response', 'plant'])
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(20, 17.5))
            letter = lambda ax, l_, dx=-12: ax.annotate(l_, xy=(0, 1), xycoords='axes fraction', xytext=(dx, 6),
                                                        textcoords='offset points', fontsize=fs + 6, fontweight='bold',
                                                        va='bottom', ha='right')
            ## a
            ax = fig.add_axes([0.08, 0.73, 0.36, 0.22])
            ax.axhline(0, color='#555555', lw=1)
            for i, r in enumerate(resp):
                for j, (c, lab, col) in enumerate([('F', 'Total cover', '#4A4F55'), *zip(comp, cname, ccol),
                                                   ('BGR', 'Bare ground', '#CFC6B8')]):
                    mu, lo, hi = tt.loc[(r, c), ['mean', 'lo95', 'hi95']]
                    xb = i + (j - 2.5) * 0.14
                    ax.bar(xb, mu, 0.128, color=col, lw=0, label=lab if i == 0 else None, zorder=2)
                    ax.errorbar(xb, mu, yerr=[[mu - lo], [hi - mu]], color='#333333', capsize=3, lw=1.1, zorder=3)
            ax.set_xticks(range(3))
            ax.set_xticklabels(resp, fontsize=fs)
            ax.tick_params(axis='x', length=0)
            ax.tick_params(axis='y', labelsize=fs)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_ylabel('Cover trend, 2000\u20132024\n(% cover per decade)', fontsize=fs)
            ax.legend(frameon=False, fontsize=fs, ncol=3, loc='lower left', bbox_to_anchor=(-0.01, 1.0),
                      handlelength=0.9, handletextpad=0.4, columnspacing=1.0, labelspacing=0.3)
            letter(ax, 'a')
            ## b
            ax = fig.add_axes([0.55, 0.36, 0.42, 0.59])
            y, yt, yl = 0, [], []
            for g in glab:
                for r in resp:
                    left = 0
                    for k, lab, col in classes:
                        v = ct.loc[(g, r), lab]
                        ax.barh(y, v, 0.84, left=left, color=col, lw=0)
                        if v >= 8:
                            ax.text(left + v / 2, y, f'{v:.0f}', ha='center', va='center', fontsize=fs,
                                    color='white' if k == 2 else 'black')
                        left += v
                    yt.append(y)
                    yl.append(r)
                    y += 1
                ax.text(0, y - 3.5, glab[g], ha='left', va='bottom', fontsize=fs)   ## type name above its bars
                y += 1.0
            ax.set_yticks(yt)
            ax.set_yticklabels(yl, fontsize=fs)
            ax.set_ylim(y - 1.4, -1.3)
            ax.set_xlim(0, 100)
            ax.tick_params(axis='y', length=0)
            ax.tick_params(axis='x', labelsize=fs)
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            ax.set_xlabel('Percentage of area (%)', fontsize=fs)
            hs = [mpatches.Patch(color=col, label=lab) for _, lab, col in classes]
            ax.legend(handles=hs, frameon=False, fontsize=fs, ncol=2, loc='lower left', bbox_to_anchor=(-0.01, 1.0),
                      handlelength=1.0, columnspacing=1.2, labelspacing=0.3)
            letter(ax, 'b')
            ## c
            ax = fig.add_axes([0.08, 0.36, 0.36, 0.32], projection=ccrs.PlateCarree())
            ax.imshow(self.pix_map(X, 'code'), cmap=ListedColormap([c for _, _, c in classes]),
                      norm=BoundaryNorm(np.arange(0.5, 5), 4), extent=self.extent, transform=ccrs.PlateCarree(),
                      interpolation='nearest')
            self.map_axes(ax, '', '')
            ax.text(0.03, 0.03, 'Colours as in b', transform=ax.transAxes, fontsize=fs, va='bottom')
            letter(ax, 'c')
            ## d
            order = list(cname) + ['none']
            tick = ['Tree', 'Shrub', 'Annual\ngrass', 'Perennial\ngrass']
            mlev = [0, 1, 2, 5, 10, 15, 20, 30, 50]
            cmap = ListedColormap(plt.get_cmap('Purples')(np.linspace(0.08, 0.95, len(mlev) - 1)))
            norm = BoundaryNorm(mlev, cmap.N)
            out = []
            for j, r in enumerate(resp):
                S = X[X['response'] == r]
                M = pd.crosstab(S['l'], S['g'], values=S['area_weight'], aggfunc='sum', normalize=True) * 100
                M = M.reindex(index=order, columns=order).fillna(0.)
                M.index.name, M.columns.name = 'largest_loss', 'largest_gain'
                out.append(M.stack().rename('area_%').reset_index().assign(response=r))
                M = M.to_numpy(dtype=float, copy=True)
                M[range(4), range(4)] = np.nan
                ax = fig.add_axes([0.13 + j * 0.29, 0.09, 0.26, 0.19])
                ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect='auto')
                for i in range(5):
                    for k in range(5):
                        v = M[i, k]
                        if np.isnan(v):
                            ax.add_patch(plt.Rectangle((k - 0.5, i - 0.5), 1, 1, color='#E6E6E6'))
                        ax.text(k, i, '\u2013' if np.isnan(v) else f'{v:.0f}' if v >= 0.5 else '<1' if v > 0 else '0',
                                ha='center', va='center', fontsize=fs, color='white' if v >= 15 else 'black')
                ax.set_xticks(np.arange(-0.5, 5), minor=True)
                ax.set_yticks(np.arange(-0.5, 5), minor=True)
                ax.grid(which='minor', color='white', lw=2)
                ax.tick_params(which='both', length=0)
                for sp_ in ax.spines.values():
                    sp_.set_visible(False)
                ax.set_xticks(range(5))
                ax.set_xticklabels(tick + ['No subst.\ngain'], fontsize=fs, linespacing=0.9)
                ax.set_yticks(range(5))
                ax.set_yticklabels(tick + ['No subst.\nloss'] if j == 0 else [], fontsize=fs, linespacing=0.9)
                ax.set_title(r, fontsize=fs, loc='left')
                if j == 0:
                    ax.set_ylabel('Largest loss', fontsize=fs)
                    letter(ax, 'd')
                if j == 1:
                    ax.set_xlabel('Largest gain', fontsize=fs)
            pd.concat(out).to_csv(self.outdir + f'{name}_gain_x_loss.csv', index=False)
            self.min_font(fig)
            plt.savefig(self.outdir + f'{name}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'{name}.pdf', bbox_inches='tight')
            plt.savefig(this_root + rf'coworkplayground\figures\{name}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', name)

    def fig_composition_by_type_SI(self, thr=1.0):
        ## 2026-12-24 (Wen): SI, the gain x loss matrices of Fig. 4d for each vegetation type (rows = LAI response,
        ##   columns = vegetation type; area % of that type x response; n = pixels), same rule as Fig. 4d
        ## output: FigS_composition_by_type.png / .pdf, _gain_x_loss.csv (+ sig: both trends also p < 0.05)
        from matplotlib.colors import ListedColormap, BoundaryNorm
        name = 'FigS_composition_by_type'
        fs = self.map_fs + 1
        X = T.load_df(this_root + rf'Result2\03_response\MODIS_Terra_fig5\\' + 'fig3_cover_change.df')
        comp = ['TRE', 'SHR', 'AFG', 'PFG']
        cname = np.array(['Tree', 'Shrub', 'Annual grass', 'Perennial grass'])
        X = X[X[[f'tr_{c}' for c in comp]].notna().all(axis=1)].copy()
        tr = X[[f'tr_{c}' for c in comp]].values * 10
        p = X[[f'p_{c}' for c in comp]].values
        ig, il, k_ = tr.argmax(axis=1), tr.argmin(axis=1), np.arange(len(X))
        X['g'] = np.where(tr[k_, ig] >= thr, cname[ig], 'none')
        X['l'] = np.where(tr[k_, il] <= -thr, cname[il], 'none')
        X['sig'] = (p[k_, ig] < 0.05) & (p[k_, il] < 0.05)
        order = list(cname) + ['none']
        tick = ['Tree', 'Shrub', 'Annual\ngrass', 'Perennial\ngrass']
        glab = {'Forest': 'Forest', 'Savanna': 'Savanna', 'Shrub': 'Shrubland', 'Grass annual': 'Annual grassland',
                'Grass perennial': 'Perennial grassland'}
        mlev = [0, 1, 2, 5, 10, 15, 20, 30, 50, 100]
        cmap = ListedColormap(plt.get_cmap('Purples')(np.linspace(0.08, 0.95, len(mlev) - 1)))
        norm = BoundaryNorm(mlev, cmap.N)
        out = []
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(3, 5, figsize=(22, 14.5), gridspec_kw={'wspace': 0.06, 'hspace': 0.16})
            for i0, r in enumerate(['Greening', 'Weak change', 'Browning']):
                for j, g in enumerate(glab):
                    ax = axs[i0, j]
                    S = X[(X['response'] == r) & (X['group5'] == g)]
                    ct = lambda w: pd.crosstab(S['l'], S['g'], values=w, aggfunc='sum').reindex(
                        index=order, columns=order).fillna(0.) / S['area_weight'].sum() * 100
                    M = ct(S['area_weight'])
                    M.index.name, M.columns.name = 'largest_loss', 'largest_gain'
                    out.append(pd.DataFrame({'area_%': M.stack(), 'area_%_both_p<0.05':
                               ct(S['area_weight'] * S['sig']).rename_axis(index='largest_loss',
                                                                          columns='largest_gain').stack()})
                               .reset_index().assign(response=r, group=g, n_pix=len(S)))
                    M = M.to_numpy(dtype=float, copy=True)
                    M[range(4), range(4)] = np.nan
                    ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect='auto')
                    for i in range(5):
                        for k in range(5):
                            v = M[i, k]
                            if np.isnan(v):
                                ax.add_patch(plt.Rectangle((k - 0.5, i - 0.5), 1, 1, color='#E6E6E6'))
                            ax.text(k, i, '\u2013' if np.isnan(v) else f'{v:.0f}' if v >= 0.5 else '<1' if v > 0 else '0',
                                    ha='center', va='center', fontsize=fs, color='white' if v >= 15 else 'black')
                    ax.set_xticks(np.arange(-0.5, 5), minor=True)
                    ax.set_yticks(np.arange(-0.5, 5), minor=True)
                    ax.grid(which='minor', color='white', lw=2)
                    ax.tick_params(which='both', length=0)
                    ax.spines[:].set_visible(False)
                    ax.set_xticks(range(5))
                    ax.set_xticklabels(tick + ['No subst.\ngain'] if i0 == 2 else [], fontsize=fs, rotation=90,
                                       linespacing=0.9)
                    ax.set_yticks(range(5))
                    ax.set_yticklabels(tick + ['No subst.\nloss'] if j == 0 else [], fontsize=fs, linespacing=0.9)
                    ax.set_title((f'{glab[g]}\n' if i0 == 0 else '') + f'n = {len(S):,}', fontsize=fs, loc='left')
                    if j == 0:
                        ax.set_ylabel(f'{r}\nLargest loss', fontsize=fs)
            axs[2, 2].set_xlabel('Largest gain', fontsize=fs)
            pd.concat(out).to_csv(self.outdir + f'{name}_gain_x_loss.csv', index=False)
            self.min_font(fig)
            plt.savefig(self.outdir + f'{name}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'{name}.pdf', bbox_inches='tight')
            plt.savefig(this_root + rf'coworkplayground\figures\{name}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', name)

    def fig_browning_cover_SI(self, thr=1.0):
        ## 2026-12-24 (Wen): SI, cover change of the browning pixels (MODIS GS LAI relative trend < -0.5 %/yr)
        ## a RAP cover trend 2000-2024 in shrublands and grasslands (forests and savannas are in Fig. 4b), as Fig. 4b
        ## b gain x loss matrices of the five vegetation types, as Fig. 4d (same thr, % cover per decade)
        ## input: MODIS_Terra_fig5.py cover_trends_browning() -> fig5_cover_trends_5types.df, ..._regional_5types.csv
        ## output: FigS_browning_cover.png / .pdf (+ coworkplayground\\figures), FigS_browning_cover_gain_x_loss.csv
        from matplotlib.colors import ListedColormap, BoundaryNorm
        f5 = this_root + rf'Result2\03_response\MODIS_Terra_fig5\\'
        name = 'FigS_browning_cover'
        fs = self.map_fs + 1
        glab = {'Forest': 'Forest', 'Savanna': 'Savanna', 'Shrub': 'Shrubland', 'Grass annual': 'Annual grassland',
                'Grass perennial': 'Perennial grassland'}
        comp = ['TRE', 'SHR', 'AFG', 'PFG']
        X = T.load_df(f5 + 'fig5_cover_trends_5types.df')
        X = X[X['browning'] & X[[f'tr_{c}' for c in comp]].notna().all(axis=1)].copy()
        tr = X[[f'tr_{c}' for c in comp]].values * 10
        cats = np.array(['Tree', 'Shrub', 'Annual grass', 'Perennial grass'])
        X['gain'] = np.where((tr >= thr).any(axis=1), cats[tr.argmax(axis=1)], 'none')
        X['loss'] = np.where((tr <= -thr).any(axis=1), cats[tr.argmin(axis=1)], 'none')
        order = list(cats) + ['none']
        tick = ['Tree', 'Shrub', 'Annual\ngrass', 'Perennial\ngrass']
        pc = pd.read_csv(f5 + 'fig5_cover_trends_regional_5types.csv')
        pc = pc[pc['set'] == 'browning']
        comps = [('F', 'Total cover', '#4A4F55'), ('TRE', 'Tree', '#5E7D5B'), ('SHR', 'Shrub', '#A3B18A'),
                 ('AFG', 'Annual grass', '#E3B04B'), ('PFG', 'Perennial grass', '#B07A4F'),
                 ('BGR', 'Bare ground', '#CFC6B8')]
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(20, 11))
            gsp = fig.add_gridspec(2, 1, height_ratios=[0.9, 1], hspace=0.3)
            ax = fig.add_subplot(gsp[0])
            gs3 = ['Shrub', 'Grass annual', 'Grass perennial']
            bw = 0.8 / len(comps)
            ax.axhline(0, color='#555555', lw=1)
            for i, g in enumerate(gs3):
                for j, (v, lab, col) in enumerate(comps):
                    mu, lo, hi = pc[(pc['group'] == g) & (pc['variable'] == v)][['mean', 'lo95', 'hi95']].values[0]
                    xb = i + (j - (len(comps) - 1) / 2) * bw
                    ax.bar(xb, mu, bw * 0.92, color=col, lw=0, label=lab if i == 0 else None, zorder=2)
                    ax.errorbar(xb, mu, yerr=[[mu - lo], [hi - mu]], color='#333333', capsize=2.5, lw=1, zorder=3)
                if i:
                    ax.axvline(i - 0.5, color='#E4E7EB', lw=1, zorder=0)
            ax.set_xticks(range(3))
            ax.set_xticklabels([glab[g] for g in gs3], fontsize=fs)
            ax.set_xlim(-0.55, 2.55)
            ax.tick_params(axis='x', length=0)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_ylabel('Cover trend, 2000\u20132024\n(% cover per decade)', fontsize=fs)
            ax.legend(frameon=False, fontsize=fs, loc='lower left', bbox_to_anchor=(-0.01, 1.0), ncol=6,
                      handlelength=0.9, handletextpad=0.4, columnspacing=1.2)
            ax.annotate('a', xy=(0, 1), xycoords='axes fraction', xytext=(-12, 4), textcoords='offset points',
                        fontsize=fs + 6, fontweight='bold', va='bottom', ha='right')
            sub = gsp[1].subgridspec(1, 5, wspace=0.06)
            mlev = [0, 1, 2, 5, 10, 15, 20, 30, 50, 100]
            cmap = ListedColormap(plt.get_cmap('Purples')(np.linspace(0.08, 0.95, len(mlev) - 1)))
            norm = BoundaryNorm(mlev, cmap.N)
            out = []
            for j, g in enumerate(glab):
                S = X[X['group5'] == g]
                M = pd.crosstab(S['loss'], S['gain'], values=S['area_weight'], aggfunc='sum', normalize=True) * 100
                M = M.reindex(index=order, columns=order).fillna(0.)
                out.append(M.stack().rename('area_%').reset_index().assign(group=g, n_browning=len(S)))
                M = M.to_numpy(dtype=float, copy=True)
                M[range(4), range(4)] = np.nan
                ax = fig.add_subplot(sub[0, j])
                ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=norm, aspect='equal')
                for i in range(5):
                    for k in range(5):
                        v = M[i, k]
                        if np.isnan(v):
                            ax.add_patch(plt.Rectangle((k - 0.5, i - 0.5), 1, 1, color='#E6E6E6'))
                            ax.text(k, i, '\u2013', ha='center', va='center', fontsize=fs)
                            continue
                        ax.text(k, i, f'{v:.0f}' if v >= 0.5 else ('<1' if v > 0 else '0'), ha='center', va='center',
                                fontsize=fs, color='white' if v >= 20 else 'black')
                ax.set_xticks(np.arange(-0.5, 5), minor=True)
                ax.set_yticks(np.arange(-0.5, 5), minor=True)
                ax.grid(which='minor', color='white', lw=2)
                ax.tick_params(which='both', length=0)
                for sp_ in ax.spines.values():
                    sp_.set_visible(False)
                ax.set_xticks(range(5))
                ax.set_xticklabels(tick + ['No substantial\ngain'], fontsize=fs, rotation=90, linespacing=0.9)
                ax.set_yticks(range(5))
                ax.set_yticklabels(tick + ['No substantial\nloss'] if j == 0 else [], fontsize=fs, linespacing=0.9)
                ax.set_title(f'{glab[g]}\n(n = {len(S):,})', fontsize=fs, loc='left')
                if j == 0:
                    ax.set_ylabel('Largest loss', fontsize=fs)
                    ax.annotate('b', xy=(0, 1), xycoords='axes fraction', xytext=(-12, 4), textcoords='offset points',
                                fontsize=fs + 6, fontweight='bold', va='bottom', ha='right')
                if j == 2:
                    ax.set_xlabel('Largest gain', fontsize=fs)
            pd.concat(out).to_csv(self.outdir + f'{name}_gain_x_loss.csv', index=False)
            self.min_font(fig)
            plt.savefig(self.outdir + f'{name}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'{name}.pdf', bbox_inches='tight')
            plt.savefig(this_root + rf'coworkplayground\figures\{name}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', name)

    def fig4_reorganization(self, ref='pre'):
        ## 2026-12-22 (Wen): Fig. 4, does greening under persistent drought mask vegetation reorganization?
        ##   greening pixels (MODIS GS LAI relative trend 2000-2024 > +0.5 %/yr) of shrublands and grasslands in the
        ##   megadrought region; MODIS LAI + RAP cover only (no AVHRR records), numbers from MODIS_Terra_fig5.py
        ## a share of the MODIS LAI trend 2000-2024 from cover expansion vs within-cover greening (ln LAI = ln F +
        ##   ln LAI / F, fig5_greening_attribution.csv), as the former Fig. 5a
        ## b change in RAP cover of total cover and each plant group, late megadrought (2020-2024) - 1986-1999
        ##   (% cover), area-weighted mean, 95 % CI of a 1 deg block bootstrap (fig5_period_change.csv, metric 'net')
        ## c map of the type of change in plant groups of each greening pixel (2026-12-22, Wen: all four plant groups,
        ##   not only perennial grass): for tree, shrub, annual grass and perennial grass, gain = net > delta, loss =
        ##   net < -delta (net = 2020-2024 mean - 1986-1999 mean, delta = 0.5 x SD of the pixel's 1986-1999 annual
        ##   cover, as the trajectory classes); the group with the largest loss and the one with the largest gain name
        ##   the type: gain without loss; perennial grass loss + annual grass gain; shrub loss + annual grass gain;
        ##   perennial grass loss + woody (tree or shrub) gain; other (other pairs, loss without gain, no change);
        ##   a type says which groups changed in the same pixel, not that one replaced the other;
        ##   non-greening shrub / grass pixels of the megadrought region in light grey
        ## d area % of each type in the greening area of each vegetation type (same colours as c); litter and bare
        ##   ground not used for the types (mean bare-ground change per type in Fig4_reorganization_d.csv)
        ## input: fig5_tests_pixels.df (per pixel net_ / sdpre_ of each RAP group), the two csv above
        ## output: Fig4_reorganization.png / .pdf (+ coworkplayground\figures\Fig4_reorganization.pdf),
        ##   Fig4_reorganization_d.csv
        ## 2026-12-23 (Wen, SI sensitivity): ref='early' compares the late megadrought (2020-2024) with the early
        ##   megadrought (2000-2004) instead of 1986-1999: change = net - ini (both relative to 1986-1999, so = late
        ##   mean - early mean), all inside the MODIS period; delta kept at 0.5 x SD of 1986-1999 (the measure of
        ##   year-to-year variability, the 5 early years are too few for an SD); b from the pixels (area-weighted mean,
        ##   1 deg block bootstrap, 1000 resamples); panel a left out (same as the main figure);
        ##   output FigS_reorganization_early.png / .pdf (+ paper copy), FigS_reorganization_early_d.csv
        import cartopy.crs as ccrs
        from matplotlib.colors import ListedColormap, BoundaryNorm
        import matplotlib.patches as mpatches
        f5 = this_root + rf'Result2\03_response\MODIS_Terra_fig5\\'
        groups = ['Shrub', 'Grass annual', 'Grass perennial']
        glab = {'Shrub': 'Shrubland', 'Grass annual': 'Annual grassland', 'Grass perennial': 'Perennial grassland'}
        fs = self.map_fs + 1
        k_sd = 0.5
        ## per pixel classes for c, d
        X = T.load_df(f5 + 'fig5_tests_pixels.df')
        comp = ['TRE', 'SHR', 'AFG', 'PFG']
        early = ref == 'early'
        name = 'FigS_reorganization_early' if early else 'FigS_reorganization_pre'   ## 2026-12-23: both SI now (main Fig. 4 = fig4_cover_trends)
        need = [f'net_{c}' for c in comp] + [f'sdpre_{c}' for c in comp] + ([f'ini_{c}' for c in comp] if early else [])
        X = X[X[need].notna().all(axis=1)].copy()
        for c in comp + ['F', 'BGR']:   ## chg_ = change used in this figure
            if f'net_{c}' in X.columns:
                X[f'chg_{c}'] = X[f'net_{c}'] - X[f'ini_{c}'] if early else X[f'net_{c}']
        net = X[[f'chg_{c}' for c in comp]].values
        sd = X[[f'sdpre_{c}' for c in comp]].values
        loss = net < -k_sd * sd
        gain = net > k_sd * sd
        lo_g = np.array(comp)[np.where(loss, net, 0).argmin(axis=1)]   ## group with the largest loss
        hi_g = np.array(comp)[np.where(gain, net, 0).argmax(axis=1)]   ## group with the largest gain
        anyl, anyg = loss.any(axis=1), gain.any(axis=1)
        types = [('Gain without loss', '#9CCB86'),
                 ('Perennial grass loss, annual grass gain', '#E3B04B'),
                 ('Shrub loss, annual grass gain', '#C26A3D'),
                 ('Perennial grass loss, woody gain', '#5E6E9A'),
                 ('Other', '#B8AD9E')]
        X['type'] = np.select([~anyl & anyg,
                               anyl & anyg & (lo_g == 'PFG') & (hi_g == 'AFG'),
                               anyl & anyg & (lo_g == 'SHR') & (hi_g == 'AFG'),
                               anyl & anyg & (lo_g == 'PFG') & np.isin(hi_g, ['TRE', 'SHR'])],
                              [t for t, _ in types[:4]], default='Other')
        G = X[X['greening']]
        rows = []
        for g in groups:
            S = G[G['group5'] == g]
            w = S['area_weight']
            for t, _ in types:
                m_ = (S['type'] == t).values
                r = {'group': g, 'type': t, 'n_pix': int(m_.sum()), 'area_%': w[m_].sum() / w.sum() * 100}
                for c in comp + (['BGR'] if 'chg_BGR' in S.columns else []):
                    r[f'mean_chg_{c}'] = np.average(S.loc[m_, f'chg_{c}'], weights=w[m_]) if m_.sum() else np.nan
                rows.append(r)
        dtab = pd.DataFrame(rows)
        dtab.to_csv(self.outdir + f'{name}_d.csv', index=False)
        print(dtab.round(2).to_string())
        ta = pd.read_csv(f5 + 'fig5_greening_attribution.csv').set_index(['group', 'term'])['mean']
        if not early:
            pc = pd.read_csv(f5 + 'fig5_period_change.csv')
            pc = pc[(pc['set'] == 'greening') & (pc['metric'] == 'net')]
        else:   ## b from the pixels: area-weighted mean change of the greening pixels, 1 deg block bootstrap
            rng = np.random.default_rng(0)
            rows_b = []
            for g in groups:
                S = G[G['group5'] == g]
                blk = (np.floor(S['lat']).astype(int).astype(str) + '_' + np.floor(S['lon']).astype(int).astype(str))
                ub, inv = np.unique(blk.values, return_inverse=True)
                Cn = np.vstack([np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub)) for _ in range(1000)])
                for c in ['F'] + comp + ['BGR']:
                    if f'chg_{c}' not in S.columns:
                        continue
                    v = S[f'chg_{c}'].values
                    w = S['area_weight'].values * np.isfinite(v)
                    num = np.bincount(inv, weights=w * np.nan_to_num(v), minlength=len(ub))
                    den = np.bincount(inv, weights=w, minlength=len(ub))
                    bs = (Cn @ num) / (Cn @ den)
                    rows_b.append({'group': g, 'variable': c, 'mean': num.sum() / den.sum(),
                                   'lo95': np.percentile(bs, 2.5), 'hi95': np.percentile(bs, 97.5)})
            pc = pd.DataFrame(rows_b)
            pc.to_csv(self.outdir + f'{name}_b.csv', index=False)
            print(pc.round(2).to_string())
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(20, 17))
            ## 2026-12-23 (Wen): bigger map; a and b now share the x axis (the three vegetation types, same order and
            ##   width, a later back to horizontal); total cover in charcoal (Wen: not the green of a, too close to tree), b reads as "which plant groups made
            ##   the cover expansion"; d vertical, next to the map, same colours as c
            gsp = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], height_ratios=[0.62, 1.38], wspace=0.12,
                                   hspace=0.22)
            top = gsp[0, :].subgridspec(1, 2, width_ratios=[0.8, 1.2] if not early else [0.001, 1], wspace=0.42)
            L = dict(zip('abcd', 'abcd' if not early else ' abc'))   ## SI: no panel a, letters move up
            c_exp = '#17765E'
            xg = np.arange(len(groups))
            gtick = [glab[g].replace(' ', '\n') for g in groups]

            def style(ax, ylab):
                ax.set_xticks(xg)
                ax.set_xticklabels(gtick, fontsize=fs - 3)
                ax.set_xlim(-0.6, len(groups) - 0.4)
                ax.tick_params(axis='x', length=0)
                ax.tick_params(axis='y', labelsize=fs - 4)
                ax.spines[['top', 'right']].set_visible(False)
                ax.set_ylabel(ylab, fontsize=fs - 2)

            if not early:
                ## a cover expansion vs within-cover greening, 100 % horizontal bars (2026-12-23, Wen: keep horizontal)
                ax = fig.add_subplot(top[0, 0])
                share_raw = np.array([ta[(g, 'h_cover')] / ta[(g, 'h_obs')] * 100 for g in groups])
                share = np.clip(share_raw, 0, 100)
                yb = np.arange(len(groups))
                ax.barh(yb, share, 0.55, color=c_exp, label='Cover expansion')
                ax.barh(yb, 100 - share, 0.55, left=share, color='#D5E6E0', label='Within-cover greening')
                for yi, sh, sr in zip(yb, share, share_raw):
                    ax.text(sh - 2, yi, f'{sr:.0f}%' if sr <= 100 else '\u2248100%', ha='right', va='center',
                            fontsize=fs, fontweight='bold', color='white')
                ax.set_yticks(yb)
                ax.set_yticklabels([glab[g] for g in groups], fontsize=fs - 2)
                ax.invert_yaxis()
                ax.set_xlim(0, 100)
                ax.set_xticks([0, 25, 50, 75, 100])
                ax.tick_params(axis='x', labelsize=fs - 4, colors='black', length=0)
                ax.tick_params(axis='y', length=0)
                ax.grid(axis='x', color='#E4E7EB', lw=1)
                ax.set_axisbelow(True)
                for sp_ in ax.spines.values():
                    sp_.set_visible(False)
                ax.set_xlabel('Share of the LAI trend 2000\u20132024 (%)', fontsize=fs - 3, color='black')
                ax.legend(frameon=False, fontsize=fs - 4, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2,
                          handlelength=1.0, columnspacing=1.2)
                ax.annotate('a', xy=(0, 1), xycoords='axes fraction', xytext=(-200, 35), textcoords='offset points',
                            fontsize=fs + 6, fontweight='bold', va='bottom')
            ## b late-megadrought change in cover by plant group, same x as a; total in the colour of a
            ax = fig.add_subplot(top[0, 1])
            comps = [('F', 'Total cover', '#4A4F55'), ('TRE', 'Tree', '#5E7D5B'), ('SHR', 'Shrub', '#A3B18A'),
                     ('AFG', 'Annual grass', '#E3B04B'), ('PFG', 'Perennial grass', '#B07A4F'),
                     ('BGR', 'Bare ground', '#CFC6B8')]
            comps = [c for c in comps if c[0] in set(pc['variable'])]
            nb = len(comps)
            bw = 0.8 / nb
            ax.axhline(0, color='#555555', lw=1)
            for i, g in enumerate(groups):
                for j, (v, lab, col) in enumerate(comps):
                    r_ = pc[(pc['group'] == g) & (pc['variable'] == v)]
                    if not len(r_):
                        continue
                    mu, lo, hi = r_[['mean', 'lo95', 'hi95']].values[0]
                    xb = i + (j - (nb - 1) / 2) * bw
                    ax.bar(xb, mu, bw * 0.92, color=col, lw=0, label=lab if i == 0 else None, zorder=2)
                    ax.errorbar(xb, mu, yerr=[[mu - lo], [hi - mu]], color='#333333', capsize=2.5, lw=1, zorder=3)
            for xi in xg[:-1]:
                ax.axvline(xi + 0.5, color='#E4E7EB', lw=1, zorder=0)
            style(ax, 'Change in cover, 2020\u20132024\nvs ' + ('2000\u20132004' if early else '1986\u20131999') + ' (% cover)')
            ax.legend(frameon=False, fontsize=fs - 4, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=6,
                      handlelength=1.0, columnspacing=1.0)
            ax.annotate(L['b'], xy=(0, 1), xycoords='axes fraction', xytext=(-105, 45), textcoords='offset points',
                        fontsize=fs + 6, fontweight='bold', va='bottom')
            ## c map
            ax = fig.add_subplot(gsp[1, 0], projection=ccrs.PlateCarree())
            tcode = {t: i + 1 for i, (t, _) in enumerate(types)}
            code = np.where(~X['greening'], 0, X['type'].map(tcode)).astype(float)
            cats = [('Not greening', '#EDEDED')] + types
            ax.imshow(self.pix_map(X.assign(code=code), 'code'), cmap=ListedColormap([c for _, c in cats]),
                      norm=BoundaryNorm(np.arange(-0.5, len(cats)), len(cats)), extent=self.extent,
                      transform=ccrs.PlateCarree(), interpolation='nearest')
            self.map_axes(ax, '', '')
            ax.text(-0.06, 1.01, L['c'], transform=ax.transAxes, fontsize=fs + 6, fontweight='bold', va='bottom',
                    ha='right')
            hs = [mpatches.Patch(color=c, label=l) for l, c in types + [cats[0]]]
            ax.legend(handles=hs, loc='upper left', bbox_to_anchor=(0, -0.05), ncol=3, frameon=False,
                      fontsize=fs - 3, handlelength=1.2, labelspacing=0.4, columnspacing=1.2)
            ## d area % of each type per vegetation type, vertical 100 % bars next to the map
            ax = fig.add_subplot(gsp[1, 1])
            bottom = np.zeros(len(groups))
            for t, col in types:
                v = np.array([dtab[(dtab['group'] == g) & (dtab['type'] == t)]['area_%'].values[0] for g in groups])
                ax.bar(xg, v, 0.62, bottom=bottom, color=col, edgecolor='white', lw=1.5)
                for xi, (b0, vi) in enumerate(zip(bottom, v)):
                    if vi >= 6:
                        ax.text(xi, b0 + vi / 2, f'{vi:.0f}%', ha='center', va='center', fontsize=fs - 2,
                                color='white' if t in ('Shrub loss, annual grass gain',
                                                       'Perennial grass loss, woody gain') else '#1F2933',
                                fontweight='bold')
                bottom += v
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 25, 50, 75, 100])
            style(ax, 'Share of the greening area (%)')
            ax.set_position(ax.get_position())   ## keep the gridspec box
            ax.annotate(L['d'], xy=(0, 1), xycoords='axes fraction', xytext=(-100, 8), textcoords='offset points',
                        fontsize=fs + 6, fontweight='bold', va='bottom')
            paper = this_root + rf'coworkplayground\figures\\'
            self.min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + f'{name}.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + f'{name}.pdf', bbox_inches='tight')
            plt.savefig(paper + f'{name}.pdf', bbox_inches='tight')
            plt.close()
        print('saved', name)

    def fig_gs_timing_SI(self):
        ## 2026-12-23 (Wen): Fig. S1, growing-season timing, redrawn to the paper figure standard (Arial, black text,
        ##   >= 6 pt at 183 mm) and the map style of the other figures; replaces the two separate maps of
        ##   MODIS_Terra_GS_extraction.maps (gs_start_month_map / gs_end_month_map, panels put together by hand)
        ## a start month, b end month of each pixel's main MODIS growing season (50 % of the seasonal amplitude,
        ##   half-month rule); discrete month colours (Spectral, as before), one shared colour bar; inset = area-weighted
        ##   share (%) of each month
        ## input: Result2\02_vegetation\MODIS_Terra_GS\growing_season_MODIS_Terra.df (gs_start_month, gs_end_month,
        ##   area_weight)
        ## output: FigS_GS_timing.png / .pdf (+ coworkplayground\figures\FigS_GS_timing.pdf)
        import cartopy.crs as ccrs
        from matplotlib.colors import BoundaryNorm
        gs = T.load_df(this_root + rf'Result2\02_vegetation\MODIS_Terra_GS\growing_season_MODIS_Terra.df')
        w = gs['area_weight'].values.astype(float)
        months = np.arange(1, 13)
        mname = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        cmap = plt.get_cmap('Spectral', 12)
        norm = BoundaryNorm(np.arange(0.5, 13), 12)
        fs = self.map_fs + 1
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(16, 7.2))
            gsp = fig.add_gridspec(1, 2, wspace=0.08)
            for j, (col, letter, head) in enumerate([('gs_start_month', 'a', 'Start month'),
                                                     ('gs_end_month', 'b', 'End month')]):
                ax = fig.add_subplot(gsp[0, j], projection=ccrs.PlateCarree())
                v = gs[col].values.astype(float)
                im = ax.imshow(self.pix_map(gs.assign(v_=v), 'v_'), cmap=cmap, norm=norm, extent=self.extent,
                               transform=ccrs.PlateCarree(), interpolation='nearest')
                self.map_axes(ax, '', '')
                ax.set_title(head, fontsize=fs, loc='left')
                ax.text(-0.02, 1.01, letter, transform=ax.transAxes, fontsize=fs + 6, fontweight='bold',
                        va='bottom', ha='right')
                ok = np.isfinite(v) & np.isfinite(w)
                area = np.array([w[ok][v[ok] == m].sum() for m in months]) / w[ok].sum() * 100
                ax_in = ax.inset_axes([0.1, 0.11, 0.23, 0.19])   ## over the Pacific / Mexico corner
                ax_in.bar(months, area, width=0.85, color=[cmap(i) for i in range(12)])
                ax_in.set_xticks([1, 4, 7, 10])
                ax_in.set_xticklabels(['Jan', 'Apr', 'Jul', 'Oct'], fontsize=fs - 4)
                ax_in.tick_params(axis='y', labelsize=fs - 4)
                ax_in.set_ylabel('Area (%)', fontsize=fs - 4)
                ax_in.spines[['top', 'right']].set_visible(False)
                ax_in.patch.set_facecolor('white')
                ax_in.set_zorder(20)
                for t in ax_in.get_xticklabels() + ax_in.get_yticklabels() + [ax_in.yaxis.label]:
                    t.set_bbox(dict(fc='white', ec='none', pad=0.3))   ## labels readable over the map
                if j == 0:
                    im0, ax0 = im, ax
            cb = fig.colorbar(im0, ax=fig.axes, orientation='horizontal', shrink=0.5, pad=0.07, aspect=40,
                              ticks=months)
            cb.ax.set_xticklabels(mname, fontsize=fs - 2)
            cb.set_label('Month', fontsize=fs - 1)
            self.min_font(fig)
            paper = this_root + rf'coworkplayground\figures\\'
            plt.savefig(self.outdir + 'FigS_GS_timing.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'FigS_GS_timing.pdf', bbox_inches='tight')
            plt.savefig(paper + 'FigS_GS_timing.pdf', bbox_inches='tight')
            plt.close()
        print('saved FigS_GS_timing')

    def fig_cover_timeseries_SI(self):
        ## 2026-12-20: SI figure, RAP cover anomaly 1986-2024 of the greening pixels (was Fig. 5c before the bars):
        ##   one panel per vegetation type, total vegetation cover (black, thick) and the five plant groups (tree,
        ##   shrub, annual grass, perennial grass, bare ground); y = cover - mean 1986-1999 (% cover), 0 line =
        ##   pre-megadrought baseline, no smoothing; shading = the 2000-2004 drought, dotted line = 2000;
        ##   area-weighted means (fig5_tests_annual.csv, MODIS_Terra_fig5.expansion_tests)
        ## output: FigS_cover_time_series.png / .pdf (+ coworkplayground\figures\FigS_cover_time_series.pdf)
        f5 = this_root + rf'Result2\03_response\MODIS_Terra_fig5\\'
        ta = pd.read_csv(f5 + 'fig5_tests_annual.csv')
        ta = ta[ta['set'] == 'greening']
        groups = ['Shrub', 'Grass annual', 'Grass perennial']
        vlab = {'Shrub': 'Shrubland', 'Grass annual': 'Annual grassland', 'Grass perennial': 'Perennial grassland'}
        comps_c = [('F', 'Total vegetation cover', '#1A1A1A', '-'),
                   ('RAP_TRE', 'Tree', '#2F6B45', '-'), ('RAP_SHR', 'Shrub', '#B08D57', '-'),
                   ('RAP_AFG', 'Annual grass', '#D9B44A', '-'), ('RAP_PFG', 'Perennial grass', '#7FB3A6', '-'),
                   ('RAP_BGR', 'Bare ground', '#8A8A8A', '--')]
        comps_c = [c for c in comps_c if c[0] in ta.columns]
        fs = self.map_fs + 2
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(1, 3, figsize=(19, 5.8), gridspec_kw={'wspace': 0.18})
            for k, (ax, g) in enumerate(zip(axs, groups)):
                ax.axvspan(1999.5, 2004.5, color='#F3E3D8', lw=0)
                ax.axvline(2000, color='#999999', ls=':', lw=1)
                ax.axhline(0, color='#555555', lw=1)
                tg = ta[ta['group'] == g].sort_values('year')
                for col_, lab_, cc_, ls_ in comps_c:
                    pre_ = tg[tg['year'] <= 1999][col_].mean()
                    ax.plot(tg['year'], tg[col_] - pre_, color=cc_, lw=3.2 if col_ == 'F' else 1.8, ls=ls_,
                            label=lab_, zorder=5 if col_ == 'F' else 3)
                ax.set_title(vlab[g], fontsize=fs, loc='left', color='black', fontweight='bold')
                ax.set_xlim(1985, 2025)
                ax.set_xticks([1990, 2000, 2010, 2020])
                ax.tick_params(labelsize=fs - 4)
                ax.spines[['top', 'right']].set_visible(False)
                if k == 0:
                    ax.set_ylabel('Change in cover relative\nto 1986\u20131999 (% cover)', fontsize=fs - 1)
            axs[1].legend(frameon=False, fontsize=fs, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3,
                          handlelength=1.8, columnspacing=1.4)
            paper = this_root + rf'coworkplayground\figures\\'
            self.min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + 'FigS_cover_time_series.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'FigS_cover_time_series.pdf', bbox_inches='tight')
            plt.savefig(paper + 'FigS_cover_time_series.pdf', bbox_inches='tight')
            plt.close()
        print('saved FigS_cover_time_series')

    def fig_trajectory_SI(self):
        ## 2026-12-20: SI figure, sensitivity of the total-cover trajectory classes (Fig. 5d): rows = delta of 0.25,
        ##   0.5 (main) and 1 SD of the 1986-1999 annual cover; columns = greening pixels (as Fig. 5d) and all shrub /
        ##   grass pixels of the megadrought region (no selection on the LAI trend); 100 % stacked bars per vegetation
        ##   type, right of each bar the area above the baseline (recovery beyond baseline + expansion without initial
        ##   decline); fig5_trajectory.csv (MODIS_Terra_fig5.expansion_tests)
        ## output: FigS_trajectory_sensitivity.png / .pdf (+ coworkplayground\figures\FigS_trajectory_sensitivity.pdf)
        f5 = this_root + rf'Result2\03_response\MODIS_Terra_fig5\\'
        tj = pd.read_csv(f5 + 'fig5_trajectory.csv')
        tj = tj[tj['variable'] == 'F']
        groups = ['Shrub', 'Grass annual', 'Grass perennial']
        rlab = ['Shrubland', 'Annual grassland', 'Perennial grassland']
        ## 2026-12-20: six classes, ordered by the net outcome (below / at / above the 1986-1999 level)
        tcls = [('Incomplete recovery', '#8C6D46'), ('Late loss', '#E08A3C'), ('Recovery', '#E3C567'),
                ('Stable', '#D9D9D9'), ('Recovery with net gain', '#8CC084'), ('Gain without initial loss', '#2F6B45')]
        ks = [0.25, 0.5, 1.0]
        sets = [('greening', 'Greening pixels'), ('all', 'All shrubland and grassland pixels')]
        fs = self.map_fs + 2
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(len(ks), 2, figsize=(19, 11), sharex=True,
                                    gridspec_kw={'hspace': 0.35, 'wspace': 0.42})
            yd = np.arange(len(groups))[::-1]
            for r, kk in enumerate(ks):
                for c, (sset, stitle) in enumerate(sets):
                    ax = axs[r, c]
                    t = tj[(tj['set'] == sset) & (tj['k'] == kk)]
                    left = np.zeros(len(groups))
                    for cl, col_ in tcls:
                        v = np.array([t[(t['group'] == g) & (t['class'] == cl)]['area_%'].sum() for g in groups])
                        ax.barh(yd, v, left=left, height=0.62, color=col_, edgecolor='white', lw=1,
                                label=cl if (r == 0 and c == 0) else None)
                        for yy, l0, vv in zip(yd, left, v):
                            if vv >= 7:
                                ax.text(l0 + vv / 2, yy, f'{vv:.0f}', ha='center', va='center', fontsize=fs - 5,
                                        color='white' if col_ in ('#8C6D46', '#2F6B45') else '#1F2933')
                        left += v
                    for yy, g in zip(yd, groups):
                        above = t[(t['group'] == g) & t['class'].isin(['Recovery with net gain',
                                                                     'Gain without initial loss'])]['area_%'].sum()
                        ax.text(102, yy, f'{above:.0f}%', ha='left', va='center', fontsize=fs - 3,
                                color='#2F6B45', fontweight='bold')
                    ax.set_yticks(yd)
                    ax.set_yticklabels(rlab, fontsize=fs - 3)
                    ax.set_xlim(0, 100)
                    ax.tick_params(axis='y', length=0)
                    ax.tick_params(axis='x', labelsize=fs - 4)
                    ax.spines[['top', 'right', 'left']].set_visible(False)
                    ax.set_title(f'{stitle}, \u03b4 = {kk:g} SD' + (' (main)' if kk == 0.5 else ''), fontsize=fs - 1,
                                 loc='left')
                    if r == 0:
                        ax.text(102, len(groups) - 0.35, 'above\nbaseline', ha='left', va='bottom', fontsize=fs - 5,
                                color='#2F6B45')
            for ax in axs[-1]:
                ax.set_xlabel('Area (%)', fontsize=fs - 2)
            fig.legend(frameon=False, fontsize=fs, loc='upper center', bbox_to_anchor=(0.5, 0.03), ncol=3,
                       handlelength=1.2, columnspacing=1.4)
            paper = this_root + rf'coworkplayground\figures\\'
            self.min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + 'FigS_trajectory_sensitivity.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'FigS_trajectory_sensitivity.pdf', bbox_inches='tight')
            plt.savefig(paper + 'FigS_trajectory_sensitivity.pdf', bbox_inches='tight')
            plt.close()
        print('saved FigS_trajectory_sensitivity')

    def fig_trajectory_heatmap_SI(self):
        ## 2026-12-20: SI figure (formerly Fig. 5d), trajectory classes of the greening pixels as 2 x 3 heat maps,
        ##   SNU LAI and total cover, delta = 0.5 SD (fig5_trajectory.csv)
        ## output: FigS_trajectory_heatmap.png / .pdf (+ coworkplayground\figures\FigS_trajectory_heatmap.pdf)
        f5 = this_root + rf'Result2\03_response\MODIS_Terra_fig5\\'
        groups = ['Shrub', 'Grass annual', 'Grass perennial', 'other']
        fs = self.map_fs + 2
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(17, 7))
            sub = fig.add_gridspec(2, 3, wspace=0.12, hspace=0.32)
            ## (2026-12-20, Wen: recovery and expansion of leaf area and vegetation cover) trajectory classes of the
            ##   greening pixels as 2 x 3 heat maps: rows = initial change 2000-2004 vs 1986-1999 (decline < -delta /
            ##   no decline), columns = net change 2020-2024 vs 1986-1999 (below -delta / within +-delta / above
            ##   delta), cell = area % (delta = 0.5 SD of each variable's own 1986-1999 annual values); panel rows =
            ##   GS LAI of SNU (1982-2024) and total vegetation cover (RAP), panel columns = vegetation types; the area
            ##   above the baseline (right column) is written above each map (fig5_trajectory.csv)
            import matplotlib as mpl
            tj = pd.read_csv(f5 + 'fig5_trajectory.csv')
            tj = tj[(tj['set'] == 'greening') & (tj['k'] == 0.5)]
            grid_cls = [['Incomplete recovery', 'Recovery', 'Recovery with net gain'],
                        ['Late loss', 'Stable', 'Gain without initial loss']]
            rows_d = groups[:-1]
            rlab_d = ['Shrubland', 'Annual grassland', 'Perennial grassland']
            vars_d = [('LAI_SNU', 'LAI'), ('F', 'Cover')]
            cmap_d = mpl.colors.LinearSegmentedColormap.from_list('d', ['#FFFFFF', '#CFE3D4', '#6FA585', '#1F5A3D'])
            norm_d = mpl.colors.Normalize(0, 60)

            for j, (v, vl) in enumerate(vars_d):
                for i, g in enumerate(rows_d):
                    ax = fig.add_subplot(sub[j, i])
                    t = tj[(tj['group'] == g) & (tj['variable'] == v)]
                    M = np.array([[t[t['class'] == cl]['area_%'].sum() for cl in row] for row in grid_cls])
                    ax.imshow(M, cmap=cmap_d, norm=norm_d, aspect='auto')
                    for a in range(2):
                        for b in range(3):
                            ax.text(b, a, f'{M[a, b]:.0f}', ha='center', va='center', fontsize=fs - 2,
                                    color='white' if M[a, b] > 35 else '#1F2933')
                    ax.set_xticks(np.arange(3.5) - 0.5, minor=True)
                    ax.set_yticks(np.arange(2.5) - 0.5, minor=True)
                    ax.grid(which='minor', color='white', lw=2.5)
                    ax.tick_params(which='both', length=0)
                    for sp in ax.spines.values():
                        sp.set_visible(False)
                    ax.set_xticks(range(3))
                    ax.set_xticklabels(['Below\nbaseline', 'Near\nbaseline', 'Above\nbaseline'] if j == 1 else [], fontsize=fs - 4)
                    ax.set_yticks(range(2))
                    ax.set_yticklabels(['Decline', 'No decline'] if i == 0 else [], fontsize=fs - 4)
                    ax.text(1, 1.0, f'{M[:, 2].sum():.0f}% above baseline', transform=ax.transAxes, ha='right', va='bottom', fontsize=fs - 5, color='black')
                    if j == 0:
                        ax.set_title(rlab_d[i], fontsize=fs - 1, color='black', pad=22)
                    if i == 0:
                        ax.text(-0.42, 0.5, vl, transform=ax.transAxes, rotation=90, ha='center', va='center',
                                fontsize=fs, fontweight='bold', color='black')
                    if j == 1 and i == 1:
                        ax.set_xlabel('Long-term change (2020\u20132024 vs 1986\u20131999)', fontsize=fs - 3)
                    if i == 0:
                        ax.set_ylabel('Initial change\n(2000\u20132004 vs 1986\u20131999)', fontsize=fs - 5)
            cax = fig.add_axes([0.93, 0.2, 0.012, 0.55])
            cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_d, cmap=cmap_d), cax=cax, extend='max')
            cb.set_label('Area of greening pixels (%)', fontsize=fs - 4)
            cb.ax.tick_params(labelsize=fs - 5)
            paper = this_root + rf'coworkplayground\figures\\'
            self.min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + 'FigS_trajectory_heatmap.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'FigS_trajectory_heatmap.pdf', bbox_inches='tight')
            plt.savefig(paper + 'FigS_trajectory_heatmap.pdf', bbox_inches='tight')
            plt.close()
        print('saved FigS_trajectory_heatmap')

    def fig_lai_products_SI(self):
        ## 2026-12-20: SI figure (Wen), robustness of the LAI changes across three long-term records, common windows:
        ##   baseline 1986-1999, early 2000-2004, late 2016-2020 (GIMMS LAI4g ends in 2020); change in growing-season
        ##   LAI of the greening pixels relative to 1986-1999 (% of the 1986-1999 mean), ratio of area-weighted means,
        ##   95 % CI of a 1 deg block bootstrap (fig5_period_change.csv: LAI_SNU_1620, LAI_GLOBMAP_1620, LAI_GIMMS)
        ## output: FigS_LAI_products.png / .pdf (+ coworkplayground\figures\FigS_LAI_products.pdf)
        import matplotlib as mpl
        f5 = this_root + rf'Result2\03_response\MODIS_Terra_fig5\\'
        pc = pd.read_csv(f5 + 'fig5_period_change.csv')
        pc = pc[pc['set'] == 'greening']
        groups = ['Shrub', 'Grass annual', 'Grass perennial']
        vlab = {'Shrub': 'Shrubland', 'Grass annual': 'Annual grassland', 'Grass perennial': 'Perennial grassland'}
        mcol = {'ini': ('Initial change (2000\u20132004)', '#D7B98E'), 'net': ('Long-term change (2016\u20132020)', '#4F7F6A')}
        bw = 0.38
        fs = self.map_fs + 2
        with plt.rc_context(self.font):
            fig = plt.figure(figsize=(19, 5.5))
            ## one panel per vegetation type, bars = initial / net change of each record, common windows
            vars_d = [('LAI_SNU_1620', 'SNU', ''), ('LAI_GLOBMAP_1620', 'GLOBMAP', ''), ('LAI_GIMMS', 'GIMMS LAI4g', '')]
            xd = np.arange(len(vars_d))
            sub = fig.add_gridspec(1, len(groups), wspace=0.22)
            for k, g in enumerate(groups):
                ax = fig.add_subplot(sub[0, k])
                ax.axhline(0, color='#555555', lw=1)
                for j, (m, (mlab, mc)) in enumerate(mcol.items()):
                    for i, (v, vl, _) in enumerate(vars_d):
                        r_ = pc[(pc['group'] == g) & (pc['variable'] == v) & (pc['metric'] == m)]
                        if not len(r_):
                            continue
                        mu, lo, hi = r_[['mean', 'lo95', 'hi95']].values[0]
                        xb = xd[i] + (j - 0.5) * bw
                        ax.bar(xb, mu, bw, color=mc, edgecolor='none', lw=1.2, zorder=2)
                        ax.errorbar(xb, mu, yerr=[[mu - lo], [hi - mu]], color='#333333', capsize=3, lw=1.1, zorder=3)
                ax.set_xticks(xd)
                ax.set_xticklabels([vl for _, vl, _ in vars_d], fontsize=fs - 5)
                ax.set_xlim(-0.6, len(vars_d) - 0.4)
                ax.tick_params(axis='x', length=0)
                ax.tick_params(axis='y', labelsize=fs - 4)
                ax.spines[['top', 'right']].set_visible(False)
                ax.set_title(vlab[g], fontsize=fs, loc='left', color='black', fontweight='bold')
                if k == 0:
                    ax.set_ylabel('Change in LAI relative\nto 1986\u20131999 (%)', fontsize=fs - 1)
                if k == 1:
                    ax.legend(handles=[mpl.patches.Patch(color=c_, label=l_) for l_, c_ in mcol.values()],
                              frameon=False, fontsize=fs, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2,
                              handlelength=1.4, columnspacing=2)
            paper = this_root + rf'coworkplayground\figures\\'
            self.min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + 'FigS_LAI_products.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'FigS_LAI_products.pdf', bbox_inches='tight')
            plt.savefig(paper + 'FigS_LAI_products.pdf', bbox_inches='tight')
            plt.close()
        print('saved FigS_LAI_products')

    def fig_greening_attribution(self, groups=('Shrub', 'Grass annual', 'Grass perennial')):
        ## 2026-12-19 (design by Wen): two panels, per vegetation type a grey bar of the observed LAI trend (95 % CI) and
        ##   next to it one positive / negative stacked bar that adds up to it:
        ## a structural sources of greening: cover expansion + within-cover greening
        ## b attribution of LAI trends: cover expansion + root-zone soil moisture + VPD + other factors
        ## greening pixels of the megadrought region, % per decade, area-weighted means; segments whose 95 % CI (1 deg
        ##   block bootstrap) includes 0 are hatched; no '% explained' text (2026-12-19, goes in the caption);
        ##   groups: shrubland and the two grasslands (2026-12-19)
        ## data: MODIS_Terra_fig5.py -> fig5_greening_attribution.csv
        ## output: Fig_greening_attribution.png / .pdf (+ coworkplayground\figures\Fig_greening_attribution.pdf)
        f5 = this_root + rf'Result2\03_response\MODIS_Terra_fig5\\'
        tab = pd.read_csv(f5 + 'fig5_greening_attribution.csv')
        names = {'Shrub': 'Shrubland', 'Grass annual': 'Annual\ngrassland', 'Grass perennial': 'Perennial\ngrassland'}
        panels = [('a', 'Structural sources of greening',
                   [('h_cover', 'Cover expansion', '#6F9C86'), ('h_within', 'Within-cover greening', '#B7CBB0')]),
                  ('b', 'Attribution of LAI trends',
                   [('h_cover', 'Cover expansion', '#6F9C86'), ('h_sm', 'Soil moisture', '#7F9BB3'),
                    ('h_vpd', 'VPD', '#C29276'), ('h_unexplained', 'Residual', '#C9C9C9')])]
        fs = self.map_fs + 2
        w = 0.8
        step = 2.8
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(1, 2, figsize=(3.6 * len(groups) * 2 + 3, 7.5), sharey=True,
                                    gridspec_kw={'wspace': 0.15})
            for ax, (letter, title, terms) in zip(axs, panels):
                for i, g in enumerate(groups):
                    t = tab[tab['group'] == g].set_index('term')
                    x0, x1 = step * i, step * i + 1
                    m, lo, hi = t.loc['h_obs', ['mean', 'lo95', 'hi95']]
                    ax.bar(x0, m, w, color='#5A5A5A', label='Observed LAI trend' if i == 0 else None)
                    ax.errorbar(x0, m, yerr=[[m - lo], [hi - m]], color='#222222', capsize=5, lw=1.6)
                    pos, neg = 0.0, 0.0
                    for term, lab, col in terms:
                        v, l_, h_ = t.loc[term, ['mean', 'lo95', 'hi95']]
                        base = pos if v >= 0 else neg
                        ax.bar(x1, v, w, bottom=base, color=col, edgecolor='white', lw=0.8,
                               label=lab if i == 0 else None)
                        if l_ <= 0 <= h_:   ## not significant
                            ax.bar(x1, v, w, bottom=base, color='none', edgecolor='white', hatch='///', lw=0)
                        if v >= 0:
                            pos += v
                        else:
                            neg += v
                ax.axhline(0, color='#777777', lw=1)
                ax.set_xticks([step * i + 0.5 for i in range(len(groups))])
                ax.set_xticklabels([names[g] for g in groups], fontsize=fs - 2)
                ax.tick_params(axis='x', length=0)
                ax.set_xlim(-0.8, step * (len(groups) - 1) + 1.8)
                ax.tick_params(axis='y', labelsize=fs - 2)
                ax.spines[['top', 'right']].set_visible(False)
                ax.text(0, 1.04, letter, transform=ax.transAxes, fontsize=fs + 6, fontweight='bold', va='bottom')
                ax.legend(frameon=False, fontsize=fs - 5, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2,
                          columnspacing=1.2, handlelength=1.4)
            axs[0].set_ylabel('LAI trend 2000\u20132024\n(% per decade)', fontsize=fs)
            y0, y1 = axs[0].get_ylim()
            axs[0].set_ylim(y0, y1 + 1.0)
            paper = this_root + rf'coworkplayground\figures\\'
            self.min_font(plt.gcf())   ## 2026-12-23: paper figure standard, every text >= 6 pt at 183 mm
            plt.savefig(self.outdir + 'Fig_greening_attribution.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'Fig_greening_attribution.pdf', bbox_inches='tight')
            plt.savefig(paper + 'Fig_greening_attribution.pdf', bbox_inches='tight')
            plt.close()
        print('saved Fig_greening_attribution')

    def fig5_mechanisms_SI(self, thr='0.5'):
        ## 2026-12-18 (moved to SI the same day: Fig. 5 redrawn as greening vs weak change, see fig5): how did grasslands and shrublands maintain leaf area? greening pixels of the megadrought
        ##   region (MODIS GS LAI relative trend > +0.5 %/yr), MODIS 2000-2024 only; numbers from MODIS_Terra_fig5.py
        ##   (fig5_summary.csv, area-weighted means per vegetation type); 3 x 2 panels:
        ## a expected (interannual sensitivity beta x SPEI trend) vs observed LAI trend; above: expected LAI change from
        ##   the SPEI step around 2000 (beta x [mean SPEI 2000-2024 - mean 1982-1999])
        ## b ln(LAI) trend = cover (RAP total cover) + LAI per cover; c RAP cover trend by component (pp / yr)
        ## d relative trends of GLEAM transpiration T, LAI and T / LAI; e summed year-to-year LAI change in wet / normal /
        ##   dry years (best-scale SPEI +-thr) and net; f additive attribution (MODIS_Terra_fig5.decomposition): cover
        ##   change by plant group + within-cover SPEI / VPD contributions + residual = observed ln(LAI) trend
        ## output: FigS_LAI_mechanisms.png / .pdf (+ coworkplayground\figures\FigS_LAI_mechanisms.pdf)
        f5 = this_root + rf'Result2\03_response\MODIS_Terra_fig5\\'
        t = pd.read_csv(f5 + 'fig5_summary.csv')
        t = t[t['set'] == 'greening'].set_index('group')
        groups = ['Shrub', 'Grass annual', 'Grass perennial', 'All three']
        glab = ['Shrubland', 'Annual\ngrassland', 'Perennial\ngrassland', 'All']
        t = t.reindex(groups)
        x = np.arange(len(groups))
        fs = self.map_fs + 1
        with plt.rc_context(self.font):
            fig, axs = plt.subplots(3, 2, figsize=(15, 17), gridspec_kw={'hspace': 0.8, 'wspace': 0.3})
            axs = axs.ravel()

            def bars(ax, cols, labels, colors, w=0.26, fmt='{:+.1f}'):
                k = len(cols)
                off = 0.03 * np.nanmax(np.abs(t[cols].values))
                for j, (c, lb, col) in enumerate(zip(cols, labels, colors)):
                    v = t[c].values
                    xx = x + (j - (k - 1) / 2) * w
                    ax.bar(xx, v, w * 0.92, color=col, label=lb)
                    for xi, vi in zip(xx, v):
                        ax.text(xi, vi + (off if vi >= 0 else -off), fmt.format(vi), ha='center',
                                va='bottom' if vi >= 0 else 'top', fontsize=fs - 6)

            def style(ax, ylab, letter, title, ncol=2):
                ax.axhline(0, color='k', lw=0.8)
                ax.set_xticks(x)
                ax.set_xticklabels(glab, fontsize=fs - 3)
                ax.set_ylabel(ylab, fontsize=fs - 2)
                ax.tick_params(axis='y', labelsize=fs - 4)
                ax.spines[['top', 'right']].set_visible(False)
                ax.text(-0.2, 1.06, letter, transform=ax.transAxes, fontsize=fs + 6, fontweight='bold')
                ax.set_title(title, fontsize=fs, loc='left', pad=14)
                ax.legend(frameon=False, fontsize=fs - 4, loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=ncol,
                          columnspacing=1.2, handlelength=1.2)

            ## a expected vs observed
            ax = axs[0]
            bars(ax, ['m1_exp_trend', 'a_obs_trend_modis'], ['Expected from SPEI', 'Observed (MODIS)'],
                 ['#C9B79C', '#2E7D32'], w=0.34, fmt='{:+.2f}')
            top_ = np.nanmax(t[['m1_exp_trend', 'a_obs_trend_modis']].values)
            for xi, v in zip(x, t['m1_exp_shift'].values):
                ax.text(xi, top_ * 1.25, f'{v:+.0f}%', ha='center', va='bottom', fontsize=fs - 4, color='black')
            ax.text(-0.5, top_ * 1.45, 'Expected change from the 2000 SPEI drop:', fontsize=fs - 5, color='black')
            ax.set_ylim(min(0, np.nanmin(t['m1_exp_trend'].values)) - 0.1, top_ * 1.6)
            style(ax, 'LAI trend 2000\u20132024\n(% of mean / yr)', 'a', 'Expected vs. observed LAI')
            ## b cover vs within-cover
            ax = axs[1]
            v1, v2 = t['b_lnF'].values, t['b_lnLAIperF'].values
            ax.bar(x, v1, 0.55, color='#8C6D31', label='Cover expansion')
            ax.bar(x, v2, 0.55, bottom=v1, color='#9CCC65', label='Within-cover greening')
            ax.scatter(x, t['b_lnLAI'].values, marker='D', s=60, color='k', zorder=5, label='Total LAI')
            for xi, a_, b_ in zip(x, v1, v2):
                ax.text(xi, max(a_ + b_, a_) + 0.05, f'{a_ / (a_ + b_) * 100:.0f}%', ha='center', va='bottom',
                        fontsize=fs - 5)
            style(ax, 'Trend 2000\u20132024 (% / yr)', 'b', 'Cover expansion vs. within-cover greening')
            ax.set_ylim(0, max(t['b_lnLAI'].max(), (v1 + v2).max()) * 1.2)
            ## c cover change by component
            ax = axs[2]
            comps = [c for c in ['TRE', 'SHR', 'PFG', 'AFG', 'BGR'] if f'f_{c}' in t.columns]
            clab = {'TRE': 'Tree', 'SHR': 'Shrub', 'PFG': 'Perennial grass', 'AFG': 'Annual grass', 'BGR': 'Bare ground'}
            ccol = {'TRE': '#1B5E20', 'SHR': '#C0892A', 'PFG': '#558B2F', 'AFG': '#D4E157', 'BGR': '#BDBDBD'}
            bars(ax, [f'f_{c}' for c in comps], [clab[c] for c in comps], [ccol[c] for c in comps], w=0.16,
                 fmt='{:+.2f}')
            style(ax, 'Cover trend 2000\u20132024\n(percentage points / yr)', 'c', 'Cover change by plant group',
                  ncol=3)
            for tx in list(ax.texts):   ## too many bars for value labels
                if tx.get_text().startswith(('+', '-')):
                    tx.remove()
            ## d canopy water use
            ax = axs[3]
            bars(ax, ['c_T', 'c_LAI', 'c_Tleaf'], ['Transpiration (T)', 'LAI', 'T / LAI'],
                 ['#4393C3', '#2E7D32', '#C0392B'], w=0.26, fmt='{:+.1f}')
            style(ax, 'Trend 2000\u20132024 (% of mean / yr)', 'd', 'Canopy water use', ncol=3)
            ## e wet / dry years
            ax = axs[4]
            wv, nv, dv = t[f'd{thr}_wet'].values, t[f'd{thr}_normal'].values, t[f'd{thr}_dry'].values
            ax.bar(x, wv, 0.55, color='#2C7FB8', label=f'Wet years (SPEI > {thr})')
            ax.bar(x, nv, 0.55, bottom=wv, color='#A6BDDB', label='Normal years')
            ax.bar(x, dv, 0.55, color='#B35806', label=f'Dry years (SPEI < \u2212{thr})')
            ax.scatter(x, t[f'd{thr}_net'].values, marker='D', s=60, color='k', zorder=5, label='Net change')
            for xi, a_, b_, c_ in zip(x, wv, nv, dv):
                ax.text(xi, a_ + b_ + 5, f'{a_ + b_:+.0f}', ha='center', va='bottom', fontsize=fs - 5)
                ax.text(xi, c_ - 5, f'{c_:+.0f}', ha='center', va='top', fontsize=fs - 5)
            style(ax, 'Summed year-to-year LAI change\n(% of mean LAI)', 'e', 'Wet-year gains vs. dry-year losses')
            ax.set_ylim(min(dv.min(), 0) * 1.25, (wv + nv).max() * 1.2)
            ## f additive attribution (2026-12-18): LAI trend = cover change by plant group (tree, shrub, perennial grass,
            ##   annual grass) + within-cover SPEI and VPD contributions + residual (incl. the small cover rest term)
            ax = axs[5]
            parts = [('g_TRE', 'Tree cover', '#1B5E20'), ('g_SHR', 'Shrub cover', '#C0892A'),
                     ('g_PFG', 'Perennial grass cover', '#558B2F'), ('g_AFG', 'Annual grass cover', '#D4E157'),
                     ('g_SPEI', 'SPEI', '#4393C3'), ('g_VPD', 'VPD', '#D6604D'), ('g_res', 'Residual', '#9E9E9E')]
            t['g_res'] = t['g_residual'] + t['g_cover_rest']
            pos_b = np.zeros(len(x))
            neg_b = np.zeros(len(x))
            for col_, lb, colr in parts:
                vals = t[col_].values
                base = np.where(vals >= 0, pos_b, neg_b)
                ax.bar(x, vals, 0.55, bottom=base, color=colr, label=lb, edgecolor='white', lw=0.6)
                pos_b = pos_b + np.where(vals >= 0, vals, 0)
                neg_b = neg_b + np.where(vals < 0, vals, 0)
            ax.scatter(x, t['g_obs'].values, marker='D', s=60, color='k', zorder=5, label='Observed LAI trend')
            for xi, r_, o_ in zip(x, t['g_res'].values, t['g_obs'].values):
                ax.text(xi, pos_b.max() * 1.08, f'{r_ / o_ * 100:.0f}%', ha='center', va='bottom', fontsize=fs - 5,
                        color='#555555')
            ax.text(-0.5, pos_b.max() * 1.22, 'Residual share of the observed trend:', fontsize=fs - 5, color='black')
            style(ax, 'Contribution to LAI trend\n(% / yr)', 'f', 'Attribution of the LAI trend', ncol=3)
            ax.set_ylim(min(neg_b.min(), 0) - 0.1, pos_b.max() * 1.4)
            paper = this_root + rf'coworkplayground\figures\\'
            plt.savefig(self.outdir + 'FigS_LAI_mechanisms.png', dpi=300, bbox_inches='tight')
            plt.savefig(self.outdir + 'FigS_LAI_mechanisms.pdf', bbox_inches='tight')
            plt.savefig(paper + 'FigS_LAI_mechanisms.pdf', bbox_inches='tight')
            plt.close()
        print('saved FigS_LAI_mechanisms')

    def lai_trend_table(self, lai, names=None, outname='Slide_MODIS_LAI_trend_4datasets.csv'):
        ## Sen's slope (% / yr) and MK p of the regional relative change, 2000 to the last year of each dataset
        rows = []
        for name in (self.lai_datasets if names is None else names):
            y = lai.loc[2000:2024, name].dropna()
            s, p = self.sen_mk(y)
            rows.append([name, f"{int(y.index[0]) % 100:02d}-{int(y.index[-1]) % 100:02d}", s, p])
        tab = pd.DataFrame(rows, columns=['dataset', 'period', 'sen_slope_pct_per_yr', 'p_MK'])
        tab.to_csv(self.outdir + outname, index=False)
        print(tab.round(4).to_string())
        return tab

    def spei_trend_table(self, sp):
        ## 2026-12-15 (paper): trend of the regional growing-season SPEI 2000-2024 for each scale; Sen's slope per
        ##   decade; Mann-Kendall p and Hamed-Rao modified MK p (long scales are strongly autocorrelated); the
        ##   labels use the Hamed-Rao p (original MK p if pymannkendall is missing) -> Slide_MODIS_SPEI_trend_bars.csv
        sp = sp.loc[2000:2024]
        try:
            import pymannkendall as mk
        except ImportError:
            mk = None
            print('pymannkendall not installed: labels use the original MK p (pip install pymannkendall)')
        rows = []
        for sc in self.scales:
            y = sp[f'SPEI{sc:02d}'].dropna()
            slope = stats.theilslopes(y.values, y.index.values.astype(float))[0] * 10
            p_mk = stats.kendalltau(y.index.values, y.values).pvalue
            p_hr = mk.hamed_rao_modification_test(y.values).p if mk is not None else np.nan
            rows.append([sc, slope, p_mk, p_hr])
        tab = pd.DataFrame(rows, columns=['scale', 'sen_slope_per_decade', 'p_MK', 'p_HamedRao'])
        tab.to_csv(self.outdir + 'Slide_MODIS_SPEI_trend_bars.csv', index=False)
        print(tab.round(4).to_string())
        p_use = tab['p_HamedRao'] if mk is not None else tab['p_MK']
        return tab, p_use

    def draw_trend_bars(self, ax, tab, p_use):
        ## bars coloured as the scales of the time series when p < 0.05, grey otherwise; exact p on every bar
        xx = np.arange(len(tab))
        cols = [self.scale_colors[sc] if p < 0.05 else '#BDBDBD' for sc, p in zip(tab['scale'], p_use)]
        ax.bar(xx, tab['sen_slope_per_decade'], color=cols, width=0.7)
        ax.axhline(0, color='k', lw=1)
        span = np.nanmax(np.abs(tab['sen_slope_per_decade'])) + 1e-9
        for x, v, p in zip(xx, tab['sen_slope_per_decade'], p_use):
            ax.text(x, v + (0.05 * span if v >= 0 else -0.05 * span), self.p_text(p) + self.star(p), ha='center',
                    va='bottom' if v >= 0 else 'top', fontsize=self.map_fs - 3, color='black')
        ax.set_xticks(xx)
        ax.set_xticklabels([f'{sc:02d}' for sc in tab['scale']])
        ax.set_xlabel('SPEI scale (months)', fontsize=self.map_fs + 1)
        ax.set_ylabel('SPEI trend 2000-24\n(per decade)', fontsize=self.map_fs + 1)
        ax.set_ylim(-1.35 * span, max(0.35 * span, 1.35 * np.nanmax(tab['sen_slope_per_decade'])))
        ax.spines[['top', 'right']].set_visible(False)

    def wmean(self, arr, w):
        ## area-weighted mean over pixels (rows) for each year (column), NaN skipped
        ok = np.isfinite(arr)
        return np.sum(np.where(ok, arr, 0) * w[:, None], axis=0) / np.sum(ok * w[:, None], axis=0)

    def spei_series(self, d, tag=''):
        outf = self.outdir + f'SPEI_GS_1958_2024_regional{tag}.csv'   ## 2026-12-17: tag for the pixel set
        if os.path.isfile(outf):
            return pd.read_csv(outf, index_col=0)
        from MODIS_Terra_GS_extraction import MODIS_Terra_GS_extraction   ## lazy: only this figure needs it
        E = MODIS_Terra_GS_extraction()
        E.year_list = list(self.spei_years)
        gs = T.load_df(self.gs_dir + 'growing_season_MODIS_Terra.df').loc[d.index]
        window_dic = E.monthly_window(gs)
        w = d['area_weight'].values
        out = pd.DataFrame(index=self.spei_years)
        for sc in self.scales:
            spei = E.monthly_SPEI(d.index, sc)
            v = E.window_mean(spei, window_dic, d.index, E.spei_first_year)
            out[f'SPEI{sc:02d}'] = self.wmean(v, w)
            del spei
        out.to_csv(outf)
        return out

    def lai_series(self, d, tag=''):
        outf = self.outdir + f'LAI_GS_2000_2024_regional{tag}.csv'
        if os.path.isfile(outf):
            return pd.read_csv(outf, index_col=0)
        df = T.load_df(self.gs_dir + 'GS_MODIS_Terra.df')
        lai = df.pivot_table(index='pix', columns='year', values='GS_LAI').reindex(index=d.index,
                                                                                columns=self.lai_years).values
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            rel = (lai / np.nanmean(lai, axis=1)[:, None] - 1) * 100
        w = d['area_weight'].values
        out = pd.DataFrame(index=self.lai_years)
        out['All'] = self.wmean(rel, w)
        for g in self.groups5:
            m = (d['group5'] == g).values
            out[g] = self.wmean(rel[m], w[m])
        out.to_csv(outf)
        return out

    def sen_mk(self, y):
        x = y.index.values.astype(float)
        v = y.values
        ok = np.isfinite(v)
        return stats.theilslopes(v[ok], x[ok])[0], stats.kendalltau(x[ok], v[ok]).pvalue

    def area_pct(self, s, c):
        w = s['area_weight'].values
        return np.sum(w[s['LAI_class'].values == c]) / np.sum(w) * 100 if len(s) > 0 else np.nan



def main():
    MODIS_Terra_slides().run()
    pass


if __name__ == '__main__':
    main()
