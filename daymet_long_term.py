# coding='utf-8'
## Daymet daily precipitation 1982-2024 for the long analyses (2026-11-28)
## step 1 convert: yearly Daymet v4 nc (Desktop\Daymet\nc) -> daily mean on the 0.05 deg template grid, one npy per year
##                 (Data\Daymet\prcp_005\{year}.npy), with Data_processing_Daymet.daymet_nc_to_005 (old code, not changed;
##                 only its year range is set here); 1982-2024 (the old 2002-2024 npy were deleted); existing years are
##                 skipped, so a rerun only converts what is missing; a year whose nc cannot be read is reported and
##                 skipped (1993: 1.37 GB, the other years ~3.7 GB -> incomplete download, to be replaced)
## step 2 metrics: per pixel x year 1983-2024, SNU growing season (growing_season_SNU.df, gs_start-gs_end) and the
##                 8 months before it (ant), same metrics as Data_processing_Daymet.daymet_rain_metrics:
##                 Ptot (mm), wetdays (days >= 1 mm), SDII (mm per wet day), heavy_frac (% of the total from days >= 10 mm),
##                 CDD (longest run of days < 1 mm)
##                 1982 is left out: its antecedent months need 1981 (no file)
##                 a year without npy -> NaN for that year (and for the antecedent of the next year)
## output : Result\Dataframe\Daymet\Daymet_GS_metrics_SNU_1983_2024.df (pix, year, GS_*, ant_*)
from Data_processing import *
from window_config import *


class Daymet_long_term():
    def __init__(self):
        self.convert_years = (1982, 2024)
        self.metric_years = (1983, 2024)
        self.n_ant = 8
        self.npy_dir = join(data_root, 'Daymet', 'prcp_005') + '\\'
        self.outdir = result_root + rf'\Dataframe\Daymet\\'
        self.dff = self.outdir + f'Daymet_GS_metrics_SNU_{self.metric_years[0]}_{self.metric_years[1]}.df'
        self.gs_dff = result_root + rf'\Dataframe\growing_season\{GS_TABLE}'

    def run(self):
        self.convert()
        self.metrics()

    def convert(self):
        dp = Data_processing_Daymet()
        for year in range(self.convert_years[0], self.convert_years[1] + 1):
            if isfile(self.npy_dir + f'{year}.npy'):
                continue
            dp.daymet_years = (year, year)
            try:
                dp.daymet_nc_to_005()
            except Exception as e:
                print(f'{year}: could not convert ({type(e).__name__}: {e}) -> skipped')

    def load_year(self, year, r, c):
        f = self.npy_dir + f'{year}.npy'
        if not isfile(f):
            return None
        P = np.load(f, mmap_mode='r')[:, r, c].T.astype(np.float32)   ## pixel x day
        m = np.array([int(d[4:6]) for d in np.load(self.npy_dir + f'{year}_dates.npy', allow_pickle=True)])
        return P, m

    def metrics(self):
        gs = T.load_df(self.gs_dff)
        gs = gs[(gs['n_season'] > 0) & (gs['gs_start'] <= gs['gs_end'])]
        pix_list = list(gs.index)
        r = np.array([p[0] for p in pix_list])
        c = np.array([p[1] for p in pix_list])
        combo = gs['gs_start'].values.astype(int) * 100 + gs['gs_end'].values.astype(int)
        dp = Data_processing_Daymet()
        result = []
        prev = self.load_year(self.metric_years[0] - 1, r, c)
        for year in range(self.metric_years[0], self.metric_years[1] + 1):
            cur = self.load_year(year, r, c)
            rows = {}
            if cur is not None:
                if prev is None:   ## no previous year: antecedent window missing -> fill the previous year with NaN
                    prev = (np.full((len(pix_list), 365), np.nan, dtype=np.float32), np.repeat(np.arange(1, 13),
                            [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]))
                P = np.concatenate([prev[0], cur[0]], axis=1)
                m_abs = np.concatenate([prev[1] - 1, cur[1] - 1 + 12])
                for cb in np.unique(combo):
                    g = np.where(combo == cb)[0]
                    s, e = cb // 100, cb % 100
                    gs_mask = (m_abs >= 12 + s - 1) & (m_abs <= 12 + e - 1)
                    ant_mask = (m_abs >= 12 + s - 1 - self.n_ant) & (m_abs < 12 + s - 1)
                    for tag, mask in [('GS', gs_mask), ('ant', ant_mask)]:
                        met = dp.daymet_rain_metrics(P[g][:, mask])
                        for k in ['Ptot', 'wetdays', 'SDII', 'heavy_frac', 'CDD']:
                            rows.setdefault(f'{tag}_{k}', np.full(len(pix_list), np.nan))[g] = met[k]
                print(year, '| GS SDII (median):', np.round(np.nanmedian(rows['GS_SDII']), 2),
                      '| ant SDII (median):', np.round(np.nanmedian(rows['ant_SDII']), 2))
            else:
                print(year, ': no npy -> NaN')
            result.append(pd.DataFrame({'pix': pix_list, 'year': year, **rows}))
            prev = cur
        df = pd.concat(result, ignore_index=True)
        T.save_df(df, self.dff)
        T.df_to_excel(df.head(2000), self.dff.replace('.df', '_head'))
        print('saved', self.dff)


def main():
    Daymet_long_term().run()


if __name__ == '__main__':
    main()
