## MTBS fire perimeters -> burned fraction on the 0.05 deg study grid (2026-11-15)
## input : Data\mtbs_perimeter_data\mtbs_perims_DD.shp (MTBS burned area boundaries, all incident types, 1984-2024)
## method: per ignition year, rasterize the perimeters on a 10x finer grid (0.005 deg, same extent as the template),
##         then the share of fine cells inside a perimeter = burned fraction of the 0.05 deg pixel
## note  : a perimeter includes unburned islands, so this is the share inside fire perimeters (slightly > burned area)
## output: Result\Dataframe\MTBS\
##   burn_frac_1984_2024.npy      : year x row x col, burned fraction per year
##   MTBS_fire.df                  : per pixel, union burned fraction for several periods, first / last burn year
from __Global__ import *
from osgeo import gdal, ogr

tif_template = data_root + rf'basedata\200902.tif'
D = DIC_and_TIF(tif_template=tif_template)


class MTBS_fire():
    def __init__(self):
        self.shp = data_root + rf'mtbs_perimeter_data\mtbs_perims_DD.shp'
        self.tif_template = tif_template
        self.outdir = result_root + rf'\Dataframe\MTBS\\'
        T.mk_dir(self.outdir, force=True)
        self.year_list = list(range(1984, 2025))
        self.factor = 10   ## fine grid = 0.05 / 10 = 0.005 deg
        ## union periods: (name, first year, last year)
        self.period_list = [('1984_2002', 1984, 2002), ('2003_2024', 2003, 2024), ('2003_2008', 2003, 2008),
                            ('2009_2014', 2009, 2014), ('2015_2024', 2015, 2024), ('1984_2024', 1984, 2024),
                            ('1984_1999', 1984, 1999), ('2000_2024', 2000, 2024)]   ## 2026-12-01: + before / after 2000
        self.min_frac = 0.1   ## a year counts as a burn year of the pixel if >= 10% of it burned (first / last year)
        pass

    def run(self):
        self.rasterize()
        self.summary()
        pass

    def grid(self):
        ds = gdal.Open(self.tif_template)
        gt = ds.GetGeoTransform()
        return gt, ds.RasterYSize, ds.RasterXSize

    def rasterize(self):
        gt, ny, nx = self.grid()
        f = self.factor
        fine_gt = (gt[0], gt[1] / f, 0, gt[3], 0, gt[5] / f)
        src = ogr.Open(self.shp)
        layer = src.GetLayer()
        x0, y1 = gt[0], gt[3]
        x1, y0 = gt[0] + gt[1] * nx, gt[3] + gt[5] * ny
        layer.SetSpatialFilterRect(x0, y0, x1, y1)
        drv = gdal.GetDriverByName('MEM')
        frac = np.zeros((len(self.year_list), ny, nx), dtype=np.float32)
        union = {name: np.zeros((ny * f, nx * f), dtype=bool) for name, _, _ in self.period_list}
        for i, year in enumerate(self.year_list):
            layer.SetAttributeFilter(f"ig_date LIKE '{year}%'")
            n_fire = layer.GetFeatureCount()
            ds = drv.Create('', nx * f, ny * f, 1, gdal.GDT_Byte)
            ds.SetGeoTransform(fine_gt)
            ds.SetProjection(gdal.Open(self.tif_template).GetProjection())
            gdal.RasterizeLayer(ds, [1], layer, burn_values=[1])
            fine = ds.GetRasterBand(1).ReadAsArray().astype(bool)
            ds = None
            frac[i] = fine.reshape(ny, f, nx, f).mean(axis=(1, 3))
            for name, y0_, y1_ in self.period_list:
                if y0_ <= year <= y1_:
                    union[name] |= fine
            print(year, '| fires:', n_fire, '| burned pixels (>= 10%):', int((frac[i] >= 0.1).sum()))
        np.save(self.outdir + 'burn_frac_1984_2024.npy', frac)
        union_frac = {name: u.reshape(ny, f, nx, f).mean(axis=(1, 3)) for name, u in union.items()}
        np.save(self.outdir + 'burn_frac_union.npy', np.stack([union_frac[n] for n, _, _ in self.period_list]))
        pass

    def summary(self):
        ## per pixel table for the whole grid (pixels never burned included)
        frac = np.load(self.outdir + 'burn_frac_1984_2024.npy')
        union = np.load(self.outdir + 'burn_frac_union.npy')
        ny, nx = frac.shape[1:]
        r, c = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
        r, c = r.ravel(), c.ravel()
        df = pd.DataFrame({'pix': list(zip(r.tolist(), c.tolist()))})
        for k, (name, _, _) in enumerate(self.period_list):
            df[f'burn_frac_{name}'] = union[k][r, c]
        years = np.array(self.year_list)
        burned = frac[:, r, c] >= self.min_frac   ## year x pixel
        any_b = burned.any(axis=0)
        df['first_burn_year'] = np.where(any_b, years[np.argmax(burned, axis=0)], np.nan)
        df['last_burn_year'] = np.where(any_b, years[len(years) - 1 - np.argmax(burned[::-1], axis=0)], np.nan)
        df['n_burn_years'] = burned.sum(axis=0)
        df = df.set_index(pd.Index(df['pix'], name='pix', tupleize_cols=False)).drop(columns='pix')
        T.save_df(df, self.outdir + 'MTBS_fire.df')
        T.df_to_excel(df[df['burn_frac_1984_2024'] > 0].head(1000), self.outdir + 'MTBS_fire_head.xlsx')
        print('pixels with any burn 1984-2024:', int((df['burn_frac_1984_2024'] > 0).sum()))
        ## maps of the union burned fraction
        for k, (name, _, _) in enumerate(self.period_list):
            arr = union[k].astype(float)
            arr[arr == 0] = np.nan
            D.arr_to_tif(arr, self.outdir + f'burn_frac_{name}.tif')
        pass


def main():
    MTBS_fire().run()


if __name__ == '__main__':
    main()
