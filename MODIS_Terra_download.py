# coding='utf-8'
from __Global__ import *
import ee
from concurrent.futures import ThreadPoolExecutor, as_completed


class MODIS_Terra_download():
    ## MODIS Terra LAI (MOD15A2H v061, 8-day) 2000-2024, downloaded from GEE straight to disk (2026-12-15)
    ##   one GeoTIFF per 8-day composite: Data\MODIS_Terra_LAI_8day\tif\YYYYMMDD.tif
    ##   grid = template (EPSG:4326, 0.05 deg, 449 x 468, upper-left -124.529167, 48.979167), set explicitly in
    ##     computePixels, so no extra row like the MCD12C1 Drive export
    ##   LAI m2/m2 (x0.1 applied), float32, nodata -999999
    ##   QC: MODLAND good quality, SCF_QC main algorithm (with or without saturation), no snow/ice, no fill values
    ##   500 m -> 0.05 deg: mean of the valid 500 m pixels (reduceResolution)
    ##   Terra starts 2000-02-18; Terra outage 2001-06-15 to 2001-07-03
    ##   needs earthengine-api; the first time run `earthengine authenticate` once
    def __init__(self):
        self.ee_project = 'starproject-487101'   ## GEE cloud project registered for Earth Engine
        self.outdir = data_root + rf'MODIS_Terra_LAI_8day\tif\\'
        T.mk_dir(self.outdir, force=True)
        self.start_date = '2000-01-01'
        self.end_date = '2025-01-01'
        self.x0, self.y0, self.res, self.nrow, self.ncol = -124.52916666666665, 48.97916666666667, 0.05, 468, 449
        self.nodata = -999999
        self.n_thread = 6
        self.n_retry = 3
        pass

    def run(self):
        self.init_ee()
        self.download()
        self.check()
        pass

    def init_ee(self):
        try:
            ee.Initialize(project=self.ee_project) if self.ee_project else ee.Initialize()
        except Exception:
            ee.Authenticate()
            ee.Initialize(project=self.ee_project) if self.ee_project else ee.Initialize()

    def get_bits(self, img, start, end):
        mask = (1 << (end - start + 1)) - 1
        return img.rightShift(start).bitwiseAnd(mask)

    def LAI_on_template(self, img):
        qc = img.select('FparLai_QC')
        extra = img.select('FparExtra_QC')
        lai = img.select('Lai_500m')
        good = (self.get_bits(qc, 0, 0).eq(0)
                .And(self.get_bits(qc, 5, 7).lte(1))
                .And(self.get_bits(extra, 2, 2).eq(0))
                .And(lai.lte(100)))
        lai = (lai.updateMask(good).multiply(0.1)
               .setDefaultProjection(lai.projection())
               .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=1024)
               .reproject(crs='EPSG:4326', crsTransform=[self.res, 0, self.x0, 0, -self.res, self.y0]))
        return lai.unmask(self.nodata).toFloat().rename('LAI')

    def download_one(self, index):
        ## index: system:index of MOD15A2H, 'YYYY_MM_DD'
        outf = self.outdir + index.replace('_', '') + '.tif'
        if os.path.isfile(outf):
            return outf, 'exists'
        img = ee.Image(f'MODIS/061/MOD15A2H/{index}')
        request = {
            'expression': self.LAI_on_template(img),
            'fileFormat': 'GEO_TIFF',
            'grid': {
                'dimensions': {'width': self.ncol, 'height': self.nrow},
                'affineTransform': {'scaleX': self.res, 'shearX': 0, 'translateX': self.x0,
                                    'shearY': 0, 'scaleY': -self.res, 'translateY': self.y0},
                'crsCode': 'EPSG:4326',
            },
        }
        err = ''
        for i in range(self.n_retry):
            try:
                data = ee.data.computePixels(request)
                with open(outf + '.part', 'wb') as f:
                    f.write(data)
                os.replace(outf + '.part', outf)
                return outf, 'ok'
            except Exception as e:
                err = str(e)
                time.sleep(10 * (i + 1))
        return outf, 'failed: ' + err

    def download(self):
        col = ee.ImageCollection('MODIS/061/MOD15A2H').filterDate(self.start_date, self.end_date)
        index_list = col.aggregate_array('system:index').getInfo()
        print(len(index_list), 'composites', index_list[0], '...', index_list[-1])
        failed = []
        with ThreadPoolExecutor(max_workers=self.n_thread) as ex:
            futures = [ex.submit(self.download_one, idx) for idx in index_list]
            for fu in tqdm(as_completed(futures), total=len(futures), desc='MOD15A2H'):
                outf, status = fu.result()
                if status.startswith('failed'):
                    failed.append((outf, status))
        print('failed:', len(failed), '(run again to retry, finished files are skipped)')
        for outf, status in failed:
            print(outf, status)

    def check(self):
        ## one summer composite: grid and value range
        f = self.outdir + '20100612.tif'
        if not os.path.isfile(f):
            return
        arr, originX, originY, pixelWidth, pixelHeight = ToRaster().raster2array(f)
        arr = np.array(arr, dtype=float)
        arr[arr <= self.nodata + 1] = np.nan
        print('shape', arr.shape, 'origin', originX, originY, 'res', pixelWidth, pixelHeight)
        print('LAI range', np.nanmin(arr), np.nanmax(arr), '| valid pixels', np.sum(~np.isnan(arr)))


def main():
    MODIS_Terra_download().run()
    pass


if __name__ == '__main__':
    main()
