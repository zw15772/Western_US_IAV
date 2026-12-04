# coding='utf-8'
## GLEAM ET, batch 1: list and download GLEAM4 monthly files over SFTP, then look at one (2026-11-25)
## why  : the water side of "the canopy held up": did evaporation (E) and transpiration (Et) keep up after 2000 while
##        SPEI fell? Et / E (and later GPP / Et) tells whether vegetation used water differently
## data : GLEAM v4.2a (Miralles et al. 2025, Sci Data), 1980-2024, 0.1 deg, monthly files, one file per variable for
##        the whole record; variables used: E (actual evaporation), Et (transpiration), Ep (potential evaporation),
##        SMrz (root-zone soil moisture), S (evaporative stress, E / Ep); add others to self.var_list if needed
## login: register at www.gleam.eu; GLEAM e-mails an SFTP host, port, user name and password. Put them in
##        C:\Users\wenzhang1.BLUECAT\.gleamrc, four lines (no quotes):
##            host: <host from the e-mail>
##            port: <port>
##            user: <user name>
##            password: <password>
##        this script reads that file and never prints the user name or password
## steps: 1 list the files on the server that match the version, the monthly folder and the variables (sizes)
##        2 download those files, resumable
##        3 open one file, print it, map the 1980-2024 mean over the study area
## needs: pip install paramiko
## output: Data\GLEAM_v4\, Result\Dataframe\GLEAM\inspect\
from __Global__ import *
import stat


class GLEAM_base:
    def __init__(self):
        self.rc = os.path.expanduser(r'~\.gleamrc')
        self.version = 'v4.2a'
        self.var_list = ['E', 'Et', 'Ep', 'SMrz', 'S']
        self.datadir = data_root + rf'GLEAM_v4\\'
        self.outdir = result_root + rf'\Dataframe\GLEAM\inspect\\'
        T.mk_dir(self.datadir, force=True)
        T.mk_dir(self.outdir, force=True)
        self.extent = [-124.529, -102.079, 25.579, 48.979]

    def login(self):
        cfg = {}
        for line in open(self.rc, encoding='utf-8'):
            if ':' in line:
                k, v = line.split(':', 1)
                cfg[k.strip().lower()] = v.strip()
        miss = [k for k in ['host', 'port', 'user', 'password'] if not cfg.get(k)]
        if miss:
            raise ValueError(f'{self.rc} misses {miss}')
        return cfg

    def match(self, path):
        ## monthly file of this version for one of the variables, e.g. .../v4.2a/monthly/E_1980-2024_GLEAM_v4.2a_MO.nc
        name = path.split('/')[-1]
        if not name.endswith('.nc') or self.version not in path:
            return False
        if 'monthly' not in path.lower() and '_MO' not in name:
            return False
        return name.split('_')[0] in self.var_list


class GLEAM_download(GLEAM_base):
    def connect(self):
        import paramiko
        cfg = self.login()
        tr = paramiko.Transport((cfg['host'], int(cfg['port'])))
        tr.connect(username=cfg['user'], password=cfg['password'])
        return tr, paramiko.SFTPClient.from_transport(tr)

    def walk(self, sftp, path='.', depth=0, out=None):
        out = [] if out is None else out
        for e in sftp.listdir_attr(path):
            p = f'{path}/{e.filename}' if path != '.' else e.filename
            if stat.S_ISDIR(e.st_mode):
                if depth < 5:
                    self.walk(sftp, p, depth + 1, out)
            else:
                out.append((p, e.st_size))
        return out

    def run(self, download=False):
        tr, sftp = self.connect()
        try:
            top = sftp.listdir('.')
            print('top folders on the server:', top)
            files = self.walk(sftp)
            sel = [(p, s) for p, s in files if self.match(p)]
            print(f'files on the server: {len(files)} | selected ({self.version}, monthly, {self.var_list}): '
                  f'{len(sel)} | {sum(s for _, s in sel) / 1e9:.2f} GB')
            for p, s in sel:
                print(f'  {p:80s} {s / 1e9:7.2f} GB')
            if not sel:
                vs = sorted({p.split('/')[0] + '/' + p.split('/')[1] for p in files if '/' in p})[:40]
                print('nothing matched; folders seen:', vs)
                return
            if not download:
                print('list only; run(download=True) to download')
                return
            for p, s in sel:
                out = self.datadir + p.split('/')[-1]
                if os.path.isfile(out) and os.path.getsize(out) == s:
                    print('have', p)
                    continue
                self.get(sftp, p, s, out)
        finally:
            sftp.close()
            tr.close()

    def get(self, sftp, p, s, out):
        done = os.path.getsize(out) if os.path.isfile(out) else 0
        with sftp.open(p, 'rb') as fr, open(out, 'ab' if done else 'wb') as fw, \
                tqdm(total=s, initial=done, unit='B', unit_scale=True, desc=p.split('/')[-1]) as bar:
            fr.seek(done)
            fr.prefetch(s - done)
            while True:
                chunk = fr.read(1 << 22)
                if not chunk:
                    break
                fw.write(chunk)
                bar.update(len(chunk))


class GLEAM_inspect(GLEAM_base):
    def run(self, var='E'):
        fs = [x for x in os.listdir(self.datadir) if x.startswith(var + '_') and x.endswith('.nc')]
        if not fs:
            raise FileNotFoundError(f'no {var}_*.nc in {self.datadir}')
        f = self.datadir + fs[0]
        ds = xarray.open_dataset(f)
        txt = str(ds) + '\n' + '\n'.join(f'{v}: dims {ds[v].dims}, attrs {dict(ds[v].attrs)}' for v in ds.data_vars)
        print(txt)
        open(self.outdir + f'inspect_{fs[0]}.txt', 'w').write(txt)
        a = ds[var] if var in ds else ds[list(ds.data_vars)[0]]
        latn = [d for d in a.dims if 'lat' in d.lower()][0]
        lonn = [d for d in a.dims if 'lon' in d.lower()][0]
        a = a.sortby(latn)
        lon0, lon1, lat0, lat1 = self.extent
        a = a.sel({latn: slice(lat0, lat1), lonn: slice(lon0, lon1)})
        tn = [d for d in a.dims if d not in (latn, lonn)][0]
        print('time:', str(a[tn].values[0])[:10], '...', str(a[tn].values[-1])[:10], '|', a.sizes[tn], 'steps')
        m = a.where(a > -999).mean(dim=tn) * 12   ## monthly sums -> mean annual total (mm per year)
        with plt.rc_context({'font.size': 22}):
            fig, ax = plt.subplots(figsize=(12, 11))
            im = ax.pcolormesh(m[lonn], m[latn], m.values, cmap='YlGnBu', shading='auto')
            cb = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.07)
            cb.set_label(f'{var}, mean annual total ({a.attrs.get("units", "")} x 12), whole record')
            ax.set_aspect(1 / np.cos(np.deg2rad(37)))
            plt.savefig(self.outdir + f'quicklook_{var}.png', dpi=150, bbox_inches='tight')
            plt.close()


def main():
    GLEAM_download().run(download=False)   ## 1: list what is on the server
    # GLEAM_download().run(download=True)  ## 2: download the selected monthly files
    # GLEAM_inspect().run('E')             ## 3: look at E


if __name__ == '__main__':
    main()
