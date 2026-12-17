"""Shanghai T1DM/T2DM CGM (figshare 20444397): participant-day glucose curves on 15/30/60-min grids."""
import pandas as pd, glob, os, numpy as np, csv, subprocess
here = os.path.dirname(os.path.abspath(__file__))
if not glob.glob(os.path.join(here, '*/Shanghai_T*DM/*.xls*')):
    subprocess.run(['curl', '-s', '-L', '--max-time', '300', '-o', os.path.join(here, 'shanghai.zip'), 'https://ndownloader.figshare.com/files/38259264'], check=True)
    subprocess.run(['unzip', '-q', '-o', os.path.join(here, 'shanghai.zip'), '-d', here], check=True)
fs = [f for f in glob.glob(os.path.join(here, '*/Shanghai_T*DM/*.xls*')) if not os.path.basename(f).startswith('~$')]
rows, ids = [], []
for f in fs:
    df = pd.read_excel(f)
    cg = [c for c in df.columns if str(c).startswith('CGM')]
    pid = os.path.basename(f).split('_')[0]; grp = 'T1DM' if 'T1DM' in f else 'T2DM'
    ts = pd.to_datetime(df['Date'], errors='coerce'); g = pd.to_numeric(df[cg[0]], errors='coerce')
    d = pd.DataFrame({'t': ts, 'g': g}).dropna()
    d['day'] = d.t.dt.date; d['bin'] = (d.t.dt.hour * 60 + d.t.dt.minute) // 15
    for day, sub in d.groupby('day'):
        v = sub.groupby('bin').g.mean().reindex(range(96))
        if v.isna().sum() <= 4:
            rows.append(v.interpolate(limit_direction='both').values); ids.append((pid, grp, str(day)))
X = np.array(rows)
np.savetxt(os.path.join(here, 'cgm_days_15min.csv'), X, delimiter=',')
np.savetxt(os.path.join(here, 'cgm_days_30min.csv'), X.reshape(len(X), 48, 2).mean(2), delimiter=',')
np.savetxt(os.path.join(here, 'cgm_days_60min.csv'), X.reshape(len(X), 24, 4).mean(2), delimiter=',')
csv.writer(open(os.path.join(here, 'cgm_days_ids.csv'), 'w')).writerows([('pid', 'group', 'day')] + ids)
print('participant-days', X.shape, 'participants', len(set(i[0] for i in ids)))
