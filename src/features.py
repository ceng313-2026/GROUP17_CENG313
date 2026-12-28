import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

GRAVITY = 9.81
ACC = ['acc_x', 'acc_y', 'acc_z']
ROT = ['rot_x', 'rot_y', 'rot_z', 'rot_w']  # scipy sırası: x, y, z, w
THM = [f'thm_{i}' for i in range(1, 6)]
N_PARTS = 4


def tof_cols(sensor):
    return [f'tof_{sensor}_v{i}' for i in range(64)]


def row_signals(df, demo, fix_left=True):
    """Her satır (zaman adımı) için sinyalleri hesaplar. df sequence_id + sequence_counter sıralı olmalı."""
    seq = df['sequence_id']
    first = (seq != seq.shift()).to_numpy()  # her kaydın ilk satırı
    left = np.zeros(len(df), dtype=bool)
    if fix_left:  # handedness: 0 = solak, 1 = sağlak
        left = (df['subject'].map(demo.set_index('subject')['handedness']) == 0).to_numpy()

    acc = df[ACC].to_numpy(dtype=float, copy=True)
    quat = df[ROT].groupby(seq.to_numpy()).ffill()
    quat = quat.groupby(seq.to_numpy()).bfill().to_numpy(dtype=float, copy=True)

    # Solakları aynala: acc_x, rot_y, rot_z işaret değiştirir
    acc[left, 0] *= -1
    quat[left, 1] *= -1
    quat[left, 2] *= -1

    has_rot = ~np.isnan(quat).any(axis=1)
    rot = Rotation.from_quat(np.where(has_rot[:, None], quat, [0, 0, 0, 1]))

    # Yerçekimini cihazın eksenlerine çevirip ivmeden çıkar -> sadece hareket kalır
    grav = rot.apply([0, 0, GRAVITY], inverse=True)
    grav[~has_rot] = np.nan
    lin = acc - grav

    # Açısal hız: ardışık iki yön arasındaki dönme
    ang = np.zeros_like(acc)
    ang[1:] = (rot[:-1].inv() * rot[1:]).as_rotvec()
    ang[first] = 0
    ang[~has_rot] = np.nan

    jerk = np.zeros_like(acc)
    jerk[1:] = np.diff(lin, axis=0)
    jerk[first] = 0

    out = {}
    for i, ax in enumerate('xyz'):
        out[f'acc_{ax}'] = acc[:, i]
        out[f'grav_{ax}'] = grav[:, i]
        out[f'lin_{ax}'] = lin[:, i]
        out[f'ang_{ax}'] = ang[:, i]
    for i, c in enumerate(ROT):
        out[c] = quat[:, i]
    for name, v in [('acc', acc), ('lin', lin), ('ang', ang), ('jerk', jerk)]:
        out[f'{name}_mag'] = np.sqrt((v ** 2).sum(axis=1))

    # Solaklarda 3 ve 5 numaralı thm/tof sensörleri yer değiştirir
    swap = {3: 5, 5: 3}
    for s in range(1, 6):
        other = swap.get(s, s)
        out[f'thm_{s}'] = np.where(left, df[f'thm_{other}'], df[f'thm_{s}'])
        stats = _tof_stats(df, s)
        if other != s:
            stats = np.where(left[:, None], _tof_stats(df, other), stats)
        for j, name in enumerate(['dist', 'near', 'spread', 'nosignal']):
            out[f'tof_{s}_{name}'] = stats[:, j]
    return pd.DataFrame(out, index=df.index).astype('float32')


def _tof_stats(df, sensor):
    """64 pikseli 4 sayıya indirir. -1 = 'yakında bir şey yok', NaN = 'sensör yok'."""
    a = df[tof_cols(sensor)].to_numpy(dtype='float32', copy=True)
    missing = np.isnan(a).all(axis=1)
    valid = ~np.isnan(a) & (a >= 0)
    n = valid.sum(axis=1)
    a[~valid] = 0
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = a.sum(axis=1) / n
        std = np.sqrt(np.maximum((a ** 2).sum(axis=1) / n - mean ** 2, 0))
    a[~valid] = np.inf
    near = a.min(axis=1)
    # Hiç sinyal yoksa: 0 (çok yakın) değil, 255 (uzak) say
    mean, near = np.where(n == 0, 255, mean), np.where(n == 0, 255, near)
    std = np.where(n == 0, 0, std)
    out = np.column_stack([mean, near, std, 1 - n / 64])
    out[missing] = np.nan
    return out


def frequency_features(x, prefix):
    """Tekrarlı hareketin hızı: kaşıma hızlı, sıkma yavaş bir ritim verir."""
    names = ['peak_freq', 'peak_share', 'low', 'mid', 'high', 'entropy', 'zero_cross']
    x = x[~np.isnan(x)]
    if len(x) < 8:
        vals = [np.nan] * len(names)
    else:
        x = x - x.mean()
        power = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=max(64, len(x)))) ** 2
        freq = np.fft.rfftfreq(max(64, len(x)))  # 0 - 0.5 arası, adım başına tekrar
        power, freq = power[1:], freq[1:]
        p = power / (power.sum() + 1e-9)
        vals = [freq[p.argmax()], p.max(), p[freq < 0.1].sum(),
                p[(freq >= 0.1) & (freq < 0.25)].sum(), p[freq >= 0.25].sum(),
                -(p * np.log(p + 1e-12)).sum(), (np.diff(np.sign(x)) != 0).mean()]
    return {f'{prefix}_{k}': v for k, v in zip(names, vals)}


def build_features(train, demo, fix_left=True):
    """Her sequence_id için tek satırlık özellik tablosu. thm/tof yoksa değerler NaN kalır."""
    df = train
    order = df.sort_values(['sequence_id', 'sequence_counter']).index
    if not order.equals(df.index):
        df = df.loc[order]
    df = df.reset_index(drop=True)
    sig = row_signals(df, demo, fix_left)
    seq = df['sequence_id']

    # 1) Bütün kaydın özeti
    g = sig.groupby(seq)
    whole = [g.mean().add_suffix('_mean'), g.std().add_suffix('_std'),
             g.min().add_suffix('_min'), g.max().add_suffix('_max'),
             g.quantile(0.25).add_suffix('_q25'), g.quantile(0.75).add_suffix('_q75')]

    # 2) Kaydı 4 parçaya böl: "el gidiyor" ile "hareketi yapıyor" ayrılsın
    pos = df.groupby('sequence_id').cumcount()
    size = seq.map(seq.value_counts())
    part = (pos * N_PARTS // size).rename('part')
    gp = sig.groupby([seq, part])
    parts = []
    for name, t in [('mean', gp.mean()), ('std', gp.std())]:
        t = t.unstack('part')
        t.columns = [f'{c}_p{p}_{name}' for c, p in t.columns]
        parts.append(t)

    # 3) Hareketin yapıldığı ikinci yarıda ritim (frekans)
    fcols = ['lin_x', 'lin_y', 'lin_z', 'lin_mag', 'ang_x', 'ang_y', 'ang_z', 'ang_mag']
    vals, starts = sig[fcols].to_numpy(), np.flatnonzero(pos.to_numpy() == 0)
    ends = np.append(starts[1:], len(df))
    rows = []
    for s, e in zip(starts, ends):
        half = vals[(s + e) // 2:e]
        r = {}
        for j, c in enumerate(fcols):
            r.update(frequency_features(half[:, j], f'{c}_freq'))
        rows.append(r)
    freq = pd.DataFrame(rows, index=seq.iloc[starts].to_numpy())

    X = pd.concat(whole + parts + [freq], axis=1).astype('float32')
    X['acc_length'] = size.iloc[starts].to_numpy(dtype='float32')
    X.index.name = 'sequence_id'

    meta_cols = [c for c in ['sequence_id', 'subject', 'gesture'] if c in df.columns]
    meta = df.iloc[starts][meta_cols]
    return meta.merge(X.reset_index(), on='sequence_id', how='left')
