import pandas as pd
import numpy as np

def load_data(data_dir="data"):
    train = pd.read_csv(f"{data_dir}/train.csv")
    demo = pd.read_csv(f"{data_dir}/train_demographics.csv")
    return train, demo

def extract_sequence_features(df, is_train=True):
    # Sensör sütunlarını bul (acc_, rot_, thm_, tof_ ile başlayanlar)
    sensor_cols = [c for c in df.columns if c.startswith(('acc_', 'rot_', 'thm_', 'tof_'))]
    
    # Her sequence_id için ortalama ve standart sapma hesapla
    agg_funcs = {col: ['mean', 'std'] for col in sensor_cols}
    features = df.groupby('sequence_id').agg(agg_funcs)
    
    # Sütun isimlerini düzleştir (örn: acc_x_mean)
    features.columns = ['_'.join(col).strip() for col in features.columns.values]
    features = features.reset_index()
    
    # Meta bilgileri (subject ve varsa gesture) ekle
    meta_cols = ['sequence_id', 'subject']
    if is_train and 'gesture' in df.columns:
        meta_cols.append('gesture')
        
    meta = df[meta_cols].drop_duplicates('sequence_id')
    result = pd.merge(meta, features, on='sequence_id', how='left')
    return result

def preprocess(df):
    # Eksik sensör değerlerini (NaN) 0 ile doldur
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(0)
    return df


def extract_features_v2(df):
    df = df.copy()
    # ToF'ta -1 "sinyal yok" demek, ortalamaya katılmamalı
    tof_cols = [c for c in df.columns if c.startswith('tof_')]
    df[tof_cols] = df[tof_cols].replace(-1, np.nan)
    # Bilekliğin yönünden daha az etkilenen toplam ivme büyüklüğü
    df['acc_mag'] = np.sqrt(df['acc_x']**2 + df['acc_y']**2 + df['acc_z']**2)

    sensor_cols = [c for c in df.columns if c.startswith(('acc_', 'rot_', 'thm_', 'tof_'))]
    features = df.groupby('sequence_id')[sensor_cols].agg(['mean', 'std', 'min', 'max', 'median'])
    features.columns = ['_'.join(col) for col in features.columns]

    meta_cols = [c for c in ['sequence_id', 'subject', 'gesture'] if c in df.columns]
    meta = df[meta_cols].drop_duplicates('sequence_id')
    return meta.merge(features.reset_index(), on='sequence_id', how='left')