import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from src.models import blank_thm_tof
from src.utils import compute_hierarchical_f1

# Bilekliği ters takmış iki kişi: eğitimden çıkarılır, testte kalır
BAD_SUBJECTS = ['SUBJ_019262', 'SUBJ_045235']
META = ['sequence_id', 'subject', 'gesture']


def random_forest():
    return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)


def extra_trees():
    return ExtraTreesClassifier(n_estimators=500, max_features=0.2, min_samples_leaf=2,
                                random_state=42, n_jobs=-1)


def boosting():
    return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, max_leaf_nodes=15,
                                          min_samples_leaf=20, l2_regularization=1.0,
                                          max_features=0.3, early_stopping=False, random_state=42)


def is_thm_tof(col):
    return col.startswith(('thm_', 'tof_'))


class TwoModels:
    """Biri tüm sensörler, biri sadece IMU için iki model. Kayıtta thm/tof yoksa IMU modeli kullanılır."""

    def __init__(self, makers):
        self.makers = makers  # birden fazla model verilirse olasılıkların ortalaması alınır

    def fit(self, X, y):
        self.imu_cols = [c for c in X.columns if not is_thm_tof(c)]
        self.other_cols = [c for c in X.columns if is_thm_tof(c)]
        full = X[self.other_cols].notna().any(axis=1)
        self.full_models = [make().fit(X[full], y[full]) for make in self.makers]
        self.imu_models = [make().fit(X[self.imu_cols], y) for make in self.makers]
        self.classes_ = self.imu_models[0].classes_
        return self

    def predict(self, X):
        full = X[self.other_cols].notna().any(axis=1).to_numpy()
        proba = np.zeros((len(X), len(self.classes_)))
        if full.any():
            proba[full] = np.mean([m.predict_proba(X[full]) for m in self.full_models], axis=0)
        if (~full).any():
            proba[~full] = np.mean([m.predict_proba(X.loc[~full, self.imu_cols]) for m in self.imu_models], axis=0)
        return self.classes_[proba.argmax(axis=1)]


class AugmentedForest:
    """Eski en iyi model (v2 + aug): thm/tof'u silinmiş bir kopya ile eğitilen Random Forest."""

    def fit(self, X, y):
        self.model = random_forest().fit(pd.concat([X, blank_thm_tof(X)]), pd.concat([y, y]))
        return self

    def predict(self, X):
        return self.model.predict(X.fillna(0))


def remove_thm_tof(X):
    """IMU-only kayıt taklidi: thm/tof özellikleri NaN olur."""
    X = X.copy()
    X[[c for c in X.columns if is_thm_tof(c)]] = np.nan
    return X


def cross_validate(df, make_model, drop_bad=False, n_splits=5):
    """Kişiye göre 5 katlı doğrulama. Her katta iki skor: tüm sensörler ve sadece IMU."""
    X = df.drop(columns=META)
    y, groups = df['gesture'], df['subject']
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = []
    pred_all = pd.Series(index=df.index, dtype=object)
    pred_imu = pd.Series(index=df.index, dtype=object)
    for fold, (tr, va) in enumerate(cv.split(X, y, groups)):
        if drop_bad:  # sadece eğitimden çıkar, doğrulamadan çıkarma
            tr = tr[~groups.iloc[tr].isin(BAD_SUBJECTS).to_numpy()]
        model = make_model().fit(X.iloc[tr], y.iloc[tr])
        pred_all.iloc[va] = model.predict(X.iloc[va])
        pred_imu.iloc[va] = model.predict(remove_thm_tof(X.iloc[va]))
        a = compute_hierarchical_f1(y.iloc[va], pred_all.iloc[va])
        i = compute_hierarchical_f1(y.iloc[va], pred_imu.iloc[va])
        scores.append({'fold': fold, 'all': a, 'imu': i, 'mean': (a + i) / 2})
        print(f'  fold {fold}: all {a:.3f} | imu {i:.3f}', flush=True)
    return pd.DataFrame(scores), pred_all, pred_imu


def summarize(results):
    rows = [{'Model': name, 'All sensors': s['all'].mean(), 'IMU only': s['imu'].mean(),
             'Average': s['mean'].mean(), 'Std (folds)': s['mean'].std()} for name, s in results.items()]
    return pd.DataFrame(rows).round(3)
