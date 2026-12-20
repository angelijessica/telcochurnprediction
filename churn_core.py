"""Modul bersama untuk analisis SHAP/CLV (shap_clv_analysis.ipynb) dan dasbor Streamlit.

Isi modul:
1. SALINAN VERBATIM dari churn_model_comparison.ipynb (pra-pemrosesan, arsitektur model, prediksi). Bagian ini
   disalin otomatis agar preprocessing_bundle.joblib dan bobot model final dapat dimuat ulang tanpa pelatihan
   ulang. Jangan diubah; bila notebook eksperimen berubah, salin ulang.
2. ChurnModel: data mentah Cell2Cell -> fitur model -> probabilitas churn (+ matriks 57 kolom untuk SHAP).
3. Evaluasi finansial (Subbab 2.1.16): Kaplan-Meier, TRR/ARR, CLV dengan batas 0,995, biaya intervensi, e-Profits.
4. Retention Decision Engine (Subbab 2.1.16.3): filter kelayakan finansial + pemetaan tindakan berbasis SHAP.
"""
from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rtdl_revisiting_models import FTTransformer
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler



DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# =====================================================================================================
# 1. SALINAN VERBATIM dari churn_model_comparison.ipynb (jangan diubah)
# =====================================================================================================

class Cell2CellPreprocessor:
    """Pra-pemrosesan Cell2Cell (3.3) yang di-fit HANYA pada data latih.

    Numerik : anomali -> NaN -> RobustScaler -> signed-log (opsional) -> KNNImputer
    Nominal : NaN -> 'Missing' -> label encoding (1..K; 0 = kategori tak dikenal)
    K-Means : [fitur numerik hasil di atas | one-hot fitur nominal]
    """

    def __init__(self, numeric_cols, ordinal_col, ordinal_order, nominal_cols,
                 knn_neighbors=5, compress_extremes=True, kmeans_max_categories=20):
        self.numeric_cols = list(numeric_cols)
        self.ordinal_col = ordinal_col
        self.ordinal_order = list(ordinal_order)
        self.nominal_cols = list(nominal_cols)
        self.knn_neighbors = knn_neighbors
        self.compress_extremes = compress_extremes
        self.kmeans_max_categories = kmeans_max_categories

    @property
    def num_feature_names(self):
        return self.numeric_cols + [self.ordinal_col]

    @property
    def cat_feature_names(self):
        return list(self.nominal_cols)

    # ---------- langkah-langkah internal ----------
    def _numeric_matrix(self, X):
        """Fitur numerik + CreditRating (0..6) sebagai matriks float, dengan anomali diubah menjadi NaN."""
        num = X[self.numeric_cols].to_numpy(dtype=float, copy=True)
        j = self.numeric_cols.index('CurrentEquipmentDays')
        num[num[:, j] < 0, j] = np.nan          # umur perangkat tidak mungkin negatif -> missing value
        ordinal = self.ordinal_encoder_.transform(X[[self.ordinal_col]].astype(object))
        return np.hstack([num, ordinal])

    def _scale(self, num):
        z = self.scaler_.transform(num)
        return np.sign(z) * np.log1p(np.abs(z)) if self.compress_extremes else z

    def _nominal_codes(self, X):
        cats = X[self.nominal_cols].astype(object).fillna('Missing')
        return (self.nominal_encoder_.transform(cats) + 1).astype(np.int64)   # -1 (tak dikenal) -> 0

    # ---------- API ----------
    def fit(self, X):
        self.ordinal_encoder_ = OrdinalEncoder(
            categories=[self.ordinal_order], handle_unknown='use_encoded_value', unknown_value=np.nan,
        ).fit(X[[self.ordinal_col]].astype(object))
        num = self._numeric_matrix(X)
        self.scaler_ = RobustScaler().fit(num)                                   # median & IQR (NaN diabaikan)
        self.imputer_ = KNNImputer(n_neighbors=self.knn_neighbors).fit(self._scale(num))
        self.nominal_encoder_ = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1).fit(
            X[self.nominal_cols].astype(object).fillna('Missing'))
        self.cat_cardinalities_ = [len(c) + 1 for c in self.nominal_encoder_.categories_]  # +1 untuk indeks 0
        self.kmeans_encoder_ = OneHotEncoder(
            handle_unknown='infrequent_if_exist', max_categories=self.kmeans_max_categories, sparse_output=False,
        ).fit(self._nominal_codes(X))
        return self

    def transform(self, X):
        """Mengembalikan (X_num float32 [n, 35], X_cat int64 [n, 21])."""
        X_num = self.imputer_.transform(self._scale(self._numeric_matrix(X))).astype(np.float32)
        return X_num, self._nominal_codes(X)

    def kmeans_matrix(self, X_num, X_cat):
        """Representasi Euclidean untuk K-Means: numerik + one-hot nominal."""
        return np.hstack([X_num, self.kmeans_encoder_.transform(X_cat)]).astype(np.float64)


def add_cluster_label(prep, kmeans, X_num, X_cat):
    """Menambahkan Cluster_Label (1..k) sebagai kolom kategorikal terakhir."""
    labels = kmeans.predict(prep.kmeans_matrix(X_num, X_cat)) + 1
    return np.column_stack([X_cat, labels]).astype(np.int64)


def tabnet_matrix(X_num, X_cat) -> np.ndarray:
    """TabNet menerima satu matriks: [35 fitur numerik | 22 indeks kategori]."""
    return np.hstack([X_num, X_cat]).astype(np.float32)


FT_FIXED = dict(attention_n_heads=8, ffn_d_hidden=None, ffn_d_hidden_multiplier=4 / 3, residual_dropout=0.0)


def build_ft_transformer(params, n_num, cat_cardinalities) -> nn.Module:
    return FTTransformer(
        n_cont_features=n_num, cat_cardinalities=list(cat_cardinalities), d_out=2,
        n_blocks=params['n_blocks'], d_block=params['d_token'],
        attention_dropout=params['dropout'], ffn_dropout=params['dropout'], **FT_FIXED)


class SAINTAttention(nn.Module):
    """Multi-Head Attention. Dipakai untuk self-attention (token = fitur) dan intersample (token = pelanggan)."""

    def __init__(self, dim, heads, dim_head, dropout):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads, self.scale = heads, dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                              # x: (b, n, dim)
        b, n, _ = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (t.reshape(b, n, self.heads, -1).transpose(1, 2) for t in (q, k, v))   # (b, h, n, d_head)
        attention = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)           # (b, h, n, n)
        out = self.dropout(attention) @ v                                                  # (b, h, n, d_head)
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class GEGLUFeedForward(nn.Module):
    """Feed-forward SAINT: Linear -> GEGLU -> Dropout -> Linear."""

    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        self.fc_in = nn.Linear(dim, dim * mult * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(dim * mult, dim)

    def forward(self, x):
        hidden, gate = self.fc_in(x).chunk(2, dim=-1)
        return self.fc_out(self.dropout(hidden * F.gelu(gate)))


class PreNormResidual(nn.Module):
    """x + f(LayerNorm(x)) — pola 'Add & Norm' versi PreNorm."""

    def __init__(self, dim, fn):
        super().__init__()
        self.norm, self.fn = nn.LayerNorm(dim), fn

    def forward(self, x):
        return x + self.fn(self.norm(x))


class SAINTBlock(nn.Module):
    def __init__(self, dim, n_tokens, heads, attn_dropout, ff_dropout, dim_head=16, intersample_dim_head=64):
        super().__init__()
        row_dim = dim * n_tokens     # satu pelanggan = satu token berdimensi (jumlah token × dim)
        self.self_attention = PreNormResidual(dim, SAINTAttention(dim, heads, dim_head, attn_dropout))
        self.self_ff = PreNormResidual(dim, GEGLUFeedForward(dim, dropout=ff_dropout))
        self.intersample_attention = PreNormResidual(
            row_dim, SAINTAttention(row_dim, heads, intersample_dim_head, attn_dropout))
        self.intersample_ff = PreNormResidual(row_dim, GEGLUFeedForward(row_dim, dropout=ff_dropout))

    def forward(self, x):                                   # x: (b, n, d)
        b, n, d = x.shape
        x = self.self_ff(self.self_attention(x))              # interaksi antar-fitur dalam satu pelanggan
        x = x.reshape(1, b, n * d)                             # batch -> satu "kalimat" berisi b pelanggan
        x = self.intersample_ff(self.intersample_attention(x))  # interaksi antar-pelanggan dalam batch
        return x.reshape(b, n, d)


class SAINT(nn.Module):
    def __init__(self, n_num, cat_cardinalities, d_out=2, dim=32, depth=1, heads=8,
                 attn_dropout=0.1, ff_dropout=0.1, mlp_hidden=1000, num_hidden=100):
        super().__init__()
        # (1a) embedding kategorikal: satu tabel bersama + offset per fitur (seperti kode resmi)
        offsets = torch.tensor(np.concatenate([[0], np.cumsum(cat_cardinalities)[:-1]]), dtype=torch.long)
        self.register_buffer('cat_offsets', offsets)
        self.cat_embedding = nn.Embedding(int(sum(cat_cardinalities)), dim)
        # (1b) embedding numerik: tiap fitur punya MLP 1 -> num_hidden -> dim sendiri (ditulis tervektorisasi)
        self.num_w1 = nn.Parameter(torch.empty(n_num, num_hidden))
        self.num_b1 = nn.Parameter(torch.empty(n_num, num_hidden))
        self.num_w2 = nn.Parameter(torch.empty(n_num, num_hidden, dim))
        self.num_b2 = nn.Parameter(torch.empty(n_num, dim))
        self.cls_token = nn.Parameter(torch.empty(1, 1, dim))
        # (2) tumpukan blok SAINT
        n_tokens = 1 + len(cat_cardinalities) + n_num
        self.blocks = nn.ModuleList([SAINTBlock(dim, n_tokens, heads, attn_dropout, ff_dropout)
                                     for _ in range(depth)])
        # (3) MLP pada token [CLS]
        self.head = nn.Sequential(nn.Linear(dim, mlp_hidden), nn.ReLU(), nn.Linear(mlp_hidden, d_out))
        self._reset_parameters()

    def _reset_parameters(self):
        # sama dengan inisialisasi default nn.Linear: U(-1/sqrt(fan_in), 1/sqrt(fan_in))
        nn.init.uniform_(self.num_w1, -1.0, 1.0)            # fan_in = 1
        nn.init.uniform_(self.num_b1, -1.0, 1.0)
        bound = 1 / math.sqrt(self.num_w2.shape[1])
        nn.init.uniform_(self.num_w2, -bound, bound)
        nn.init.uniform_(self.num_b2, -bound, bound)
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x_num, x_cat):
        cat_tokens = self.cat_embedding(x_cat + self.cat_offsets)                        # (b, n_cat, d)
        hidden = torch.relu(x_num.unsqueeze(-1) * self.num_w1 + self.num_b1)            # (b, n_num, h)
        num_tokens = torch.einsum('bnh,nhd->bnd', hidden, self.num_w2) + self.num_b2     # (b, n_num, d)
        cls = self.cls_token.expand(x_num.shape[0], -1, -1)
        x = torch.cat([cls, cat_tokens, num_tokens], dim=1)                              # (b, 1+n_cat+n_num, d)
        for block in self.blocks:
            x = block(x)
        return self.head(x[:, 0])


SAINT_FIXED = dict(dim=32, attn_dropout=0.1, ff_dropout=0.1)


def build_saint(params, n_num, cat_cardinalities) -> nn.Module:
    return SAINT(n_num=n_num, cat_cardinalities=list(cat_cardinalities), depth=params['depth'],
                 heads=params['heads'], **SAINT_FIXED)


@torch.no_grad()
def predict_proba_torch(model, X_num, X_cat, batch_size) -> np.ndarray:
    """Probabilitas churn (kelas 1) dengan urutan & ukuran batch tetap (penting untuk SAINT)."""
    model.eval()
    probs = []
    for start in range(0, len(X_num), batch_size):
        xn = torch.as_tensor(X_num[start:start + batch_size], dtype=torch.float32, device=DEVICE)
        xc = torch.as_tensor(X_cat[start:start + batch_size], dtype=torch.long, device=DEVICE)
        probs.append(torch.softmax(model(xn, xc), dim=1)[:, 1].float().cpu())
    return torch.cat(probs).numpy()


# =====================================================================================================
# 2. Memuat artefak & model final
# =====================================================================================================
def load_bundle(models_dir) -> dict:
    """Memuat preprocessing_bundle.joblib.

    Bundle disimpan dari notebook (modul __main__), sehingga kelas Cell2CellPreprocessor dicari di __main__.
    Kelas dari modul ini didaftarkan ke __main__ sebelum memuat bila belum ada.
    """
    main = sys.modules['__main__']
    if not hasattr(main, 'Cell2CellPreprocessor'):
        main.Cell2CellPreprocessor = Cell2CellPreprocessor
    return joblib.load(Path(models_dir) / 'preprocessing_bundle.joblib')


def resolve_model_file(models_dir, recorded_path) -> Path:
    """Path di bundle bisa berupa path Colab absolut; bila tidak ada, cari nama file yang sama di models_dir."""
    path = Path(recorded_path)
    return path if path.exists() else Path(models_dir) / path.name


def available_models(bundle, models_dir) -> list:
    return [m for m, p in bundle['model_files'].items() if resolve_model_file(models_dir, p).exists()]


class ChurnModel:
    """Model final + pra-pemrosesan yang tersimpan: data mentah -> probabilitas churn."""

    def __init__(self, bundle: dict, models_dir, model_name: str | None = None):
        self.bundle = bundle
        self.model_name = model_name or bundle['best_model_name']
        self.threshold = float(bundle['decision_thresholds'][self.model_name])
        self.batch_size = int(bundle['batch_sizes'][self.model_name])
        self.num_feature_names = list(bundle['num_feature_names'])
        self.cat_feature_names = list(bundle['cat_feature_names'])
        self.feature_names = self.num_feature_names + self.cat_feature_names
        self.n_num = len(self.num_feature_names)
        path = resolve_model_file(models_dir, bundle['model_files'][self.model_name])
        if not path.exists():
            raise FileNotFoundError(f'File model {self.model_name} tidak ditemukan: {path}')
        if self.model_name == 'TabNet':
            from pytorch_tabnet.tab_model import TabNetClassifier
            self.model = TabNetClassifier(device_name=DEVICE.type)
            self.model.load_model(str(path))
        else:
            checkpoint = torch.load(path, map_location=DEVICE)
            build = build_ft_transformer if self.model_name == 'FT-Transformer' else build_saint
            self.model = build(checkpoint['params'], checkpoint['n_num'], checkpoint['cat_cardinalities']).to(DEVICE)
            self.model.load_state_dict(checkpoint['state_dict'])
            self.model.eval()

    # ---- data mentah -> fitur model ----
    def transform(self, df: pd.DataFrame):
        prep, kmeans = self.bundle['preprocessor'], self.bundle['kmeans']
        X_num, X_cat = prep.transform(df[self.bundle['feature_cols']])
        return X_num, add_cluster_label(prep, kmeans, X_num, X_cat)

    def to_matrix(self, X_num, X_cat) -> np.ndarray:
        """Satu matriks [35 numerik | 22 kategorikal] untuk SHAP."""
        return np.hstack([X_num, X_cat]).astype(np.float64)

    # ---- prediksi ----
    def predict_proba_arrays(self, X_num, X_cat) -> np.ndarray:
        if self.model_name == 'TabNet':
            return self.model.predict_proba(tabnet_matrix(X_num, X_cat))[:, 1]
        return predict_proba_torch(self.model, X_num, X_cat, self.batch_size)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_proba_arrays(*self.transform(df))

    def predict_proba_matrix(self, Z) -> np.ndarray:
        """Fungsi model untuk SHAP: matriks 57 kolom -> probabilitas churn."""
        Z = np.asarray(Z, dtype=np.float64)
        X_num = Z[:, :self.n_num].astype(np.float32)
        X_cat = np.rint(Z[:, self.n_num:]).astype(np.int64)
        return self.predict_proba_arrays(X_num, X_cat)


# =====================================================================================================
# 3. Evaluasi finansial (Subbab 2.1.16; Manzoor et al., 2026)
# =====================================================================================================
@dataclass
class FinancialParams:
    # Nilai bawaan mengikuti contoh perhitungan e-Profits (Manzoor et al., 2026, Subbab 3.8).
    margin: float = 0.30        # M  : margin keuntungan tetap dari pendapatan bulanan
    cpo: float = 0.10           # CPO: biaya penawaran retensi sebagai proporsi CLV
    c0: float = 5.0             # c0 : biaya kontak minimum per pelanggan (USD)
    c1: float = 0.30            # c1 : pengali biaya kontak terhadap biaya penawaran
    delta: float = 1.0          # Δ  : panjang satu periode retensi (bulan)
    retention_cap: float = 0.995  # batas numerik r_i pada rumus CLV
    success_rate: float = 1.0   # γ  : peluang pelanggan churn yang diintervensi benar-benar bertahan
                                #      (1,0 = rumus Subbab 2.1.16.1 apa adanya; < 1 untuk analisis sensitivitas)

    def as_dict(self) -> dict:
        return asdict(self)


def kaplan_meier(durations, events) -> pd.DataFrame:
    """Estimator Kaplan-Meier S(t) = Π_{t_j ≤ t} (1 − d_j / n_j)."""
    data = pd.DataFrame({'t': np.asarray(durations, dtype=float), 'e': np.asarray(events, dtype=int)})
    table = data.groupby('t')['e'].agg(events='sum', total='size').sort_index()
    table['n_at_risk'] = table['total'][::-1].cumsum()[::-1]
    table['survival'] = (1 - table['events'] / table['n_at_risk']).cumprod()
    return table.reset_index()[['t', 'n_at_risk', 'events', 'survival']]


def survival_at(km: pd.DataFrame, t) -> np.ndarray:
    """S(t) sebagai fungsi tangga: 1 sebelum waktu pertama, nilai terakhir yang diketahui setelahnya."""
    t = np.asarray(t, dtype=float)
    idx = np.searchsorted(km['t'].to_numpy(), t, side='right') - 1
    surv = km['survival'].to_numpy()
    return np.where(idx >= 0, surv[np.clip(idx, 0, None)], 1.0)


def at_risk_count(km: pd.DataFrame, t) -> np.ndarray:
    """Jumlah pelanggan yang masih berisiko pada waktu t (durasi ≥ t)."""
    t = np.asarray(t, dtype=float)
    times, n = km['t'].to_numpy(), km['n_at_risk'].to_numpy()
    idx = np.searchsorted(times, t, side='left')
    return np.where(idx < len(times), n[np.clip(idx, 0, len(times) - 1)], 0)


def tenure_retention_rate(km: pd.DataFrame, tenure, delta: float = 1.0, min_at_risk: int = 30) -> np.ndarray:
    """TRR_i(Δ) = S(T_i + Δ) / S(T_i).

    Di ekor kurva, risk set sangat kecil (mis. 1 pelanggan pada bulan ke-61) sehingga rasio S tidak stabil. Bila
    pelanggan yang masih berisiko pada T_i + Δ kurang dari min_at_risk, dipakai rata-rata TRR pada bagian kurva yang
    stabil (ARR).
    """
    tenure = np.asarray(tenure, dtype=float)
    s_now = survival_at(km, tenure)
    s_next = survival_at(km, tenure + delta)
    trr = np.divide(s_next, s_now, out=np.zeros_like(s_now, dtype=float), where=s_now > 0)
    unstable = at_risk_count(km, tenure + delta) < min_at_risk
    if unstable.any():
        grid = km['t'].to_numpy()
        with np.errstate(divide='ignore', invalid='ignore'):
            grid_trr = np.divide(survival_at(km, grid + delta), survival_at(km, grid))
        stable = at_risk_count(km, grid + delta) >= min_at_risk
        weights = km['n_at_risk'].to_numpy()[stable]
        trr = np.where(unstable, np.average(grid_trr[stable], weights=weights), trr)
    return trr


def average_retention_rate(km: pd.DataFrame, tenure, delta: float = 1.0, min_at_risk: int = 30) -> float:
    """ARR(Δ) = rata-rata TRR_i(Δ) atas distribusi tenure."""
    return float(np.mean(tenure_retention_rate(km, tenure, delta, min_at_risk)))


def clean_revenue(revenue, fill_value: float) -> np.ndarray:
    """R_i: MonthlyRevenue; kosong -> median data latih, negatif -> 0."""
    return np.clip(pd.Series(revenue, dtype=float).fillna(fill_value).to_numpy(), 0, None)


def customer_lifetime_value(revenue, retention, params: FinancialParams) -> np.ndarray:
    """CLV_i = R_i × M / (1 − min(r_i, 0,995))."""
    r = np.minimum(np.asarray(retention, dtype=float), params.retention_cap)
    return np.asarray(revenue, dtype=float) * params.margin / (1 - r)


def intervention_costs(clv, params: FinancialParams):
    """C_offer,i = CPO × CLV_i ; C_contact,i = max(c0, c1 × C_offer,i)."""
    offer = params.cpo * np.asarray(clv, dtype=float)
    contact = np.maximum(params.c0, params.c1 * offer)
    return offer, contact


def profit_per_customer(y_true, y_pred, clv, offer, contact, success_rate: float = 1.0) -> np.ndarray:
    """Π_i: TP -> γ·CLV − C_offer − C_contact ; FP -> −(C_offer + C_contact) ; tidak ditargetkan -> 0.
    Dengan γ = 1 (bawaan) sama persis dengan rumus e-Profits di Subbab 2.1.16.1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    gain = np.where(y_true == 1, success_rate * np.asarray(clv) - offer - contact, -(offer + contact))
    return np.where(y_pred == 1, gain, 0.0)


def e_profits(y_true, y_pred, clv, params: FinancialParams) -> float:
    offer, contact = intervention_costs(clv, params)
    return float(profit_per_customer(y_true, y_pred, clv, offer, contact, params.success_rate).sum())


def top_segment(prob, fraction: float = 0.2) -> np.ndarray:
    """True untuk fraction pelanggan dengan probabilitas churn tertinggi (evaluasi top-segment e-Profits)."""
    prob = np.asarray(prob, dtype=float)
    k = int(np.ceil(fraction * len(prob)))
    mask = np.zeros(len(prob), dtype=bool)
    mask[np.argsort(-prob, kind='stable')[:k]] = True
    return mask


@dataclass
class ProbabilityCalibrator:
    """Platt scaling: p_kalibrasi = 1 / (1 + exp(−(a · logit(p) + b))).

    Model dilatih pada data hasil SMOTE-NC (kelas 50:50), sehingga probabilitasnya lebih tinggi daripada peluang
    churn sebenarnya (rata-rata ±0,39 vs tingkat churn 0,29). Untuk perhitungan nilai harapan (p × CLV),
    probabilitas dikalibrasi pada early-stopping set: data latih dengan distribusi asli yang tidak dipakai untuk
    memperbarui bobot model. Ambang keputusan ŷ tetap memakai probabilitas asli.
    """
    a: float = 1.0
    b: float = 0.0

    def __call__(self, prob) -> np.ndarray:
        p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
        return 1 / (1 + np.exp(-(self.a * np.log(p / (1 - p)) + self.b)))


def fit_platt(prob, y) -> ProbabilityCalibrator:
    from sklearn.linear_model import LogisticRegression
    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    lr = LogisticRegression(C=1e6).fit(np.log(p / (1 - p)).reshape(-1, 1), np.asarray(y))
    return ProbabilityCalibrator(float(lr.coef_[0, 0]), float(lr.intercept_[0]))


def expected_targeting_profit(prob, clv, offer, contact, success_rate: float = 1.0) -> np.ndarray:
    """Nilai harapan bila pelanggan ditargetkan: p_i × γ × CLV_i − C_offer,i − C_contact,i
    (bentuk kuantitatif dari "Probabilitas Churn × Nilai Pelanggan > Biaya Intervensi")."""
    return np.asarray(prob) * success_rate * np.asarray(clv) - offer - contact


# =====================================================================================================
# 4. Retention Decision Engine (Subbab 2.1.16.3)
# =====================================================================================================
ACTION_CATEGORIES = {
    'A': {'nama': 'Harga/tarif', 'tindakan': 'Tawarkan paket lebih hemat atau diskon tarif berlangganan',
          'fitur': ['MonthlyRevenue', 'TotalRecurringCharge', 'OverageMinutes', 'RoamingCalls',
                    'DirectorAssistedCalls', 'PercChangeRevenues', 'AdjustmentsToCreditRating']},
    'B': {'nama': 'Kualitas layanan/teknis',
          'tindakan': 'Prioritaskan penanganan tim teknis atau layanan pelanggan jalur cepat (tanpa diskon)',
          'fitur': ['DroppedCalls', 'BlockedCalls', 'UnansweredCalls', 'DroppedBlockedCalls', 'CustomerCareCalls',
                    'RetentionCalls', 'MadeCallToRetentionTeam', 'RetentionOffersAccepted']},
    'C': {'nama': 'Perangkat', 'tindakan': 'Tawarkan subsidi atau upgrade perangkat',
          'fitur': ['CurrentEquipmentDays', 'HandsetRefurbished', 'HandsetWebCapable', 'HandsetPrice', 'Handsets',
                    'HandsetModels']},
}
GENERAL_ACTION = {'nama': 'Umum', 'tindakan': 'Penawaran retensi standar; tinjau manual oleh tim retensi'}


def action_from_shap(shap_row, feature_names) -> str:
    """Kategori dengan total SHAP positif terbesar (fitur yang saling berkorelasi, mis. DroppedCalls dan
    DroppedBlockedCalls, tidak memecah bobot satu kategori). 'U' bila tidak ada kategori yang mendorong churn."""
    values = pd.Series(np.asarray(shap_row, dtype=float), index=list(feature_names)).clip(lower=0)
    totals = {code: values.reindex(cfg['fitur']).fillna(0).sum() for code, cfg in ACTION_CATEGORIES.items()}
    best = max(totals, key=totals.get)
    return best if totals[best] > 0 else 'U'


def action_label(code: str) -> str:
    cfg = ACTION_CATEGORIES.get(code, GENERAL_ACTION)
    return f"{code if code in ACTION_CATEGORIES else 'U'} – {cfg['nama']}"


def decision_engine(prob, threshold, clv, params: FinancialParams,
                    calibrator: ProbabilityCalibrator | None = None) -> pd.DataFrame:
    """Tahap 1 (Financial Viability Filter): ditargetkan bila ŷ = 1 (probabilitas model ≥ ambang) dan nilai harapan
    intervensi positif. Nilai harapan memakai probabilitas terkalibrasi bila calibrator diberikan."""
    prob = np.asarray(prob, dtype=float)
    prob_cal = calibrator(prob) if calibrator is not None else prob
    offer, contact = intervention_costs(clv, params)
    expected = expected_targeting_profit(prob_cal, clv, offer, contact, params.success_rate)
    predicted = prob >= threshold
    return pd.DataFrame({
        'prob_churn': prob, 'prob_kalibrasi': prob_cal, 'pred_churn': predicted.astype(int), 'clv': clv,
        'biaya_penawaran': offer, 'biaya_kontak': contact, 'nilai_harapan_intervensi': expected,
        'target': (predicted & (expected > 0)).astype(int),
        'status': np.where(~predicted, 'Tidak diprediksi churn',
                           np.where(expected > 0, 'Target intervensi', 'Do not target (tidak layak finansial)')),
    })
