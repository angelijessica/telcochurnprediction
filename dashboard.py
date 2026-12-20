"""Dasbor Streamlit: prediksi churn, penjelasan SHAP, dan Retention Decision Engine (Subbab 3.8).

Menjalankan:  streamlit run dashboard.py

Yang dibutuhkan (sudah ada di repositori):
- churn_core.py                         — logika bersama dengan shap_clv_analysis.ipynb
- outputs/models/preprocessing_bundle.joblib dan outputs/models/ft_transformer_final.pt
Opsional: outputs/app/ dari shap_clv_analysis.ipynb. Bila tidak ada, artefak yang sama dihitung ulang dari
cell2celltrain.csv (diunduh otomatis) saat dasbor pertama kali dibuka.
"""
from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

import churn_core as cc

ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get('CHURN_MODELS_DIR', ROOT / 'outputs' / 'models'))
APP_DIR = Path(os.environ.get('CHURN_APP_DIR', ROOT / 'outputs' / 'app'))
DATA_PATH = Path(os.environ.get('CHURN_DATA_PATH', ROOT / 'cell2celltrain.csv'))
DATA_URL = 'https://raw.githubusercontent.com/leylatulu/Telecom-Churn-Analysis/master/cell2celltrain.csv'
SEED, TEST_SIZE, EARLY_STOPPING_SIZE, N_BACKGROUND = 42, 0.10, 0.10, 50
ID_COL, TARGET_COL = 'CustomerID', 'Churn'

# Warna mengikuti notebook (palet kategorikal tervalidasi); merah/biru = mendorong/menahan churn.
RISK, LOYAL = '#eb6834', '#2a78d6'
PUSH, HOLD = '#e34948', '#2a78d6'
ACTION_COLORS = {'A': '#eda100', 'B': '#e87ba4', 'C': '#008300', 'U': '#b5b4ad'}
MUTED = '#898781'

st.set_page_config(page_title='Dasbor Retensi Pelanggan', page_icon='📉', layout='wide')

# Streamlit ≥ 1.49 memakai width='stretch'; versi lama memakai use_container_width=True.
_ST_VERSION = tuple(int(x) for x in st.__version__.split('.')[:2] if x.isdigit())
FULL_WIDTH = {'width': 'stretch'} if _ST_VERSION >= (1, 49) else {'use_container_width': True}


# =====================================================================================================
# Memuat model, artefak, dan data
# =====================================================================================================
@st.cache_resource(show_spinner='Memuat model…')
def load_model():
    bundle = cc.load_bundle(MODELS_DIR)
    return bundle, cc.ChurnModel(bundle, MODELS_DIR)


@st.cache_data(show_spinner='Memuat dataset Cell2Cell…')
def load_reference_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    return pd.read_csv(DATA_PATH)


def reference_split():
    df = load_reference_data()
    X_all = df.drop(columns=[ID_COL, TARGET_COL])
    y_all = (df[TARGET_COL] == 'Yes').astype(int)
    X_tv, X_test, y_tv, _ = train_test_split(X_all, y_all, test_size=TEST_SIZE, stratify=y_all, random_state=SEED)
    return df, X_tv, y_tv, X_test


def early_stopping_split(X_tv, y_tv):
    """Bagian train_val yang dipakai model final: data latih (X_fit) dan early-stopping set (X_es)."""
    return train_test_split(X_tv, y_tv, test_size=EARLY_STOPPING_SIZE, stratify=y_tv, random_state=SEED)


def fit_calibration() -> dict:
    _, model = load_model()
    _, X_tv, y_tv, _ = reference_split()
    _, X_es, _, y_es = early_stopping_split(X_tv, y_tv)
    cal = cc.fit_platt(model.predict_proba(X_es), y_es)
    return {'a': cal.a, 'b': cal.b}


@st.cache_resource(show_spinner='Menyiapkan artefak SHAP dan Kaplan-Meier…')
def load_artifacts() -> dict:
    """Artefak dari shap_clv_analysis.ipynb (outputs/app); bila tidak ada, dihitung ulang dengan cara yang sama."""
    files = [APP_DIR / 'shap_background.npy', APP_DIR / 'kaplan_meier_survival.csv', APP_DIR / 'financial_defaults.json']
    if all(f.exists() for f in files):
        defaults = json.loads(files[2].read_text())
        if not defaults.get('calibration'):          # artefak dari versi notebook sebelum kalibrasi ditambahkan
            defaults['calibration'] = fit_calibration()
        return {'background': np.load(files[0]), 'km': pd.read_csv(files[1]), 'defaults': defaults,
                'calibrator': cc.ProbabilityCalibrator(**defaults['calibration']), 'source': str(APP_DIR)}
    _, model = load_model()
    _, X_tv, y_tv, _ = reference_split()
    X_fit, _, _, _ = early_stopping_split(X_tv, y_tv)
    rng = np.random.default_rng(SEED)
    background = model.to_matrix(*model.transform(X_fit.iloc[rng.choice(len(X_fit), N_BACKGROUND, replace=False)]))
    km = cc.kaplan_meier(X_tv['MonthsInService'], y_tv)
    params = cc.FinancialParams()
    defaults = {**params.as_dict(), 'revenue_fill': float(X_tv['MonthlyRevenue'].median()),
                'arr': cc.average_retention_rate(km, X_tv['MonthsInService'], params.delta), 'shap_max_evals': 230,
                'calibration': fit_calibration()}
    return {'background': background, 'km': km, 'defaults': defaults,
            'calibrator': cc.ProbabilityCalibrator(**defaults['calibration']),
            'source': 'dihitung ulang dari cell2celltrain.csv'}


def demo_customers() -> pd.DataFrame:
    """Test set terkunci (10%) — data yang tidak pernah dipakai melatih model; label Churn ikut untuk evaluasi."""
    df, _, _, X_test = reference_split()
    return df.loc[X_test.index].reset_index(drop=True)


@st.cache_data(show_spinner='Menghitung probabilitas churn…')
def score_customers(df: pd.DataFrame) -> pd.DataFrame:
    bundle, model = load_model()
    art = load_artifacts()
    X_num, X_cat = model.transform(df[bundle['feature_cols']])
    out = pd.DataFrame({ID_COL: df[ID_COL].to_numpy()})
    out['prob_churn'] = model.predict_proba_arrays(X_num, X_cat)
    out['pred_churn'] = (out['prob_churn'] >= model.threshold).astype(int)
    out['prob_kalibrasi'] = art['calibrator'](out['prob_churn'])
    out['MonthlyRevenue'] = cc.clean_revenue(df['MonthlyRevenue'], art['defaults']['revenue_fill'])
    out['MonthsInService'] = df['MonthsInService'].to_numpy()
    out['TRR'] = cc.tenure_retention_rate(art['km'], out['MonthsInService'], art['defaults']['delta'])
    out['Cluster_Label'] = X_cat[:, -1]
    if TARGET_COL in df.columns:
        out['churn_sebenarnya'] = (df[TARGET_COL].astype(str) == 'Yes').astype(int).to_numpy()
    return out


@st.cache_data(show_spinner='Menghitung nilai SHAP pelanggan ini (±5–15 detik)…')
def explain_customer(row: pd.DataFrame) -> pd.DataFrame:
    """Permutation SHAP untuk satu pelanggan (metode sama dengan §4 notebook)."""
    import shap
    bundle, model = load_model()
    art = load_artifacts()
    Z = model.to_matrix(*model.transform(row[bundle['feature_cols']]))
    explainer = shap.PermutationExplainer(model.predict_proba_matrix,
                                          shap.maskers.Independent(art['background'], max_samples=len(art['background'])),
                                          feature_names=model.feature_names, seed=SEED)
    exp = explainer(Z, max_evals=int(art['defaults'].get('shap_max_evals', 230)), batch_size=50, silent=True)
    raw = row.reindex(columns=model.feature_names).iloc[0].astype(object)
    raw['Cluster_Label'] = int(Z[0, -1])
    return pd.DataFrame({'fitur': model.feature_names, 'shap': exp.values[0], 'nilai': raw.to_numpy(),
                         'base': float(exp.base_values[0])})


def financial_params() -> cc.FinancialParams:
    d = load_artifacts()['defaults']
    base = cc.FinancialParams(**{k: d[k] for k in cc.FinancialParams().as_dict() if k in d})
    s = st.session_state
    return replace(base, cpo=s.get('cpo', base.cpo), margin=s.get('margin', base.margin),
                   success_rate=s.get('gamma', base.success_rate), c0=s.get('c0', base.c0), c1=s.get('c1', base.c1))


def usd(x) -> str:
    return f'US$ {x:,.0f}'


def chart_layout(fig, height=320, **kw):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation='h', y=-0.2), **kw)
    return fig


# =====================================================================================================
# Sidebar: sumber data & navigasi
# =====================================================================================================
bundle, model = load_model()
st.sidebar.title('Dasbor Retensi Pelanggan')
st.sidebar.caption(f'Model: **{bundle["best_model_name"]}** · ambang keputusan {model.threshold:.3f}')
page = st.sidebar.radio('Halaman', ['1. Dasbor Prediksi Massal', '2. Analisis Pelanggan Individu',
                                     '3. Simulator Finansial & Decision Engine'])
source = st.sidebar.radio('Sumber data', ['Data contoh (test set Cell2Cell)', 'Unggah file CSV'])
data = None
if source == 'Unggah file CSV':
    upload = st.sidebar.file_uploader('File CSV pelanggan (format kolom sama dengan Cell2Cell)', type='csv')
    if upload is not None:
        data = pd.read_csv(upload)
        missing = [c for c in [ID_COL, *bundle['feature_cols']] if c not in data.columns]
        if missing:
            st.sidebar.error(f'{len(missing)} kolom tidak ditemukan: {", ".join(missing[:8])}'
                             + ('…' if len(missing) > 8 else ''))
            data = None
else:
    data = demo_customers()
    st.sidebar.caption('5.105 pelanggan test set yang tidak pernah dipakai melatih model; label churn hanya '
                       'dipakai untuk evaluasi.')

if data is None:
    st.info('Unggah file CSV pelanggan di panel kiri, atau pilih data contoh.')
    st.stop()

scored = score_customers(data)
art = load_artifacts()
params = financial_params()
scored['CLV'] = cc.customer_lifetime_value(scored['MonthlyRevenue'], scored['TRR'], params)
has_labels = 'churn_sebenarnya' in scored.columns
THRESHOLD_CAL = float(art['calibrator'](model.threshold))     # ambang yang sama, dalam skala terkalibrasi
PROB_NOTE = ('Probabilitas terkalibrasi (Platt scaling pada early-stopping set): model dilatih dengan SMOTE-NC '
             'sehingga probabilitas aslinya terlalu tinggi.')


# =====================================================================================================
# Halaman 1 — Dasbor Prediksi Massal
# =====================================================================================================
def page_batch():
    st.title('Dasbor Prediksi Massal')
    n, n_churn = len(scored), int(scored['pred_churn'].sum())
    equity = float((scored['prob_kalibrasi'] * scored['CLV']).sum())
    revenue_risk = float(scored.loc[scored['pred_churn'] == 1, 'MonthlyRevenue'].sum())
    c = st.columns(4)
    c[0].metric('Jumlah pelanggan', f'{n:,}')
    c[1].metric('Diprediksi churn', f'{n_churn:,} ({n_churn / n:.1%})')
    c[2].metric('Customer Equity at Risk', usd(equity), help='Σ probabilitas churn × CLV (CLV berbasis TRR)')
    c[3].metric('Pendapatan bulanan berisiko', usd(revenue_risk), help='Σ MonthlyRevenue pelanggan yang diprediksi churn')

    left, right = st.columns([1, 1.6])
    with left:
        fig = go.Figure(go.Pie(labels=['Berisiko churn', 'Diprediksi bertahan'], values=[n_churn, n - n_churn],
                               hole=0.55, marker=dict(colors=[RISK, LOYAL], line=dict(color='white', width=2)),
                               textinfo='label+percent', sort=False,
                               hovertemplate='%{label}: %{value:,} pelanggan (%{percent})<extra></extra>'))
        st.plotly_chart(chart_layout(fig, title='Struktur loyalitas pelanggan', showlegend=False), **FULL_WIDTH)
    with right:
        fig = go.Figure(go.Histogram(x=scored['prob_kalibrasi'], nbinsx=40, marker=dict(color=LOYAL, line=dict(color='white', width=1)),
                                     hovertemplate='Probabilitas %{x}<br>%{y:,} pelanggan<extra></extra>'))
        fig.add_vline(x=THRESHOLD_CAL, line=dict(color=MUTED, dash='dash'),
                      annotation_text=f'ambang {THRESHOLD_CAL:.3f}', annotation_position='top right')
        chart_layout(fig, title='Sebaran probabilitas churn', xaxis_title='Probabilitas churn', yaxis_title='Pelanggan')
        st.plotly_chart(fig, **FULL_WIDTH)
        st.caption(PROB_NOTE)

    seg = scored.groupby('Cluster_Label').agg(pelanggan=(ID_COL, 'size'), berisiko=('pred_churn', 'mean'),
                                              equity=('prob_kalibrasi', lambda s: float((s * scored.loc[s.index, 'CLV']).sum())))
    fig = go.Figure(go.Bar(x=[f'Klaster {i}' for i in seg.index], y=seg['berisiko'], marker_color=LOYAL,
                           text=[f'{v:.0%}' for v in seg['berisiko']], textposition='outside',
                           customdata=np.c_[seg['pelanggan'], seg['equity']],
                           hovertemplate='%{x}<br>Diprediksi churn: %{y:.1%}<br>%{customdata[0]:,} pelanggan'
                                         '<br>Equity at risk: US$ %{customdata[1]:,.0f}<extra></extra>'))
    chart_layout(fig, 300, title='Proporsi pelanggan berisiko per segmen (Cluster_Label K-Means)',
                 yaxis=dict(tickformat='.0%', range=[0, 1.1]))
    st.plotly_chart(fig, **FULL_WIDTH)

    st.subheader('Pelanggan dengan potensi kerugian terbesar')
    top = scored.assign(potensi_kerugian=scored['prob_kalibrasi'] * scored['CLV']).sort_values('potensi_kerugian', ascending=False)
    st.dataframe(top[[ID_COL, 'prob_kalibrasi', 'MonthlyRevenue', 'MonthsInService', 'CLV', 'potensi_kerugian']].head(20),
                 hide_index=True, **FULL_WIDTH,
                 column_config={'prob_kalibrasi': st.column_config.ProgressColumn('Probabilitas churn', min_value=0, max_value=1, format='%.3f'),
                                'MonthlyRevenue': st.column_config.NumberColumn('Pendapatan/bulan', format='$%.2f'),
                                'MonthsInService': 'Masa langganan (bulan)',
                                'CLV': st.column_config.NumberColumn('CLV', format='$%.0f'),
                                'potensi_kerugian': st.column_config.NumberColumn('p × CLV', format='$%.0f')})
    st.download_button('Unduh hasil prediksi (CSV)', top.to_csv(index=False).encode(), 'prediksi_churn.csv', 'text/csv')

    if has_labels:
        with st.expander('Evaluasi terhadap label sebenarnya (hanya tersedia pada data berlabel)'):
            y, p = scored['churn_sebenarnya'], scored['pred_churn']
            e = st.columns(3)
            e[0].metric('F1-Score', f'{f1_score(y, p):.4f}')
            e[1].metric('Precision', f'{precision_score(y, p):.4f}')
            e[2].metric('Recall', f'{recall_score(y, p):.4f}')


# =====================================================================================================
# Halaman 2 — Analisis Pelanggan Individu
# =====================================================================================================
def page_individual():
    st.title('Analisis Pelanggan Individu')
    ordered = scored.sort_values('prob_churn', ascending=False)[ID_COL].tolist()
    default = st.session_state.get('selected_customer', ordered[0])
    customer = st.selectbox('Cari CustomerID', ordered, index=ordered.index(default) if default in ordered else 0,
                            help='Ketik nomor pelanggan; daftar diurutkan dari risiko tertinggi.')
    st.session_state['selected_customer'] = customer
    rec = scored.loc[scored[ID_COL] == customer].iloc[0]
    row = data.loc[data[ID_COL] == customer]

    left, right = st.columns([1, 1.5])
    with left:
        p, p_cal = float(rec['prob_churn']), float(rec['prob_kalibrasi'])
        fig = go.Figure(go.Indicator(
            mode='gauge+number', value=p_cal * 100, number=dict(suffix='%', valueformat='.1f'),
            gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=RISK if p >= model.threshold else LOYAL),
                       threshold=dict(line=dict(color=MUTED, width=3), value=THRESHOLD_CAL * 100))))
        st.plotly_chart(chart_layout(fig, 250, title='Probabilitas churn'), **FULL_WIDTH)
        status = 'Berisiko churn' if p >= model.threshold else 'Diprediksi bertahan'
        st.markdown(f'**Status:** {status} (ambang {THRESHOLD_CAL:.1%})')
        st.caption(PROB_NOTE)
        profile = {'Pendapatan bulanan': usd(rec['MonthlyRevenue']), 'Masa langganan': f'{rec["MonthsInService"]:.0f} bulan',
                   'Umur perangkat': f'{row["CurrentEquipmentDays"].iloc[0]:.0f} hari',
                   'Harga handset': str(row['HandsetPrice'].iloc[0]),
                   'Panggilan ke customer care': f'{row["CustomerCareCalls"].iloc[0]:.1f} / bulan',
                   'Panggilan terputus': f'{row["DroppedCalls"].iloc[0]:.1f} / bulan',
                   'Peluang bertahan 1 bulan (TRR)': f'{rec["TRR"]:.3f}', 'CLV': usd(rec['CLV'])}
        if has_labels:
            profile['Label sebenarnya'] = 'Churn' if rec['churn_sebenarnya'] == 1 else 'Tidak churn'
        st.table(pd.DataFrame({'Profil': list(profile.values())}, index=list(profile.keys())))

    with right:
        sv = explain_customer(row)
        top = sv.reindex(sv['shap'].abs().sort_values(ascending=False).index).head(10).iloc[::-1]
        labels = [f'{f} = {v}' if not isinstance(v, float) else f'{f} = {v:,.2f}' for f, v in zip(top['fitur'], top['nilai'])]
        fig = go.Figure(go.Bar(x=top['shap'], y=labels, orientation='h',
                               marker_color=[PUSH if v > 0 else HOLD for v in top['shap']],
                               text=[f'{v:+.3f}' for v in top['shap']], textposition='outside',
                               hovertemplate='%{y}<br>SHAP %{x:+.4f}<extra></extra>'))
        span = float(top['shap'].abs().max())
        chart_layout(fig, 420, title='Kontribusi fitur (SHAP): merah mendorong churn, biru menahan',
                     xaxis=dict(title='Perubahan probabilitas churn', range=[-1.45 * span, 1.45 * span]))
        st.plotly_chart(fig, **FULL_WIDTH)
        st.caption(f'Nilai SHAP dihitung pada probabilitas asli model: rata-rata latar belakang {sv["base"].iloc[0]:.3f} '
                   f'+ jumlah seluruh nilai SHAP ({sv["shap"].sum():+.3f}) = {p:.3f}.')
        code = cc.action_from_shap(sv['shap'].to_numpy(), sv['fitur'])
        cfg = cc.ACTION_CATEGORIES.get(code, cc.GENERAL_ACTION)
        st.markdown(f'**Rekomendasi tindakan (Decision Engine):** {cc.action_label(code)} — {cfg["tindakan"]}')


# =====================================================================================================
# Halaman 3 — Simulator Finansial & Decision Engine
# =====================================================================================================
def page_simulator():
    st.title('Simulator Finansial & Retention Decision Engine')
    d = art['defaults']
    c = st.columns(3)
    c[0].slider('Diskon / biaya penawaran (CPO, proporsi CLV)', 0.0, 0.6, float(d['cpo']), 0.01, key='cpo',
                help='Biaya penawaran retensi = CPO × CLV pelanggan.')
    c[1].slider('Margin keuntungan (M)', 0.1, 0.6, float(d['margin']), 0.05, key='margin')
    c[2].slider('Peluang penawaran berhasil (γ)', 0.1, 1.0, float(d['success_rate']), 0.05, key='gamma',
                help='1,0 = rumus e-Profits (semua pelanggan churn yang diintervensi bertahan).')
    with st.expander('Biaya kontak'):
        k = st.columns(2)
        k[0].number_input('Biaya kontak minimum c0 (USD)', 0.0, 100.0, float(d['c0']), 1.0, key='c0')
        k[1].number_input('Pengali biaya kontak c1', 0.0, 2.0, float(d['c1']), 0.05, key='c1')
    prm = financial_params()
    clv = cc.customer_lifetime_value(scored['MonthlyRevenue'], scored['TRR'], prm)
    engine = cc.decision_engine(scored['prob_churn'], model.threshold, clv, prm, calibrator=art['calibrator'])
    engine.insert(0, ID_COL, scored[ID_COL].to_numpy())
    engine['MonthlyRevenue'] = scored['MonthlyRevenue'].to_numpy()
    targeted = engine[engine['target'] == 1]

    m = st.columns(4)
    m[0].metric('Ditargetkan', f'{len(targeted):,}')
    m[1].metric('Do not target', f'{int((engine["status"] == "Do not target (tidak layak finansial)").sum()):,}',
                help='Diprediksi churn, tetapi nilai harapan intervensi ≤ 0.')
    m[2].metric('Total biaya intervensi', usd((targeted['biaya_penawaran'] + targeted['biaya_kontak']).sum()))
    m[3].metric('Nilai harapan kampanye', usd(targeted['nilai_harapan_intervensi'].sum()),
                help='Σ (p terkalibrasi × γ × CLV − biaya penawaran − biaya kontak) pelanggan yang ditargetkan.')
    if has_labels:
        realised = cc.e_profits(scored['churn_sebenarnya'], engine['target'], clv, prm)
        st.caption(f'e-Profits dengan label sebenarnya (data contoh): **{usd(realised)}**')

    cpo_grid = np.round(np.arange(0.0, 0.61, 0.05), 2)
    counts, values = [], []
    for cpo in cpo_grid:
        g = cc.decision_engine(scored['prob_churn'], model.threshold, clv, replace(prm, cpo=float(cpo)),
                               calibrator=art['calibrator'])
        counts.append(int(g['target'].sum()))
        values.append(float(g.loc[g['target'] == 1, 'nilai_harapan_intervensi'].sum()))
    a, b = st.columns(2)
    for col, ys, title, fmt in ((a, counts, 'Pelanggan yang lolos filter finansial', ',.0f'),
                                (b, values, 'Nilai harapan kampanye (USD)', ',.0f')):
        fig = go.Figure(go.Scatter(x=cpo_grid, y=ys, mode='lines+markers', line=dict(color=LOYAL, width=2),
                                   marker=dict(size=8), hovertemplate='CPO %{x:.2f}: %{y:' + fmt + '}<extra></extra>'))
        fig.add_vline(x=prm.cpo, line=dict(color=MUTED, dash='dash'), annotation_text='CPO saat ini')
        col.plotly_chart(chart_layout(fig, 280, title=title, xaxis_title='CPO'), **FULL_WIDTH)
    st.caption('Model tidak memperkirakan efek diskon terhadap perilaku pelanggan. Slider CPO menunjukkan bagaimana '
               'biaya penawaran mengubah kelayakan finansial dan jumlah pelanggan yang layak dipertahankan.')

    st.subheader('Pelanggan yang lolos Financial Viability Filter')
    table = targeted.sort_values('nilai_harapan_intervensi', ascending=False).head(100)
    st.dataframe(table[[ID_COL, 'prob_kalibrasi', 'MonthlyRevenue', 'clv', 'biaya_penawaran', 'biaya_kontak',
                        'nilai_harapan_intervensi']], hide_index=True, **FULL_WIDTH,
                 column_config={'prob_kalibrasi': st.column_config.ProgressColumn('Probabilitas churn', min_value=0, max_value=1, format='%.3f'),
                                'MonthlyRevenue': st.column_config.NumberColumn('Pendapatan/bulan', format='$%.2f'),
                                'clv': st.column_config.NumberColumn('CLV', format='$%.0f'),
                                'biaya_penawaran': st.column_config.NumberColumn('Biaya penawaran', format='$%.0f'),
                                'biaya_kontak': st.column_config.NumberColumn('Biaya kontak', format='$%.0f'),
                                'nilai_harapan_intervensi': st.column_config.NumberColumn('Nilai harapan', format='$%.0f')})
    if table.empty:
        st.warning('Tidak ada pelanggan yang layak secara finansial dengan parameter ini.')
        return
    chosen = st.selectbox('Pilih pelanggan untuk melihat rekomendasi tindakan', table[ID_COL].tolist())
    r = table.loc[table[ID_COL] == chosen].iloc[0]
    costs = r['biaya_penawaran'] + r['biaya_kontak']
    d1, d2 = st.columns([1, 1.3])
    with d1:
        st.markdown(f'**Pendapatan bulanan:** {usd(r["MonthlyRevenue"])}  \n**Probabilitas churn:** {r["prob_kalibrasi"]:.1%}  \n'
                    f'**CLV (TRR):** {usd(r["clv"])}  \n**Biaya intervensi:** {usd(costs)}  \n'
                    f'**Nilai harapan:** {usd(r["nilai_harapan_intervensi"])} (ROI {r["nilai_harapan_intervensi"] / costs:.1f}×)')
    with d2:
        if st.button('Tentukan tindakan berbasis SHAP'):
            sv = explain_customer(data.loc[data[ID_COL] == chosen])
            code = cc.action_from_shap(sv['shap'].to_numpy(), sv['fitur'])
            cfg = cc.ACTION_CATEGORIES.get(code, cc.GENERAL_ACTION)
            drivers = sv[sv['shap'] > 0].sort_values('shap', ascending=False).head(3)['fitur'].tolist()
            st.success(f'**{cc.action_label(code)}** — {cfg["tindakan"]}')
            st.caption('Pendorong churn terbesar: ' + ', '.join(drivers))


{'1': page_batch, '2': page_individual, '3': page_simulator}[page[0]]()
st.sidebar.caption('Artefak SHAP/Kaplan-Meier: ' + (Path(art['source']).name if Path(art['source']).exists() else art['source']))
