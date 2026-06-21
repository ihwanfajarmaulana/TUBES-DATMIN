
import os
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px


# ======================================================
# PAGE CONFIG
# ======================================================
st.set_page_config(
    page_title="Dashboard Mental Health",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ======================================================
# CUSTOM CSS
# ======================================================
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(180deg, #06101f 0%, #0b1730 55%, #0d1b38 100%);
        color: #f8fafc;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1380px;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #111c33 0%, #0b1428 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    section[data-testid="stSidebar"] * {
        color: #f8fafc !important;
    }

    .hero-box {
        background: linear-gradient(135deg, rgba(37,99,235,0.24), rgba(14,165,233,0.14), rgba(59,130,246,0.12));
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 30px;
        padding: 38px;
        margin-bottom: 26px;
        box-shadow: 0 18px 45px rgba(0,0,0,0.35);
    }

    .hero-title {
        font-size: 2.6rem;
        font-weight: 900;
        line-height: 1.2;
        color: #ffffff;
        margin-bottom: 12px;
    }

    .hero-subtitle {
        color: #dbeafe;
        font-size: 1.03rem;
        line-height: 1.8;
        margin-bottom: 18px;
    }

    .badge-row {
        display: flex;
        gap: 10px;
        flex-wrap: wrap;
        margin-top: 14px;
    }

    .badge {
        background: rgba(255,255,255,0.09);
        border: 1px solid rgba(255,255,255,0.14);
        padding: 8px 15px;
        border-radius: 999px;
        color: #e0f2fe;
        font-size: 0.9rem;
        font-weight: 700;
    }

    .metric-card {
        background: linear-gradient(135deg, rgba(29,78,216,0.30), rgba(14,165,233,0.17));
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 24px;
        padding: 24px;
        box-shadow: 0 12px 30px rgba(0,0,0,0.25);
        min-height: 135px;
        margin-bottom: 18px;
    }

    .metric-label {
        color: #dbeafe;
        font-size: 0.95rem;
        margin-bottom: 8px;
        font-weight: 600;
    }

    .metric-value {
        color: #ffffff;
        font-size: 2.1rem;
        font-weight: 900;
        margin-bottom: 6px;
    }

    .metric-desc {
        color: #bfdbfe;
        font-size: 0.88rem;
        line-height: 1.5;
    }

    .card {
        background: rgba(255,255,255,0.055);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 22px;
        padding: 24px;
        box-shadow: 0 12px 32px rgba(0,0,0,0.22);
        margin-bottom: 20px;
    }

    .section-title {
        font-size: 1.75rem;
        font-weight: 900;
        color: #ffffff;
        margin-top: 8px;
        margin-bottom: 18px;
        letter-spacing: 0.2px;
    }

    .small-title {
        font-size: 1.18rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 10px;
    }

    .muted {
        color: #d1d5db;
        line-height: 1.8;
        font-size: 0.98rem;
    }

    .insight-card {
        background: linear-gradient(135deg, rgba(255,255,255,0.07), rgba(255,255,255,0.035));
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 22px;
        padding: 22px;
        min-height: 160px;
        box-shadow: 0 12px 32px rgba(0,0,0,0.20);
    }

    .insight-title {
        font-size: 1.15rem;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 12px;
    }

    .success-box {
        background: linear-gradient(135deg, rgba(16,185,129,0.25), rgba(5,150,105,0.13));
        border: 1px solid rgba(16,185,129,0.38);
        border-radius: 22px;
        padding: 24px;
        margin-top: 18px;
        box-shadow: 0 12px 32px rgba(0,0,0,0.20);
    }

    .warning-box {
        background: linear-gradient(135deg, rgba(245,158,11,0.25), rgba(217,119,6,0.13));
        border: 1px solid rgba(245,158,11,0.38);
        border-radius: 22px;
        padding: 24px;
        margin-top: 18px;
        box-shadow: 0 12px 32px rgba(0,0,0,0.20);
    }

    div.stButton > button, div.stFormSubmitButton > button {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        color: white !important;
        border: none;
        border-radius: 15px;
        padding: 0.8rem 1.2rem;
        font-weight: 800;
        width: 100%;
        box-shadow: 0 10px 22px rgba(37,99,235,0.28);
    }

    div.stButton > button:hover, div.stFormSubmitButton > button:hover {
        background: linear-gradient(135deg, #1d4ed8, #1e40af);
        color: white !important;
    }

    .stDataFrame, .stTable {
        border-radius: 18px;
        overflow: hidden;
    }

    #MainMenu {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }
</style>
""", unsafe_allow_html=True)


# ======================================================
# LOAD MODEL DAN DATASET
# ======================================================
@st.cache_resource
def load_model_files():
    model = joblib.load("best_model.pkl")
    scaler = joblib.load("scaler_supervised.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, scaler, feature_columns


@st.cache_data
def load_data():
    dataset_path_1 = "dataset/Mental_Health_and_Social_Media_Balance_Dataset.csv"
    dataset_path_2 = "Mental_Health_and_Social_Media_Balance_Dataset.csv"

    if os.path.exists(dataset_path_1):
        return pd.read_csv(dataset_path_1)
    elif os.path.exists(dataset_path_2):
        return pd.read_csv(dataset_path_2)
    else:
        st.error("Dataset tidak ditemukan. Pastikan file CSV berada di folder project atau folder dataset.")
        st.stop()


model, scaler, feature_columns = load_model_files()
df = load_data()


# ======================================================
# STYLE PLOTLY
# ======================================================
PLOT_FONT_COLOR = "#FFFFFF"
PLOT_TITLE_COLOR = "#FFFFFF"
PLOT_BG = "rgba(15, 23, 42, 0.95)"
PLOT_GRID = "rgba(255,255,255,0.09)"


def style_plotly(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PLOT_BG,
        font=dict(
            color=PLOT_FONT_COLOR,
            size=13
        ),
        title_font=dict(
            color=PLOT_TITLE_COLOR,
            size=22,
            family="Arial"
        ),
        margin=dict(l=35, r=35, t=65, b=35),
        legend=dict(
            bgcolor="rgba(255,255,255,0.06)",
            bordercolor="rgba(255,255,255,0.12)",
            borderwidth=1,
            font=dict(color="#FFFFFF")
        )
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor=PLOT_GRID,
        zeroline=False,
        title_font=dict(color="#FFFFFF", size=14),
        tickfont=dict(color="#FFFFFF", size=12)
    )

    fig.update_yaxes(
        showgrid=True,
        gridcolor=PLOT_GRID,
        zeroline=False,
        title_font=dict(color="#FFFFFF", size=14),
        tickfont=dict(color="#FFFFFF", size=12)
    )

    return fig


# ======================================================
# SIDEBAR
# ======================================================
st.sidebar.markdown("## 🧠 Dashboard")
st.sidebar.markdown("### Pilih Halaman")

menu = st.sidebar.radio(
    "",
    [
        "Home",
        "Dataset Overview",
        "Visualisasi Data",
        "Prediksi Kebahagiaan"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Tentang Dashboard**  

Dashboard ini menampilkan hasil analisis data mining mengenai hubungan penggunaan media sosial, kualitas tidur, stres, aktivitas fisik, dan tingkat kebahagiaan pengguna.
""")

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Teknologi**
- Streamlit
- Plotly
- Scikit-learn
- Joblib
""")


# ======================================================
# HOME
# ======================================================
if menu == "Home":
    st.markdown("""
        <div class="hero-box">
            <div class="hero-title">
                Analisis Pengaruh Penggunaan Media Sosial terhadap Tingkat Kebahagiaan
            </div>
            <div class="hero-subtitle">
                Dashboard ini dirancang untuk menyajikan hasil analisis data mining secara interaktif dan visual.
                Fokus utama analisis adalah mengevaluasi hubungan antara <b>durasi penggunaan media sosial</b>,
                <b>kualitas tidur</b>, <b>tingkat stres</b>, <b>aktivitas fisik</b>, dan
                <b>tingkat kebahagiaan pengguna</b>.
            </div>
            <div class="badge-row">
                <div class="badge">K-Means Clustering</div>
                <div class="badge">Logistic Regression</div>
                <div class="badge">Naive Bayes</div>
                <div class="badge">Hyperparameter Tuning</div>
                <div class="badge">Dashboard Prediction</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Jumlah Data</div>
                <div class="metric-value">{df.shape[0]}</div>
                <div class="metric-desc">Jumlah record pengguna yang dianalisis.</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Jumlah Variabel</div>
                <div class="metric-value">{df.shape[1]}</div>
                <div class="metric-desc">Terdiri dari variabel numerik dan kategorikal.</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
            <div class="metric-card">
                <div class="metric-label">Target Analisis</div>
                <div class="metric-value" style="font-size:1.65rem;">Happiness Index</div>
                <div class="metric-desc">Indikator utama tingkat kebahagiaan pengguna.</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Metode yang Digunakan</div>', unsafe_allow_html=True)

    st.markdown("""
        <div class="card">
            <div class="muted">
                Penelitian ini menggunakan <b>K-Means Clustering</b> untuk mengelompokkan pengguna berdasarkan pola perilaku,
                serta <b>Logistic Regression</b> dan <b>Gaussian Naive Bayes</b> untuk memprediksi kategori kebahagiaan.
                Model yang digunakan pada dashboard ini merupakan <b>model terbaik hasil evaluasi dan hyperparameter tuning</b>.
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Insight Utama</div>', unsafe_allow_html=True)

    insight1, insight2, insight3 = st.columns(3)

    with insight1:
        st.markdown("""
            <div class="insight-card">
                <div class="insight-title">📱 Screen Time</div>
                <div class="muted">
                    Durasi penggunaan media sosial yang lebih tinggi cenderung berkaitan dengan penurunan tingkat kebahagiaan.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with insight2:
        st.markdown("""
            <div class="insight-card">
                <div class="insight-title">😴 Kualitas Tidur</div>
                <div class="muted">
                    Kualitas tidur yang lebih baik cenderung berhubungan dengan tingkat kebahagiaan yang lebih tinggi.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with insight3:
        st.markdown("""
            <div class="insight-card">
                <div class="insight-title">😵 Tingkat Stres</div>
                <div class="muted">
                    Tingkat stres yang tinggi berkaitan dengan penurunan kesejahteraan psikologis dan kebahagiaan pengguna.
                </div>
            </div>
        """, unsafe_allow_html=True)


# ======================================================
# DATASET OVERVIEW
# ======================================================
elif menu == "Dataset Overview":
    st.markdown('<div class="section-title">Dataset Overview</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2.3, 1])

    with col1:
        st.markdown("""
            <div class="card">
                <div class="small-title">Preview Dataset</div>
                <div class="muted">
                    Berikut adalah beberapa data awal dari dataset Mental Health and Social Media Balance.
                </div>
            </div>
        """, unsafe_allow_html=True)

        st.dataframe(df.head(10), use_container_width=True)

    with col2:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Jumlah Baris</div>
                <div class="metric-value">{df.shape[0]}</div>
                <div class="metric-desc">Total record pengguna.</div>
            </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Jumlah Kolom</div>
                <div class="metric-value">{df.shape[1]}</div>
                <div class="metric-desc">Total variabel dataset.</div>
            </div>
        """, unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Missing Value", "Statistik Deskriptif"])

    with tab1:
        missing_data = df.isnull().sum().reset_index()
        missing_data.columns = ["Kolom", "Jumlah Missing Value"]
        st.dataframe(missing_data, use_container_width=True)

    with tab2:
        st.dataframe(df.describe(), use_container_width=True)


# ======================================================
# VISUALISASI DATA
# ======================================================
elif menu == "Visualisasi Data":
    st.markdown('<div class="section-title">Visualisasi Data</div>', unsafe_allow_html=True)

    st.markdown("""
        <div class="card">
            <div class="muted">
                Visualisasi berikut digunakan untuk memahami pola hubungan antara variabel penggunaan media sosial,
                tingkat stres, kualitas tidur, dan Happiness Index.
            </div>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        fig1 = px.histogram(
            df,
            x="Happiness_Index(1-10)",
            nbins=10,
            title="Distribusi Happiness Index",
            color_discrete_sequence=["#60A5FA"]
        )
        fig1.update_layout(
            xaxis_title="Happiness Index",
            yaxis_title="Jumlah Data"
        )
        style_plotly(fig1)
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        fig2 = px.scatter(
            df,
            x="Daily_Screen_Time(hrs)",
            y="Happiness_Index(1-10)",
            title="Daily Screen Time vs Happiness Index",
            color_discrete_sequence=["#38BDF8"],
            opacity=0.78
        )
        fig2.update_traces(marker=dict(size=8, line=dict(width=0.5, color="#ffffff")))
        fig2.update_layout(
            xaxis_title="Daily Screen Time (hrs)",
            yaxis_title="Happiness Index"
        )
        style_plotly(fig2)
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        fig3 = px.scatter(
            df,
            x="Stress_Level(1-10)",
            y="Happiness_Index(1-10)",
            title="Stress Level vs Happiness Index",
            color_discrete_sequence=["#818CF8"],
            opacity=0.78
        )
        fig3.update_traces(marker=dict(size=8, line=dict(width=0.5, color="#ffffff")))
        fig3.update_layout(
            xaxis_title="Stress Level",
            yaxis_title="Happiness Index"
        )
        style_plotly(fig3)
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        fig4 = px.scatter(
            df,
            x="Sleep_Quality(1-10)",
            y="Happiness_Index(1-10)",
            title="Sleep Quality vs Happiness Index",
            color_discrete_sequence=["#93C5FD"],
            opacity=0.78
        )
        fig4.update_traces(marker=dict(size=8, line=dict(width=0.5, color="#ffffff")))
        fig4.update_layout(
            xaxis_title="Sleep Quality",
            yaxis_title="Happiness Index"
        )
        style_plotly(fig4)
        st.plotly_chart(fig4, use_container_width=True)

    col5, col6 = st.columns(2)

    with col5:
        if "Social_Media_Platform" in df.columns:
            platform_counts = df["Social_Media_Platform"].value_counts().reset_index()
            platform_counts.columns = ["Platform", "Jumlah"]

            fig5 = px.bar(
                platform_counts,
                x="Platform",
                y="Jumlah",
                title="Jumlah Pengguna berdasarkan Platform",
                color="Jumlah",
                color_continuous_scale="Blues"
            )
            fig5.update_layout(
                xaxis_title="Platform Media Sosial",
                yaxis_title="Jumlah Pengguna",
                coloraxis_showscale=False
            )
            style_plotly(fig5)
            st.plotly_chart(fig5, use_container_width=True)

    with col6:
        fig6 = px.box(
            df,
            y="Daily_Screen_Time(hrs)",
            title="Sebaran Daily Screen Time",
            color_discrete_sequence=["#60A5FA"]
        )
        fig6.update_layout(
            yaxis_title="Daily Screen Time (hrs)"
        )
        style_plotly(fig6)
        st.plotly_chart(fig6, use_container_width=True)


# ======================================================
# PREDIKSI KEBAHAGIAAN
# ======================================================
elif menu == "Prediksi Kebahagiaan":
    st.markdown('<div class="section-title">Prediksi Tingkat Kebahagiaan Pengguna</div>', unsafe_allow_html=True)

    st.markdown("""
        <div class="card">
            <div class="muted">
                Masukkan data pengguna pada form berikut. Sistem akan memprediksi kategori kebahagiaan berdasarkan
                model terbaik hasil training dan hyperparameter tuning.
            </div>
        </div>
    """, unsafe_allow_html=True)

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            daily_screen_time = st.number_input(
                "Daily Screen Time (jam)",
                min_value=0.0,
                max_value=24.0,
                value=5.0,
                step=0.1
            )

            sleep_quality = st.slider(
                "Sleep Quality (1-10)",
                min_value=1,
                max_value=10,
                value=7
            )

            stress_level = st.slider(
                "Stress Level (1-10)",
                min_value=1,
                max_value=10,
                value=5
            )

        with col2:
            if "Gender" in df.columns:
                gender = st.selectbox(
                    "Gender",
                    sorted(df["Gender"].dropna().unique())
                )
            else:
                gender = "Unknown"

            if "Social_Media_Platform" in df.columns:
                platform = st.selectbox(
                    "Social Media Platform",
                    sorted(df["Social_Media_Platform"].dropna().unique())
                )
            else:
                platform = "Unknown"

        submit_button = st.form_submit_button("Prediksi Sekarang")

    if submit_button:
        input_data = pd.DataFrame({
            "Daily_Screen_Time(hrs)": [daily_screen_time],
            "Sleep_Quality(1-10)": [sleep_quality],
            "Stress_Level(1-10)": [stress_level],
            "Gender": [gender],
            "Social_Media_Platform": [platform]
        })

        input_encoded = pd.get_dummies(
            input_data,
            columns=["Gender", "Social_Media_Platform"],
            drop_first=True,
            dtype=int
        )

        for col in feature_columns:
            if col not in input_encoded.columns:
                input_encoded[col] = 0

        input_encoded = input_encoded[feature_columns]

        input_scaled = scaler.transform(input_encoded)
        prediction = model.predict(input_scaled)[0]

        st.markdown('<div class="section-title">Ringkasan Data Input</div>', unsafe_allow_html=True)
        st.dataframe(input_data, use_container_width=True)

        if prediction == 1:
            st.markdown("""
                <div class="success-box">
                    <h3>✅ Prediksi: Tingkat Kebahagiaan Tinggi</h3>
                    <p class="muted">
                        Berdasarkan data yang dimasukkan, pengguna cenderung memiliki tingkat kebahagiaan yang tinggi.
                        Kondisi ini umumnya berkaitan dengan kualitas tidur yang baik, tingkat stres yang lebih rendah,
                        dan pola penggunaan media sosial yang lebih seimbang.
                    </p>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
                <div class="warning-box">
                    <h3>⚠️ Prediksi: Tingkat Kebahagiaan Rendah / Sedang</h3>
                    <p class="muted">
                        Berdasarkan data yang dimasukkan, pengguna cenderung berada pada kategori kebahagiaan rendah atau sedang.
                        Faktor seperti screen time yang tinggi, kualitas tidur yang kurang baik, dan stres yang tinggi
                        dapat berkontribusi terhadap kondisi tersebut.
                    </p>
                </div>
            """, unsafe_allow_html=True)


# ======================================================
# FOOTER
# ======================================================
st.markdown("""
<hr style="border: 1px solid rgba(255,255,255,0.08); margin-top: 35px; margin-bottom: 12px;">
<p style="text-align:center; color:#cbd5e1; font-size:0.9rem;">
Dashboard Mental Health & Social Media Balance • Streamlit • Plotly • Scikit-learn
</p>
""", unsafe_allow_html=True)
