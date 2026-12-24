import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="MindCheck | Prediksi Risiko Depresi Mahasiswa",
    page_icon=":material/psychology:",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "model_depresi.pkl"
METADATA_PATH = PROJECT_DIR / "model_metadata.json"
ASSETS_DIR = PROJECT_DIR / "assets"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --mindcheck-plum: #4C2544;
        --mindcheck-ink: #351826;
        --mindcheck-green: #22C55E;
        --mindcheck-cream: #F8EDCF;
        --mindcheck-surface: #FFF9E8;
        --mindcheck-border: #DFD4BA;
    }

    *:not(.material-symbols-rounded):not([class*="material-icons"]) {
        font-family: "Plus Jakarta Sans", sans-serif !important;
        font-weight: 700 !important;
    }

    .mindcheck-hero {
        margin: 0 auto 1.5rem;
        max-width: 52rem;
        text-align: center;
    }

    .mindcheck-badge {
        display: inline-block;
        margin-bottom: 0.85rem;
        padding: 0.38rem 0.9rem;
        border-radius: 999px;
        background: var(--mindcheck-green);
        color: #FFFFFF;
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }

    .mindcheck-title {
        margin: 0;
        color: var(--mindcheck-plum) !important;
        font-size: clamp(3rem, 8vw, 3.6rem) !important;
        font-weight: 800 !important;
        letter-spacing: -0.03em !important;
        line-height: 1.08 !important;
    }

    .mindcheck-subtitle {
        margin: 0.8rem 0 0.65rem;
        color: var(--mindcheck-ink) !important;
        font-size: clamp(1.05rem, 2.8vw, 1.3rem) !important;
        font-weight: 700 !important;
        line-height: 1.5 !important;
    }

    .mindcheck-description {
        max-width: 40rem;
        width: 100%;
        margin-left: auto !important;
        margin-right: auto !important;
        color: rgba(53, 24, 38, 0.76);
        font-size: 0.94rem;
        line-height: 1.7;
        text-align: center;
        text-wrap: balance;
    }

    .stagger-word {
        display: inline-block;
        opacity: 0;
        animation: mindcheck-word-rise 0.72s both;
        animation-delay: calc(var(--i) * 0.09s);
        animation-timing-function: cubic-bezier(0.22, 1, 0.36, 1);
    }

    @keyframes mindcheck-word-rise {
        from { opacity: 0; transform: translateY(16px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .mindcheck-disclaimer {
        margin: 0.5rem 0 1.5rem;
        padding: 1rem 1.15rem;
        border: 1px solid #E7D8B5;
        border-left: 4px solid var(--mindcheck-plum);
        border-radius: 14px;
        background: #F3E6C3;
        color: var(--mindcheck-ink);
        font-size: 0.92rem;
        line-height: 1.65;
        text-align: center;
    }

    .st-key-mindcheck_form_card,
    .st-key-mindcheck_performance_card {
        padding: 1.25rem 1.4rem;
        border: 1px solid var(--mindcheck-border);
        border-radius: 20px;
        background: var(--mindcheck-surface);
        box-shadow: 0 12px 32px rgba(76, 37, 68, 0.06);
    }

    .st-key-mindcheck_form_card h3,
    .st-key-mindcheck_form_card h4,
    .st-key-mindcheck_performance_card h3 {
        color: var(--mindcheck-plum) !important;
        font-weight: 800 !important;
    }

    [class*="st-key-mindcheck_input_"] {
        color: var(--mindcheck-ink) !important;
    }

    [class*="st-key-mindcheck_input_"] [data-baseweb="select"] > div,
    [class*="st-key-mindcheck_input_"] [data-baseweb="input"],
    [class*="st-key-mindcheck_input_"] input {
        border-color: var(--mindcheck-border) !important;
        background-color: #FFFDF7 !important;
        color: var(--mindcheck-ink) !important;
    }

    [class*="st-key-mindcheck_input_"] [data-baseweb="select"]:focus-within > div,
    [class*="st-key-mindcheck_input_"] [data-baseweb="input"]:focus-within,
    [class*="st-key-mindcheck_input_"] input:focus {
        border-color: var(--mindcheck-green) !important;
        box-shadow: 0 0 0 0.18rem rgba(34, 197, 94, 0.2) !important;
    }

    [role="listbox"] {
        border: 1px solid var(--mindcheck-border) !important;
        background: #FFFDF7 !important;
        color: var(--mindcheck-ink) !important;
    }

    [role="option"] {
        color: var(--mindcheck-ink) !important;
    }

    [role="option"][aria-selected="true"],
    [role="option"]:hover {
        background: #F3E6C3 !important;
        color: var(--mindcheck-ink) !important;
    }

    .st-key-mindcheck_submit button {
        border: 0 !important;
        border-radius: 999px !important;
        background: var(--mindcheck-green) !important;
        color: #FFFFFF !important;
        font-weight: 800 !important;
        box-shadow: 0 10px 24px rgba(34, 197, 94, 0.38);
        transition: transform 180ms ease, box-shadow 180ms ease, background 180ms ease;
    }

    .st-key-mindcheck_submit button:hover {
        transform: translateY(-2px);
        background: #1DB455 !important;
        box-shadow: 0 12px 28px rgba(34, 197, 94, 0.46);
    }

    .st-key-mindcheck_result_safe,
    .st-key-mindcheck_result_risk {
        margin-top: 1.5rem;
        padding: 1.25rem 1.4rem 0.75rem;
        border-radius: 20px;
    }

    .st-key-mindcheck_result_safe {
        border: 1px solid #B8E8C9;
        background: #E8FBF0;
        color: #166534;
    }

    .st-key-mindcheck_result_risk {
        border: 1px solid #E8C2BD;
        background: #F9E9E7;
        color: var(--mindcheck-ink);
    }

    .st-key-mindcheck_result_safe [data-testid="stAlert"] {
        border-color: #B8E8C9 !important;
        background: #E8FBF0 !important;
        color: #166534 !important;
    }

    .st-key-mindcheck_result_risk [data-testid="stAlert"] {
        border-color: #E8C2BD !important;
        background: #F9E9E7 !important;
        color: var(--mindcheck-ink) !important;
    }

    .st-key-mindcheck_result_safe [data-testid="stAlert"] *,
    .st-key-mindcheck_result_safe [data-testid="stMetricLabel"],
    .st-key-mindcheck_result_safe [data-testid="stMetricValue"] {
        color: #166534 !important;
    }

    .st-key-mindcheck_result_risk [data-testid="stAlert"] *,
    .st-key-mindcheck_result_risk [data-testid="stMetricLabel"],
    .st-key-mindcheck_result_risk [data-testid="stMetricValue"] {
        color: var(--mindcheck-ink) !important;
    }

    @media (prefers-reduced-motion: reduce) {
        .stagger-word {
            opacity: 1;
            animation: none;
            transform: none;
        }

        .st-key-mindcheck_submit button {
            transition: none;
        }
    }
    </style>
    <header class="mindcheck-hero">
      <span class="mindcheck-badge">Prototipe ML • UAP</span>
      <div role="heading" aria-level="1" class="mindcheck-title">
        <span class="stagger-word" style="--i: 0">MindCheck</span>
      </div>
      <p class="mindcheck-subtitle">
        <span class="stagger-word" style="--i: 1">Deteksi</span>
        <span class="stagger-word" style="--i: 2">dini</span>
        <span class="stagger-word" style="--i: 3">risiko</span>
        <span class="stagger-word" style="--i: 4">depresi</span>
        <span class="stagger-word" style="--i: 5">mahasiswa.</span>
      </p>
      <p class="mindcheck-description">
        Isi data berikut untuk melihat perkiraan dari sistem. Jawaban diproses
        di aplikasi ini dan tidak disimpan.
      </p>
    </header>
    <div class="mindcheck-disclaimer" role="note">
      Hasil ini hanya perkiraan untuk tujuan edukasi, bukan diagnosis dan bukan
      pengganti bantuan tenaga kesehatan profesional.
    </div>
    """,
    unsafe_allow_html=True,
)

missing_artifacts = [
    path.name
    for path in (MODEL_PATH, METADATA_PATH)
    if not path.is_file()
]
if missing_artifacts:
    st.error(
        f"Berkas model belum lengkap: {', '.join(missing_artifacts)}. "
        "Jalankan semua sel di `analisis_dan_modeling.ipynb`, lalu buka kembali aplikasi."
    )
    st.stop()


@st.cache_resource(show_spinner="Memuat model MindCheck...")
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    return model, metadata


model, metadata = load_artifacts()
feature_columns = metadata.get("feature_columns")
numeric_columns = metadata.get("numeric_columns")
categorical_values = metadata.get("categorical_values")
threshold_value = metadata.get("threshold_optimal")

if not isinstance(feature_columns, list) or len(feature_columns) != 12:
    st.error("Metadata model harus memuat tepat 12 kolom fitur.")
    st.stop()
if not isinstance(numeric_columns, list) or not isinstance(categorical_values, dict):
    st.error("Struktur kolom pada metadata model tidak valid.")
    st.stop()
if set(feature_columns) != set(numeric_columns).union(categorical_values):
    st.error("Kolom numerik dan kategorikal tidak cocok dengan daftar fitur model.")
    st.stop()
if not isinstance(threshold_value, (int, float)) or not 0 <= threshold_value <= 1:
    st.error("Nilai ambang pada metadata model tidak valid.")
    st.stop()
if any(not values for values in categorical_values.values()):
    st.error("Metadata model memiliki kategori jawaban yang kosong.")
    st.stop()

model_features = getattr(model, "feature_names_in_", None)
if model_features is not None and list(model_features) != feature_columns:
    st.error("Urutan fitur model tidak sesuai dengan metadata.")
    st.stop()
if 1 not in list(getattr(model, "classes_", [])):
    st.error("Model tidak memiliki kelas target risiko yang diperlukan.")
    st.stop()

FIELD_LABELS = {
    "Gender": "Jenis kelamin",
    "Age": "Usia",
    "Academic Pressure": "Tekanan akademik",
    "CGPA": "IPK",
    "Study Satisfaction": "Kepuasan belajar",
    "Sleep Duration": "Durasi tidur",
    "Dietary Habits": "Pola makan",
    "Degree": "Jenjang atau program studi",
    "Have you ever had suicidal thoughts ?": (
        "Pernahkah kamu berpikir untuk mengakhiri hidup?"
    ),
    "Work/Study Hours": "Jam kerja atau belajar per hari",
    "Financial Stress": "Tekanan keuangan",
    "Family History of Mental Illness": "Riwayat gangguan kesehatan mental di keluarga",
}

FIELD_HELP = {
    "Gender": "Pilih jenis kelamin dari pilihan yang tersedia.",
    "Age": "Masukkan usia dalam tahun.",
    "Academic Pressure": "Nilai 1 berarti tekanan terasa rendah, sedangkan 5 berarti tinggi.",
    "CGPA": "Masukkan IPK sesuai skala data, yaitu 5,03 sampai 10.",
    "Study Satisfaction": "Nilai 1 berarti sangat tidak puas, sedangkan 5 berarti sangat puas.",
    "Sleep Duration": "Pilih lama tidur yang paling mendekati kebiasaanmu.",
    "Dietary Habits": "Pilih gambaran pola makan yang paling mendekati kebiasaanmu.",
    "Degree": "Pilih jenjang atau program studi yang paling sesuai.",
    "Have you ever had suicidal thoughts ?": (
        "Jawab sesuai pengalamanmu. Jika saat ini kamu merasa tidak aman, "
        "segera cari bantuan dari orang tepercaya atau tenaga profesional."
    ),
    "Work/Study Hours": "Perkiraan jumlah jam kerja atau belajar setiap hari.",
    "Financial Stress": "Nilai 1 berarti tekanan keuangan rendah, sedangkan 5 berarti tinggi.",
    "Family History of Mental Illness": (
        "Pilih 'Ada' jika anggota keluarga pernah mengalami gangguan kesehatan mental."
    ),
}

NUMERIC_WIDGETS = {
    "Age": (18.0, 59.0, 25.0, 1.0, "%0.0f"),
    "Academic Pressure": (1.0, 5.0, 3.0, 1.0, "%0.0f"),
    "CGPA": (5.03, 10.0, 7.77, 0.01, "%0.2f"),
    "Study Satisfaction": (1.0, 5.0, 3.0, 1.0, "%0.0f"),
    "Work/Study Hours": (0.0, 12.0, 8.0, 0.5, "%0.1f"),
    "Financial Stress": (1.0, 5.0, 3.0, 1.0, "%0.0f"),
}

CATEGORY_TRANSLATIONS = {
    "Gender": {"Female": "Perempuan", "Male": "Laki-laki"},
    "Sleep Duration": {
        "5-6 hours": "5-6 jam",
        "7-8 hours": "7-8 jam",
        "Less than 5 hours": "Kurang dari 5 jam",
        "More than 8 hours": "Lebih dari 8 jam",
    },
    "Dietary Habits": {
        "Healthy": "Sehat",
        "Moderate": "Sedang",
        "Unhealthy": "Kurang sehat",
    },
    "Have you ever had suicidal thoughts ?": {"No": "Tidak", "Yes": "Ya"},
    "Family History of Mental Illness": {"No": "Tidak ada", "Yes": "Ada"},
}

DEGREE_LABELS = {
    "Class 12": "SMA / SMK Kelas 12 (Class 12)",
    "B.Arch": "S1 Arsitektur (B.Arch)",
    "B.Com": "S1 Perdagangan & Bisnis (B.Com)",
    "B.Ed": "S1 Pendidikan (B.Ed)",
    "B.Pharm": "S1 Farmasi (B.Pharm)",
    "B.Tech": "S1 Teknologi / Rekayasa (B.Tech)",
    "BA": "S1 Sastra / Humaniora (BA)",
    "BBA": "S1 Administrasi Bisnis (BBA)",
    "BCA": "S1 Aplikasi Komputer / SI (BCA)",
    "BE": "S1 Teknik (BE)",
    "BHM": "S1 Manajemen Perhotelan (BHM)",
    "BSc": "S1 Sains / MIPA (BSc)",
    "LLB": "S1 Hukum (LLB)",
    "MBBS": "S1 / Profesi Kedokteran (MBBS)",
    "M.Com": "S2 Perdagangan & Bisnis (M.Com)",
    "M.Ed": "S2 Pendidikan (M.Ed)",
    "M.Pharm": "S2 Farmasi (M.Pharm)",
    "M.Tech": "S2 Teknologi / Rekayasa (M.Tech)",
    "MA": "S2 Sastra / Humaniora (MA)",
    "MBA": "S2 Administrasi Bisnis (MBA)",
    "MCA": "S2 Aplikasi Komputer / SI (MCA)",
    "MD": "S2 / Spesialis Kedokteran (MD)",
    "ME": "S2 Teknik (ME)",
    "MHM": "S2 Manajemen Perhotelan (MHM)",
    "MSc": "S2 Sains / MIPA (MSc)",
    "LLM": "S2 Hukum (LLM)",
    "PhD": "S3 Doktor (PhD)",
    "Others": "Lainnya (Others)",
}

WIDGET_KEYS = {
    "Gender": "gender",
    "Age": "age",
    "Academic Pressure": "academic_pressure",
    "CGPA": "cgpa",
    "Study Satisfaction": "study_satisfaction",
    "Sleep Duration": "sleep_duration",
    "Dietary Habits": "dietary_habits",
    "Degree": "degree",
    "Have you ever had suicidal thoughts ?": "suicidal_thoughts",
    "Work/Study Hours": "work_study_hours",
    "Financial Stress": "financial_stress",
    "Family History of Mental Illness": "family_history",
}

for column in feature_columns:
    if column not in FIELD_LABELS or column not in FIELD_HELP or column not in WIDGET_KEYS:
        st.error(f"Form belum memiliki label dan penjelasan untuk kolom {column}.")
        st.stop()
    if column in numeric_columns and column not in NUMERIC_WIDGETS:
        st.error(f"Form belum memiliki rentang angka untuk kolom {column}.")
        st.stop()
    if column in categorical_values:
        translations = (
            DEGREE_LABELS if column == "Degree" else CATEGORY_TRANSLATIONS.get(column, {})
        )
        if any(value not in translations for value in categorical_values[column]):
            st.error(f"Terjemahan belum tersedia untuk pilihan kolom {column}.")
            st.stop()

tab_prediksi, tab_performa = st.tabs(
    ["Prediksi risiko", "Performa & analisis model"]
)

with tab_prediksi:
    input_values = {}
    with st.container(key="mindcheck_form_card"):
        st.subheader("Data mahasiswa")
        st.caption("Pilih atau masukkan jawaban yang paling sesuai.")
        with st.form("form_analisis_risiko", border=False):
            kolom_kiri, kolom_kanan = st.columns(2)
            for index, column in enumerate(feature_columns):
                target_column = kolom_kiri if index < 6 else kolom_kanan
                with target_column:
                    if index == 0:
                        st.markdown("#### Profil dan tekanan akademik")
                    elif index == 6:
                        st.markdown("#### Keseharian dan kesejahteraan")

                    widget_key = f"mindcheck_input_{WIDGET_KEYS[column]}"
                    if column in numeric_columns:
                        minimum, maximum, default, step, number_format = NUMERIC_WIDGETS[column]
                        input_values[column] = st.number_input(
                            FIELD_LABELS[column],
                            min_value=minimum,
                            max_value=maximum,
                            value=default,
                            step=step,
                            format=number_format,
                            help=FIELD_HELP[column],
                            key=widget_key,
                        )
                    else:
                        raw_options = categorical_values[column]
                        if column == "Degree":
                            raw_options = [
                                value for value in DEGREE_LABELS if value in raw_options
                            ]
                            input_values[column] = st.selectbox(
                                FIELD_LABELS[column],
                                options=raw_options,
                                format_func=lambda x: DEGREE_LABELS.get(x, x),
                                help=FIELD_HELP[column],
                                key=widget_key,
                            )
                        else:
                            translations = CATEGORY_TRANSLATIONS.get(column, {})
                            input_values[column] = st.selectbox(
                                FIELD_LABELS[column],
                                options=raw_options,
                                format_func=lambda x: translations.get(x, x),
                                help=FIELD_HELP[column],
                                key=widget_key,
                            )

            submitted = st.form_submit_button(
                "Analisis Risiko",
                type="primary",
                width="stretch",
                key="mindcheck_submit",
            )

    if submitted:
        input_data = pd.DataFrame([input_values], columns=feature_columns)
        positive_class_index = list(model.classes_).index(1)
        risk_probability = float(
            model.predict_proba(input_data)[0][positive_class_index]
        )
        is_at_risk = risk_probability >= float(threshold_value)
        result_key = (
            "mindcheck_result_risk" if is_at_risk else "mindcheck_result_safe"
        )
        with st.container(key=result_key):
            st.subheader("Hasil analisis")
            if is_at_risk:
                st.error("Perkiraan sistem: **Berisiko Depresi**.")
                st.write(
                    "Pertimbangkan untuk berbicara dengan orang yang kamu percaya, "
                    "konselor kampus, atau tenaga kesehatan mental. Kamu tidak harus "
                    "menghadapinya sendirian."
                )
                if input_values.get("Have you ever had suicidal thoughts ?") == "Yes":
                    st.warning(
                        "Jika saat ini kamu merasa tidak aman atau berada dalam "
                        "bahaya, segera hubungi orang tepercaya atau layanan darurat setempat."
                    )
            else:
                st.success("Perkiraan sistem: **Tidak Berisiko**.")
                st.write(
                    "Tetap jaga waktu istirahat dan keseimbangan kegiatan. Jika kamu "
                    "merasa kesulitan, dukungan dari orang tepercaya atau tenaga "
                    "profesional tetap dapat membantu."
                )

            st.metric(
                "Perkiraan kemungkinan risiko depresi",
                f"{risk_probability:.1%}".replace(".", ","),
            )
            st.progress(
                risk_probability,
                text=f"Probabilitas model: {risk_probability:.1%}".replace(".", ","),
            )
            st.caption(
                f"Ambang keputusan: {threshold_value:.0%}. Hasil ditandai berisiko "
                "jika probabilitas model mencapai ambang tersebut. Persentase ini "
                "bukan kepastian atau diagnosis medis."
            )

with tab_performa:
    st.subheader("Ringkasan model terpilih")
    st.caption(
        "Metrik evaluasi akhir memakai ambang keputusan yang dipilih dari "
        "prediksi validasi silang (OOF), bukan dari data uji."
    )
    metrik = metadata.get("metrics")
    if not isinstance(metrik, dict):
        st.error("Metadata belum memuat metrik evaluasi model.")
        st.stop()

    st.markdown(
        f"**Model:** {metadata.get('model_name', 'Tidak diketahui')}  \n"
        f"**Strategi imbalance:** {metadata.get('imbalance_strategy', 'Tidak diketahui')}"
    )
    metric_columns = st.columns(5)
    metric_names = [
        ("Accuracy", "Akurasi"),
        ("Precision", "Presisi"),
        ("Recall", "Recall"),
        ("F1-Score", "Skor F1"),
        ("ROC-AUC", "ROC-AUC"),
    ]
    for column, (metric_name, metric_label) in zip(metric_columns, metric_names):
        value = metrik.get(metric_name)
        if not isinstance(value, (int, float)):
            st.error(f"Metrik {metric_name} tidak tersedia atau tidak valid.")
            st.stop()
        column.metric(metric_label, f"{value:.3f}")

    perbandingan = metadata.get("model_comparison")
    if not isinstance(perbandingan, list) or not perbandingan:
        st.error("Metadata belum memuat tabel perbandingan model.")
        st.stop()
    st.subheader("Perbandingan empat model")
    st.caption(
        "Akurasi, presisi, recall, skor F1, dan ROC-AUC pada tabel berikut "
        "menggunakan ambang klasifikasi bawaan 0,50."
    )
    st.dataframe(
        pd.DataFrame(perbandingan).rename(
            columns={
                "Model": "Model",
                "CV ROC-AUC": "ROC-AUC CV",
                "Accuracy": "Akurasi",
                "Precision": "Presisi",
                "Recall": "Recall",
                "F1-Score": "Skor F1",
                "ROC-AUC": "ROC-AUC uji",
            }
        ),
        hide_index=True,
        width="stretch",
        alt="Tabel perbandingan kinerja model pada data pengujian",
    )

    st.subheader("Grafik evaluasi")
    chart_files = [
        ("model_comparison.png", "Perbandingan metrik empat model pada data pengujian."),
        ("confusion_matrix_roc.png", "Confusion matrix dan kurva ROC model terpilih."),
        ("feature_importance.png", "Sepuluh fitur teratas berdasarkan permutation importance."),
    ]
    missing_charts = [
        filename
        for filename, _ in chart_files
        if not (ASSETS_DIR / filename).is_file()
    ]
    if missing_charts:
        st.error(
            "Grafik evaluasi belum tersedia: "
            + ", ".join(missing_charts)
            + ". Jalankan notebook sampai selesai."
        )
    else:
        st.image(
            str(ASSETS_DIR / chart_files[0][0]),
            caption=chart_files[0][1],
            alt=chart_files[0][1],
            width="stretch",
        )
        grafik_kiri, grafik_kanan = st.columns(2)
        with grafik_kiri:
            st.image(
                str(ASSETS_DIR / chart_files[1][0]),
                caption=chart_files[1][1],
                alt=chart_files[1][1],
                width="stretch",
            )
        with grafik_kanan:
            st.image(
                str(ASSETS_DIR / chart_files[2][0]),
                caption=chart_files[2][1],
                alt=chart_files[2][1],
                width="stretch",
            )

st.caption(
    "MindCheck adalah purwarupa pembelajaran mesin untuk edukasi, bukan alat "
    "diagnosis medis resmi. Untuk penilaian atau bantuan, hubungi tenaga kesehatan "
    "yang berkompeten."
)
