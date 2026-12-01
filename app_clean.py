
import streamlit as st
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import joblib
import matplotlib.pyplot as plt
from io import BytesIO
from pathlib import Path

st.set_page_config(
    page_title="WATEEN AI | وتين",
    page_icon="🎧",
    layout="wide"
)

# ---------- Styling ----------
st.markdown("""
<style>
.stApp {
    direction: rtl;
}
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    color: #00B8D9;
}
.subtitle {
    text-align: center;
    color: #9CA3AF;
    font-size: 17px;
    margin-bottom: 30px;
}
.result {
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    font-size: 25px;
    font-weight: bold;
    margin-top: 15px;
}
.normal {
    background-color: #123D32;
    color: #6EE7B7;
}
.anomaly {
    background-color: #4A2028;
    color: #FCA5A5;
}
</style>
""", unsafe_allow_html=True)

# ---------- Header ----------
st.markdown(
    '<div class="main-title">وتين | WATEEN AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">الذكاء الاصطناعي للاستماع إلى الآلات واكتشاف الأنماط الصوتية غير المعتادة</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------- Feature extraction ----------
def extract_features(audio, sr):

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if len(audio) == 0:
        raise ValueError("التسجيل الصوتي فارغ.")

    rms = librosa.feature.rms(y=audio)[0]
    centroid = librosa.feature.spectral_centroid(
        y=audio, sr=sr
    )[0]
    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio, sr=sr
    )[0]
    zcr = librosa.feature.zero_crossing_rate(
        y=audio
    )[0]
    rolloff = librosa.feature.spectral_rolloff(
        y=audio, sr=sr
    )[0]

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13
    )

    features = {}

    for name, values in [
        ("rms", rms),
        ("centroid", centroid),
        ("bandwidth", bandwidth),
        ("zcr", zcr),
        ("rolloff", rolloff)
    ]:
        features[f"{name}_mean"] = np.mean(values)
        features[f"{name}_std"] = np.std(values)

    for i in range(13):
        features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
        features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

    return features


# ---------- Device selection ----------
st.subheader("تحليل صوت الجهاز")

col1, col2 = st.columns(2)

with col1:
    device = st.selectbox(
        "اختر الجهاز الصناعي",
        ["00", "02", "04", "06"],
        format_func=lambda x: f"مضخة صناعية - الجهاز {x}"
    )

with col2:
    uploaded_file = st.file_uploader(
        "ارفع التسجيل الصوتي",
        type=["wav"]
    )

st.caption(
    "يدعم النموذج حاليًا ملفات WAV، ويُفضّل استخدام تسجيلات مشابهة "
    "لبيانات التدريب من حيث ظروف التسجيل."
)

# ---------- Analysis ----------
if uploaded_file is not None:

    st.divider()
    st.subheader("التسجيل الصوتي")

    st.audio(uploaded_file, format="audio/wav")

    if st.button("ابدأ تحليل الصوت", type="primary", use_container_width=True):

        model_path = Path(f"models/pump_{device}.joblib")

        if not model_path.exists():
            st.error("لم يتم العثور على نموذج هذا الجهاز.")
            st.stop()

        try:
            audio, sr = sf.read(
                BytesIO(uploaded_file.getvalue()),
                dtype="float32"
            )

            if audio.ndim > 1:
                audio = audio.mean(axis=1)

            duration = len(audio) / sr

            if duration < 1:
                st.error("التسجيل قصير جدًا. يرجى رفع تسجيل أطول.")
                st.stop()

            features = extract_features(audio, sr)

            saved = joblib.load(model_path)

            feature_cols = saved["feature_cols"]

            X = pd.DataFrame(
                [[features[c] for c in feature_cols]],
                columns=feature_cols
            )

            X = X.replace(
                [np.inf, -np.inf], np.nan
            ).fillna(0)

            model = saved["model"]

            prediction = model.predict(X)[0]
            anomaly_score = -model.decision_function(X)[0]

            st.success("اكتمل تحليل التسجيل.")

            st.subheader("نتيجة التحليل")

            if prediction == -1:
                st.markdown(
                    '<div class="result anomaly">⚠️ صوت غير معتاد - يحتاج إلى فحص</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="result normal">✅ الصوت ضمن النمط الطبيعي الذي تعلمه النموذج</div>',
                    unsafe_allow_html=True
                )

            st.caption(
                "هذه النتيجة تصنيف آلي للنمط الصوتي وليست تشخيصًا مؤكدًا لعطل ميكانيكي."
            )

            st.divider()

            c1, c2, c3 = st.columns(3)

            c1.metric("الجهاز", device)
            c2.metric("مدة التسجيل", f"{duration:.2f} ثانية")
            c3.metric("معدل العينات", f"{sr:,} Hz")

            st.metric(
                "درجة الشذوذ",
                f"{anomaly_score:.4f}",
                help="كلما ارتفعت الدرجة زاد ابتعاد الصوت عن النمط الطبيعي الذي تعلمه النموذج. الصفر هو حد القرار."
            )

            # Waveform
            st.subheader("تحليل الموجة الصوتية")

            time_axis = np.arange(len(audio)) / sr

            fig, ax = plt.subplots(figsize=(11, 3))
            ax.plot(time_axis, audio, linewidth=0.5)
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Amplitude")
            ax.set_title("Audio Waveform")
            ax.grid(alpha=0.2)

            st.pyplot(fig)
            plt.close(fig)

            # MFCC visualization
            st.subheader("الخصائص الصوتية MFCC")

            mfcc = librosa.feature.mfcc(
                y=audio,
                sr=sr,
                n_mfcc=13
            )

            fig2, ax2 = plt.subplots(figsize=(11, 4))

            image = librosa.display.specshow(
                mfcc,
                x_axis="time",
                sr=sr,
                ax=ax2
            )

            ax2.set_title("MFCC Features")
            fig2.colorbar(image, ax=ax2)

            st.pyplot(fig2)
            plt.close(fig2)

            st.info(
                f"تم تحليل التسجيل باستخدام نموذج الجهاز {device} "
                "وخصائص MFCC وعددها 26."
            )

        except Exception as e:
            st.error(f"حدث خطأ أثناء التحليل: {e}")

else:
    st.info("ارفع ملف WAV للبدء في تحليل الصوت.")

st.divider()

st.markdown(
    "<div style='text-align:center;color:gray;'>"
    "WATEEN AI | Industrial Sound Anomaly Detection"
    "<br>وتين - نسمع ما لا يُرى"
    "</div>",
    unsafe_allow_html=True
)
