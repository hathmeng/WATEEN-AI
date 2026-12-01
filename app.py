import streamlit as st
import numpy as np
import pandas as pd
import librosa
import librosa.display
import soundfile as sf
import joblib
import matplotlib.pyplot as plt
from io import BytesIO
from pathlib import Path

st.set_page_config(page_title="WATEEN AI | وتين", page_icon="🎧", layout="wide")

st.markdown("""
<style>
.stApp {direction: rtl;}
.main-title {text-align:center;font-size:42px;font-weight:800;color:#00B8D9;}
.subtitle {text-align:center;color:#9CA3AF;font-size:17px;margin-bottom:30px;}
.result {padding:22px;border-radius:15px;text-align:center;font-size:25px;font-weight:bold;margin-top:15px;}
.normal {background-color:#123D32;color:#6EE7B7;}
.anomaly {background-color:#4A2028;color:#FCA5A5;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">وتين | WATEEN AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">الذكاء الاصطناعي للاستماع إلى الآلات واكتشاف الأنماط الصوتية غير المعتادة</div>', unsafe_allow_html=True)
st.divider()


def extract_features(audio, sr):
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) == 0:
        raise ValueError("التسجيل الصوتي فارغ.")

    rms = librosa.feature.rms(y=audio)[0]
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y=audio)[0]
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)

    features = {}
    for name, values in [
        ("rms", rms), ("centroid", centroid),
        ("bandwidth", bandwidth), ("zcr", zcr),
        ("rolloff", rolloff)
    ]:
        features[f"{name}_mean"] = np.mean(values)
        features[f"{name}_std"] = np.std(values)

    for i in range(13):
        features[f"mfcc_{i+1}_mean"] = np.mean(mfcc[i])
        features[f"mfcc_{i+1}_std"] = np.std(mfcc[i])

    return features


st.subheader("جرّب بنفسك")
st.write("اختر المضخة واستمع إلى أحد التسجيلات، ثم ابدأ الفحص.")

col1, col2 = st.columns(2)

with col1:
    device = st.selectbox(
        "اختر المضخة الصناعية",
        ["00", "02", "04", "06"],
        format_func=lambda x: f"المضخة الصناعية {x}"
    )

with col2:
    mode = st.radio(
        "طريقة اختيار الصوت",
        ["تسجيلات وتين الجاهزة", "رفع تسجيل صوتي"],
        horizontal=True
    )

audio_bytes = None
actual_label = None
sample_name = None

if mode == "تسجيلات وتين الجاهزة":
    sample_choice = st.selectbox(
        "اختر التسجيل",
        ["التسجيل الأول", "التسجيل الثاني"]
    )

    sample_number = "sample_1.wav" if sample_choice == "التسجيل الأول" else "sample_2.wav"
    sample_path = Path("demo_audio") / f"pump_{device}" / sample_number

    if sample_path.exists():
        audio_bytes = sample_path.read_bytes()
        st.audio(audio_bytes, format="audio/wav")
        st.caption("التصنيف الأصلي للتسجيل غير معروض قبل الفحص.")
    else:
        st.error("لم يتم العثور على التسجيل المختار.")

else:
    uploaded_file = st.file_uploader("ارفع تسجيل WAV", type=["wav"])
    if uploaded_file is not None:
        audio_bytes = uploaded_file.getvalue()
        st.audio(audio_bytes, format="audio/wav")

if audio_bytes is not None:
    if st.button("ابدأ فحص الصوت", type="primary", use_container_width=True):
        model_path = Path(f"models/pump_{device}.joblib")

        if not model_path.exists():
            st.error("لم يتم العثور على نموذج هذه المضخة.")
            st.stop()

        try:
            audio, sr = sf.read(BytesIO(audio_bytes), dtype="float32")

            if audio.ndim > 1:
                audio = audio.mean(axis=1)

            duration = len(audio) / sr

            if duration < 1:
                st.error("التسجيل قصير جدًا.")
                st.stop()

            features = extract_features(audio, sr)
            saved = joblib.load(model_path)
            feature_cols = saved["feature_cols"]

            X = pd.DataFrame(
                [[features[c] for c in feature_cols]],
                columns=feature_cols
            )
            X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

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

            c1, c2, c3 = st.columns(3)
            c1.metric("المضخة", device)
            c2.metric("مدة التسجيل", f"{duration:.2f} ثانية")
            c3.metric("معدل العينات", f"{sr:,} Hz")

            st.metric("درجة الشذوذ", f"{anomaly_score:.4f}")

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

            st.subheader("الخصائص الصوتية MFCC")
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            fig2, ax2 = plt.subplots(figsize=(11, 4))
            image = librosa.display.specshow(
                mfcc, x_axis="time", sr=sr, ax=ax2
            )
            ax2.set_title("MFCC Features")
            fig2.colorbar(image, ax=ax2)
            st.pyplot(fig2)
            plt.close(fig2)

            st.info(
                f"تم تحليل التسجيل باستخدام نموذج المضخة {device} "
                "وخصائص MFCC وعددها 26."
            )

            if mode == "تسجيلات وتين الجاهزة":
                st.caption(
                    f"التصنيف الأصلي المسجل في بيانات الاختبار: "
                    f"{'طبيعي' if sample_number == 'sample_1.wav' else 'غير طبيعي'}"
                )

        except Exception as e:
            st.error(f"حدث خطأ أثناء التحليل: {e}")

else:
    st.info("اختر تسجيلًا جاهزًا أو ارفع ملف WAV للبدء.")

st.divider()
st.markdown(
    "<div style='text-align:center;color:gray;'>"
    "WATEEN AI | Industrial Sound Anomaly Detection"
    "<br>وتين - نسمع ما لا يُرى"
    "</div>",
    unsafe_allow_html=True
)
