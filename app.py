import streamlit as st   # ✅ MUST BE FIRST

import os
import re
import tempfile
from collections import Counter
from PyPDF2 import PdfReader
from langdetect import detect, LangDetectException
from deep_translator import GoogleTranslator
from sentence_transformers import SentenceTransformer, util

# ================= LOAD MODEL =================
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

bert_model = load_model()

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="AI Resume Screening",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= CUSTOM CSS =================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #eef2ff, #f8fafc);
    font-family: 'Poppins', sans-serif;
}

/* HEADER */
.header {
    padding: 25px;
    border-radius: 18px;
    background: linear-gradient(90deg, #4f46e5, #3b82f6);
    color: white;
    text-align: center;
    font-size: 36px;
    font-weight: bold;
    box-shadow: 0 10px 30px rgba(0,0,0,0.1);
}

/* KPI */
.kpi {
    background: white;
    padding: 20px;
    border-radius: 16px;
    text-align: center;
    box-shadow: 0 6px 20px rgba(0,0,0,0.08);
}

.kpi-title {
    color: gray;
    font-size: 14px;
}

.kpi-value {
    font-size: 30px;
    font-weight: bold;
    color: #4f46e5;
}

/* CARD */
.card {
    background: white;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 15px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.08);
    border-left: 6px solid #4f46e5;
}

.green {color:#16a34a;}
.orange {color:#f59e0b;}
.red {color:#ef4444;}
</style>
""", unsafe_allow_html=True)

# ================= HEADER =================
st.markdown('<div class="header">🚀 AI Resume Screening Dashboard</div>', unsafe_allow_html=True)
st.caption("Smart multilingual ranking using BERT embeddings")
st.divider()

# ================= FUNCTIONS =================
def extract_contact_info(text):
    email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    return list(set(re.findall(email_pattern, text)))

def detect_language(text):
    try:
        sample = text[:500]
        if len(sample.strip()) < 10:
            return 'unknown'
        return detect(sample)
    except LangDetectException:
        return 'unknown'

def translate_to_english(text, source_lang):
    if source_lang in ['en', 'unknown']:
        return text
    try:
        return GoogleTranslator(source=source_lang, target='en').translate(text)
    except:
        return text

def extract_text_from_pdf(pdf_file):
    text = ""
    reader = PdfReader(pdf_file)
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + " "
    return text.strip()

def rank_resumes(job_description, resume_texts, resume_files):
    job_lang = detect_language(job_description)
    if job_lang not in ['en', 'unknown']:
        job_description = translate_to_english(job_description, job_lang)

    job_embedding = bert_model.encode(job_description, convert_to_tensor=True)

    similarities = []

    for i, text in enumerate(resume_texts):

        if not text.strip():
            similarities.append((resume_files[i], 0, 'unknown', []))
            continue

        lang = detect_language(text)
        emails = extract_contact_info(text)

        if lang not in ['en', 'unknown']:
            text = translate_to_english(text, lang)

        resume_embedding = bert_model.encode(text, convert_to_tensor=True)
        score = util.cos_sim(job_embedding, resume_embedding).item()

        similarities.append((resume_files[i], score, lang, emails))

    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities

# ================= SIDEBAR =================
st.sidebar.header("⚙️ Settings")

job_description = st.sidebar.text_area("📄 Job Description", height=200)

min_score_threshold = st.sidebar.slider(
    "🎯 Minimum Match Score (%)",
    0, 100, 0, step=5
)

uploaded_files = st.sidebar.file_uploader(
    "📂 Upload Resume PDFs",
    type="pdf",
    accept_multiple_files=True
)

# ================= PROCESS =================
if uploaded_files and job_description.strip():

    resume_texts = []
    resume_files = []

    with st.spinner("🚀 Processing resumes..."):
        progress_bar = st.progress(0)

        for i, uploaded_file in enumerate(uploaded_files):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.read())
                tmp_file.flush()

                text = extract_text_from_pdf(tmp_file.name)
                resume_texts.append(text)
                resume_files.append(uploaded_file.name)

            os.unlink(tmp_file.name)
            progress_bar.progress((i + 1) / len(uploaded_files))

    rankings = rank_resumes(job_description, resume_texts, resume_files)

    filtered_rankings = [
        (f, s, l, c)
        for f, s, l, c in rankings
        if s * 100 >= min_score_threshold
    ]

    st.subheader("📊 Candidate Insights")

    if filtered_rankings:

        total_resumes = len(filtered_rankings)
        strong_matches = len([1 for _, s, _, _ in filtered_rankings if s > 0.6])

        col1, col2 = st.columns(2)

        col1.markdown(f"""
        <div class="kpi">
            <div class="kpi-title">Total Resumes</div>
            <div class="kpi-value">{total_resumes}</div>
        </div>
        """, unsafe_allow_html=True)

        col2.markdown(f"""
        <div class="kpi">
            <div class="kpi-title">Strong Matches</div>
            <div class="kpi-value">{strong_matches}</div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        st.subheader("🏆 Ranked Candidates")

        for rank, (resume_file, score, language, emails) in enumerate(filtered_rankings, 1):

            if score > 0.6:
                status = "🟢 Strong Match"
                cls = "green"
            elif score > 0.3:
                status = "🟡 Moderate Match"
                cls = "orange"
            else:
                status = "🔴 Low Match"
                cls = "red"

            st.markdown(f"""
            <div class="card">
                <h4>#{rank} - {resume_file}</h4>
                <p><b>Language:</b> {language.upper()}</p>
                <p class="{cls}"><b>Score:</b> {score:.4f} ({status})</p>
            </div>
            """, unsafe_allow_html=True)

            st.progress(min(score, 1.0))

            if emails:
                st.write("📧 Emails:")
                for email in emails:
                    st.write(f"- {email}")
            else:
                st.write("No email found")

    else:
        st.warning("❌ No resumes match the selected threshold.")

else:
    st.info("👈 Enter job description & upload resumes from sidebar.")