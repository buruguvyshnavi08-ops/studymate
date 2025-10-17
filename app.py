import streamlit as st
from backend.pdf_processor import extract_text_from_pdf
from backend.utils import chunk_text
from backend.embedder import build_faiss_index, load_faiss_index, search_similar
from backend.llm_answer import generate_answer
from backend.quiz_generator import generate_quiz, generate_fill_in_blanks
from backend.tts import text_to_speech
import os

st.set_page_config(page_title="StudyMate AI", layout="wide")
st.title("🎓 StudyMate AI – Your Smart Study Assistant")

st.sidebar.header("📂 Upload PDFs")
uploaded_files = st.sidebar.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    all_text = ""
    os.makedirs("data/uploads", exist_ok=True)
    for file in uploaded_files:
        save_path = os.path.join("data/uploads", file.name)
        with open(save_path, "wb") as f:
            f.write(file.getbuffer())
        all_text += extract_text_from_pdf(save_path)

    chunks = chunk_text(all_text)
    index = build_faiss_index(chunks)
    st.sidebar.success(f"✅ Processed {len(chunks)} chunks and built FAISS index.")

st.markdown("## 💬 Ask Questions")
question = st.text_input("Enter your question:")

col1, col2 = st.columns(2)
with col1:
    if st.button("Get Answer"):
        index, chunks = load_faiss_index()
        relevant_chunks = search_similar(question, index, chunks)
        context = "\n".join(relevant_chunks)
        answer = generate_answer(question, context)
        st.markdown("### 🧠 Answer:")
        st.write(answer)

        if st.checkbox("🔊 Listen to Answer"):
            audio_file = text_to_speech(answer)
            audio_bytes = open(audio_file, "rb").read()
            st.audio(audio_bytes, format="audio/mp3")

with col2:
    if st.button("Generate Quiz"):
        index, chunks = load_faiss_index()
        context = "\n".join(chunks[:5])  # limit to top 5 chunks for quiz
        quiz = generate_quiz(context)
        st.markdown("### 🧩 Quiz Questions:")
        st.write(quiz)

st.markdown("## ✏️ Generate Fill-in-the-Blanks")
if st.button("Generate Fill-in-Blanks"):
    index, chunks = load_faiss_index()
    context = "\n".join(chunks[:5])
    fib = generate_fill_in_blanks(context)
    st.markdown("### ✍️ Fill in the Blanks:")
    st.write(fib)
