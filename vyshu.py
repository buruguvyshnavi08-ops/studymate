import streamlit as st
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pandas as pd
import uuid
import genanki
import pdf2image
import random
import io
from transformers import AutoTokenizer, AutoModelForCausalLM, TextGenerationPipeline
import torch

# --- Configuration Fix ---
# 🩹 Fix for "Cannot copy out of meta tensor"
# Ensures embedding model runs safely on CPU (works everywhere)
torch.set_default_device("cpu")
EMBED_MODEL = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')

# --- Load Granite 3.3 2B Instruct model ---
MODEL_NAME = "ibm-granite/granite-3.3-2b-instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)
model.eval()

granite_pipe = TextGenerationPipeline(
    model=model,
    tokenizer=tokenizer,
    device=model.device.index if hasattr(model.device, "index") else -1
)

# --- Session State Initialization ---
if 'texts' not in st.session_state:
    st.session_state.texts = []
if 'vectors' not in st.session_state:
    st.session_state.vectors = None
if 'faiss_index' not in st.session_state:
    st.session_state.faiss_index = None
if 'pdf_path' not in st.session_state:
    st.session_state.pdf_path = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# --- Helper Functions ---
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text_by_page = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            text_by_page.append((page.number + 1, text))
    return text_by_page

def highlight_text_in_pdf(pdf_path, search_text, output_path="highlighted_output.pdf"):
    doc = fitz.open(pdf_path)
    found = False
    for page in doc:
        matches = page.search_for(search_text)
        for match in matches:
            highlight = page.add_highlight_annot(match)
            highlight.update()
            found = True
    if not found:
        raise ValueError("Search text not found in PDF.")
    doc.save(output_path)
    return output_path

def render_pdf_to_image(pdf_path, page_num=0):
    images = pdf2image.convert_from_path(pdf_path)
    return images[page_num]

def export_to_anki(flashcards, filename="study_deck.apkg"):
    model_anki = genanki.Model(
        1607392319,
        'StudyMateModel',
        fields=[{"name": "Question"}, {"name": "Answer"}],
        templates=[{
            "name": "Card 1",
            "qfmt": "{{Question}}",
            "afmt": "{{FrontSide}}<hr id='answer'>{{Answer}}"
        }]
    )
    deck = genanki.Deck(2059400110, "StudyMate Deck")
    for card in flashcards:
        note = genanki.Note(model=model_anki, fields=[card["question"], card["answer"]])
        deck.add_note(note)
    genanki.Package(deck).write_to_file(filename)
    return filename

def generate_quiz_question(text):
    prompt = f"""
Based on the following study content, create a multiple-choice question with 4 options (A to D), and clearly mark the correct answer.

Content:
{text}

Format:
Q: What is …?
A. Option A
B. Option B
C. Option C
D. Option D
Answer: B
"""
    res = granite_pipe(prompt, max_new_tokens=200, clean_up_tokenization_spaces=True)
    return res[0]["generated_text"]

def generate_matching_puzzle(text):
    prompt = f"""
From the content below, create a match-the-following puzzle with 5 pairs. Label the left side with A-E and the right side with 1-5.

Content:
{text}

Format:
A. Term 1 – 1. Definition A
B. Term 2 – 2. Definition B
C. Term 3 – 3. Definition C
D. Term 4 – 4. Definition D
E. Term 5 – 5. Definition E

Answer:
A-3, B-1, C-2, D-5, E-4
"""
    res = granite_pipe(prompt, max_new_tokens=200, clean_up_tokenization_spaces=True)
    return res[0]["generated_text"]

# --- Streamlit UI ---
st.title("📚 StudyMate with IBM Granite 3.3 2B Instruct")

uploaded_file = st.file_uploader("Upload your academic PDF", type=["pdf"])
if uploaded_file:
    st.session_state.pdf_path = f"temp_{uuid.uuid4()}.pdf"
    with open(st.session_state.pdf_path, "wb") as f:
        f.write(uploaded_file.read())
    st.success("✅ PDF uploaded successfully")

    st.session_state.texts = extract_text_from_pdf(st.session_state.pdf_path)
    if len(st.session_state.texts) == 0:
        st.warning("No extractable text found in PDF.")
    else:
        embeddings = EMBED_MODEL.encode([txt for _, txt in st.session_state.texts])
        st.session_state.vectors = np.array(embeddings).astype("float32")
        index = faiss.IndexFlatL2(st.session_state.vectors.shape[1])
        index.add(st.session_state.vectors)
        st.session_state.faiss_index = index
        st.success(f"Document indexed: {len(st.session_state.texts)} pages.")

st.subheader("Ask a Question")
query = st.text_input("Enter your question about the document:")

if query and st.button("Get Answer"):
    if st.session_state.faiss_index is None:
        st.warning("Upload and index a PDF first.")
    else:
        try:
            q_emb = EMBED_MODEL.encode([query]).astype("float32")
            D, I = st.session_state.faiss_index.search(q_emb, k=3)
            retrieved = [st.session_state.texts[i] for i in I[0]]
            context = "\n\n".join(f"(Page {pg}): {txt[:500]}" for pg, txt in retrieved)

            prompt = f"""
You are StudyMate, an academic tutor. Using only the content below, answer the question concisely and include a quote with page reference.

Context:
{context}

Question: {query}

Answer:
"""
            res = granite_pipe(prompt, max_new_tokens=200, clean_up_tokenization_spaces=True)
            answer = res[0]["generated_text"]
            st.markdown("### 📖 Answer")
            st.write(answer)

            flashcards = [{"question": query, "answer": answer}]
            csv_buf = io.StringIO()
            pd.DataFrame(flashcards).to_csv(csv_buf, index=False)
            st.download_button("📇 Download Flashcard CSV", csv_buf.getvalue(), "flashcards.csv", "text/csv")

            if st.button("🧪 Generate Quiz"):
                quiz = generate_quiz_question(retrieved[0][1])
                st.text_area("Quiz Question", quiz, height=250)

            if st.button("🧩 Generate Puzzle"):
                puzzle = generate_matching_puzzle(retrieved[0][1])
                st.text_area("Matching Puzzle", puzzle, height=300)

            if st.button("🎯 Memory Test"):
                card = random.choice(flashcards)
                st.markdown("### 🧠 Memory Test")
                st.write(f"**Q:** {card['question']}")
                if st.button("Show Answer", key="show_answer"):
                    st.success(f"**A:** {card['answer']}")

        except Exception as e:
            st.error(f"Error: {e}")
