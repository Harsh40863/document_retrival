import os
import tempfile
import datetime
import numpy as np
import nltk
from datetime import datetime
from pdf2image import convert_from_path
import pytesseract
from PyPDF2 import PdfReader
from docx import Document as DocxDocument
from pptx import Presentation
from sklearn.cluster import KMeans
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# NLP + ML libraries
from nltk.tokenize import sent_tokenize
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

# Your custom modules (ensure these are in your PYTHONPATH or working directory)
from text_preprocessing.cleaner import clean_text
from embedding.embedder import get_embeddings
from search.vector_search import VectorSearchEngine
from summarization.summarizer import flan_summarize_with_query as summarize_text_with_query
from rag.rag_engine import generate_answer_with_rag

# ---------------------------
# Helper Functions for File Processing
# ---------------------------
def extract_text_from_file(file_path):
    """
    Extract text from different file types.
    """
    ext = file_path.lower().split('.')[-1]
    if ext == 'pdf':
        reader = PdfReader(file_path)
        text = ""
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text and page_text.strip():
                text += page_text + "\n"
            else:
                # Fall back to OCR if text extraction fails.
                try:
                    with tempfile.TemporaryDirectory() as tmpdir:
                        images = convert_from_path(file_path, first_page=i+1, last_page=i+1, output_folder=tmpdir)
                        for img in images:
                            ocr_text = pytesseract.image_to_string(img)
                            text += ocr_text + "\n"
                except Exception as e:
                    st.error(f"OCR failed for page {i+1}: {e}")
        return text.strip()
    elif ext == 'docx':
        doc = DocxDocument(file_path)
        return "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
    elif ext == 'pptx':
        prs = Presentation(file_path)
        text_runs = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text_runs.append(shape.text)
        return "\n".join(text_runs)
    elif ext == 'txt':
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    else:
        return ""

def get_documents_from_folder(folder_path):
    """
    Iterate over supported files in the folder and extract their text content.
    """
    supported_exts = [".pdf", ".docx", ".pptx", ".txt"]
    documents = []
    for i, filename in enumerate(os.listdir(folder_path)):
        if not any(filename.lower().endswith(ext) for ext in supported_exts):
            continue
        path = os.path.join(folder_path, filename)
        text = extract_text_from_file(path)
        # Skip documents with very little content.
        if len(text) < 100:
            continue
        doc_id = f"doc_{i:03}"
        metadata = {
            "author": "Unknown",
            "date": datetime.fromtimestamp(os.path.getmtime(path)).strftime('%Y-%m-%d')
        }
        documents.append({
            "doc_id": doc_id,
            "name": filename,
            "content": text,
            "metadata": metadata
        })
    return documents

# ---------------------------
# Custom UI and Page Configuration
# ---------------------------
st.set_page_config(page_title="SUMMARY.AI", layout="wide")

# Custom CSS to create a more "wireframe" or mock-up look
custom_css = """
<style>
    * {
        font-family: 'Courier New', Courier, monospace;
    }
    .css-18e3th9 { padding: 0 !important; }
    .css-1d391kg { background-color: #F8F8F8; border-right: 1px solid #ccc; }
    .history-heading { font-size: 1.5em; margin-top: 0px; margin-bottom: 0.5em; text-align: left; border-bottom: 2px solid #ccc; }
    .response-container { border: 2px solid #ccc; border-radius: 5px; padding: 1em; min-height: 300px; margin-bottom: 1em; }
    .footer-container { display: flex; align-items: center; justify-content: flex-start; gap: 10px; margin-top: 1em; }
    .button-style { background-color: #2B2B2B; color: white; padding: 0.5em 1em; text-transform: uppercase; border-radius: 5px; border: none; cursor: pointer; }
    .button-style:hover { background-color: #555; }
    .css-1c2dlow { border: 2px solid #ccc !important; margin-bottom: 10px; }
    .css-1outpf7 { background-color: #000000 !important; }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# ---------------------------
# Sidebar: File Upload and Settings
# ---------------------------
st.sidebar.header("📤 Upload Files")
# Define a folder path to save uploaded files (change as needed)
pdf_folder_path = os.path.join(os.getcwd(), "pdf_files")
os.makedirs(pdf_folder_path, exist_ok=True)

uploaded_files = st.sidebar.file_uploader(
    "Drop PDF/DOCX/PPTX/TXT files here",
    accept_multiple_files=True,
    type=["pdf", "docx", "pptx", "txt"]
)

if uploaded_files:
    for uploaded_file in uploaded_files:
        file_path = os.path.join(pdf_folder_path, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
    st.sidebar.success("✅ Files uploaded successfully! Refresh the page if necessary.")

# ---------------------------
# Load and Preprocess Documents
# ---------------------------
documents = get_documents_from_folder(pdf_folder_path)
if not documents:
    st.error("No valid documents found in the folder. Please upload files with sufficient content.")
    st.stop()

# Clean document texts and compute embeddings
doc_texts = [clean_text(doc["content"]) for doc in documents]
doc_embeddings = get_embeddings(doc_texts)

# Optional: perform clustering to group similar documents
n_clusters = min(len(documents), 3)
kmeans = KMeans(n_clusters=n_clusters, random_state=42).fit(doc_embeddings)
topic_labels = kmeans.labels_

# Build a vector search engine index for retrieval
search_engine = VectorSearchEngine(dimension=doc_embeddings.shape[1])
search_engine.build_index(doc_embeddings, doc_texts)

# ---------------------------
# Main Layout: Sidebar History & Main Content
# ---------------------------
col_sidebar, col_main = st.columns([1, 8])

# Left Sidebar: Recent Queries/History Panel
with col_sidebar:
    st.markdown("<div class='history-heading'>History</div>", unsafe_allow_html=True)
    if "prev_queries" not in st.session_state:
        st.session_state["prev_queries"] = []
    # Display the last five queries
    for i, prev_q in enumerate(reversed(st.session_state.prev_queries[-5:]), 1):
        st.markdown(f"{i}. {prev_q}")

# Main Content Area
with col_main:
    # Search bar and controls
    query = st.text_input("🔍 Enter your query:", "", placeholder="Type your search query here...")
    col_buttons = st.columns(3)
    with col_buttons[0]:
        search_button = st.button("🔎 Search")
    with col_buttons[1]:
        think_button = st.button("🧠 Think")
    with col_buttons[2]:
        st.button("🌐 Website", on_click=lambda: st.write("Website button clicked."))

    # ---------------------------
    # SEARCH MODE: Query-Focused Summarization with RAG
    # ---------------------------
    if query:
        st.session_state.prev_queries.append(query)
        clean_query = clean_text(query)
        query_embedding = get_embeddings([clean_query])

        st.subheader("🔍 Search Results (Query-Focused)")
        found_relevant = False
        relevant_results = []

        for idx, doc in enumerate(documents):
            # Tokenize into sentences
            sentences = sent_tokenize(doc["content"])
            if not sentences:
                continue

            sentence_embeddings = get_embeddings(sentences)
            sim_scores = np.dot(sentence_embeddings, query_embedding.T).flatten()
            best_score = np.max(sim_scores)
            best_idx = np.argmax(sim_scores)

            threshold = 0.35  # adjust similarity threshold as needed
            if best_score < threshold:
                continue

            found_relevant = True
            start = max(0, best_idx - 1)
            end = min(len(sentences), best_idx + 2)
            relevant_chunk = " ".join(sentences[start:end])

            # Generate a query-focused summary using RAG (or Flan-T5 based summarization)
            query_summary = generate_answer_with_rag(query, relevant_chunk, doc["name"])

            relevant_results.append({
                "doc": doc,
                "best_sentence": sentences[best_idx],
                "score": best_score,
                "relevant_chunk": relevant_chunk,
                "summary": query_summary
            })

            # Save latest summary and document name to session state for further “Think” analysis
            st.session_state["last_summary"] = query_summary
            st.session_state["last_docname"] = doc["name"]

        if not found_relevant:
            st.warning("🤷 No relevant documents found for your query.")
        else:
            # Sort the results by relevance score and display
            relevant_results = sorted(relevant_results, key=lambda x: x["score"], reverse=True)
            for result in relevant_results:
                doc = result["doc"]
                st.markdown(f"### 📄 {doc['name']}")
                st.markdown(f"*Best Matching Sentence:* {result['best_sentence']} (Score: {result['score']:.2f})")
                st.markdown(f"*Summary:* {result['summary']}")

    st.markdown("</div>", unsafe_allow_html=True)

    # ---------------------------
    # THINK MODE: Deep AI Insight Using Google Generative API (via LangChain)
    # ---------------------------
    if think_button:
        st.subheader("🧠 Deep AI Insight")
        summary = st.session_state.get("last_summary", "")
        docname = st.session_state.get("last_docname", "")
        if not summary or not docname:
            st.warning("Please run a search first to generate a summary.")
        else:
            try:
                # Import the Google Gen AI method dynamically (make sure the module exists)
                from rag.Google_Gen_AI import generate_answer_with_google
                refined_answer = generate_answer_with_google(query, summary, docname)
                st.markdown(refined_answer)
            except Exception as e:
                st.error(f"Error generating deep AI insight: {e}")

    # ---------------------------
    # Conversation Mode: Follow-Up Queries with LangChain Buffer Memory
    # ---------------------------
    if st.checkbox("Enter Conversation Mode"):
        st.subheader("Conversation Mode")
        memory_length = st.slider("Conversation Memory Length (Number of messages)", min_value=1, max_value=20, value=5, step=1)
        from langchain.memory import ConversationBufferMemory
        from langchain.chains import ConversationChain
        from langchain_google_genai.chat_models import ChatGoogleGenerativeAI

        memory = ConversationBufferMemory(return_messages=True)
        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-pro-001",
            temperature=0.8,
            google_api_key=GOOGLE_API_KEY
        )
        conversation_chain = ConversationChain(llm=llm, memory=memory)

        followup = st.text_input("Enter your follow-up question (or type 'done' to exit):")
        if st.button("Send Follow-Up"):
            if followup.lower() == "done":
                st.info("Ending conversation mode.")
            else:
                convo_answer = conversation_chain.run(followup)
                st.markdown(f"AI: {convo_answer}")

        st.subheader("Conversation History")
        messages = memory.chat_memory.messages
        for msg in messages[-memory_length:]:
            st.markdown(f"- *{msg.role.capitalize()}*: {msg.content}")

    st.info("TXT support, drag & drop, and more intelligent clustering are live! 🎉 More features coming soon!")
