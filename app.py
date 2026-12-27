import streamlit as st
import numpy as np
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

# Page Configuration
st.set_page_config(page_title="Docs Q&A Bot - Jyoti Saiyam", page_icon="📄")
st.title("📄 Smart PDF Q&A Assistant (RAG System)")
st.caption("Developed by Jyoti Saiyam | Generative AI & LLMs Internship Project")

# Sidebar for API Key and PDF Upload
with st.sidebar:
    st.header("⚙️ Settings & Upload")
    api_key = st.secrets["GEMINI_API_KEY"]
    pdf_docs = st.file_uploader("Upload your PDF Document", type=["pdf"])
    process_btn = st.button("Process Document")

# 1. Extract text from PDF
def get_pdf_text(pdf_file):
    text = ""
    pdf_reader = PdfReader(pdf_file)
    for page in pdf_reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted
    return text

# 2. Split text into smaller chunks
def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return text_splitter.split_text(text)

# 3. Create Vector Embeddings
def create_embeddings(chunks, api_key):
    embeddings_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)
    vectors = embeddings_model.embed_documents(chunks)
    return np.array(vectors)

# 4. Find most relevant chunks using Cosine Similarity
def find_relevant_chunks(question, chunks, chunk_vectors, api_key, top_k=3):
    embeddings_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)
    q_vector = np.array(embeddings_model.embed_query(question))
    
    # Cosine Similarity calculation
    norms = np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q_vector)
    similarities = np.dot(chunk_vectors, q_vector) / (norms + 1e-10)
    
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return "\n\n".join([chunks[i] for i in top_indices])

# Store data in Session State
if "chunks" not in st.session_state:
    st.session_state.chunks = None
if "vectors" not in st.session_state:
    st.session_state.vectors = None

# Action on Process Document button click
if process_btn:
    if not api_key:
        st.sidebar.error("Please enter your Google Gemini API Key first!")
    elif not pdf_docs:
        st.sidebar.error("Please upload a PDF document first!")
    else:
        with st.spinner("Processing PDF document..."):
            raw_text = get_pdf_text(pdf_docs)
            chunks = get_text_chunks(raw_text)
            vectors = create_embeddings(chunks, api_key)
            st.session_state.chunks = chunks
            st.session_state.vectors = vectors
            st.sidebar.success("✅ PDF is ready! You can ask questions now.")

# Main screen input box for questions
user_question = st.text_input("Ask a question from the uploaded PDF:")

if user_question:
    if st.session_state.vectors is None:
        st.warning("⚠️ Please upload a PDF and click 'Process Document' in the sidebar first.")
    else:
        with st.spinner("Searching for the answer..."):
            context = find_relevant_chunks(user_question, st.session_state.chunks, st.session_state.vectors, api_key)
            prompt = f"""You are a helpful AI assistant. Answer the question based ONLY on the provided context below. If the answer is not in the context, say "This information is not available in the uploaded document."

Context:
{context}

Question: {user_question}
Answer:"""
            llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.2, google_api_key=api_key)
            response = llm.invoke([HumanMessage(content=prompt)])
            st.subheader("🤖 AI Answer:")
            answer = response.content
            if isinstance(answer, list):
                answer = "". join([part["text"] for part in answer if isinstance(part, dict) and "text" in part])
            st.werite(answer)
