import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss

def split_text_into_chunks(text, chunk_size=10, chunk_overlap=5):
    words = text.split()
    chunks = []
    step_size = chunk_size - chunk_overlap

    for start_index in range(0, len(words), step_size):
        end_index = min(start_index + chunk_size, len(words))
        chunk_words = words[start_index:end_index]
        chunk_text = " ".join(chunk_words)
        if chunk_text.strip():
            chunks.append(chunk_text)

    return chunks

def create_chunk_embeddings(chunks,model):

    embeddings= model.encode_document(
                chunks,
                convert_to_numpy-True,
                normalize_embeddings=True
            )
    return embeddings

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

embedding_model=load_embedding_model()


st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="D",
    layout="wide",
)

st.title("RAG Document Chatbot")

st.write("Upload a PDF document and ask questions based on its content.")

uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])


if uploaded_file:
    pdf_reader = PdfReader(uploaded_file)
    text = "\n".join(page.extract_text() or "" for page in pdf_reader.pages)
    st.write("Document content:")
    if text.strip():
        
        st.write(text)
        chunks = split_text_into_chunks(text)
        chunk_length=len(chunks)
        st.write(f"Document has been split into {chunk_length} chunks.")
        for index, chunk in enumerate(chunks, start=1):
            with st.expander(f"Chunk {index}"):
                st.write(chunk)

        with st.spinner("Creating document embeddings..."):
            chunk_embeddings = (
                create_chunk_embeddings (chunks,embedding_model)
            )

    else:
        st.warning("No extractable text was found in this PDF.")


