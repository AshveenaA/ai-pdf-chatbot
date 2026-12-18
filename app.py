import os

from typer import prompt
import streamlit as st
from google.genai import types
from pypdf import PdfReader
from google import genai

from sentence_transformers import SentenceTransformer
import faiss

from dotenv import  load_dotenv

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


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

embedding_model=load_embedding_model()

def create_chunk_embeddings(chunks,model):

    embeddings= model.encode_document(
                chunks,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
    return embeddings


def create_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    embeddings = embeddings.astype("float32")
    index.add(embeddings)
    return index

def retrieve_relevant_chunks(question, model, index, chunks, top_k=3):
    question_embedding = model.encode_query(
        question,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    question_embedding = question_embedding.astype("float32").reshape(1, -1)

    scores, indices = index.search(question_embedding, top_k)

    relevant_chunks = []
    for chunk_index in indices[0]:
        if chunk_index != -1:
            relevant_chunks.append(chunks[chunk_index])

    return relevant_chunks


def generate_answer(question, relevant_chunks,history, googleclient):

    if not relevant_chunks:
        return "I couldn't find relevant information in the PDF."

    context = "\n".join(relevant_chunks)

   
    contents = [
        types.Content(
            role="model" if message["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=message["content"])],
        )
        for message in history[-10:]
    ]

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(
                text=f"PDF context:\n{context}\n\nQuestion:\n{question}"
            )],
        )
    )

    system_prompt = """
    Answer using relevant information from either the PDF context or earlier conversation messages. User-provided facts are conversation information, not verified PDF content. If you rely on a fact the user shared, make that clear. If neither source supports an answer, say you don't know.
    """

    user_prompt = f"""
    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = googleclient.models.generate_content(
        model=GOOGLE_MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=500,
            temperature=0.2,
        ),
    )

    print("FULL RESPONSE:", response)

    if response.text:
        return response.text.strip()

    return "Gemini returned an empty response. Please try again."

st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="D",
    layout="wide",
)

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
GOOGLE_MODEL_NAME = os.getenv("GOOGLE_MODEL_NAME")

if not api_key:
    raise RuntimeError("GOOGLE_API_KEY is missing from the .env file.")

if not GOOGLE_MODEL_NAME:
    raise RuntimeError("GOOGLE_MODEL_NAME is missing from the .env file.")

google_client = genai.Client(api_key=api_key)


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None


st.title("RAG Document Chatbot")

st.write("Upload a PDF document and ask questions based on its content.")

uploaded_file = st.file_uploader(
    "Upload a PDF document",
    type=["pdf"]
)


if uploaded_file is not None:

    # Check whether a new PDF has been uploaded
    if st.session_state.uploaded_file != uploaded_file.name:
        st.session_state.messages = []
        st.session_state.uploaded_file = uploaded_file.name

    # Extract PDF text
    pdf_reader = PdfReader(uploaded_file)

    text = "\n".join(
        page.extract_text() or ""
        for page in pdf_reader.pages
    )

    if text.strip():

        st.success("PDF uploaded successfully!")

        # Split document into chunks
        chunks = split_text_into_chunks(text)

        st.write(f"Document has been split into {len(chunks)} chunks.")

        for index, chunk in enumerate(chunks, start=1):
            with st.expander(f"Chunk {index}"):
                st.write(chunk)

        # Create embeddings and FAISS index
        with st.spinner("Creating document embeddings..."):

            chunk_embeddings = create_chunk_embeddings(
                chunks,
                embedding_model
            )

            faiss_index = create_faiss_index(chunk_embeddings)

        st.success("Document embeddings created successfully!")

        # Display previous chat messages
        for message in st.session_state.messages:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Get user question
        question = st.chat_input("Ask a question about your PDF...")

        if question:

            # Display and save user message
            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            # Retrieve relevant chunks
            with st.spinner("Searching relevant information..."):

                relevant_chunks = retrieve_relevant_chunks(
                    question,
                    embedding_model,
                    faiss_index,
                    chunks
                )

            # Generate answer
            with st.chat_message("assistant"):

                with st.spinner("Generating answer..."):
                    history = st.session_state.messages[:-1]


                    answer = generate_answer(
                        question,
                        relevant_chunks,history,
                        google_client
                    )

                st.markdown(answer)

            # Save assistant response
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

    else:
        st.warning("No extractable text was found in this PDF.")

else:
    st.info("Please upload a PDF document to start chatting.")
