import streamlit as st
import os

from dotenv import load_dotenv
load_dotenv()

from utils import create_vectorstore
from utils import load_vectorstore
from utils import ask_question

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Document RAG Chatbot")

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)

if uploaded_file is not None:

    os.makedirs("uploads", exist_ok=True)

    pdf_path = os.path.join(
        "uploads",
        uploaded_file.name
    )

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner("Creating Vector Database..."):

        vector_store = create_vectorstore(pdf_path)

    st.success("Document Indexed Successfully!")

else:

    if os.path.exists("chroma_db"):
        vector_store = load_vectorstore()
    else:
        vector_store = None

question = st.text_input(
    "Ask your question"
)

if st.button("Ask"):

    if vector_store is None:

        st.warning("Please upload a document first.")

    else:

        with st.spinner("Thinking..."):

            answer = ask_question(
                vector_store,
                question
            )

        st.markdown("### Answer")

        st.write(answer)