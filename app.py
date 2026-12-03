import streamlit as st

from src.pipeline import run_rag

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("PDF Question Answering Assistant")

st.write(
    "Ask questions based on your uploaded PDF documents."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Ask something about your PDFs...")

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching documents..."):

            result = run_rag(question)

        st.write(result["answer"])

        with st.expander("View retrieved sources"):

            for source in result["sources"]:

                st.write(
                    f"Document: {source['document']}"
                )

                st.write(
                    f"Page: {source['page']}"
                )

                st.write(source["content"])

                st.divider()

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"]
        })