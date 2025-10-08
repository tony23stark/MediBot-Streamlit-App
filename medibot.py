import os
import streamlit as st
from dotenv import load_dotenv

# --- Imports ---
# Cleaned up imports into a single, organized block.
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS

# --- Load Environment Variables ---
# This ensures the HF_TOKEN is loaded from your .env file at the start.
load_dotenv()

# --- App Configuration & Constants ---
st.set_page_config(page_title="MediBot", page_icon="⚕️", layout="centered")

DB_FAISS_PATH = "vectorstore/db_faiss"
HUGGING_FACE_REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3"
HF_TOKEN = os.getenv("HF_TOKEN")

CUSTOM_PROMPT_TEMPLATE = """Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}
Question: {question}

Helpful Answer:"""

# --- Caching Functions for Performance ---
# Caching the vector store loading.
@st.cache_resource
def get_vectorstore():
    """Loads the FAISS vector store from the local path."""
    if not os.path.exists(DB_FAISS_PATH):
        st.error(f"Vector store not found at path: {DB_FAISS_PATH}")
        return None
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db

# Caching the LLM loading for significant speed improvement.
@st.cache_resource
def load_llm():
    """Loads the Hugging Face model and wraps it for chat."""
    if not HF_TOKEN:
        st.error("Hugging Face API token is not set. Please check your .env file.")
        return None
    endpoint = HuggingFaceEndpoint(
        repo_id=HUGGING_FACE_REPO_ID,
        huggingfacehub_api_token=HF_TOKEN,
        temperature=0.5,
        max_new_tokens=512
    )
    llm = ChatHuggingFace(llm=endpoint)
    return llm

# Caching the retrieval chain creation.
@st.cache_resource
def load_qa_chain(_vectorstore, _llm):
    """Creates and returns the QA retrieval chain."""
    prompt = PromptTemplate(template=CUSTOM_PROMPT_TEMPLATE, input_variables=["context", "question"])
    qa_chain = RetrievalQA.from_chain_type(
        llm=_llm,
        chain_type="stuff",
        retriever=_vectorstore.as_retriever(search_kwargs={"k": 3}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    return qa_chain

# --- Main Streamlit App Logic ---
def main():
    st.title("⚕️ Ask MediBot")
    st.markdown("Your personal assistant for health and medicine questions, powered by local data.")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Load the components once and handle potential loading errors
    vectorstore = get_vectorstore()
    llm = load_llm()
    
    # *** THIS IS THE MAIN LOGIC FIX ***
    # We proceed only if BOTH the vectorstore AND the llm loaded successfully.
    if vectorstore and llm:
        qa_chain = load_qa_chain(vectorstore, llm)

        # React to user input
        if prompt := st.chat_input("Ask a question, e.g., 'What are the symptoms of diabetes?'"):
            # Display user message
            st.chat_message("user").markdown(prompt)
            st.session_state.messages.append({"role": "user", "content": prompt})

            with st.spinner("MediBot is thinking..."):
                try:
                    # The chain is now invoked correctly in the right place
                    response = qa_chain.invoke({'query': prompt})
                    result = response['result']
                    
                    # Display assistant response
                    with st.chat_message("assistant"):
                        st.markdown(result)
                        with st.expander("View Sources"):
                            # Nicely format the source documents
                            for i, doc in enumerate(response.get("source_documents", [])):
                                st.info(f"**Source {i+1}:**\n\n{doc.page_content}")

                    # Add assistant response to chat history
                    st.session_state.messages.append({"role": "assistant", "content": result})

                except Exception as e:
                    st.error(f"An error occurred while generating the response: {str(e)}")
    else:
        st.warning("The chatbot is not available due to a configuration issue. Please check the logs.")

if __name__ == "__main__":
    main()

# to run this code,
# just write in your terminal:
# streamlit run medibot.py