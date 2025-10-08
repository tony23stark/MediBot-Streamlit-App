# This is the new, correct line
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS



# step 1:- load raw PDF
DATA_PATH = "data/"
def load_pdf_files(data_path=DATA_PATH):
    loader = DirectoryLoader(data_path,
                             glob="*.pdf",
                             loader_cls=PyPDFLoader)
    documents = loader.load()
    return documents

documents = load_pdf_files(data_path=DATA_PATH)
# print("Length of PDF pages: ",len(documents))

#create chunks
def create_chunks(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,
                                                   chunk_overlap=50)
    text_chunks = text_splitter.split_documents(extracted_data)
    return text_chunks

text_chunks = create_chunks(documents)
# print("Length of text chunks: ",len(text_chunks))

#create vector Embeddings

def get_embedding_model():
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_model= HuggingFaceEmbeddings(model_name=model_name)
    return embedding_model

embedding_model = get_embedding_model()

#store embedding in FAISS
DB_FAISS_PATH ="vectorstore/db_faiss"
db= FAISS.from_documents(text_chunks,embedding_model)
db.save_local(DB_FAISS_PATH)