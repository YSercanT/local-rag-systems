from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredExcelLoader, CSVLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

def load_and_chunk_file(file_path):
    ext = file_path.split(".")[-1].lower()

    if ext == "pdf":
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        return text_splitter.split_documents(docs)

    elif ext == "docx":
        loader = Docx2txtLoader(file_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        return text_splitter.split_documents(docs)
    elif ext == "txt":
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        return text_splitter.split_documents(docs)
    elif ext in ["xlsx", "xls"]:
        loader = UnstructuredExcelLoader(file_path)
        docs = loader.load()
        return docs  # satırları olduğu gibi döndürür

    elif ext == "csv":
        loader = CSVLoader(file_path)
        docs = loader.load()
        return docs  # her satır zaten bir Document sayılır
    
def save_chunks_to_vector_db(chunks, embeddings, db_path="./vector_db"):
    # Çevirici 
    
    # Database Oluşturma ve kayıt işlemi
    vector_db =Chroma.from_documents(embedding = embeddings,
                                     documents= chunks,
                                     persist_directory=db_path)
    

    return vector_db
