from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredExcelLoader, CSVLoader, TextLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter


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
    elif ext == "md":
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()

        # başlıklara göre böl
        md_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
            strip_headers=False)
        sections = md_splitter.split_text(docs[0].page_content)
        #split_text 'source' bilgisini kaybediyor, geri ekliyoruz
        for section in sections:
            section.metadata["source"] = file_path

        # 2. aşama: çok uzun bölümleri karakter bazında böl
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        return text_splitter.split_documents(sections)
    elif ext in ["xlsx", "xls"]:
        loader = UnstructuredExcelLoader(file_path)
        docs = loader.load()
        return docs  # satırları olduğu gibi döndürür

    elif ext == "csv":
        loader = CSVLoader(file_path)
        docs = loader.load()
        return docs  # her satır zaten bir Document sayılır
    raise ValueError(f"Desteklenmeyen dosya türü: .{ext}")

def save_chunks_to_vector_db(chunks, embeddings, db_path="./vector_db"):
    # Çevirici

    # Database Oluşturma ve kayıt işlemi
    vector_db =Chroma.from_documents(embedding = embeddings,
                                     documents= chunks,
                                     persist_directory=db_path)


    return vector_db
