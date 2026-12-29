import hashlib

from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredExcelLoader, CSVLoader, TextLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter

import config


def load_and_chunk_file(file_path, chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP):
    ext = file_path.split(".")[-1].lower()

    if ext == "pdf":
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        return text_splitter.split_documents(docs)

    elif ext == "docx":
        loader = Docx2txtLoader(file_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        return text_splitter.split_documents(docs)
    elif ext == "txt":
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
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
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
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

def chunk_id(doc):
    """Parçanın kaynağı ve içeriğinden sabit bir kimlik üretir.

    Aynı dosyanın aynı parçası her yüklemede aynı ID'yi alır. Chroma kayıt
    sırasında 'upsert' kullandığı için bu ID ile gelen parça yeni kayıt
    açmaz, mevcut kaydın üzerine yazılır. Böylece tekrar yükleme kopya üretmez.
    """
    source = str(doc.metadata.get("source", ""))
    page = str(doc.metadata.get("page", ""))
    key = f"{source}|{page}|{doc.page_content}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def save_chunks_to_vector_db(chunks, embeddings, collection_name, db_path=config.VECTOR_DB_DIR):
    # Aynı yükleme içindeki birebir aynı parçaları ayıkla
    # (Chroma tek bir istekte aynı ID'nin iki kez gelmesine izin vermez)
    unique = {}
    for doc in chunks:
        unique.setdefault(chunk_id(doc), doc)

    # Database Oluşturma ve kayıt işlemi
    vector_db = Chroma.from_documents(
        documents=list(unique.values()),
        ids=list(unique.keys()),
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=db_path,
    )
    return vector_db
