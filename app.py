import streamlit as st
import os
import shutil
from langchain_ollama import OllamaLLM
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Modül içe aktarmaları
from src.data_ingestion import load_and_chunk_file, save_chunks_to_vector_db
from src.strategies.NaiveRAG import NaiveRAG
from src.strategies.AdvancedRAG import AdvancedRAG
from src.strategies.AgenticRAG import AgenticRAG
from src.strategies.GraphRAG import GraphRAG

# Sayfa Yapılandırması
st.set_page_config(page_title="Yerel RAG Sistemi", layout="wide")
st.title("Coklu Mimari Yerel RAG Paneli")

@st.cache_resource
def load_vector_db(_embeddings):
    return Chroma(persist_directory="./vector_db", embedding_function=_embeddings)

# LLM ve Embeddings
@st.cache_resource
def init_models():
    llm = OllamaLLM(model="llama3", temperature=0.1)
    embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
    return llm, embeddings

llm, embeddings = init_models()

# Sidebar Yapılandırması
with st.sidebar:
    st.header("Yapilandirma")

    selected_strategy = st.selectbox(
        "RAG Mimarisi Secin",
        ["Naive RAG", "Advanced RAG", "Agentic RAG", "Graph RAG"]
    )

    st.divider()
    os.makedirs("data", exist_ok=True)

    # Mevcut dosyalar
    existing_files = [f for f in os.listdir("data") if os.path.isfile(f"data/{f}")]
    selected_files = []

    if existing_files:
        st.subheader("Kayitli Belgeler")
        for f in existing_files:
            if st.checkbox(f, key=f"chk_{f}"):
                selected_files.append(f"data/{f}")

    # Yeni dosya yükleme
    st.subheader("Yeni Belge Yukle")
    uploaded_file = st.file_uploader("Belge Yukleyin", type=["pdf", "docx", "xlsx", "xls", "csv", "txt","md"])

    if uploaded_file:
        file_path = f"data/{uploaded_file.name}"
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        if file_path not in selected_files:
            selected_files.append(file_path)

    # Seçili dosyaları yükle
    if selected_files and st.button("Secili Belgeleri Yukle"):
        with st.spinner("Belgeler isleniyor..."):
            all_chunks = []
            all_page_contents = []
            loaded = 0
            for file_path in selected_files:
                try:
                    chunks = load_and_chunk_file(file_path)
                except ValueError as e:
                    st.warning(f"{os.path.basename(file_path)}: {e}")
                    continue

                if not chunks:
                    st.warning(f"{os.path.basename(file_path)}: dosya boş, atlandı")
                    continue

                all_chunks.extend(chunks)
                all_page_contents.extend([doc.page_content for doc in chunks])
                loaded += 1

            if not all_chunks:
                st.error("Yüklenecek içerik bulunamadı.")
            else:
                save_chunks_to_vector_db(all_chunks, embeddings)
                load_vector_db.clear()

                st.session_state["chunks"] = all_page_contents
                st.session_state["db_ready"] = True
                st.session_state.pop("graph_rag_engine", None)
                st.success(f"{loaded} belge yuklendi")

    st.divider()

    # Veritabanı sıfırlama butonu
    if st.button("Veritabanini Sifirla", type="secondary"):
        if os.path.exists("./vector_db"):
            shutil.rmtree("./vector_db")
        load_vector_db.clear()
        st.session_state.pop("db_ready", None)
        st.session_state.pop("chunks", None)
        st.session_state.pop("graph_rag_engine", None)
        st.session_state["messages"] = []
        st.success("Veritabani sifirlandi")

# Chat Hafızası
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Soru-Cevap Mantığı
if query := st.chat_input("Sorunuzu buraya yazin..."):
    if "db_ready" not in st.session_state:
        st.error("Lutfen once bir belge yukleyin.")
    else:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Islem yapiliyor..."):
                db = load_vector_db(embeddings)

                if selected_strategy == "Naive RAG":
                    rag_engine = NaiveRAG(vector_store=db, llm=llm)

                elif selected_strategy == "Advanced RAG":
                    rag_engine = AdvancedRAG(vector_store=db, llm=llm)

                elif selected_strategy == "Agentic RAG":
                    rag_engine = AgenticRAG(vector_store=db, llm=llm)

                elif selected_strategy == "Graph RAG":
                    if "graph_rag_engine" not in st.session_state:
                        engine = GraphRAG(vector_store=db, llm=llm)
                        engine.build_graph(st.session_state["chunks"])
                        st.session_state["graph_rag_engine"] = engine
                    rag_engine = st.session_state["graph_rag_engine"]

                response = rag_engine.run(query)

                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
