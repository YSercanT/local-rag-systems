import streamlit as st
import os
from langchain_chroma import Chroma

import config

# Modül içe aktarmaları
from src.data_ingestion import load_and_chunk_file, save_chunks_to_vector_db
from src.llm import available_llms, get_embeddings, get_llm
from src.strategies.NaiveRAG import NaiveRAG
from src.strategies.AdvancedRAG import AdvancedRAG
from src.strategies.AgenticRAG import AgenticRAG
from src.strategies.GraphRAG import GraphRAG

# Sayfa Yapılandırması
st.set_page_config(page_title="Yerel RAG Sistemi", layout="wide")
st.title("Coklu Mimari Yerel RAG Paneli")


# Modeller her seçenek için bir kez yüklenir ve önbellekte tutulur
@st.cache_resource
def load_llm(name):
    return get_llm(name)


@st.cache_resource
def load_embeddings(name):
    return get_embeddings(name)


@st.cache_resource
def load_vector_db(embedding_name):
    model_id = config.EMBEDDING_MODELS[embedding_name]
    return Chroma(
        collection_name=config.collection_name_for(model_id),
        persist_directory=config.VECTOR_DB_DIR,
        embedding_function=load_embeddings(embedding_name),
    )


# Sidebar Yapılandırması
with st.sidebar:
    st.header("Yapilandirma")

    selected_strategy = st.selectbox(
        "RAG Mimarisi Secin",
        ["Naive RAG", "Advanced RAG", "Agentic RAG", "Graph RAG"]
    )

    llm_options = available_llms()
    if not llm_options:
        st.error("Kullanılabilir LLM yok. Ollama'yı başlatın veya .env dosyasına bir API anahtarı ekleyin.")
        st.stop()
    selected_llm = st.selectbox(
        "LLM", llm_options,
        index=llm_options.index(config.DEFAULT_LLM) if config.DEFAULT_LLM in llm_options else 0,
    )

    embedding_options = list(config.EMBEDDING_MODELS)
    selected_embedding = st.selectbox(
        "Embedding modeli", embedding_options,
        index=embedding_options.index(config.DEFAULT_EMBEDDING),
        help="Her embedding modelinin kendi veritabanı koleksiyonu vardır. "
             "Model değiştirince belgeleri yeniden yüklemeniz gerekir.",
    )

    llm = load_llm(selected_llm)
    embeddings = load_embeddings(selected_embedding)
    db = load_vector_db(selected_embedding)
    st.caption(f"Bu koleksiyonda {db._collection.count()} chunk var.")
    if "flash" in st.session_state:  # rerun'dan önceki işlemin sonucu
        st.success(st.session_state.pop("flash"))

    st.divider()
    os.makedirs(config.DATA_DIR, exist_ok=True)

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
                loaded += 1

            if not all_chunks:
                st.error("Yüklenecek içerik bulunamadı.")
            else:
                save_chunks_to_vector_db(
                    all_chunks, embeddings,
                    collection_name=config.collection_name_for(config.EMBEDDING_MODELS[selected_embedding]),
                )
                load_vector_db.clear()
                st.session_state.pop("graph_rag_engines", None)
                st.session_state["flash"] = f"{loaded} belge yuklendi"
                st.rerun()  # chunk sayısı ve veritabanı bağlantısı yenilensin

    st.divider()

    # Veritabanı sıfırlama butonu
    # Klasörü silmek yerine koleksiyonu Chroma'nın kendisine sildiriyoruz:
    # açık bir bağlantı varken klasörü silmek veritabanını bozabiliyor.
    if st.button("Veritabanini Sifirla", type="secondary"):
        db.delete_collection()
        load_vector_db.clear()
        st.session_state.pop("graph_rag_engines", None)
        st.session_state["messages"] = []
        st.session_state["flash"] = "Veritabani sifirlandi"
        st.rerun()

# Chat Hafızası
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Soru-Cevap Mantığı
if query := st.chat_input("Sorunuzu buraya yazin..."):
    # Durumu oturumdan değil veritabanının kendisinden okuyoruz:
    # uygulama yeniden başlasa da diskteki belgeler kullanılabilir kalır.
    if db._collection.count() == 0:
        st.error("Lutfen once bir belge yukleyin.")
    else:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Islem yapiliyor..."):
                if selected_strategy == "Naive RAG":
                    rag_engine = NaiveRAG(vector_store=db, llm=llm)

                elif selected_strategy == "Advanced RAG":
                    rag_engine = AdvancedRAG(vector_store=db, llm=llm)

                elif selected_strategy == "Agentic RAG":
                    rag_engine = AgenticRAG(vector_store=db, llm=llm)

                elif selected_strategy == "Graph RAG":
                    # Graf her (LLM, embedding) ikilisi için bir kez kurulur.
                    # Chunk'lar oturumdan değil veritabanından okunur.
                    engines = st.session_state.setdefault("graph_rag_engines", {})
                    key = (selected_llm, selected_embedding)
                    if key not in engines:
                        engine = GraphRAG(vector_store=db, llm=llm)
                        engine.build_graph(db.get(include=["documents"])["documents"])
                        engines[key] = engine
                    rag_engine = engines[key]

                response = rag_engine.run(query)

                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
