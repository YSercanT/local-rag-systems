"""Projenin tüm ayarları tek yerde.

Gizli bilgiler (API anahtarları) koda yazılmaz, .env dosyasından okunur.
Örnek için .env.example dosyasına bakın.
"""
import os
import re

from dotenv import load_dotenv

load_dotenv()

# Unstructured kütüphanesinin her Excel yüklemesinde bastığı reklam mesajını kapat
os.environ.setdefault("UNSTRUCTURED_DISABLE_NOTICE", "1")

# --- LLM'ler ---------------------------------------------------------------
# Arayüzde görünen ad -> (sağlayıcı, model kimliği)
# Bulut modellerinin kimlikleri sağlayıcılar tarafından zamanla değiştirilebilir;
# bu yüzden .env üzerinden değiştirilebilirler.
LLM_MODELS = {
    "Llama 3 8B (Ollama, lokal)": ("ollama", "llama3"),
    "Qwen3 8B (Ollama, lokal)": ("ollama", "qwen3:8b"),
    "Groq (bulut)": ("groq", os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")),
    "Nemotron 3.5 Lightning (OpenRouter, bulut)": (
        "openrouter",
        os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free"),
    ),
}
DEFAULT_LLM = "Qwen3 8B (Ollama, lokal)"
LLM_TEMPERATURE = 0.1

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# --- Embedding modelleri ---------------------------------------------------
EMBEDDING_MODELS = {
    "MiniLM çok dilli (hızlı, 384 boyut)": "paraphrase-multilingual-MiniLM-L12-v2",
    "BGE-M3 (kaliteli, 1024 boyut)": "BAAI/bge-m3",
}
DEFAULT_EMBEDDING = "BGE-M3 (kaliteli, 1024 boyut)"

# --- Bölme (chunking) ve arama ---------------------------------------------
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 6

# --- Yollar ----------------------------------------------------------------
DATA_DIR = "data"
VECTOR_DB_DIR = "./vector_db"


def collection_name_for(embedding_model: str) -> str:
    """Her embedding modeli için ayrı bir Chroma koleksiyonu adı üretir.

    Modeller farklı boyutta vektör üretir (384 / 1024). Aynı koleksiyona
    karışık boyutta vektör yazılamaz, bu yüzden her model kendi koleksiyonunu kullanır.
    """
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", embedding_model).strip("-").lower()
    return f"docs-{slug}"
