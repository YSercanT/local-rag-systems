"""LLM ve embedding modellerini sağlayıcıdan bağımsız olarak oluşturur.

Stratejiler hangi sağlayıcının (Ollama, Groq, OpenRouter) kullanıldığını bilmez.
Hepsi aynı arayüzü görür: llm.invoke(prompt) -> str
"""
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr
import json
import urllib.request
import config

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_thinking(text: str) -> str:
    """Qwen3 gibi 'düşünen' modellerin <think>...</think> bloğunu cevaptan çıkarır."""
    return _THINK_BLOCK.sub("", text).strip()

def _installed_ollama_models() -> set[str]:
    """Bilgisayarda indirilmiş Ollama modellerinin adlarını döndürür."""
    url = config.OLLAMA_BASE_URL + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            data = json.load(response)
    except OSError:
        return set()          # Ollama kapalıysa: boş bir küme döndür

    names = set()
    for model in data["models"]:
        full_name = model["name"]            # örnek: "llama3:latest"
        names.add(full_name)
        names.add(full_name.split(":")[0])   # "llama3" halini de ekle
    return names

def available_llms() -> list[str]:
    """Kullanılabilir modelleri döndürür: bulut modelleri sadece API anahtarı varsa listelenir."""
    installed=_installed_ollama_models()
    names = []
    for name, (provider, model) in config.LLM_MODELS.items():
        if provider == "ollama" and model not in installed:
            continue
        if provider == "groq" and not config.GROQ_API_KEY:
            continue
        if provider == "openrouter" and not config.OPENROUTER_API_KEY:
            continue
        names.append(name)
    return names


def get_llm(name: str, temperature: float = config.LLM_TEMPERATURE):
    """Arayüzdeki model adından, invoke(prompt) ile düz metin döndüren bir LLM üretir."""
    provider, model = config.LLM_MODELS[name]

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        chat = ChatOllama(
            model=model,
            temperature=temperature,
            base_url=config.OLLAMA_BASE_URL,
            reasoning=False,  # Qwen3'ün düşünme modunu kapat: daha hızlı, daha kısa cevap
        )
    elif provider == "groq":
        from langchain_groq import ChatGroq

        chat = ChatGroq(model=model, temperature=temperature, api_key=SecretStr(config.GROQ_API_KEY or ""))
    elif provider == "openrouter":
        from langchain_openai import ChatOpenAI

        chat = ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=SecretStr(config.OPENROUTER_API_KEY or ""),
            base_url=config.OPENROUTER_BASE_URL,
        )
    else:
        raise ValueError(f"Bilinmeyen LLM sağlayıcısı: {provider}")

    # Sohbet modelleri mesaj nesnesi döndürür; StrOutputParser onu düz metne çevirir.
    # Böylece stratejiler hangi sağlayıcı olursa olsun hep str alır.
    return chat | StrOutputParser() | RunnableLambda(_strip_thinking)


def get_embeddings(name: str):
    """Arayüzdeki embedding adından bir embedding modeli üretir (GPU varsa GPU'da)."""
    import torch
    from langchain_huggingface import HuggingFaceEmbeddings

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODELS[name],
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )
