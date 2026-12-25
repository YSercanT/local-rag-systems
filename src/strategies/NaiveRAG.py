from .base_rag import BaseRAG

class NaiveRAG(BaseRAG):
    def retrieve(self, query):
        results = self.vector_store.similarity_search(query, k=6)
        return [doc.page_content for doc in results]

    def generate(self, query: str, context: list):
        context_text = "\n\n---\n\n".join(context)

        prompt = f"""Sen Türkçe cevap veren bir asistansın. Cevabını MUTLAKA Türkçe yaz.
Aşağıdaki belge parçalarını kullanarak soruyu yanıtla.
Belgede yeterli bilgi varsa detaylı açıkla. Bilgi yoksa sadece "Belgede bu bilgi yok" de.
Aynı cümleyi asla tekrar etme.

BAĞLAM:
{context_text}

SORU:
{query}

TÜRKÇE CEVAP:"""
        
        # 3. Ollama üzerinden Llama-3'ü çağır
        # LangChain'de LLM'i çalıştırmak için .invoke() metodunu kullanıyoruz

        response = self.llm.invoke(prompt)
        return response
    