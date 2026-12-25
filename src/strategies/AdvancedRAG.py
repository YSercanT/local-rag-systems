from .NaiveRAG import NaiveRAG
from sentence_transformers import CrossEncoder
class AdvancedRAG(NaiveRAG):
    def __init__(self, vector_store, llm, initial_k=50, final_k=6):
        #Super ile üst sınıfa gidiyoruz
        super().__init__(vector_store, llm)
        self.initial_k = initial_k  # Geniş tarama sayısı
        self.final_k = final_k      # LLM'e gidecek en kaliteli parça sayısı
        #Yeni Model ekleme
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    def retrieve(self, query):
        # Ağı geniş atıyoruz (K=15) - Bu hala Bi-Encoder (Hızlı ama kaba)
        initial_results = self.vector_store.similarity_search(query, k=self.initial_k)
       
        # Re-Ranker için [Soru, Metin] çiftlerini hazırlıyoruz
        # Cross-Encoder her metni soruyla birebir kıyaslar
        pairs = [[query, doc.page_content] for doc in initial_results]
        scores = self.reranker.predict(pairs)

        #Dokümanları aldıkları puanlara göre sıralıyoruz
        # (Doküman, Skor) eşleşmesi yapıp skoru en yüksek olanı başa alıyoruz
        results_with_scores = sorted(
            zip(initial_results, scores), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        # Sadece en iyi final_k parçayı seçip döndürüyoruz
        # Artık LLM'e giden veri  en alakalı 3 veridir
        top_k= [doc.page_content for doc, score in results_with_scores[:self.final_k]]
        return top_k
    