from .AdvancedRAG import AdvancedRAG

class AgenticRAG(AdvancedRAG):
    def __init__(self, vector_store, llm, initial_k=30, final_k=6):
        
        super().__init__(vector_store=vector_store,llm=llm,initial_k=initial_k, final_k=final_k)
        # Ajana Not verme görevini yapabilmesi için bir prompt
        self.grader_prompt="""
        Sen bir kalite kontrol uzmanısın. Sana verilen belge parçasının, kullanıcının sorusuna cevap verip vermediğini değerlendirmen gerekiyor.
        
        Sadece "EVET" veya "HAYIR" şeklinde cevap ver. 
        Eğer belge az da olsa alakalıysa "EVET" de. Tamamen alakasızsa "HAYIR" de.
        
        BELGE: {document}
        SORU: {query}
        NOT:
        """
    def grade_documents(self,query:str, documents: list):
        # Dökümanların kalitesini sorguladığımız agent fonksiyonu
        filtered_docs =[]
        for doc in documents:
            # Llama-3'ü bu dökümanı puanlaması için çağırıyoruz
            scoring_prompt = self.grader_prompt.format(document=doc, query=query)
            score = self.llm.invoke(scoring_prompt).strip().upper()
            if "EVET" in score or "YES" in score:

                    filtered_docs.append(doc)
            
        return filtered_docs
    
    def run(self,query: str):
        #Advanced RAG'den gelen 'retrieve' metodunu kullan (Re-ranker dahil)
        initial_docs = self.retrieve(query)

        # Grader ile belgeleri eleme işlemi
        refined_docs =self.grade_documents(query=query,documents=initial_docs)

        # Dökümanların hepsi alakassız ise refined docs boş ise dur.
        if not refined_docs:
             return "Üzgünüm, yüklediğiniz belgelerde bu soruya cevap verebilecek yeterli bilgi bulamadım."

        # Sadece elenmiş belgelerle cevap üret
        return self.generate(query,refined_docs)
        