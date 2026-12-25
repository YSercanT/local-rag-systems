import networkx as nx
from .NaiveRAG import NaiveRAG
from .graph_utils import GraphExtractor 

class GraphRAG(NaiveRAG):
    def __init__(self, vector_store, llm):
        super().__init__(vector_store, llm)
        # 1. Bilgi grafını oluştur
        self.graph = nx.Graph()
        # 2. Yardımcı sınıfmızı (Extractor) içeri çek ve LLM'i ona pasla
        self.extractor = GraphExtractor(llm)

    def build_graph(self, documents: list):
        """PDF metinlerini okuyup grafı inşa eden ana motor"""
        for doc in documents:
            # Extractor'ın o güzel regexli fonksiyonunu çağırıyoruz
            # Buradan bize [('Varlık1', 'İlişki', 'Varlık2'), ...] listesi döner
            triplets = self.extractor.extract_triplets(doc)
            
            # Grafımıza ekliyoruz
            self._add_to_graph(triplets)

    def _add_to_graph(self, triplets: list):
        """Temizlenmiş üçlüleri NetworkX yapısına düğüm ve kenar olarak ekler"""
        for v1, iliski, v2 in triplets:
            # v1 ve v2 düğüm (node), aradaki çizgi ise kenar (edge) olur
            self.graph.add_edge(v1, v2, relation=iliski)

    def _extract_entities_from_query(self, query):
        """Sorgu içindeki anahtar kelimeleri Llama-3 ile hızlıca ayıklar"""
        prompt = f"Aşağıdaki sorudaki anahtar kavramları (hastalık, değer, kişi vb.) virgülle ayırarak yaz: {query}"
        response = self.llm.invoke(prompt)
        # Llama'dan gelen "Glikoz, Diyabet, Kan" gibi cevabı listeye çeviriyoruz
        entities = [e.strip() for e in str(response).split(',')]
        return entities

    def retrieve(self, query):
        """Graf üzerinde ilişkisel arama (Expansion) yapan fonksiyon"""
        # 1. Aşama: Standart Vektör Araması (NaiveRAG'den gelen)
        # Bu bize "konuyla ilgili olabilecek" döküman parçalarını getirir.
        initial_docs = super().retrieve(query)
        
        # 2. Aşama: Sorgudaki Varlıkları Bul
        query_entities = self._extract_entities_from_query(query)
        
        graph_facts = []
        # 3. Aşama: Graf Üzerinde Gezinti
        for entity in query_entities:
            if self.graph.has_node(entity):
                # Bu düğüme bağlı olan komşuları buluyoruz
                neighbors = list(self.graph.neighbors(entity))
                for neighbor in neighbors:
                    # Aradaki ilişkinin adını alıyoruz (relation)
                    relation = self.graph[entity][neighbor].get('relation', 'bağlantılıdır')
                    # Bu bilgiyi bir cümle (fact) haline getiriyoruz
                    fact = f"Graf Bilgisi: [{entity}] -> {relation} -> [{neighbor}]"
                    graph_facts.append(fact)
        
        # 4. Aşama: Vektör dökümanları ile Graf gerçeklerini birleştir
        # Artık LLM'in elinde hem döküman metinleri hem de net 'ilişki kuralları' olacak.
        return initial_docs + graph_facts