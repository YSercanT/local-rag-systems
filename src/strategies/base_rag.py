from abc import ABC, abstractmethod
from typing import List

class BaseRAG(ABC):
    def __init__(self, vector_store, llm):

        self.vector_store = vector_store #Vektor database
        self.llm = llm # LLM model

    @abstractmethod
    def retrieve(self, query: str) -> List[str]:
        """
        Kullanıcının sorusuna (query) en uygun bağlamı (doküman parçalarını) 
        veritabanından çekme mantığı.
        Zorunlu kılıyoruz: Her alt sınıf bu fonksiyonu kendi mantığıyla doldurmak ZORUNDA.
        """
        pass

    @abstractmethod
    def generate(self, query: str, context: List[str]) -> str:
        """
        Bulunan bağlamı ve soruyu LLM'e gönderip nihai cevabı üretme mantığı.
        """
        pass
    
    def run(self, query: str) -> str:
        """
        Ana akış: Arayüzden (Streamlit) sadece bu fonksiyon çağrılacak.
        Önce veriyi bulur, sonra cevabı üretir.
        """
        context = self.retrieve(query)
        return self.generate(query, context)