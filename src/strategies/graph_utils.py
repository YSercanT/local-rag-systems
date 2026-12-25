import re

class GraphExtractor:
    def __init__(self, llm):
        self.llm = llm
        self.extraction_prompt = """
        Sana verilen metinden önemli varlıkları ve bu varlıklar arasındaki ilişkileri çıkar.
        Formatı kesinlikle bozma: [Varlık1] -> [İlişki] -> [Varlık2]
        Her ilişkiyi yeni bir satıra yaz.
        
        METİN: {text}
        """

    def extract_triplets(self, text: str):
        # 1. Llama-3'ten ham metni alıyoruz
        raw_response = self.llm.invoke(self.extraction_prompt.format(text=text))
        
        # 2. Ham metni ayrıştırıp liste haline getiriyoruz
        triplets = []
        
        # Satır satır okuyoruz (LLM bazen birden fazla ilişki bulur)
        lines = raw_response.content.split('\n') if hasattr(raw_response, 'content') else str(raw_response).split('\n')
        
        for line in lines:
            # Regex ile köşeli parantez içindekileri yakalıyoruz: [A] -> [B] -> [C]
            items = re.findall(r'\[(.*?)\]', line)
            
            if len(items) == 3:
                # (Varlık1, İlişki, Varlık2) şeklinde temizleyip ekliyoruz
                triplets.append(tuple(item.strip() for item in items))
                
        return triplets # Artık buradan temiz bir LİSTE dönüyor!