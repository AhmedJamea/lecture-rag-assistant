from sentence_transformers import SentenceTransformer
class Encoder:
    def __init__(self,model_name,batch_size:int =32):
        self.model_name =model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name)

    def text_embedding(self,text:list[str]):
        embeddings = self.model.encode(
            text,
            batch_size=self.batch_size,
            normalize_embeddings=True
        )
        return embeddings.tolist()