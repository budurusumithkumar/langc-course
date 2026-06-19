from langchain_ollama.embeddings import OllamaEmbeddings


from dotenv import load_dotenv
import numpy as np

load_dotenv()

embeddings_model = OllamaEmbeddings(model="nomic-embed-text")
text = "This is a test document for generating embeddings."
#embedding_vector = embeddings.embed_query(text)
#print(len(embedding_vector))

def embedding_cache():
    from langchain_classic.embeddings.cache import CacheBackedEmbeddings
    from langchain_classic.storage import LocalFileStore
    import tempfile

    with tempfile.TemporaryDirectory() as temp_dir:
        storage = LocalFileStore(root_path = temp_dir)

        cached_embeddings = CacheBackedEmbeddings.from_bytes_store(
            underlying_embeddings=embeddings_model,
            document_embedding_cache=storage,
            namespace="excercise"
        )
        vector1 = cached_embeddings.embed_documents([text])
        vector2 = cached_embeddings.embed_documents([text])
        print(f"Same vectors:{np.allclose(vector1[0], vector2[0])}")

if __name__ == "__main__" :
    embedding_cache()
