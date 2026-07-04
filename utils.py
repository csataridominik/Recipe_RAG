
from sentence_transformers import SentenceTransformer
import numpy as np
import chromadb
from chromadb.types import Collection,Any
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

def create_embeddings(model: SentenceTransformer,
                      recipes: list[str]) -> np.ndarray:
    
    embeddings = model.encode(recipes)
    return embeddings


def get_or_create_chroma_db(embeddings:np.ndarray,
                     processed_dataset: list[str],
                     embedding_function: SentenceTransformerEmbeddingFunction)-> Collection:
    
    chroma_client = chromadb.PersistentClient(path="./data/chroma_db")

    collection = chroma_client.get_or_create_collection(name="recipe_collection",embedding_function=embedding_function)

    collection.add(
        embeddings=embeddings.tolist(),
        documents=processed_dataset,
        ids=[str(i) for i in range(len(processed_dataset))]
    )

    return collection

def query_collection(collection,query,n)-> Any:
    
    results = collection.query(
    query_texts=query,
    n_results=n
    )

    return results
