import os
import logging
from typing import Any, Optional
import numpy as np
from datasets import DatasetDict
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
from chromadb.types import Collection
from dataset import preprocess_dataset, load_recipe_dataset 
from utils import create_embeddings, query_collection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("RAGPipeline")


class RAGPipeline:
    def __init__(
        self, 
        data_path: str = "gossminn/wikibooks-cookbook", 
        model_name: Optional[str] = None,
        db_path: Optional[str] = None
    ):
        self.dataset_path: str = data_path
        self.model_name: str = model_name or os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5")
        self.db_path: str = db_path or os.getenv("CHROMA_DB_PATH", "./data/chroma_db")
        
        self.dataset: Optional[DatasetDict] = None
        self.processed_dataset: list[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.collection: Optional[Collection] = None

        self.chroma_client = chromadb.PersistentClient(path=self.db_path)
        self.embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=self.model_name
        )

    def init_pipeline(self, force_reindex: bool = False) -> RAGPipeline:
        logger.info("Initializing RAG Pipeline...")
        
        self.collection = self.chroma_client.get_or_create_collection(
            name="recipe_collection",
            embedding_function=self.embedding_function
        )

        existing_count = self.collection.count()
        
        if existing_count > 0 and not force_reindex:
            logger.info(f"Vector database found on disk with {existing_count} entries. Skipping indexing.")
            return self

        if force_reindex:
            logger.warning("force_reindex=True flag passed. Rebuilding vector index...")

        self._load_and_preprocess_data()
        self._generate_embeddings()
        self._build_vector_store()
        
        logger.info("Pipeline successfully initialized and indexed.")
        return self

    def _load_and_preprocess_data(self) -> None:
        logger.info(f"Loading dataset from source: {self.dataset_path}")
        self.dataset = load_recipe_dataset()
        if self.dataset is None:
            raise RuntimeError("Database population aborted: Dataset failed to load.")
            
        self.processed_dataset = preprocess_dataset(self.dataset)
        logger.info(f"Successfully preprocessed {len(self.processed_dataset)} recipe documents.")

    def _generate_embeddings(self) -> None:
        if not self.processed_dataset:
            raise ValueError("No text documents found to embed.")
        
        logger.info(f"Loading embedding model '{self.model_name}' to compute vectors...")
        model = SentenceTransformer(self.model_name)
        self.embeddings = create_embeddings(model, self.processed_dataset)
        logger.info("Embeddings generation complete.")

    def _build_vector_store(self) -> None:
        if self.embeddings is None or self.collection is None:
            raise ValueError("Embeddings or Collection missing during vector store construction.")
            
        logger.info(f"Writing {len(self.processed_dataset)} records into ChromaDB...")
        
        if self.collection.count() > 0:
            self.chroma_client.delete_collection("recipe_collection")
            self.collection = self.chroma_client.get_or_create_collection(
                name="recipe_collection",
                embedding_function=self.embedding_function
            )

        self.collection.add(
            embeddings=self.embeddings.tolist(),
            documents=self.processed_dataset,
            ids=[str(i) for i in range(len(self.processed_dataset))]
        )
        logger.info("Vector database storage synchronized.")

    def search(self, query: str, topK: int = 2) -> Any:
        if self.collection is None:
            raise RuntimeError("Pipeline is uninitialized. Call init_pipeline() before executing queries.")
            
        logger.info(f"Executing vector query for: '{query}'")
        return query_collection(self.collection, query, topK)


if __name__ == "__main__":
    pipeline = RAGPipeline().init_pipeline()
    
   
    pipeline_duplicate = RAGPipeline().init_pipeline()
    
    results = pipeline_duplicate.search("Spicy tomato pasta", topK=2)
    print("\nSearch Results Target:", results)