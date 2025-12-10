"""
Embeddings manager for creating and managing embeddings with HuggingFace models.
Handles ChromaDB vector store operations.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document

from .utils.config import app_config
from .utils.logger import get_logger, Timer

logger = get_logger(__name__)


@dataclass
class EmbeddingStats:
    """Statistics about embeddings and vector store."""
    total_documents: int
    collection_size: int
    embedding_dimension: int
    collection_name: str
    persist_directory: str


class EmbeddingsManager:
    """
    Manages embeddings creation, storage, and retrieval using HuggingFace models and ChromaDB.
    """
    
    def __init__(self, config=None):
        """
        Initialize the embeddings manager.
        
        Args:
            config: VectorStoreConfig object (uses default if None)
        """
        self.config = config or app_config.vector_store_config
        self.embeddings_model = None
        self.vector_store = None
        
        # Ensure persist directory exists
        os.makedirs(self.config.persist_directory, exist_ok=True)
        
    def initialize_embeddings(self) -> HuggingFaceEmbeddings:
        """
        Initialize the HuggingFace embeddings model.
        
        Returns:
            Initialized HuggingFaceEmbeddings instance
        """
        with Timer("Embeddings model initialization"):
            try:
                logger.info(f"Loading embeddings model: {app_config.embedding_config.model_name}")
                
                self.embeddings_model = HuggingFaceEmbeddings(
                    model_name=app_config.embedding_config.model_name,
                    model_kwargs=app_config.embedding_config.model_kwargs,
                    encode_kwargs=app_config.embedding_config.encode_kwargs
                )
                
                # Test the embeddings model
                test_text = "Hello, world!"
                test_embedding = self.embeddings_model.embed_query(test_text)
                logger.info(f"Embeddings model loaded successfully. Dimension: {len(test_embedding)}")
                
                return self.embeddings_model
                
            except Exception as e:
                logger.error(f"Failed to load embeddings model: {e}")
                raise
    
    def create_vector_store(self, documents: List[Document]) -> Chroma:
        """
        Create a new vector store from documents.
        
        Args:
            documents: List of LangChain Document objects
        
        Returns:
            Chroma vector store instance
        """
        with Timer("Vector store creation"):
            if self.embeddings_model is None:
                self.initialize_embeddings()
            
            logger.info(f"Creating vector store with {len(documents)} documents")
            logger.info(f"Collection name: {self.config.collection_name}")
            logger.info(f"Persist directory: {self.config.persist_directory}")
            
            try:
                # Create Chroma vector store
                self.vector_store = Chroma.from_documents(
                    documents=documents,
                    embedding=self.embeddings_model,
                    persist_directory=self.config.persist_directory,
                    collection_name=self.config.collection_name,
                    collection_metadata={"hnsw:space": "cosine"}  # Cosine similarity
                )
                
                # Persist to disk
                self.vector_store.persist()
                
                stats = self.get_stats()
                logger.info(f"Vector store created successfully: {stats}")
                
                return self.vector_store
                
            except Exception as e:
                logger.error(f"Failed to create vector store: {e}")
                raise
    
    def load_existing_vector_store(self) -> Optional[Chroma]:
        """
        Load existing vector store from disk.
        
        Returns:
            Chroma vector store instance if exists, None otherwise
        """
        with Timer("Vector store loading"):
            # Check if vector store exists
            if not self._vector_store_exists():
                logger.info("No existing vector store found")
                return None
            
            if self.embeddings_model is None:
                self.initialize_embeddings()
            
            logger.info(f"Loading existing vector store from {self.config.persist_directory}")
            
            try:
                self.vector_store = Chroma(
                    persist_directory=self.config.persist_directory,
                    embedding_function=self.embeddings_model,
                    collection_name=self.config.collection_name
                )
                
                stats = self.get_stats()
                logger.info(f"Vector store loaded successfully: {stats}")
                
                return self.vector_store
                
            except Exception as e:
                logger.error(f"Failed to load vector store: {e}")
                return None
    
    def _vector_store_exists(self) -> bool:
        """Check if vector store exists on disk."""
        persist_path = Path(self.config.persist_directory)
        
        # Check if directory exists and has files
        if not persist_path.exists():
            return False
        
        # Check for ChromaDB files
        chroma_files = list(persist_path.glob("*.parquet"))
        if chroma_files:
            return True
        
        # Also check for collection metadata
        import glob
        collection_files = glob.glob(f"{self.config.persist_directory}/chroma.sqlite*")
        return len(collection_files) > 0
    
    def get_or_create_vector_store(self, documents: Optional[List[Document]] = None) -> Chroma:
        """
        Get existing vector store or create new one.
        
        Args:
            documents: Documents to create store with if needed
        
        Returns:
            Chroma vector store instance
        """
        # Try to load existing
        vector_store = self.load_existing_vector_store()
        
        if vector_store is not None:
            self.vector_store = vector_store
            return vector_store
        
        # Create new if documents provided
        if documents is not None:
            return self.create_vector_store(documents)
        else:
            raise ValueError("No existing vector store found and no documents provided to create one")
    
    def similarity_search(
        self, 
        query: str, 
        k: Optional[int] = None
    ) -> List[Document]:
        """
        Perform similarity search on vector store.
        
        Args:
            query: Search query string
            k: Number of results to return (uses config if None)
        
        Returns:
            List of similar documents
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Call get_or_create_vector_store() first.")
        
        k = k or self.config.similarity_top_k
        
        with Timer(f"Similarity search (k={k})"):
            logger.debug(f"Searching for: {query}")
            
            results = self.vector_store.similarity_search(
                query=query,
                k=k
            )
            
            logger.debug(f"Found {len(results)} similar documents")
            
            # Log top result preview
            if results:
                first_result = results[0].page_content[:100] + "..." if len(results[0].page_content) > 100 else results[0].page_content
                logger.debug(f"Top result: {first_result}")
            
            return results
    
    def similarity_search_with_score(
        self, 
        query: str, 
        k: Optional[int] = None
    ) -> List[Tuple[Document, float]]:
        """
        Perform similarity search with relevance scores.
        
        Args:
            query: Search query string
            k: Number of results to return (uses config if None)
        
        Returns:
            List of (document, score) tuples
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized. Call get_or_create_vector_store() first.")
        
        k = k or self.config.similarity_top_k
        
        with Timer(f"Similarity search with scores (k={k})"):
            logger.debug(f"Searching with scores for: {query}")
            
            results = self.vector_store.similarity_search_with_score(
                query=query,
                k=k
            )
            
            logger.debug(f"Found {len(results)} similar documents with scores")
            
            # Log scores
            for i, (doc, score) in enumerate(results[:3]):
                preview = doc.page_content[:50] + "..." if len(doc.page_content) > 50 else doc.page_content
                logger.debug(f"Result {i+1}: Score={score:.4f}, Preview={preview}")
            
            return results
    
    def get_stats(self) -> EmbeddingStats:
        """
        Get statistics about the vector store.
        
        Returns:
            EmbeddingStats object
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized")
        
        try:
            # Get collection info
            client = chromadb.PersistentClient(
                path=self.config.persist_directory,
                settings=Settings(anonymized_telemetry=False)
            )
            
            collection = client.get_collection(self.config.collection_name)
            
            # Get embedding dimension from a sample
            if collection.count() > 0:
                sample = collection.peek(1)
                if sample['embeddings'] and len(sample['embeddings']) > 0:
                    embedding_dim = len(sample['embeddings'][0])
                else:
                    # Try to get from embeddings model
                    if self.embeddings_model:
                        test_embedding = self.embeddings_model.embed_query("test")
                        embedding_dim = len(test_embedding)
                    else:
                        embedding_dim = 384  # Default for all-MiniLM-L6-v2
            else:
                embedding_dim = 0
            
            stats = EmbeddingStats(
                total_documents=collection.count(),
                collection_size=collection.count(),
                embedding_dimension=embedding_dim,
                collection_name=self.config.collection_name,
                persist_directory=self.config.persist_directory
            )
            
            return stats
            
        except Exception as e:
            logger.warning(f"Could not get detailed stats: {e}")
            # Return basic stats
            return EmbeddingStats(
                total_documents=0,
                collection_size=0,
                embedding_dimension=0,
                collection_name=self.config.collection_name,
                persist_directory=self.config.persist_directory
            )
    
    def delete_vector_store(self) -> bool:
        """
        Delete the vector store from disk.
        
        Returns:
            True if successful, False otherwise
        """
        import shutil
        
        try:
            if os.path.exists(self.config.persist_directory):
                shutil.rmtree(self.config.persist_directory)
                logger.info(f"Deleted vector store: {self.config.persist_directory}")
                self.vector_store = None
                return True
            else:
                logger.warning("Vector store directory does not exist")
                return False
        except Exception as e:
            logger.error(f"Failed to delete vector store: {e}")
            return False
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Add documents to existing vector store.
        
        Args:
            documents: List of Document objects to add
        
        Returns:
            List of document IDs
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized")
        
        with Timer(f"Adding {len(documents)} documents"):
            logger.info(f"Adding {len(documents)} documents to vector store")
            
            try:
                doc_ids = self.vector_store.add_documents(documents)
                self.vector_store.persist()
                
                logger.info(f"Successfully added {len(doc_ids)} documents")
                return doc_ids
                
            except Exception as e:
                logger.error(f"Failed to add documents: {e}")
                raise
    
    def create_retriever(self, search_kwargs: Optional[Dict] = None):
        """
        Create a retriever from the vector store.
        
        Args:
            search_kwargs: Additional search parameters
        
        Returns:
            Vector store retriever
        """
        if self.vector_store is None:
            raise ValueError("Vector store not initialized")
        
        default_kwargs = {"k": self.config.similarity_top_k}
        if search_kwargs:
            default_kwargs.update(search_kwargs)
        
        return self.vector_store.as_retriever(search_kwargs=default_kwargs)


# Convenience functions
def get_embeddings_manager() -> EmbeddingsManager:
    """Get a configured embeddings manager instance."""
    return EmbeddingsManager()


def create_and_save_embeddings(documents: List[Document]) -> Chroma:
    """
    Convenience function to create and save embeddings.
    
    Args:
        documents: List of Document objects
    
    Returns:
        Chroma vector store
    """
    manager = EmbeddingsManager()
    return manager.create_vector_store(documents)


def load_vector_store() -> Optional[Chroma]:
    """
    Convenience function to load existing vector store.
    
    Returns:
        Chroma vector store if exists, None otherwise
    """
    manager = EmbeddingsManager()
    return manager.load_existing_vector_store()


if __name__ == "__main__":
    # Test the embeddings manager
    from document_processor import load_and_split_document
    
    print("Testing Embeddings Manager")
    print("=" * 50)
    
    try:
        # Initialize manager
        manager = EmbeddingsManager()
        
        # Test embeddings model
        embeddings = manager.initialize_embeddings()
        print(f"✓ Embeddings model initialized")
        
        # Test vector store operations
        if manager._vector_store_exists():
            print("✓ Vector store exists on disk")
            vector_store = manager.load_existing_vector_store()
            if vector_store:
                stats = manager.get_stats()
                print(f"✓ Vector store loaded: {stats.total_documents} documents")
        else:
            print("✗ No vector store found on disk")
            
            # Try creating one if we have documents
            try:
                documents = load_and_split_document()
                if documents:
                    vector_store = manager.create_vector_store(documents)
                    stats = manager.get_stats()
                    print(f"✓ Vector store created: {stats.total_documents} documents")
            except FileNotFoundError:
                print("ℹ No documents available to create vector store")
        
        # Test similarity search if vector store exists
        if manager.vector_store:
            print("\nTesting similarity search:")
            test_query = "What is constitutional morality?"
            results = manager.similarity_search(test_query, k=2)
            
            for i, doc in enumerate(results):
                print(f"Result {i+1}: {doc.page_content[:100]}...")
                print(f"  Metadata: {doc.metadata}")
                print()
        
        print("=" * 50)
        print("Embeddings manager test completed")
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()