"""
Configuration management for the Ambedkar RAG CLI system.
Handles environment variables, model configurations, and system settings.
"""

import os
from typing import Optional
from dataclasses import dataclass


@dataclass
class OllamaConfig:
    """Configuration for Ollama LLM."""
    model: str = "mistral:7b"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.1
    max_tokens: int = 512
    timeout: int = 60


@dataclass
class EmbeddingConfig:
    """Configuration for embeddings."""
    model_name: str = "all-MiniLM-L6-v2"
    model_kwargs: dict = None
    encode_kwargs: dict = None
    
    def __post_init__(self):
        if self.model_kwargs is None:
            self.model_kwargs = {'device': 'cpu'}
        if self.encode_kwargs is None:
            self.encode_kwargs = {'normalize_embeddings': True}


@dataclass
class VectorStoreConfig:
    """Configuration for ChromaDB vector store."""
    persist_directory: str = "./chroma_db"
    collection_name: str = "ambedkar_speech"
    similarity_top_k: int = 3


@dataclass
class TextProcessingConfig:
    """Configuration for text processing."""
    chunk_size: int = 500
    chunk_overlap: int = 50
    separators: list = None
    
    def __post_init__(self):
        if self.separators is None:
            self.separators = ["\n\n", "\n", ". ", " ", ""]


@dataclass
class AppConfig:
    """Main application configuration."""
    # Paths
    data_directory: str = "./data"
    speech_file: str = "speech.txt"
    
    # Components
    ollama_config: OllamaConfig = None
    embedding_config: EmbeddingConfig = None
    vector_store_config: VectorStoreConfig = None
    text_processing_config: TextProcessingConfig = None
    
    # RAG settings
    system_prompt: str = """You are a helpful assistant that answers questions based ONLY on the provided context.
    Your responses must be grounded in the context provided. If the context doesn't contain information
    to answer the question, say "I cannot answer this question based on the provided context."
    
    Context: {context}
    
    Question: {question}
    
    Answer: """
    
    def __post_init__(self):
        if self.ollama_config is None:
            self.ollama_config = OllamaConfig()
        if self.embedding_config is None:
            self.embedding_config = EmbeddingConfig()
        if self.vector_store_config is None:
            self.vector_store_config = VectorStoreConfig()
        if self.text_processing_config is None:
            self.text_processing_config = TextProcessingConfig()
    
    @property
    def speech_file_path(self) -> str:
        """Get full path to speech file."""
        return os.path.join(self.data_directory, self.speech_file)


def load_config() -> AppConfig:
    """
    Load configuration from environment variables with defaults.
    Environment variables override default values.
    """
    # Load from .env file if present
    from dotenv import load_dotenv
    load_dotenv()
    
    # Ollama configuration
    ollama_config = OllamaConfig(
        model=os.getenv("OLLAMA_MODEL", "mistral:7b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=float(os.getenv("TEMPERATURE", "0.1")),
        max_tokens=int(os.getenv("MAX_TOKENS", "512")),
        timeout=int(os.getenv("OLLAMA_TIMEOUT", "60"))
    )
    
    # Embedding configuration
    embedding_config = EmbeddingConfig(
        model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    
    # Vector store configuration
    vector_store_config = VectorStoreConfig(
        persist_directory=os.getenv("PERSIST_DIRECTORY", "./chroma_db"),
        collection_name=os.getenv("COLLECTION_NAME", "ambedkar_speech"),
        similarity_top_k=int(os.getenv("SIMILARITY_TOP_K", "3"))
    )
    
    # Text processing configuration
    text_processing_config = TextProcessingConfig(
        chunk_size=int(os.getenv("CHUNK_SIZE", "500")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "50"))
    )
    
    # Main app configuration
    config = AppConfig(
        data_directory=os.getenv("DATA_DIRECTORY", "./data"),
        speech_file=os.getenv("SPEECH_FILE", "speech.txt"),
        ollama_config=ollama_config,
        embedding_config=embedding_config,
        vector_store_config=vector_store_config,
        text_processing_config=text_processing_config
    )
    
    # Custom system prompt from environment if provided
    custom_prompt = os.getenv("SYSTEM_PROMPT")
    if custom_prompt:
        config.system_prompt = custom_prompt
    
    return config


# Global configuration instance
app_config = load_config()


if __name__ == "__main__":
    # Test configuration loading
    config = load_config()
    print("Configuration loaded successfully:")
    print(f"Ollama Model: {config.ollama_config.model}")
    print(f"Embedding Model: {config.embedding_config.model_name}")
    print(f"Chunk Size: {config.text_processing_config.chunk_size}")
    print(f"Speech File: {config.speech_file_path}")
    print(f"Collection Name: {config.vector_store_config.collection_name}")