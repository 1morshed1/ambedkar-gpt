"""
Document processing module for loading and splitting text files.
Handles the speech.txt file and prepares it for embedding.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from .utils.config import app_config
from .utils.logger import get_logger, Timer

logger = get_logger(__name__)


@dataclass
class DocumentChunk:
    """Represents a chunk of text with metadata."""
    content: str
    metadata: Dict[str, Any]
    chunk_index: int
    start_char: int
    end_char: int


class DocumentProcessor:
    """
    Handles loading and processing of text documents.
    Specifically designed for the Ambedkar speech text file.
    """
    
    def __init__(self, config=None):
        """
        Initialize the document processor.
        
        Args:
            config: AppConfig object (uses default if None)
        """
        self.config = config or app_config.text_processing_config
        self.text_splitter = self._create_text_splitter()
        
    def _create_text_splitter(self) -> RecursiveCharacterTextSplitter:
        """Create and configure the text splitter."""
        return RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            length_function=len,
            separators=self.config.separators,
            is_separator_regex=False
        )
    
    def load_document(self, file_path: Optional[str] = None) -> str:
        """
        Load the text document from file.
        
        Args:
            file_path: Path to text file (uses config if None)
        
        Returns:
            Raw text content
        
        Raises:
            FileNotFoundError: If the file doesn't exist
            IOError: If there's an error reading the file
        """
        if file_path is None:
            file_path = app_config.speech_file_path
        
        # Validate file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Document file not found: {file_path}")
        
        # Check file size
        file_size = os.path.getsize(file_path)
        if file_size > 10 * 1024 * 1024:  # 10MB limit
            logger.warning(f"Large file detected: {file_size/1024/1024:.2f}MB")
        
        logger.info(f"Loading document: {file_path}")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            # Basic validation
            if not content.strip():
                raise ValueError("Document is empty")
            
            logger.info(f"Document loaded successfully. Size: {len(content)} characters")
            return content
            
        except UnicodeDecodeError:
            # Try different encodings
            encodings = ['utf-8-sig', 'latin-1', 'iso-8859-1']
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as file:
                        content = file.read()
                    logger.info(f"Loaded with encoding: {encoding}")
                    return content
                except UnicodeDecodeError:
                    continue
            
            raise ValueError(f"Could not decode file with any supported encoding: {file_path}")
    
    def split_text(self, text: str) -> List[DocumentChunk]:
        """
        Split text into chunks with metadata.
        
        Args:
            text: Raw text content
        
        Returns:
            List of DocumentChunk objects
        """
        with Timer("Text splitting"):
            # Create LangChain documents
            documents = self.text_splitter.create_documents([text])
            
            # Convert to our DocumentChunk format
            chunks = []
            current_position = 0
            
            for i, doc in enumerate(documents):
                # Find the position of this chunk in original text
                chunk_text = doc.page_content
                start_char = text.find(chunk_text, current_position)
                
                if start_char == -1:
                    # Fallback: approximate position
                    start_char = current_position
                
                end_char = start_char + len(chunk_text)
                current_position = end_char
                
                # Create metadata
                metadata = {
                    'source': 'speech.txt',
                    'chunk_id': i,
                    'total_chunks': len(documents),
                    'char_length': len(chunk_text),
                    'word_count': len(chunk_text.split()),
                }
                
                # Update metadata with any from LangChain document
                if doc.metadata:
                    metadata.update(doc.metadata)
                
                chunk = DocumentChunk(
                    content=chunk_text,
                    metadata=metadata,
                    chunk_index=i,
                    start_char=start_char,
                    end_char=end_char
                )
                
                chunks.append(chunk)
            
            logger.info(f"Split text into {len(chunks)} chunks")
            logger.debug(f"Chunk sizes: {[len(c.content) for c in chunks[:3]]}...")
            
            return chunks
    
    def analyze_chunks(self, chunks: List[DocumentChunk]) -> Dict[str, Any]:
        """
        Analyze the chunk statistics.
        
        Args:
            chunks: List of DocumentChunk objects
        
        Returns:
            Dictionary with analysis metrics
        """
        if not chunks:
            return {}
        
        chunk_sizes = [len(chunk.content) for chunk in chunks]
        word_counts = [chunk.metadata.get('word_count', 0) for chunk in chunks]
        
        analysis = {
            'total_chunks': len(chunks),
            'avg_chunk_size': sum(chunk_sizes) / len(chunk_sizes),
            'min_chunk_size': min(chunk_sizes),
            'max_chunk_size': max(chunk_sizes),
            'avg_word_count': sum(word_counts) / len(word_counts),
            'total_words': sum(word_counts),
            'total_characters': sum(chunk_sizes),
        }
        
        logger.info(f"Chunk analysis: {analysis}")
        return analysis
    
    def convert_to_langchain_documents(self, chunks: List[DocumentChunk]) -> List[Document]:
        """
        Convert DocumentChunks to LangChain Document objects.
        
        Args:
            chunks: List of DocumentChunk objects
        
        Returns:
            List of LangChain Document objects
        """
        documents = []
        
        for chunk in chunks:
            doc = Document(
                page_content=chunk.content,
                metadata=chunk.metadata.copy()
            )
            documents.append(doc)
        
        return documents
    
    def save_chunks_to_file(self, chunks: List[DocumentChunk], output_dir: str = "./data/processed"):
        """
        Save chunks to individual files for inspection.
        
        Args:
            chunks: List of DocumentChunk objects
            output_dir: Directory to save chunk files
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for i, chunk in enumerate(chunks):
            filename = output_path / f"chunk_{i:04d}.txt"
            
            # Create header with metadata
            header = f"""---
chunk_id: {chunk.chunk_index}
start_char: {chunk.start_char}
end_char: {chunk.end_char}
char_length: {len(chunk.content)}
word_count: {chunk.metadata.get('word_count', 'N/A')}
---

"""
            
            with open(filename, 'w', encoding='utf-8') as file:
                file.write(header)
                file.write(chunk.content)
        
        logger.info(f"Saved {len(chunks)} chunks to {output_dir}")
    
    def process_document(self, file_path: Optional[str] = None) -> List[Document]:
        """
        Complete document processing pipeline.
        
        Args:
            file_path: Path to text file (uses config if None)
        
        Returns:
            List of LangChain Document objects ready for embedding
        """
        logger.info("Starting document processing pipeline")
        
        # Load document
        text = self.load_document(file_path)
        
        # Split into chunks
        chunks = self.split_text(text)
        
        # Analyze chunks
        self.analyze_chunks(chunks)
        
        # Convert to LangChain format
        documents = self.convert_to_langchain_documents(chunks)
        
        logger.info(f"Document processing completed. Created {len(documents)} documents.")
        
        return documents
    
    def preview_chunks(self, chunks: List[DocumentChunk], num_chunks: int = 3):
        """
        Preview first few chunks for debugging.
        
        Args:
            chunks: List of DocumentChunk objects
            num_chunks: Number of chunks to preview
        """
        logger.info(f"Previewing first {min(num_chunks, len(chunks))} chunks:")
        
        for i, chunk in enumerate(chunks[:num_chunks]):
            preview = chunk.content[:100] + "..." if len(chunk.content) > 100 else chunk.content
            logger.info(f"Chunk {i}: {preview}")
            logger.info(f"  Metadata: {chunk.metadata}")
            logger.info("-" * 50)


# Convenience function
def load_and_split_document(file_path: Optional[str] = None) -> List[Document]:
    """
    Convenience function to load and split a document.
    
    Args:
        file_path: Path to text file (uses config if None)
    
    Returns:
        List of LangChain Document objects
    """
    processor = DocumentProcessor()
    return processor.process_document(file_path)


if __name__ == "__main__":
    # Test the document processor
    processor = DocumentProcessor()
    
    try:
        # Test loading and splitting
        documents = processor.process_document()
        
        # Print statistics
        print(f"Total documents: {len(documents)}")
        if documents:
            print(f"First document preview: {documents[0].page_content[:200]}...")
            print(f"First document metadata: {documents[0].metadata}")
        
        # Test chunk preview
        chunks = processor.split_text(processor.load_document())
        processor.preview_chunks(chunks, num_chunks=2)
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure speech.txt is in the data/ directory")
    except Exception as e:
        print(f"Unexpected error: {e}")