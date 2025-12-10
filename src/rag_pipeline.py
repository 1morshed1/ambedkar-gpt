"""
RAG (Retrieval-Augmented Generation) pipeline implementation.
Combines document retrieval with Ollama Mistral 7B for Q&A.
"""

import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.callbacks.manager import CallbackManager
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain_community.llms import Ollama

from .embeddings_manager import EmbeddingsManager, get_embeddings_manager
from .utils.config import app_config
from .utils.logger import get_logger, Timer
from .utils.validator import AnswerValidator, validate_rag_response

logger = get_logger(__name__)


@dataclass
class RAGResponse:
    """Structured RAG response."""
    question: str
    answer: str
    source_documents: List[Dict[str, Any]]
    validation_result: Optional[Any] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'question': self.question,
            'answer': self.answer,
            'source_documents': self.source_documents,
            'validation_result': self.validation_result,
            'metadata': self.metadata
        }
    
    def formatted_output(self, include_sources: bool = True) -> str:
        """Format response for display."""
        output = f"Q: {self.question}\n\n"
        output += f"A: {self.answer}\n\n"
        
        if include_sources and self.source_documents:
            output += "Sources:\n"
            for i, source in enumerate(self.source_documents[:3], 1):
                source_text = source.get('content', source.get('page_content', ''))
                preview = source_text[:150] + "..." if len(source_text) > 150 else source_text
                output += f"{i}. {preview}\n"
        
        if self.validation_result:
            output += f"\nValidation: {self.validation_result}\n"
        
        return output


class RAGPipeline:
    """
    Main RAG pipeline that combines retrieval with generation.
    Ensures answers are based only on the provided context.
    """
    
    def __init__(
        self, 
        embeddings_manager: Optional[EmbeddingsManager] = None,
        validator: Optional[AnswerValidator] = None
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            embeddings_manager: Pre-initialized embeddings manager
            validator: Answer validator instance
        """
        self.config = app_config
        self.embeddings_manager = embeddings_manager or get_embeddings_manager()
        self.validator = validator or AnswerValidator()
        self.llm = None
        self.qa_chain = None
        
        # Initialize components
        self._initialize_llm()
        self._initialize_vector_store()
        self._initialize_prompt()
        self._initialize_qa_chain()
    
    def _initialize_llm(self) -> Ollama:
        """Initialize the Ollama LLM with Mistral 7B."""
        with Timer("LLM initialization"):
            logger.info(f"Initializing Ollama with model: {self.config.ollama_config.model}")
            logger.info(f"Ollama base URL: {self.config.ollama_config.base_url}")
            
            # Check if Ollama is running
            if not self._check_ollama_available():
                logger.error("Ollama is not running. Please start Ollama service.")
                raise ConnectionError("Ollama service not available")
            
            try:
                self.llm = Ollama(
                    model=self.config.ollama_config.model,
                    base_url=self.config.ollama_config.base_url,
                    temperature=self.config.ollama_config.temperature,
                    num_ctx=4096,  # Context window size
                    callback_manager=CallbackManager([StreamingStdOutCallbackHandler()]),
                    timeout=self.config.ollama_config.timeout
                )
                
                # Test the LLM
                test_response = self.llm("Hello")
                logger.info(f"LLM initialized successfully. Test response: {test_response[:50]}...")
                
                return self.llm
                
            except Exception as e:
                logger.error(f"Failed to initialize LLM: {e}")
                logger.info("Make sure you have pulled the Mistral model: ollama pull mistral:7b")
                raise
    
    def _check_ollama_available(self) -> bool:
        """Check if Ollama service is available."""
        import requests
        
        try:
            response = requests.get(
                f"{self.config.ollama_config.base_url}/api/tags",
                timeout=5
            )
            return response.status_code == 200
        except:
            return False
    
    def _initialize_vector_store(self):
        """Initialize or load the vector store."""
        with Timer("Vector store initialization"):
            try:
                # Try to load existing vector store
                self.vector_store = self.embeddings_manager.get_or_create_vector_store()
                logger.info("Vector store initialized successfully")
                
            except ValueError as e:
                logger.warning(f"Vector store not available: {e}")
                logger.info("You need to create embeddings first. Run the embedding pipeline.")
                self.vector_store = None
    
    def _initialize_prompt(self) -> PromptTemplate:
        """Create the prompt template for RAG."""
        self.prompt_template = PromptTemplate(
            template=self.config.system_prompt,
            input_variables=["context", "question"]
        )
        
        logger.debug(f"Prompt template initialized: {self.prompt_template.template[:100]}...")
        return self.prompt_template
    
    def _initialize_qa_chain(self):
        """Initialize the RetrievalQA chain."""
        if self.vector_store is None:
            logger.warning("QA chain not initialized - vector store unavailable")
            return
        
        with Timer("QA chain initialization"):
            try:
                self.qa_chain = RetrievalQA.from_chain_type(
                    llm=self.llm,
                    chain_type="stuff",  # Simple concatenation of context
                    retriever=self.embeddings_manager.create_retriever(),
                    chain_type_kwargs={
                        "prompt": self.prompt_template,
                        "verbose": False
                    },
                    return_source_documents=True,
                    verbose=False
                )
                
                logger.info("QA chain initialized successfully")
                
            except Exception as e:
                logger.error(f"Failed to initialize QA chain: {e}")
                self.qa_chain = None
    
    def ask_question(self, question: str, validate: bool = True) -> RAGResponse:
        """
        Ask a question using the RAG pipeline.
        
        Args:
            question: The question to ask
            validate: Whether to validate the answer against context
        
        Returns:
            RAGResponse object
        """
        with Timer(f"Question processing: {question[:50]}..."):
            if self.qa_chain is None:
                raise ValueError("RAG pipeline not properly initialized. Vector store may be missing.")
            
            logger.info(f"Processing question: {question}")
            
            try:
                # Get answer from QA chain
                result = self.qa_chain({"query": question})
                
                # Extract answer and sources
                answer = result.get('result', '').strip()
                source_docs = result.get('source_documents', [])
                
                # Convert source documents to serializable format
                serialized_sources = []
                for doc in source_docs:
                    serialized_sources.append({
                        'content': doc.page_content,
                        'metadata': doc.metadata,
                        'source': doc.metadata.get('source', 'unknown')
                    })
                
                # Validate the answer if requested
                validation_result = None
                metadata = {}
                
                if validate:
                    # Extract source texts for validation
                    source_texts = [doc.page_content for doc in source_docs]
                    
                    # Perform validation
                    is_valid, validation_result, val_metadata = validate_rag_response(
                        question=question,
                        answer=answer,
                        source_chunks=source_texts,
                        validator=self.validator
                    )
                    
                    metadata.update(val_metadata)
                    metadata['is_valid'] = is_valid
                    
                    if not is_valid:
                        logger.warning(f"Answer validation failed for: {question}")
                        logger.warning(f"Validation issues: {validation_result.issues}")
                    
                    # If answer is invalid and claims knowledge, we might want to handle it
                    if not is_valid and not validation_result.hallucination_score > 0.7:
                        # Could add fallback logic here
                        pass
                
                # Create response object
                response = RAGResponse(
                    question=question,
                    answer=answer,
                    source_documents=serialized_sources,
                    validation_result=validation_result,
                    metadata=metadata
                )
                
                logger.info(f"Question answered successfully. Answer length: {len(answer)} chars")
                logger.debug(f"Sources used: {len(source_docs)}")
                
                return response
                
            except Exception as e:
                logger.error(f"Error processing question: {e}")
                raise
    
    def batch_ask_questions(
        self, 
        questions: List[str], 
        validate: bool = True
    ) -> List[RAGResponse]:
        """
        Process multiple questions in batch.
        
        Args:
            questions: List of questions
            validate: Whether to validate answers
        
        Returns:
            List of RAGResponse objects
        """
        responses = []
        
        for i, question in enumerate(questions, 1):
            logger.info(f"Processing question {i}/{len(questions)}")
            try:
                response = self.ask_question(question, validate=validate)
                responses.append(response)
            except Exception as e:
                logger.error(f"Failed to process question '{question}': {e}")
                # Create error response
                responses.append(RAGResponse(
                    question=question,
                    answer=f"Error: {str(e)}",
                    source_documents=[],
                    metadata={'error': str(e), 'processed': False}
                ))
        
        return responses
    
    def interactive_mode(self):
        """Start interactive Q&A mode."""
        print("\n" + "="*60)
        print("Ambedkar Speech RAG System - Interactive Mode")
        print("="*60)
        print(f"Model: {self.config.ollama_config.model}")
        print(f"Context: B.R. Ambedkar Speech")
        print("Type 'quit', 'exit', or 'q' to exit")
        print("Type 'sources on/off' to toggle source display")
        print("="*60)
        
        show_sources = True
        
        while True:
            try:
                question = input("\nQuestion: ").strip()
                
                # Check for exit commands
                if question.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                # Check for source toggle
                if question.lower() == 'sources on':
                    show_sources = True
                    print("✓ Source display enabled")
                    continue
                elif question.lower() == 'sources off':
                    show_sources = False
                    print("✓ Source display disabled")
                    continue
                
                # Check for empty question
                if not question:
                    continue
                
                # Process question
                response = self.ask_question(question, validate=True)
                
                # Display response
                print("\n" + "-"*40)
                print(f"A: {response.answer}")
                print("-"*40)
                
                if show_sources and response.source_documents:
                    print("\nRelevant Sources:")
                    for i, source in enumerate(response.source_documents[:2], 1):
                        content = source['content']
                        preview = content[:200] + "..." if len(content) > 200 else content
                        print(f"{i}. {preview}")
                        print()
                
                # Show validation if available
                if response.validation_result:
                    print(f"Validation: {response.validation_result}")
                
            except KeyboardInterrupt:
                print("\n\nInterrupted. Exiting...")
                break
            except Exception as e:
                print(f"\nError: {e}")
                logger.error(f"Interactive mode error: {e}")
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status."""
        status = {
            'llm_initialized': self.llm is not None,
            'vector_store_available': self.vector_store is not None,
            'qa_chain_initialized': self.qa_chain is not None,
            'ollama_model': self.config.ollama_config.model,
            'embedding_model': self.config.embedding_config.model_name,
            'collection_name': self.config.vector_store_config.collection_name
        }
        
        if self.embeddings_manager and self.embeddings_manager.vector_store:
            try:
                stats = self.embeddings_manager.get_stats()
                status['document_count'] = stats.total_documents
                status['embedding_dimension'] = stats.embedding_dimension
            except:
                status['document_count'] = 0
        
        return status


# Convenience functions
def create_rag_pipeline() -> RAGPipeline:
    """Create and initialize a RAG pipeline."""
    return RAGPipeline()


def test_rag_pipeline():
    """Test the RAG pipeline with sample questions."""
    print("Testing RAG Pipeline")
    print("=" * 60)
    
    try:
        # Create pipeline
        pipeline = create_rag_pipeline()
        
        # Check status
        status = pipeline.get_pipeline_status()
        print("Pipeline Status:")
        for key, value in status.items():
            print(f"  {key}: {value}")
        
        print("\n" + "=" * 60)
        
        if not status['qa_chain_initialized']:
            print("⚠ QA chain not initialized. Cannot test questions.")
            return
        
        # Sample questions about Ambedkar speech
        sample_questions = [
            "Who is the author of this speech?",
            "What is the main theme of this speech?",
            "What does the author say about constitutional morality?"
        ]
        
        print("Testing with sample questions:\n")
        
        for question in sample_questions:
            print(f"Q: {question}")
            
            try:
                response = pipeline.ask_question(question, validate=True)
                print(f"A: {response.answer[:200]}...")
                
                if response.validation_result:
                    print(f"  Validation: {response.validation_result}")
                
                print()
                
            except Exception as e:
                print(f"  Error: {e}")
                print()
        
        print("=" * 60)
        print("RAG pipeline test completed")
        
    except Exception as e:
        print(f"✗ Error creating RAG pipeline: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Test the RAG pipeline
    test_rag_pipeline()