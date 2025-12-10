#!/usr/bin/env python3
"""
Main entry point for the Ambedkar RAG CLI system.
Command-line interface for Q&A based on B.R. Ambedkar's speech.
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import List, Optional

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.config import app_config, load_config
from src.utils.logger import setup_logging, get_logger, Timer
from src.document_processor import DocumentProcessor, load_and_split_document
from src.embeddings_manager import EmbeddingsManager, create_and_save_embeddings
from src.rag_pipeline import RAGPipeline, create_rag_pipeline, test_rag_pipeline
from src.utils.validator import AnswerValidator


logger = get_logger(__name__)


def check_requirements() -> bool:
    """Check if all requirements are met."""
    issues = []
    
    # Check if speech.txt exists
    speech_path = app_config.speech_file_path
    if not os.path.exists(speech_path):
        issues.append(f"Speech file not found: {speech_path}")
        issues.append(f"Expected location: {os.path.abspath(speech_path)}")
    
    # Check if data directory exists
    data_dir = app_config.data_directory
    if not os.path.exists(data_dir):
        issues.append(f"Data directory not found: {data_dir}")
        issues.append("Please create the 'data' directory and add speech.txt")
    
    if issues:
        print("\n".join(issues))
        return False
    
    return True


def create_embeddings(force_recreate: bool = False):
    """
    Create embeddings from the speech document.
    
    Args:
        force_recreate: If True, delete existing embeddings and recreate
    """
    logger.info("Starting embeddings creation process")
    
    # Initialize embeddings manager
    embeddings_manager = EmbeddingsManager()
    
    # Check if vector store exists
    if embeddings_manager._vector_store_exists():
        if force_recreate:
            logger.info("Deleting existing vector store...")
            success = embeddings_manager.delete_vector_store()
            if not success:
                logger.error("Failed to delete existing vector store")
                return
        else:
            logger.info("Vector store already exists. Use --recreate to force recreation.")
            return
    
    try:
        # Load and process document
        logger.info(f"Loading document: {app_config.speech_file_path}")
        processor = DocumentProcessor()
        documents = processor.process_document()
        
        if not documents:
            logger.error("No documents were processed")
            return
        
        # Create embeddings
        logger.info("Creating embeddings and vector store...")
        vector_store = embeddings_manager.create_vector_store(documents)
        
        # Get statistics
        stats = embeddings_manager.get_stats()
        logger.info(f"Embeddings created successfully!")
        logger.info(f"  Documents: {stats.total_documents}")
        logger.info(f"  Embedding dimension: {stats.embedding_dimension}")
        logger.info(f"  Collection: {stats.collection_name}")
        logger.info(f"  Storage: {stats.persist_directory}")
        
    except Exception as e:
        logger.error(f"Failed to create embeddings: {e}")
        sys.exit(1)


def ask_single_question(question: str, show_sources: bool = True, validate: bool = True):
    """
    Ask a single question and display the answer.
    
    Args:
        question: The question to ask
        show_sources: Whether to show source documents
        validate: Whether to validate the answer
    """
    logger.info(f"Asking question: {question}")
    
    try:
        # Create RAG pipeline
        pipeline = create_rag_pipeline()
        
        # Get answer
        response = pipeline.ask_question(question, validate=validate)
        
        # Display results
        print("\n" + "="*60)
        print(f"Q: {question}")
        print("-"*60)
        print(f"A: {response.answer}")
        print("="*60)
        
        if show_sources and response.source_documents:
            print("\n📚 Relevant Sources:")
            for i, source in enumerate(response.source_documents[:3], 1):
                content = source['content']
                metadata = source.get('metadata', {})
                
                # Create preview
                preview_lines = content.split('\n')
                preview = preview_lines[0][:150] if preview_lines[0] else content[:150]
                if len(content) > 150:
                    preview += "..."
                
                print(f"\n{i}. {preview}")
                if metadata:
                    chunk_info = f"Chunk {metadata.get('chunk_id', '?')}"
                    print(f"   [{chunk_info}]")
        
        if validate and response.validation_result:
            print(f"\n✅ Validation: {response.validation_result}")
        
        print()  # Final newline
        
        return response
        
    except Exception as e:
        logger.error(f"Error asking question: {e}")
        print(f"Error: {e}")
        return None


def batch_process_questions(questions_file: str, output_file: Optional[str] = None):
    """
    Process multiple questions from a file.
    
    Args:
        questions_file: Path to file containing questions (one per line)
        output_file: Optional file to save results (JSON format)
    """
    logger.info(f"Processing questions from: {questions_file}")
    
    # Read questions
    try:
        with open(questions_file, 'r', encoding='utf-8') as f:
            questions = [line.strip() for line in f if line.strip()]
        
        if not questions:
            print("No questions found in file")
            return
        
        print(f"Found {len(questions)} questions")
        
    except Exception as e:
        logger.error(f"Failed to read questions file: {e}")
        return
    
    # Create RAG pipeline
    try:
        pipeline = create_rag_pipeline()
    except Exception as e:
        logger.error(f"Failed to create RAG pipeline: {e}")
        return
    
    # Process questions
    results = []
    
    for i, question in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] Processing: {question}")
        
        try:
            response = pipeline.ask_question(question, validate=True)
            results.append(response.to_dict())
            
            # Print summary
            print(f"   Answer: {response.answer[:100]}...")
            if response.validation_result:
                status = "✓" if response.validation_result.is_valid else "✗"
                print(f"   Validation: {status} (Confidence: {response.validation_result.confidence_score:.0%})")
            
        except Exception as e:
            logger.error(f"Failed to process question '{question}': {e}")
            results.append({
                'question': question,
                'answer': f"ERROR: {str(e)}",
                'source_documents': [],
                'error': str(e)
            })
    
    # Save results if output file specified
    if output_file:
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\nResults saved to: {output_file}")
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
    
    return results


def show_system_status():
    """Display system status and configuration."""
    print("\n" + "="*60)
    print("Ambedkar RAG System - Status")
    print("="*60)
    
    # Configuration
    print("\n📋 Configuration:")
    print(f"  Speech file: {app_config.speech_file_path}")
    print(f"  Ollama model: {app_config.ollama_config.model}")
    print(f"  Embedding model: {app_config.embedding_config.model_name}")
    print(f"  Chunk size: {app_config.text_processing_config.chunk_size}")
    print(f"  Chunk overlap: {app_config.text_processing_config.chunk_overlap}")
    
    # Check file existence
    print("\n🔍 File System:")
    speech_exists = os.path.exists(app_config.speech_file_path)
    print(f"  Speech file: {'✓ Found' if speech_exists else '✗ Missing'}")
    
    # Check embeddings
    print("\n🗄️  Vector Store:")
    embeddings_manager = EmbeddingsManager()
    if embeddings_manager._vector_store_exists():
        try:
            stats = embeddings_manager.get_stats()
            print(f"  Status: ✓ Ready ({stats.total_documents} documents)")
            print(f"  Collection: {stats.collection_name}")
            print(f"  Embedding dim: {stats.embedding_dimension}")
        except:
            print(f"  Status: ✓ Exists (details unavailable)")
    else:
        print(f"  Status: ✗ Not created")
        print(f"  Run: python main.py --create-embeddings")
    
    # Check Ollama
    print("\n🤖 Ollama Status:")
    try:
        pipeline = create_rag_pipeline()
        status = pipeline.get_pipeline_status()
        if status['llm_initialized']:
            print(f"  Status: ✓ Connected ({app_config.ollama_config.model})")
        else:
            print(f"  Status: ✗ Not connected")
    except:
        print(f"  Status: ✗ Not available")
        print(f"  Make sure Ollama is running: ollama serve")
        print(f"  And model is pulled: ollama pull {app_config.ollama_config.model}")
    
    print("\n" + "="*60)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Ambedkar Speech RAG Q&A System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --question "What is constitutional morality?"
  %(prog)s --interactive
  %(prog)s --create-embeddings
  %(prog)s --status
  %(prog)s --batch questions.txt --output answers.json
        """
    )
    
    # Main action arguments
    action_group = parser.add_argument_group("Actions")
    action_group.add_argument(
        "--question", "-q",
        type=str,
        help="Ask a single question"
    )
    action_group.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Start interactive Q&A mode"
    )
    action_group.add_argument(
        "--create-embeddings",
        action="store_true",
        help="Create embeddings from speech.txt"
    )
    action_group.add_argument(
        "--recreate-embeddings",
        action="store_true",
        help="Force recreate embeddings (deletes existing)"
    )
    action_group.add_argument(
        "--batch",
        type=str,
        metavar="FILE",
        help="Process questions from a file (one per line)"
    )
    action_group.add_argument(
        "--status",
        action="store_true",
        help="Show system status and configuration"
    )
    action_group.add_argument(
        "--test",
        action="store_true",
        help="Run system tests"
    )
    
    # Output options
    output_group = parser.add_argument_group("Output Options")
    output_group.add_argument(
        "--output", "-o",
        type=str,
        metavar="FILE",
        help="Save output to JSON file (used with --batch)"
    )
    output_group.add_argument(
        "--no-sources",
        action="store_true",
        help="Don't show source documents"
    )
    output_group.add_argument(
        "--no-validate",
        action="store_true",
        help="Don't validate answers"
    )
    output_group.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging"
    )
    output_group.add_argument(
        "--log-file",
        type=str,
        help="Save logs to file"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(
        log_level=log_level,
        log_to_file=bool(args.log_file),
        log_file_path=args.log_file
    )
    
    # Check requirements
    if not check_requirements():
        logger.error("System requirements not met")
        sys.exit(1)
    
    # Handle actions
    try:
        # Create embeddings
        if args.create_embeddings or args.recreate_embeddings:
            create_embeddings(force_recreate=args.recreate_embeddings)
        
        # Show status
        elif args.status:
            show_system_status()
        
        # Run tests
        elif args.test:
            test_rag_pipeline()
        
        # Batch processing
        elif args.batch:
            batch_process_questions(args.batch, args.output)
        
        # Interactive mode
        elif args.interactive:
            pipeline = create_rag_pipeline()
            pipeline.interactive_mode()
        
        # Single question
        elif args.question:
            ask_single_question(
                question=args.question,
                show_sources=not args.no_sources,
                validate=not args.no_validate
            )
        
        # No action specified - show help
        else:
            parser.print_help()
            print("\n💡 Tip: Start with --status to check system setup")
            print("      Then use --create-embeddings to process the speech")
            print("      Finally use --interactive or --question to ask questions")
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Exiting...")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()