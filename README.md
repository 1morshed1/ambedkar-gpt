# Ambedkar RAG System

A Retrieval-Augmented Generation (RAG) system for Question & Answering based on Dr. B.R. Ambedkar's last speech in the Constituent Assembly. This system uses local LLM capabilities via Ollama with the Mistral 7B model to provide accurate answers grounded in the historical speech content.

## 🎯 Overview

This project is a sophisticated RAG implementation that:
- Processes Dr. B.R. Ambedkar's historical speech delivered on November 25, 1949
- Uses sentence transformers for embeddings (all-MiniLM-L6-v2)
- Stores vector embeddings in ChromaDB for efficient retrieval
- Generates answers using Ollama's Mistral 7B model
- Validates answers to ensure they're grounded in the source document
- Provides both CLI and interactive modes for querying

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   speech.txt    │───▶│ DocumentProcessor │───▶│  Chunks (500)   │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                        │
                                                        ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Question      │───▶│   RAGPipeline    │◀───│  ChromaDB       │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                │
                                ▼
                       ┌──────────────────┐
                       │     Ollama       │
                       │  (mistral:7b)    │
                       └──────────────────┘
```

## 🚀 Features

- **Smart Document Processing**: Chunking with overlap for better context preservation
- **Vector Search**: Efficient similarity search using ChromaDB
- **Local LLM**: Privacy-focused with Ollama and Mistral 7B
- **Answer Validation**: Ensures responses are grounded in source material
- **Multiple Interfaces**: CLI commands, interactive mode, batch processing
- **Comprehensive Logging**: Detailed logs for debugging and monitoring
- **Flexible Configuration**: Environment-based configuration management

## 📋 Prerequisites

### System Requirements
- Python 3.8 or higher
- Ollama installed and running
- At least 4GB RAM for embeddings processing
- 2GB disk space for models and database

### Ollama Setup
1. Install Ollama:
   ```bash
   curl -fsSL https://ollama.ai/install.sh | sh
   ```

2. Start Ollama service:
   ```bash
   ollama serve
   ```

3. Pull the Mistral model:
   ```bash
   ollama pull mistral:7b
   ```

## 🛠️ Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd ambedkar-gpt
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up environment configuration:
   ```bash
   cp .env.example .env
   # Edit .env file with your preferences
   ```

5. Ensure the speech document is in place:
   ```bash
   # The system expects data/speech.txt to contain Ambedkar's speech
   # The file should already be present in the repository
   ```

## 📖 Usage

### Quick Start

1. **Check system status**:
   ```bash
   python src/main.py --status
   ```

2. **Create embeddings** (one-time setup):
   ```bash
   python src/main.py --create-embeddings
   ```

3. **Ask a question**:
   ```bash
   python src/main.py --question "What is constitutional morality?"
   ```

4. **Interactive mode**:
   ```bash
   python src/main.py --interactive
   ```

### Command Line Options

#### Actions
- `--question, -q TEXT` - Ask a single question
- `--interactive, -i` - Start interactive Q&A mode
- `--create-embeddings` - Create embeddings from speech.txt
- `--recreate-embeddings` - Force recreate embeddings (deletes existing)
- `--batch FILE` - Process questions from file (one per line)
- `--status` - Show system status and configuration
- `--test` - Run system tests

#### Output Options
- `--output, -o FILE` - Save output to JSON file (with --batch)
- `--no-sources` - Don't show source documents
- `--no-validate` - Don't validate answers
- `--verbose, -v` - Enable verbose logging
- `--log-file FILE` - Save logs to file

### Examples

**Single Question with Sources:**
```bash
python src/main.py --question "Who is the author of this speech?"
```

**Batch Processing:**
```bash
echo -e "What is the main theme?\nWhat does Ambedkar say about democracy?" > questions.txt
python src/main.py --batch questions.txt --output answers.json
```

**Interactive Mode with Debugging:**
```bash
python src/main.py --interactive --verbose --log-file debug.log
```

## ⚙️ Configuration

The system uses environment variables for configuration. Copy `.env.example` to `.env` and modify as needed:

### Ollama Configuration
```env
OLLAMA_MODEL=mistral:7b
OLLAMA_BASE_URL=http://localhost:11434
TEMPERATURE=0.1
MAX_TOKENS=512
```

### Embeddings Configuration
```env
EMBEDDING_MODEL=all-MiniLM-L6-v2
CHUNK_SIZE=500
CHUNK_OVERLAP=50
```

### Vector Database Configuration
```env
PERSIST_DIRECTORY=./chroma_db
COLLECTION_NAME=ambedkar_speech
SIMILARITY_TOP_K=3
```

## 📊 System Architecture

### Core Components

1. **DocumentProcessor** (`src/document_processor.py`)
   - Handles text chunking and preprocessing
   - Creates manageable chunks with overlap
   - Preserves metadata for source tracking

2. **EmbeddingsManager** (`src/embeddings_manager.py`)
   - Manages vector embeddings using sentence transformers
   - Handles ChromaDB operations
   - Provides similarity search capabilities

3. **RAGPipeline** (`src/rag_pipeline.py`)
   - Main orchestration component
   - Combines retrieval with generation
   - Implements answer validation

4. **AnswerValidator** (`src/utils/validator.py`)
   - Ensures answers are grounded in context
   - Detects hallucinations and out-of-context responses
   - Provides confidence scores

### Data Flow

1. **Ingestion**: Speech document → Chunks → Embeddings → Vector Store
2. **Query**: Question → Similarity Search → Context → LLM → Answer
3. **Validation**: Answer + Context → Validation → Final Response

## 🔧 Development

### Project Structure
```
ambedkar-gpt/
├── src/
│   ├── main.py                 # CLI entry point
│   ├── rag_pipeline.py         # Main RAG implementation
│   ├── embeddings_manager.py   # Vector store management
│   ├── document_processor.py   # Document preprocessing
│   └── utils/
│       ├── config.py           # Configuration management
│       ├── logger.py           # Logging utilities
│       └── validator.py        # Answer validation
├── data/
│   └── speech.txt              # Source document
├── chroma_db/                  # Vector database (created after embedding)
├── logs/                       # Log files
├── requirements.txt            # Python dependencies
├── .env.example               # Environment template
└── README.md                  # This file
```

### Adding New Features

1. **New Document Types**: Extend `DocumentProcessor` for different file formats
2. **Custom Embeddings**: Modify `EmbeddingsManager` to use different models
3. **Alternative LLMs**: Update `RAGPipeline` to support other Ollama models
4. **Validation Rules**: Enhance `AnswerValidator` with custom validation logic

### Testing

Run the built-in test suite:
```bash
python src/main.py --test
```

Check system health:
```bash
python src/main.py --status
```

## 🐛 Troubleshooting

### Common Issues

1. **Ollama Connection Failed**
   ```bash
   # Check if Ollama is running
   curl http://localhost:11434/api/tags
   
   # Start Ollama if not running
   ollama serve
   ```

2. **Model Not Found**
   ```bash
   # Pull the required model
   ollama pull mistral:7b
   ```

3. **Embeddings Not Created**
   ```bash
   # Create embeddings first
   python src/main.py --create-embeddings
   
   # Or recreate if corrupted
   python src/main.py --recreate-embeddings
   ```

4. **Memory Issues**
   - Reduce `CHUNK_SIZE` in `.env`
   - Close other applications
   - Ensure sufficient RAM available

5. **Slow Response Times**
   - Check `SIMILARITY_TOP_K` setting (lower = faster)
   - Verify Ollama service performance
   - Consider CPU vs GPU for embeddings

### Debug Mode

Enable verbose logging for troubleshooting:
```bash
python src/main.py --verbose --log-file debug.log --question "test question"
```

## 📈 Performance Tips

1. **Optimal Chunk Size**: 400-600 tokens work well for most documents
2. **Embedding Model**: `all-MiniLM-L6-v2` provides good balance of speed/quality
3. **Database Location**: Use SSD for better ChromaDB performance
4. **Memory Management**: Monitor RAM usage during embedding creation

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make changes and test thoroughly
4. Ensure code follows existing style
5. Submit a pull request with clear description

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Dr. B.R. Ambedkar** - For the profound speech that forms the foundation of this project
- **Ollama Team** - For the excellent local LLM infrastructure
- **LangChain Community** - For the robust RAG framework
- **ChromaDB Team** - For the efficient vector database solution

## 📚 Historical Context

This system processes Dr. B.R. Ambedkar's final speech in the Constituent Assembly, delivered on November 25, 1949. This historic address marked the adoption of the Indian Constitution and contains profound insights on:

- Constitutional morality and democracy
- Federalism and center-state relations
- Social equality and fraternity
- The dangers of hero-worship in politics
- The importance of maintaining independence
- The challenges facing Indian democracy

The RAG system preserves this important historical content while making it accessible through modern AI technology, enabling researchers, students, and citizens to explore Ambedkar's thoughts and warnings about India's democratic future.

---

**Note**: This system is designed for educational and research purposes. The answers generated are based solely on the provided speech content and should be used as a starting point for deeper study rather than as definitive interpretations.
