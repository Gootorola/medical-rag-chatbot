# 🔬 Medical Research Paper Assistant

An AI-powered RAG (Retrieval-Augmented Generation) chatbot that analyzes medical research papers and answers questions using local LLM inference.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.31+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 🎯 Overview

This application helps researchers, students, and healthcare professionals quickly extract insights from medical research papers. Built as part of the Codecademy Agentic AI Bootcamp, it demonstrates the implementation of a complete RAG pipeline using modern AI technologies.

**Key Features:**
- 📄 Upload multiple PDF research papers simultaneously
- 🔍 Semantic search using sentence embeddings
- 🤖 Local LLM inference with Llama 3.2 (privacy-first, no API calls)
- 📚 Source tracking - know which paper each answer comes from
- 💬 Conversation history for context
- 🎨 Clean, intuitive user interface

## 🚀 Demo

<!-- Add screenshots here after uploading to GitHub -->
*Upload PDFs → Ask Questions → Get AI-Powered Answers*

## 🛠️ Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Frontend** | Streamlit | User interface and interaction |
| **PDF Processing** | PyPDF | Extract text from research papers |
| **Text Chunking** | LangChain Text Splitters | Split documents into manageable pieces |
| **Embeddings** | Sentence Transformers (all-MiniLM-L6-v2) | Convert text to semantic vectors |
| **Vector Database** | FAISS | Fast similarity search |
| **LLM** | Llama 3.2 3B (via Ollama) | Generate natural language answers |
| **Framework** | LangChain | Orchestrate RAG pipeline |

## 📊 Architecture

```
User Question
    ↓
PDF Upload → Text Extraction → Chunking → Embeddings → FAISS Vector Store
                                                              ↓
                                                    Semantic Search (Top 6 chunks)
                                                              ↓
                                        Context + Question → Llama 3.2 → Answer
```

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- Ollama installed with Llama 3.2 model
- 4GB+ RAM recommended

### Setup Steps

1. **Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/medical-rag-chatbot.git
cd medical-rag-chatbot
```

2. **Create virtual environment** (recommended)
```bash
python -m venv venv

# Activate on Mac/Linux:
source venv/bin/activate

# Activate on Windows:
venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Install and setup Ollama**
```bash
# Download from: https://ollama.ai

# Pull Llama 3.2 model
ollama pull llama3.2:3b
```

5. **Run the application**
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 🎮 Usage

1. **Upload Papers**: Click the sidebar uploader and select one or more PDF research papers
2. **Wait for Processing**: The app will extract text, create embeddings, and build the vector database (~30-60 seconds for first paper)
3. **Ask Questions**: Type your question in the text input
4. **Get Answers**: Click "Get Answer" to receive AI-generated responses based on your papers
5. **View Sources**: Expand the source chunks section to see which parts of the papers were used

### Example Questions

- "What is the relationship between thiamine and Parkinson's disease?"
- "What was the sample size in each study?"
- "Compare the methodologies used across papers"
- "What were the key findings?"
- "What are the limitations mentioned?"

## 📚 Where to Find Research Papers

**Free & Legal Sources:**
- [PubMed Central](https://www.ncbi.nlm.nih.gov/pmc/) - Free full-text medical research
- [bioRxiv](https://www.biorxiv.org/) - Preprint papers
- [Google Scholar](https://scholar.google.com/) - Search with PDF filter

## 🔧 Configuration

You can customize the following parameters in `app.py`:

```python
MODEL_NAME = "llama3.2:3b"      # LLM model to use
CHUNK_SIZE = 1000                # Characters per chunk
CHUNK_OVERLAP = 200              # Overlap between chunks
search_kwargs={"k": 6}           # Number of chunks to retrieve
```

## 🧠 How It Works

### RAG (Retrieval-Augmented Generation) Pipeline

1. **Document Processing**
   - PDFs are uploaded and text is extracted using PyPDF
   - Text is split into overlapping chunks (1000 chars with 200 overlap)
   - Each chunk retains metadata about its source paper

2. **Embedding Creation**
   - Chunks are converted to 384-dimensional vectors using Sentence Transformers
   - Embeddings capture semantic meaning, not just keywords
   - Stored in FAISS vector database for fast similarity search

3. **Question Answering**
   - User question is embedded using the same model
   - FAISS finds the 6 most semantically similar chunks
   - Chunks are labeled with their source paper names
   - Context + question sent to Llama 3.2 for answer generation
   - Model generates response based only on provided context

### Why RAG?

Traditional LLMs are limited to their training data. RAG allows the model to access external knowledge (your research papers) at inference time, providing:
- ✅ Up-to-date information
- ✅ Domain-specific knowledge
- ✅ Source attribution
- ✅ Privacy (no data sent to external APIs)

## 🎯 Project Features

### ✅ Implemented
- Multi-PDF upload and processing
- Semantic search with FAISS
- Local LLM inference (no API keys needed)
- Source paper tracking
- Conversation history
- Clean UI with Streamlit
- Comprehensive error handling

### 🔮 Future Enhancements
- Export Q&A to PDF/Markdown
- Advanced paper comparison features
- Medical terminology glossary
- Custom embedding models
- Batch processing for large document sets

## 🐛 Troubleshooting

### Common Issues

**"No module named 'langchain'"**
```bash
pip install langchain langchain-community langchain-core langchain-text-splitters
```

**Slow first-time processing**
- Expected: Downloads 500MB embedding model on first run
- Subsequent uploads are much faster

**"Connection refused" when asking questions**
```bash
# Ensure Ollama is running
ollama list
ollama pull llama3.2:3b
```

**Answers not relevant**
- Try rephrasing your question
- Ensure PDFs uploaded successfully
- Check if topic is actually covered in papers

## 📈 Performance

- **Processing Time**: 5-15 seconds per paper (after initial model download)
- **Answer Generation**: 5-15 seconds depending on complexity
- **Memory Usage**: ~2-4GB RAM for LLM, ~500MB for embeddings
- **Storage**: Minimal (vector store is in-memory)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**Caesar Chan**
- Built as part of the Codecademy Agentic AI Bootcamp
- Focused on healthcare applications of AI
- [LinkedIn](#) | [GitHub](#)

## 🙏 Acknowledgments

- Codecademy Agentic AI Bootcamp for the learning opportunity
- Anthropic for Claude AI assistance in development
- LangChain community for excellent documentation
- Ollama team for local LLM inference

## 📖 Learn More

- [LangChain Documentation](https://python.langchain.com/)
- [FAISS Documentation](https://github.com/facebookresearch/faiss)
- [Sentence Transformers](https://www.sbert.net/)
- [Ollama Documentation](https://ollama.ai/)

---

**⭐ If you find this project helpful, please consider giving it a star!**

**#CodecademyAgenticAIBootcamp #RAG #MedicalAI #LLM**
