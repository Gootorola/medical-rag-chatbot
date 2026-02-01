import streamlit as st
from pathlib import Path
import tempfile
import os

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

# ─── Page Configuration ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Medical Research Assistant",
    page_icon="🔬",
    layout="wide"
)

# ─── Initialize Session State ─────────────────────────────────────────────
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "processed_files" not in st.session_state:
    st.session_state.processed_files = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ─── Configuration ────────────────────────────────────────────────────────
MODEL_NAME = "llama3.2:3b"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

PROMPT_TEMPLATE = """You are a helpful medical research assistant. 
Answer the question based ONLY on the following context from research papers.
Each chunk shows which paper it's from using [Paper: filename].
When answering questions about multiple papers, clearly identify which finding belongs to which paper.

Context:
{context}

Question: {question}

Answer (be clear about which paper each finding comes from):"""

# ─── Helper Functions ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_embeddings():
    """Initialize embeddings model (cached to avoid reloading)"""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )

@st.cache_resource(show_spinner=False)
def get_llm():
    """Initialize LLM (cached)"""
    return ChatOllama(
        model=MODEL_NAME,
        temperature=0.2
    )

def process_pdf(uploaded_file, filename):
    """Extract text from a single PDF file and add source metadata"""
    # Create temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        tmp_path = tmp_file.name
    
    try:
        # Load PDF
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        
        # Add source filename to metadata
        for doc in documents:
            doc.metadata['source_file'] = filename
        
        # Clean up temp file
        os.unlink(tmp_path)
        
        return documents
    except Exception as e:
        os.unlink(tmp_path)
        raise e

def chunk_documents(documents):
    """Split documents into smaller chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

def create_vector_store(chunks, embeddings):
    """Create FAISS vector store from document chunks"""
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store

def get_answer(question, vector_store, llm):
    """Get answer using RAG pipeline with source tracking"""
    # Retrieve relevant chunks
    retriever = vector_store.as_retriever(search_kwargs={"k": 6})  # Increased to 6 for multiple papers
    relevant_docs = retriever.invoke(question)
    
    # Combine context with paper source labels
    context_parts = []
    for doc in relevant_docs:
        source = doc.metadata.get('source_file', 'Unknown')
        context_parts.append(f"[Paper: {source}]\n{doc.page_content}")
    
    context = "\n\n".join(context_parts)
    
    # Create prompt
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=PROMPT_TEMPLATE
    )
    
    formatted_prompt = prompt.format(context=context, question=question)
    
    # Get response from LLM
    response = llm.invoke(formatted_prompt)
    
    return response.content, relevant_docs

# ─── Main Title ───────────────────────────────────────────────────────────
st.title("🔬 Medical Research Paper Assistant")
st.markdown("Upload medical research papers and ask questions about them!")

# ─── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📄 Upload Papers")
    st.markdown("Upload one or more medical research papers (PDF format)")
    
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload medical research papers from PubMed, journals, etc."
    )
    
    if uploaded_files:
        # Check if files have changed
        current_file_names = [f.name for f in uploaded_files]
        
        if current_file_names != st.session_state.processed_files:
            with st.spinner("🔄 Processing papers..."):
                try:
                    # Process all PDFs
                    all_documents = []
                    for uploaded_file in uploaded_files:
                        st.write(f"📄 Processing: {uploaded_file.name}")
                        docs = process_pdf(uploaded_file, uploaded_file.name)  # Pass filename
                        all_documents.extend(docs)
                    
                    # Chunk documents
                    st.write("✂️ Chunking documents...")
                    chunks = chunk_documents(all_documents)
                    st.write(f"Created {len(chunks)} text chunks")
                    
                    # Create embeddings
                    st.write("🧮 Creating embeddings...")
                    embeddings = get_embeddings()
                    
                    # Create vector store
                    st.write("💾 Building vector database...")
                    vector_store = create_vector_store(chunks, embeddings)
                    
                    # Store in session state
                    st.session_state.vector_store = vector_store
                    st.session_state.processed_files = current_file_names
                    
                    st.success(f"✅ Successfully processed {len(uploaded_files)} paper(s)!")
                    
                except Exception as e:
                    st.error(f"❌ Error processing PDFs: {str(e)}")
                    st.session_state.vector_store = None
                    st.session_state.processed_files = []
        else:
            st.success(f"✅ {len(uploaded_files)} paper(s) loaded")
            for file in uploaded_files:
                st.write(f"📄 {file.name}")
    
    # Show processing status
    if st.session_state.vector_store is not None:
        st.markdown("---")
        st.markdown("### 📊 Status")
        st.write("✅ Vector store ready")
        st.write(f"📚 Papers: {len(st.session_state.processed_files)}")

# ─── Main Area ────────────────────────────────────────────────────────────
if st.session_state.vector_store is not None:
    st.subheader("💬 Ask Questions About Your Papers")
    
    # Question input
    question = st.text_input(
        "Enter your question:",
        placeholder="e.g., What is the relationship between thiamine and Parkinson's disease?",
        key="question_input"
    )
    
    if st.button("Get Answer", type="primary") and question:
        with st.spinner("🤔 Thinking..."):
            try:
                llm = get_llm()
                answer, relevant_docs = get_answer(question, st.session_state.vector_store, llm)
                
                # Display answer
                st.markdown("### 📝 Answer")
                st.markdown(answer)
                
                # Show relevant sources with paper names
                with st.expander("📚 View Source Chunks"):
                    for i, doc in enumerate(relevant_docs, 1):
                        source = doc.metadata.get('source_file', 'Unknown')
                        st.markdown(f"**Chunk {i} - from {source}:**")
                        st.text(doc.page_content[:500] + "...")
                        st.markdown("---")
                
                # Add to chat history
                st.session_state.chat_history.append({
                    "question": question,
                    "answer": answer
                })
                
            except Exception as e:
                st.error(f"❌ Error generating answer: {str(e)}")
    
    # Display chat history
    if st.session_state.chat_history:
        st.markdown("---")
        st.subheader("📜 Previous Questions")
        for i, chat in enumerate(reversed(st.session_state.chat_history[-5:]), 1):
            with st.expander(f"Q: {chat['question'][:60]}..."):
                st.markdown(f"**Question:** {chat['question']}")
                st.markdown(f"**Answer:** {chat['answer']}")
    
else:
    if uploaded_files:
        st.info("⏳ Processing your papers... Please wait.")
    else:
        # Welcome message
        st.markdown("""
        ### 👋 Welcome!
        
        This assistant helps you analyze medical research papers using AI.
        
        **How to use:**
        1. 📤 Upload PDF research papers in the sidebar (supports multiple papers!)
        2. ⏳ Wait for processing (text extraction + embedding)
        3. ❓ Ask questions about methodology, findings, limitations
        4. 💡 Get AI-powered answers based on the paper content
        
        **Example questions you can ask:**
        - What is the relationship between thiamine and Parkinson's disease?
        - What was the sample size in each study?
        - Compare the methodologies across papers
        - What were the key findings in each paper?
        - What are the limitations mentioned?
        
        **Get started by uploading papers! ➡️**
        """)
        
        # Sample papers suggestion
        with st.expander("📚 Where to find research papers?"):
            st.markdown("""
            **Recommended sources (Free & Legal):**
            
            1. **PubMed Central**: https://www.ncbi.nlm.nih.gov/pmc/
               - All papers are free full-text PDFs
               - High-quality peer-reviewed research
            
            2. **bioRxiv**: https://www.biorxiv.org/
               - Preprint papers (not yet peer-reviewed)
               - Latest research
            
            3. **Google Scholar**: https://scholar.google.com/
               - Search for papers and filter by PDF availability
            
            **Suggested topics:**
            - Parkinson's disease research
            - Thiamine (Vitamin B1) studies
            - Neurodegenerative diseases
            - Treatment effectiveness studies
            """)

# ─── Footer ───────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("🔬 Medical Research Assistant | Built with Streamlit + LangChain + Llama 3.2")
st.caption("💡 Tip: Upload multiple papers and ask comparative questions!")
