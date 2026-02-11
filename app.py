import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
import os

# Page configuration - MUST be first Streamlit command
st.set_page_config(
    page_title="RAG Chatbot with Google Gemini",
    page_icon="🤖",
    layout="wide"
)

# Load environment variables
load_dotenv()

# ============================================
# Phase 2: The Assembly Line Functions
# ============================================

def extract_text_from_pdf(pdf_file):
    """
    The Extraction (Reading): Extract all raw text from PDF pages
    and hold it in memory.
    """
    text = ""
    pdf_reader = PdfReader(pdf_file)
    
    # Read through each page and extract text
    for page in pdf_reader.pages:
        text += page.extract_text()
    
    return text


def chunk_text(text):
    """
    The Chunking (Slicing): Slice the document into small, manageable
    paragraphs (~1000 characters each) with overlap to avoid cutting
    sentences in half.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,        # Each chunk is about 1000 characters
        chunk_overlap=200,      # 200 character overlap to prevent cutting sentences
        length_function=len,
        separators=["\n\n", "\n", " ", ""]  # Try to split at natural boundaries
    )
    
    chunks = text_splitter.split_text(text)
    return chunks


# ============================================
# Phase 3: The Translation (Math & Storage)
# ============================================

def create_vector_database(text_chunks):
    """
    The Embedding: Translate text chunks into massive lists of numbers (vectors)
    using Google Gemini.
    
    The Vector Database: Store those number lists in a local ChromaDB database
    folder, making the PDF searchable by AI.
    """
    # Initialize Google Gemini embeddings (the translator)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    # Create a local database folder and store the vectors
    # This creates a "chroma_db" folder on your computer
    vector_db = Chroma.from_texts(
        texts=text_chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"  # Local folder for storage
    )
    
    return vector_db


# ============================================
# Phase 4: The Conversation (The Brain)
# ============================================

def answer_question(question, vector_db):
    """
    The Retrieval: Translate the question into numbers and search the database
    for matching paragraphs.
    
    The Generation: Pass the matching paragraphs to Gemini AI with strict
    instructions to answer ONLY using the provided information.
    """
    # Step 1: The Retrieval (The Search)
    # Find the most relevant chunks (paragraphs whose numbers match closest)
    retriever = vector_db.as_retriever(search_kwargs={"k": 4})  # Get top 4 matches
    relevant_docs = retriever.invoke(question)  # Updated method for newer LangChain
    
    # Combine the relevant chunks into context
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    # Step 2: The Generation (The Answer)
    # Initialize Gemini AI (using flash-lite for better free tier availability)
    llm = ChatGoogleGenerativeAI(model="models/gemini-flash-lite-latest", temperature=0.3)
    
    # Create a strict prompt
    prompt = f"""You are a helpful assistant. Answer the user's question based ONLY on the following context from the document.
If the answer is not in the context, say "I cannot find this information in the document."

Context from document:
{context}

User's question: {question}

Answer:"""
    
    # Generate the answer
    response = llm.invoke(prompt)
    
    return response.content, relevant_docs

# Main title
st.title("🤖 RAG Chatbot with Google Gemini")
st.markdown("### Upload a PDF document and ask questions about it!")

# Create a clean layout with columns
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("#### 📄 Document Upload")
    st.markdown("Upload your PDF document here:")
    
    # File upload button - The Drop Zone
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=['pdf'],
        help="Upload a PDF document (e.g., legal code, report, research paper)"
    )
    
    if uploaded_file is not None:
        st.success(f"✅ File uploaded: {uploaded_file.name}")
        st.info(f"📊 File size: {uploaded_file.size / 1024:.2f} KB")
        
        # Phase 2: Process the PDF
        with st.spinner("🔄 Processing PDF..."):
            try:
                # Step 1: Extract text from PDF (The Reading)
                raw_text = extract_text_from_pdf(uploaded_file)
                st.success(f"✅ Extracted {len(raw_text):,} characters from PDF")
                
                # Step 2: Chunk the text (The Slicing)
                text_chunks = chunk_text(raw_text)
                st.success(f"✅ Sliced document into {len(text_chunks)} manageable chunks")
                
                # Store in session state for later use
                st.session_state['text_chunks'] = text_chunks
                st.session_state['raw_text'] = raw_text
                
                # Show details
                with st.expander("📊 View Processing Details"):
                    st.write(f"**Total characters:** {len(raw_text):,}")
                    st.write(f"**Number of chunks:** {len(text_chunks)}")
                    st.write(f"**Average chunk size:** {len(raw_text) // len(text_chunks):,} characters")
                    st.write(f"**First chunk preview:**")
                    st.text(text_chunks[0][:300] + "...")
        
                # Phase 3: Create Vector Database
                with st.spinner("🔢 Translating text into vectors and storing in database..."):
                    # The Embedding & Storage
                    vector_db = create_vector_database(text_chunks)
                    st.session_state['vector_db'] = vector_db
                    
                    st.success(f"✅ Created vector database with {len(text_chunks)} embeddings")
                    st.success("✅ Database saved to './chroma_db' folder")
                    
                    with st.expander("🔢 View Vector Database Details"):
                        st.write(f"**Embedding model:** Google Gemini (models/gemini-embedding-001)")
                        st.write(f"**Vector dimensions:** 768 (each text chunk = 768 numbers)")
                        st.write(f"**Total vectors stored:** {len(text_chunks)}")
                        st.write(f"**Storage location:** ./chroma_db")
                        st.info("💡 Your PDF is now AI-searchable!")
                    
            except Exception as e:
                st.error(f"❌ Error processing PDF: {str(e)}")
    else:
        st.warning("⚠️ Please upload a PDF file to get started")

with col2:
    st.markdown("#### 💬 Chat Interface")
    st.markdown("Ask questions about your document here:")
    
    if uploaded_file is not None and 'vector_db' in st.session_state:
        # Initialize chat history in session state
        if 'chat_history' not in st.session_state:
            st.session_state['chat_history'] = []
        
        # Display chat history
        chat_container = st.container()
        with chat_container:
            for message in st.session_state['chat_history']:
                if message['role'] == 'user':
                    st.markdown(f"**🙋 You:** {message['content']}")
                else:
                    st.markdown(f"**🤖 Assistant:** {message['content']}")
                    if 'sources' in message:
                        with st.expander("📚 View source chunks"):
                            for i, doc in enumerate(message['sources'], 1):
                                st.text(f"Source {i}:\n{doc.page_content[:200]}...")
                st.markdown("---")
        
        # Chat input box at the bottom
        user_question = st.text_input(
            "Type your question here:",
            key="user_input",
            placeholder="e.g., What is the penalty for this offense?"
        )
        
        col_send, col_clear = st.columns([1, 1])
        
        with col_send:
            send_button = st.button("🚀 Send", use_container_width=True)
        
        with col_clear:
            clear_button = st.button("🗑️ Clear Chat", use_container_width=True)
        
        # Handle send button
        if send_button and user_question:
            # Add user message to history
            st.session_state['chat_history'].append({
                'role': 'user',
                'content': user_question
            })
            
            # Get answer from RAG system
            with st.spinner("🔍 Searching document and generating answer..."):
                try:
                    answer, sources = answer_question(
                        user_question, 
                        st.session_state['vector_db']
                    )
                    
                    # Add assistant response to history
                    st.session_state['chat_history'].append({
                        'role': 'assistant',
                        'content': answer,
                        'sources': sources
                    })
                    
                    # Rerun to update the display
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error generating answer: {str(e)}")
        
        # Handle clear button
        if clear_button:
            st.session_state['chat_history'] = []
            st.rerun()
            
    else:
        st.info("👈 Upload a PDF document first to start chatting")

# Footer
st.markdown("---")
st.markdown("*Powered by Google Gemini API and ChromaDB*")
