# AskMyDocs - RAG Chatbot with Google Gemini

A powerful RAG (Retrieval-Augmented Generation) chatbot that allows you to upload PDF documents and ask questions about them using Google Gemini AI - completely free!

## Features

- 📄 **PDF Upload**: Drag and drop any PDF document
- 🔍 **Smart Text Extraction**: Automatically extracts text from PDFs
- ✂️ **Intelligent Chunking**: Splits documents into manageable pieces with overlap
- 🧮 **Vector Embeddings**: Converts text to 768-dimensional vectors using Google Gemini
- 💾 **Local Vector Database**: Stores embeddings in ChromaDB for fast retrieval
- 💬 **Conversational Interface**: Chat with your documents naturally
- 🎯 **Source Attribution**: See which document chunks were used for each answer
- 🆓 **100% Free**: Uses Google Gemini free tier API

## Installation

1. Clone the repository:
```bash
git clone https://github.com/ravindudilshaan01/askmydocs.git
cd askmydocs
```

2. Install required packages:
```bash
pip install streamlit python-dotenv pypdf langchain-google-genai chromadb langchain-text-splitters langchain-community
```

3. Set up your Google Gemini API key:
   - Get a free API key from [Google AI Studio](https://aistudio.google.com/)
   - Create a `.env` file in the project root
   - Add your API key:
```
GOOGLE_API_KEY=your_api_key_here
```

## Usage

1. Run the application:
```bash
streamlit run app.py
```

2. Open your browser (usually http://localhost:8501)

3. Upload a PDF document

4. Wait for processing (extraction → chunking → embedding → storage)

5. Ask questions about your document!

## How It Works

### Phase 1: Document Upload
- User-friendly interface for PDF file upload
- Validates file type and displays file information

### Phase 2: Text Processing
- **Extraction**: Reads all text from PDF pages
- **Chunking**: Splits text into ~1000 character chunks with 200 character overlap
- Prevents sentence fragmentation for better context

### Phase 3: Vector Database Creation
- **Embedding**: Converts each chunk into 768-dimensional vectors using Google Gemini
- **Storage**: Saves vectors locally in ChromaDB
- Makes documents AI-searchable by semantic meaning

### Phase 4: Conversational Q&A
- **Retrieval**: Translates user questions to vectors and finds similar chunks
- **Generation**: Gemini AI answers using only the retrieved context
- **Display**: Shows answers with source attribution

## Tech Stack

- **Frontend**: Streamlit
- **LLM**: Google Gemini (gemini-flash-lite-latest)
- **Embeddings**: Google Gemini Embeddings (models/gemini-embedding-001)
- **Vector Database**: ChromaDB
- **Text Processing**: LangChain

## Project Structure

```
askmydocs/
├── app.py                          # Main Streamlit application
├── .env                            # Environment variables (API key)
├── .gitignore                      # Git ignore file
├── test_embeddings.py              # Test script for embeddings
├── list_generation_models.py       # List available Gemini models
└── chroma_db/                      # Local vector database (auto-created)
```

## Free Tier Limits

Google Gemini free tier provides generous quotas:
- Rate limits apply per model
- If you hit limits, wait a few seconds or switch models
- Monitor usage at https://ai.dev/rate-limit

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

## License

MIT License

## Acknowledgments

- Google Gemini AI for free API access
- LangChain for RAG framework
- ChromaDB for vector storage
- Streamlit for the amazing UI framework

---

**Built with ❤️ using free tools**
