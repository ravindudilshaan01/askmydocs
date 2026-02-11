from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Initialize the embedding model
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Test sentence
test_text = "Hello, world!"

print("Testing Google Gemini embeddings...")
print(f"Input text: '{test_text}'")

# Generate embedding
try:
    embedding_vector = embeddings.embed_query(test_text)
    
    # Print first 5 numbers of the embedding vector
    print(f"\nFirst 5 numbers of embedding vector:")
    print(embedding_vector[:5])
    
    print(f"\n✓ Success! Your Google API key is working.")
    print(f"Total embedding dimensions: {len(embedding_vector)}")
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    print("Please check your API key in the .env file.")
