from src.ingestion.load_documents import DocumentLoader
from src.ingestion.chunk_documents import DocumentChunker
from src.ingestion.create_embeddings import VectorStoreManager

# Load documents
docs = DocumentLoader.load_documents()

# Chunk
chunker = DocumentChunker()
chunks = chunker.chunk_documents(docs)

# Create vector store
vector_manager = VectorStoreManager()
vector_manager.create_vector_store(chunks)

print("✅ Vector DB created successfully")