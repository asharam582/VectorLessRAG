"""
Setup embeddings and configuration for vector-based RAG
"""
import os
from dotenv import load_dotenv

load_dotenv()

# Embedding model configuration (using Ollama)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding")
# Note: Will be auto-detected from first embedding if not set
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "0"))  # 0 = auto-detect

# Ollama URL for embeddings
OLLAMA_EMBED_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# FAISS configuration
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "faiss_index.db")

# Token-based chunking (1000 tokens per chunk, 200 token overlap)
CHUNK_SIZE_TOKENS = int(os.getenv("CHUNK_SIZE_TOKENS", "1000"))
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", "200"))

# Approximate tokens per word ratio (for rough estimation)
TOKENS_PER_WORD = 1.3  # Rough estimate: 1 word ≈ 1.3 tokens

# LLM configuration (shared with PageIndex)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3-vl:latest")

# Retrieval configuration
TOP_K = int(os.getenv("TOP_K", "5"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.5"))

print(f"✓ Embedding Model: {EMBEDDING_MODEL}")
print(f"✓ Token-based chunking: {CHUNK_SIZE_TOKENS} tokens per chunk")
print(f"✓ Token overlap: {CHUNK_OVERLAP_TOKENS} tokens")
print(f"✓ Embedding Dimension: {EMBEDDING_DIM}")
print(f"✓ Top-K Retrieval: {TOP_K}")
print(f"✓ LLM: {OLLAMA_MODEL}")
