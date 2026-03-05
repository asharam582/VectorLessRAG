"""
Vector similarity-based retrieval using FAISS
"""
import json
import logging
import numpy as np
import faiss
import ollama

from setup_embeddings import (
    EMBEDDING_MODEL, FAISS_INDEX_PATH, TOP_K, SIMILARITY_THRESHOLD, EMBEDDING_DIM, OLLAMA_EMBED_URL
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorRetriever:
    """Retrieve relevant chunks using vector similarity search"""
    
    def __init__(self, index_path=FAISS_INDEX_PATH):
        """Load FAISS index and Ollama embedding model"""
        print(f"\n⚙️  Initializing retriever with {EMBEDDING_MODEL}...")
        
        self.ollama_model = EMBEDDING_MODEL
        self.ollama_url = OLLAMA_EMBED_URL
        
        # Load FAISS index
        print(f"📂 Loading FAISS index from: {index_path}")
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        metadata_path = index_path.replace('.db', '_metadata.json')
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        self.documents = [m['text'] for m in self.metadata]
        
        print(f"✓ Index loaded with {len(self.documents)} chunks")
        print(f"✓ Retriever initialized with Ollama embeddings")
    
    def retrieve(self, query, top_k=TOP_K):
        """
        Retrieve top-k most similar chunks using cosine similarity
        
        Args:
            query: User query string
            top_k: Number of chunks to retrieve
        
        Returns:
            List of retrieved chunks with similarity scores
        """
        print(f"\n🔍 Query: {query}")
        
        # Embed query with Ollama
        print(f"🔄 Embedding query with {self.ollama_model}...")
        response = ollama.embed(model=self.ollama_model, input=query)
        query_embedding = np.array([response.embeddings[0]], dtype=np.float32)
        
        # Search FAISS index (L2 distance)
        print(f"📊 Searching {len(self.documents)} chunks (top-k={top_k})...")
        distances, indices = self.index.search(query_embedding, min(top_k, len(self.documents)))
        
        # Convert L2 distance to similarity score
        # L2 distance -> similarity: similarity = 1 / (1 + distance)
        results = []
        
        print(f"\n📋 Retrieved Chunks (sorted by relevance):")
        print("-" * 80)
        
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx < len(self.metadata):
                # Convert L2 distance to similarity (higher is better)
                similarity_score = 1.0 / (1.0 + float(dist))
                
                metadata = self.metadata[idx]
                chunk_text = self.documents[idx]
                
                result = {
                    "rank": i + 1,
                    "chunk_id": int(idx),
                    "similarity_score": float(similarity_score),
                    "distance": float(dist),
                    "text": chunk_text,
                    "metadata": metadata
                }
                results.append(result)
                
                # Display
                preview = chunk_text[:100].replace('\n', ' ') + "..."
                print(f"{i+1}. [Score: {similarity_score:.3f}] {preview}")
        
        print("-" * 80)
        return results
    
    def retrieve_with_threshold(self, query, threshold=SIMILARITY_THRESHOLD):
        """Retrieve chunks above similarity threshold"""
        all_results = self.retrieve(query, top_k=len(self.documents))
        
        filtered_results = [r for r in all_results if r['similarity_score'] >= threshold]
        
        print(f"\n🔗 Chunks above threshold ({threshold}):")
        print(f"Total retrieved: {len(all_results)}")
        print(f"Above threshold: {len(filtered_results)}")
        
        return filtered_results


def perform_vector_retrieval(query, index_path=FAISS_INDEX_PATH, top_k=TOP_K):
    """Perform vector similarity search"""
    
    retriever = VectorRetriever(index_path)
    results = retriever.retrieve(query, top_k=top_k)
    
    return retriever, results


if __name__ == "__main__":
    # Example usage
    query = "What are the conclusions in this document?"
    retriever, results = perform_vector_retrieval(query)
    
    print(f"\n✅ Retrieved {len(results)} relevant chunks")
