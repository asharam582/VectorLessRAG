"""
Create vector database from PDF documents using FAISS
"""
import os
import json
import requests
import logging
from pathlib import Path

import numpy as np
import faiss
import ollama
import PyPDF2

from setup_embeddings import (
    EMBEDDING_MODEL, FAISS_INDEX_PATH, CHUNK_SIZE_TOKENS,
    CHUNK_OVERLAP_TOKENS, TOP_K, EMBEDDING_DIM, OLLAMA_EMBED_URL, TOKENS_PER_WORD
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorDatabase:
    """Create and manage FAISS vector database"""
    
    def __init__(self):
        """Initialize Ollama embeddings and FAISS index"""
        print(f"\n⚙️  Using Ollama embedding model: {EMBEDDING_MODEL}")
        self.ollama_model = EMBEDDING_MODEL
        self.embedding_dim = EMBEDDING_DIM
        self.ollama_url = OLLAMA_EMBED_URL
        self.embedding_dim_detected = False
        
        # FAISS index will be initialized after first embedding (auto-detect dim)
        self.index = None
        self.documents = []  # Store original text chunks
        self.metadata = []   # Store document metadata
        
        print(f"✓ Ollama embedding model: {self.ollama_model}")
        print(f"⏳ FAISS index will be initialized with first embedding")
    
    def chunk_text_by_tokens(self, text, chunk_size_tokens=CHUNK_SIZE_TOKENS, overlap_tokens=CHUNK_OVERLAP_TOKENS):
        """Split text into overlapping chunks based on token count (rough estimate)"""
        # Rough token estimation: split by words and estimate tokens
        words = text.split()
        chunks = []
        
        # Estimate chars per token window size
        chars_per_chunk = int(chunk_size_tokens / TOKENS_PER_WORD)
        chars_per_overlap = int(overlap_tokens / TOKENS_PER_WORD)
        
        for i in range(0, len(text), chars_per_chunk - chars_per_overlap):
            chunk = text[i:i + chars_per_chunk]
            if len(chunk.strip()) > 20:  # Minimum chunk size
                chunks.append(chunk)
        
        return chunks
    
    def extract_text_from_pdf(self, pdf_path):
        """Extract text from PDF file"""
        print(f"\n📄 Extracting text from: {pdf_path}")
        text = ""
        try:
            with open(pdf_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                num_pages = len(pdf_reader.pages)
                print(f"📖 PDF has {num_pages} pages")
                
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    text += f"\n[Page {page_num + 1}]\n{page_text}\n"
            
            print(f"✓ Extracted {len(text)} characters")
            return text
        except Exception as e:
            logger.error(f"Error extracting PDF: {e}")
            raise
    
    def add_document(self, pdf_path, doc_name=None):
        """Add document to vector database"""
        if doc_name is None:
            doc_name = Path(pdf_path).stem
        
        # Extract text
        text = self.extract_text_from_pdf(pdf_path)
        
        # Chunk text by tokens
        print(f"\n✂️  Chunking text by tokens ({CHUNK_SIZE_TOKENS} tokens per chunk, {CHUNK_OVERLAP_TOKENS} overlap)")
        chunks = self.chunk_text_by_tokens(text)
        print(f"✓ Created {len(chunks)} chunks")
        
        # Embed chunks using Ollama
        print(f"\n🔄 Embedding {len(chunks)} chunks with {self.ollama_model}...")
        embeddings = []
        for i, chunk in enumerate(chunks):
            if (i + 1) % 10 == 0:
                print(f"  Embedded {i + 1}/{len(chunks)} chunks...")
            response = ollama.embed(model=self.ollama_model, input=chunk)
            embedding = response.embeddings[0]
            
            # Auto-detect embedding dimension on first chunk
            if i == 0 and not self.embedding_dim_detected:
                actual_dim = len(embedding)
                print(f"\n✓ Detected embedding dimension: {actual_dim}")
                if self.index is None:
                    self.index = faiss.IndexFlatL2(actual_dim)
                self.embedding_dim_detected = True
            
            embeddings.append(embedding)
        
        embeddings = np.array(embeddings, dtype=np.float32)
        
        # Add to FAISS
        self.index.add(embeddings)
        
        # Store metadata
        for i, chunk in enumerate(chunks):
            self.documents.append(chunk)
            self.metadata.append({
                "doc_name": doc_name,
                "chunk_id": len(self.documents) - 1,
                "chunk_index": i,
                "text": chunk
            })
        
        print(f"✓ Added {len(chunks)} embeddings to index")
        print(f"✓ Total documents in index: {len(self.documents)}")
        
        return len(chunks)
    
    def save_index(self, index_path=FAISS_INDEX_PATH):
        """Save FAISS index and metadata to disk"""
        print(f"\n💾 Saving index to: {index_path}")
        
        # Save FAISS index
        faiss.write_index(self.index, index_path)
        
        # Save metadata
        metadata_path = index_path.replace('.db', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
        
        print(f"✓ Index saved: {index_path}")
        print(f"✓ Metadata saved: {metadata_path}")
    
    def load_index(self, index_path=FAISS_INDEX_PATH):
        """Load FAISS index and metadata from disk"""
        print(f"\n📂 Loading index from: {index_path}")
        
        if not os.path.exists(index_path):
            print(f"❌ Index not found: {index_path}")
            return False
        
        # Load FAISS index
        self.index = faiss.read_index(index_path)
        
        # Load metadata
        metadata_path = index_path.replace('.db', '_metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            self.documents = [m['text'] for m in self.metadata]
        
        print(f"✓ Index loaded ({len(self.documents)} chunks)")
        return True


def create_vector_db_from_pdf(pdf_url=None, pdf_path=None, index_path=FAISS_INDEX_PATH):
    """Create vector database from PDF"""
    
    db = VectorDatabase()
    
    # Download PDF if URL provided
    if pdf_url and not pdf_path:
        pdf_path = os.path.join("data", pdf_url.split('/')[-1])
        os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
        
        print(f"\n📥 Downloading PDF from: {pdf_url}")
        response = requests.get(pdf_url)
        with open(pdf_path, 'wb') as f:
            f.write(response.content)
        print(f"✓ Downloaded to: {pdf_path}")
    
    # Add document to database
    db.add_document(pdf_path)
    
    # Save index
    db.save_index(index_path)
    
    return db


if __name__ == "__main__":
    # Example: Create vector DB from arXiv PDF
    pdf_url = "https://arxiv.org/pdf/2501.12948.pdf"
    db = create_vector_db_from_pdf(pdf_url=pdf_url)
    print("\n✅ Vector database created successfully!")