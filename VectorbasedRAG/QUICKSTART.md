VECTOR-BASED RAG - QUICK START
==============================

Traditional Vector-Based RAG Implementation
Chunks → Embeddings → FAISS Index → Similarity Search → LLM Answer

🚀 QUICK SETUP:

1. Install dependencies:
   pip install -r requirements.txt
2. Configure .env (already set up with defaults)
3. Run the pipeline:
   python main.py
4. Use the comparison dashboard:
   streamlit run comparison_dashboard.py

📁 FILE STRUCTURE:

setup_embeddings.py
  ├─ Configure embedding model 
  ├─ Set chunk size, overlap
  └─ FAISS index configuration

create_vectordb.py
  ├─ Download PDF
  ├─ Chunk text (1000 tokens, 50 tokens overlap)
  ├─ Embed chunks
  └─ Store in FAISS index

vector_retrieval.py
  ├─ Load FAISS index
  ├─ Embed query
  ├─ Cosine similarity search (top-k)
  └─ Return ranked results

answer_generation.py
  ├─ Format context from chunks
  ├─ Create LLM prompt
  └─ Generate answer

main.py
  └─ Orchestrates full pipeline

comparison_dashboard.py
  └─ Streamlit app for side-by-side comparison

⚙️ CONFIGURATION:

Edit .env to customize:

EMBEDDING_MODEL= qwen3-embedding:latest

CHUNK_SIZE=1000
  • Larger = more context, slower
  • Smaller = faster, less context

TOP_K=5
  • Number of chunks to retrieve
  • More = slower but more context

🎯 WORKFLOW:

1. PDF → Text extraction
2. Text → Chunking (1000 token, 100 overlap)
3. Chunks → Embeddings
4. Embeddings → FAISS index (L2 distance)
5. Query → Embedded
6. Search → Top-5 similar chunks add mmr
7. Chunks → LLM prompt
8. LLM → Answer

⏱️ EXPECTED TIMING:

First run (create DB):    ~2-5 minutes (embedding all chunks)
Subsequent runs:          ~1-2 seconds (load cached index)
Retrieval:                ~100ms (FAISS search)
Answer generation:        ~10-30 seconds (LLM)

📊 METRICS TRACKED:

- Total processing time
- Per-step timing
- Chunks stored vs retrieved
- Context size
- Prompt size
- Similarity scores

🔍 COMPARISON WITH PAGEINDEX:

Vector-Based RAG:
  ✓ Simple, proven approach
  ✓ Fast retrieval (<100ms)
  ✓ Works with any document
  ✓ Easy to understand
  ✗ May miss context without chunking
  ✗ Similarity ≠ relevance

PageIndex (Vectorless):
  ✓ Preserves document structure
  ✓ Reasoning-based selection
  ✓ No artificial chunking
  ✓ Transparent retrieval
  ✗ Slower (requires LLM reasoning)
  ✗ API key required

🚀 NEXT STEPS:

1. Run vector-based RAG:
   python main.py
2. Compare both systems:
   streamlit run comparison_dashboard.py
3. Analyze differences:

   - Response quality
   - Token usage
   - Retrieval accuracy
   - Processing time

✨ Ready to start!
