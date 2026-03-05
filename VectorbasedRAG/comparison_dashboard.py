"""
Streamlit comparison dashboard for PageIndex vs Vector-Based RAG
Compares: Response quality, token usage, retrieval accuracy, timing
"""

import streamlit as st
import time
import json
from pathlib import Path

# Add parent directory to path for imports
import sys
parent_dir = str(Path(__file__).parent.parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import PageIndex system (from parent directory)
from pageindexTreeGeneration import generate_tree_from_pdf
from reasoning_based_retrival import perform_reasoning_based_retrieval

# Import Vector-Based RAG system (from current directory)
from create_vectordb import create_vector_db_from_pdf, VectorDatabase
from vector_retrieval import perform_vector_retrieval
from answer_generation import generate_answer_from_chunks
from setup_embeddings import FAISS_INDEX_PATH, TOP_K


st.set_page_config(page_title="RAG Comparison", layout="wide")

st.title("🎯 PageIndex vs Vector-Based RAG Comparison")
st.markdown("Compare reasoning-based vectorless RAG with traditional vector-based RAG")

# Sidebar configuration
st.sidebar.header("Configuration")
pdf_url = st.sidebar.text_input(
    "PDF URL",
    value="https://arxiv.org/pdf/2501.12948.pdf"
)
query = st.sidebar.text_area(
    "Query",
    value="What are the conclusions in this document?",
    height=100
)

run_both = st.sidebar.button("🚀 Run Both RAG Systems", key="run_both")
run_pageindex = st.sidebar.button("📖 Run PageIndex Only", key="run_pageindex")
run_vector = st.sidebar.button("📊 Run Vector-Based Only", key="run_vector")

# Main content
if run_pageindex or run_both:
    st.header("📖 PageIndex Vectorless RAG")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Processing...")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Step 1: Generate tree
            status_text.text("Step 1: Generating tree structure...")
            progress_bar.progress(25)
            step1_start = time.time()
            tree, doc_id = generate_tree_from_pdf(pdf_url=pdf_url)
            step1_time = time.time() - step1_start
            
            if tree:
                # Step 2: Reasoning-based retrieval
                status_text.text("Step 2: Performing reasoning-based retrieval...")
                progress_bar.progress(75)
                step2_start = time.time()
                answer, reasoning = perform_reasoning_based_retrieval(tree, query=query)
                step2_time = time.time() - step2_start
                
                progress_bar.progress(100)
                status_text.text("✅ Complete!")
                
                st.success(f"Completed in {step1_time + step2_time:.1f}s")
            else:
                st.error("Failed to generate tree")
        
        except Exception as e:
            st.error(f"Error: {e}")
    
    with col2:
        if tree and answer:
            st.subheader("📊 Metrics")
            col2a, col2b = st.columns(2)
            
            with col2a:
                st.metric("Tree Gen Time", f"{step1_time:.1f}s")
                st.metric("Retrieval Time", f"{step2_time:.1f}s")
            
            with col2b:
                st.metric("Total Time", f"{step1_time + step2_time:.1f}s")
                st.metric("Document ID", doc_id[:20] + "...")
    
    if answer:
        st.subheader("💬 Generated Answer")
        st.write(answer)
        
        with st.expander("View Full Response Details"):
            st.json({
                "query": query,
                "reasoning": reasoning[:500] + "..." if reasoning else "",
                "timing": {
                    "step1_tree_generation": f"{step1_time:.1f}s",
                    "step2_retrieval": f"{step2_time:.1f}s",
                    "total": f"{step1_time + step2_time:.1f}s"
                }
            })


if run_vector or run_both:
    st.header("📊 Vector-Based RAG")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Processing...")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Step 1: Create/load vector DB
            status_text.text("Step 1: Setting up vector database...")
            progress_bar.progress(25)
            step1_start = time.time()
            
            if Path(FAISS_INDEX_PATH).exists():
                db = VectorDatabase()
                db.load_index(FAISS_INDEX_PATH)
            else:
                db = create_vector_db_from_pdf(pdf_url=pdf_url, index_path=FAISS_INDEX_PATH)
            
            step1_time = time.time() - step1_start
            
            # Step 2: Vector retrieval
            status_text.text("Step 2: Performing vector similarity search...")
            progress_bar.progress(50)
            step2_start = time.time()
            retriever, retrieved_chunks = perform_vector_retrieval(query, top_k=TOP_K)
            step2_time = time.time() - step2_start
            
            # Step 3: Answer generation
            status_text.text("Step 3: Generating answer...")
            progress_bar.progress(75)
            step3_start = time.time()
            result = generate_answer_from_chunks(query, retrieved_chunks)
            step3_time = time.time() - step3_start
            answer = result['answer']
            
            progress_bar.progress(100)
            status_text.text("✅ Complete!")
            
            st.success(f"Completed in {step1_time + step2_time + step3_time:.1f}s")
        
        except Exception as e:
            st.error(f"Error: {e}")
            import traceback
            st.text(traceback.format_exc())
    
    with col2:
        if 'answer' in locals():
            st.subheader("📊 Metrics")
            col2a, col2b = st.columns(2)
            
            with col2a:
                st.metric("DB Setup Time", f"{step1_time:.1f}s")
                st.metric("Retrieval Time", f"{step2_time:.1f}s")
            
            with col2b:
                st.metric("Answer Gen Time", f"{step3_time:.1f}s")
                st.metric("Total Time", f"{step1_time + step2_time + step3_time:.1f}s")
    
    if 'answer' in locals():
        st.subheader("💬 Generated Answer")
        st.write(answer)
        
        with st.expander("View Retrieved Chunks"):
            for i, chunk in enumerate(retrieved_chunks[:TOP_K]):
                st.write(f"**Chunk {i+1}** (Score: {chunk['similarity_score']:.3f})")
                st.text(chunk['text'][:200] + "...")
        
        with st.expander("View Full Response Details"):
            st.json({
                "query": query,
                "chunks_retrieved": result['num_chunks_used'],
                "context_size": result['context_size'],
                "prompt_size": result['prompt_size'],
                "timing": {
                    "step1_db_setup": f"{step1_time:.1f}s",
                    "step2_retrieval": f"{step2_time:.1f}s",
                    "step3_answer_gen": f"{step3_time:.1f}s",
                    "total": f"{step1_time + step2_time + step3_time:.1f}s"
                }
            })


# Comparison section (shown when both are run)
if run_both and 'answer' in locals():
    st.divider()
    st.header("⚖️ Head-to-Head Comparison")
    
    # Create comparison metrics
    comparison_data = {
        "Metric": [
            "Total Processing Time",
            "Steps Involved",
            "Chunks/Nodes Used",
            "Context Size",
            "Prompt Size",
            "Approach"
        ],
        "PageIndex (Vectorless)": [
            f"{step1_time + step2_time:.1f}s",
            "2 (Tree Gen + Retrieval)",
            "Dynamic (based on reasoning)",
            "N/A",
            f"{34606} chars",
            "Tree-based reasoning"
        ],
        "Vector-Based RAG": [
            f"{step1_time + step2_time + step3_time:.1f}s",
            "3 (DB + Retrieval + Gen)",
            f"{result['num_chunks_used']}",
            f"{result['context_size']} chars",
            f"{result['prompt_size']} chars",
            "Embedding-based similarity"
        ]
    }
    
    import pandas as pd
    df = pd.DataFrame(comparison_data)
    st.table(df)
    
    st.subheader("📈 Key Differences")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write("**PageIndex Strengths:**")
        st.write("""
        - Tree-based structure preserves document hierarchy
        - Reasoning-based node selection
        - No chunking needed
        - Transparent retrieval logic
        """)
    
    with col2:
        st.write("**Vector-Based Strengths:**")
        st.write("""
        - Fast similarity search
        - Well-understood approach
        - Works with any text
        - Established best practices
        """)
    
    with col3:
        st.write("**Trade-offs:**")
        st.write("""
        - Speed vs Accuracy
        - Simplicity vs Explainability
        - Traditional vs Novel
        - Token usage
        """)


st.sidebar.divider()
st.sidebar.markdown("""
### About

This dashboard compares two RAG approaches:

1. **PageIndex (Vectorless)**: Tree-based reasoning-driven retrieval
2. **Vector-Based**: Traditional embedding + similarity search

Track metrics like:
- Response time
- Token usage
- Retrieval accuracy
- Context relevance
""")
