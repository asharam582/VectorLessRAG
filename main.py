#!/usr/bin/env python3
"""
PageIndex Vectorless RAG Framework - Main Runner with Real-time Streaming
Demonstrates complete workflow: document indexing → tree generation → reasoning-based retrieval → answer generation
"""

import time
from pageindexTreeGeneration import generate_tree_from_pdf
from reasoning_based_retrival import perform_reasoning_based_retrieval


def main():
    print("\n" + "="*70)
    print("🎯 PageIndex Vectorless RAG Framework - Complete Workflow")
    print("="*70)
    
    # Configuration
    pdf_url = "https://arxiv.org/pdf/2501.12948.pdf"
    query = "What are the conclusions in this document?"
    
    overall_start = time.time()
    
    # Step 1: Generate tree from PDF
    print(f"\n📚 Step 1: Tree Generation from PDF")
    print("-" * 70)
    step1_start = time.time()
    tree, doc_id = generate_tree_from_pdf(pdf_url=pdf_url)
    step1_time = time.time() - step1_start
    
    if tree is None:
        print("\n❌ Failed to generate tree. Please try again later.")
        return
    
    print(f"✓ Step 1 completed in {step1_time:.1f}s")
    
    # Step 2: Perform reasoning-based retrieval
    print(f"\n🔎 Step 2: Reasoning-Based Retrieval")
    print("-" * 70)
    step2_start = time.time()
    answer, reasoning = perform_reasoning_based_retrieval(tree, query=query)
    step2_time = time.time() - step2_start
    
    if answer is None:
        print("\n❌ Failed to generate answer.")
        return
    
    overall_time = time.time() - overall_start
    
    print("\n" + "="*70)
    print("✅ Workflow Complete!")
    print("="*70)
    print(f"\n📌 Document ID: {doc_id}")
    print(f"❓ Query: {query}")
    print(f"\n⏱️  Timing Summary:")
    print(f"   Step 1 (Tree Generation): {step1_time:.1f}s")
    print(f"   Step 2 (Retrieval & Answer): {step2_time:.1f}s")
    print(f"   Total: {overall_time:.1f}s ({overall_time/60:.1f} minutes)")
    print(f"\n✨ Successfully demonstrated vectorless RAG with PageIndex!")


if __name__ == "__main__":
    main()
