#!/usr/bin/env python3
"""
PageIndex Vectorless RAG - Test with cached tree (no new API calls)
Demonstrates improved JSON parsing and node selection
"""

import time
import json
from reasoning_based_retrival import perform_reasoning_based_retrieval
from setup_pageindex import utils

# Use the previously generated tree from your last run
cached_tree = [{'title': 'Abstract', 'node_id': '0000', 'summary': 'This text discusses the challenge of gen...'},
 {'title': '1 Introduction',
  'node_id': '0001',
  'summary': 'This text discusses the development of r...'},
 {'title': '2 DeepSeek-R1-Zero',
  'node_id': '0002',
  'summary': 'The text details the training of DeepSee...'},
 {'title': '3. DeepSeek-R1',
  'node_id': '0003',
  'summary': 'This text introduces DeepSeek-R1, an enh...'},
 {'title': '4 Experiment',
  'node_id': '0004',
  'summary': 'The text details the experimental evalua...'},
 {'title': '5 Ethics and Safety Statement',
  'node_id': '0005',
  'summary': 'The text addresses the ethical risks of ...'},
 {'title': '6 Conclusion, Limitation, and Future Wor...',
  'node_id': '0006',
  'summary': 'The text introduces DeepSeek-R1-Zero and...'},
 {'title': '7 Author List',
  'node_id': '0007',
  'summary': 'The text presents an author list organiz...'}]

def test_reasoning():
    """Test reasoning-based retrieval with different queries"""
    
    print("\n" + "="*70)
    print("🎯 Testing Improved JSON Parsing & Node Selection")
    print("="*70)
    
    queries = [
        "What are the conclusions in this document?",
        "What is the methodology and training approach?",
        "What were the experimental results?"
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n\n{'='*70}")
        print(f"TEST {i}: {query}")
        print(f"{'='*70}")
        
        answer, reasoning = perform_reasoning_based_retrieval(cached_tree, query=query)
        
        if answer:
            print(f"\n✅ SUCCESS - Got answer")
            print(f"Token count: {len(answer.split())}")
        else:
            print(f"\n❌ FAILED - No answer generated")
        
        # Add delay between requests
        if i < len(queries):
            print("\n⏳ Waiting before next query...")
            time.sleep(5)

if __name__ == "__main__":
    test_reasoning()
