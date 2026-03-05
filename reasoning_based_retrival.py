import json
import time
import re
from setup_pageindex import utils
from llm_client import llm_generate


def extract_json_from_text(text):
    """
    Extract JSON from text that might have other content.
    Tries multiple strategies to find valid JSON.
    
    Args:
        text: Text that may contain JSON
    
    Returns:
        Parsed JSON object or None
    """
    # Try direct parsing first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Try to find JSON in markdown code blocks (```json ... ```)
    json_code_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
    match = re.search(json_code_pattern, text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    
    # Try to find JSON in curly braces - be greedy to get complete JSON
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    match = re.search(json_pattern, text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    
    # Look for array pattern within text
    array_pattern = r'\[\s*["\']?[0-9]{4}["\']?.*?\]'
    array_match = re.search(array_pattern, text, re.DOTALL)
    if array_match:
        try:
            node_list = json.loads(array_match.group())
            return {"node_list": node_list, "thinking": "Extracted from text"}
        except json.JSONDecodeError:
            pass
    
    # Try to fix common JSON issues
    fixed_text = text.strip()
    
    # Remove markdown formatting if present
    if fixed_text.startswith('```'):
        fixed_text = fixed_text.split('```')[1]
        if fixed_text.startswith('json'):
            fixed_text = fixed_text[4:]
        fixed_text = fixed_text.strip()
    
    # Add braces if missing
    if not fixed_text.startswith('{'):
        json_start = fixed_text.find('{')
        if json_start != -1:
            fixed_text = fixed_text[json_start:]
    
    if not fixed_text.endswith('}'):
        json_end = fixed_text.rfind('}')
        if json_end != -1:
            fixed_text = fixed_text[:json_end+1]
    
    # Try parsing again
    try:
        return json.loads(fixed_text)
    except json.JSONDecodeError:
        return None


def perform_reasoning_based_retrieval(tree, query="What are the conclusions in this document?"):
    """
    Perform reasoning-based retrieval using LLM tree search with streaming.
    
    Args:
        tree: PageIndex tree structure
        query: User question to answer
    
    Returns:
        answer: Generated answer based on retrieved context
        reasoning: LLM reasoning process
    """
    print(f"\n🔍 Query: {query}")
    print("\n" + "="*60)
    print("STEP 1: Reasoning-Based Tree Search")
    print("="*60)
    
    # Prepare tree without text for reasoning
    print("\n⚙️  Preparing document tree structure...")
    tree_without_text = utils.remove_fields(tree.copy(), fields=['text'])
    tree_json = json.dumps(tree_without_text, indent=2)
    print(f"✓ Tree structure ready ({len(tree_json)} chars)")
    
    # Create detailed search prompt that encourages comprehensive reasoning
    search_prompt = f"""Analyze this document structure to find ALL nodes relevant to the question.

QUESTION: {query}

DOCUMENT STRUCTURE:
{tree_json}

TASK: Identify ALL sections that help answer the question. Be thorough and comprehensive.

RESPONSE FORMAT - Return ONLY this JSON structure (no other text before or after):
{{
    "thinking": "Detailed analysis of which nodes are most relevant and why. Explain your reasoning comprehensively.",
    "node_list": ["0001", "0002", "0006"]
}}

Important: Include nodes for context, methodology, results, AND conclusions. Return valid JSON only."""
    
    # Get LLM reasoning with streaming
    print(f"\n📝 Sending to LLM ({len(search_prompt)} chars)...")
    print(f"⏱️  Starting LLM inference...\n")
    
    step1_start = time.time()
    tree_search_result = llm_generate(search_prompt, show_streaming=True)
    step1_time = time.time() - step1_start
    
    print(f"\n✓ Step 1 complete ({step1_time:.1f}s)")
    
    # Parse JSON with fallback handling
    print("\n⚙️  Parsing response...")
    tree_search_result_json = extract_json_from_text(tree_search_result)
    
    # If first attempt failed, show what we got and retry
    if tree_search_result_json is None:
        print(f"\n⚠️  Response was not valid JSON")
        print(f"Raw response (first 500 chars): {tree_search_result[:500]}")
        print(f"\n🔄 Retrying with explicit JSON-only format...")
        
        # Retry with ultra-explicit prompt asking for node IDs in list format
        node_titles = [
            f"'{n.get('node_id')}' = {n.get('title')}" 
            for n in tree_without_text 
            if isinstance(n, dict) and 'node_id' in n
        ][:15]  # Show first 15 nodes to keep prompt manageable
        
        simple_prompt = f"""TASK: Find the node IDs relevant to this question:
{query}

AVAILABLE NODES:
{chr(10).join(node_titles)}

OUTPUT FORMAT: Return ONLY this JSON (no text before or after):
{{"node_list": ["0001", "0006"], "thinking": "Explanation"}}

Which node IDs are most relevant? Return valid JSON only."""
        
        tree_search_result = llm_generate(simple_prompt, show_streaming=True)
        tree_search_result_json = extract_json_from_text(tree_search_result)
        
        if tree_search_result_json is None:
            print(f"\n❌ Still unable to parse response")
            print(f"Response: {tree_search_result[:300]}")
            return None, None
        
        print(f"✓ Successfully parsed fallback response")
    else:
        print(f"✓ Parsed response successfully")
    
    # Display reasoning
    print('\n💬 LLM Analysis:')
    print("-" * 60)
    if 'thinking' in tree_search_result_json:
        reasoning = tree_search_result_json['thinking']
        print(f"{reasoning}")
    
    # Create node mapping and display retrieved nodes
    node_map = utils.create_node_mapping(tree)
    retrieved_nodes = tree_search_result_json.get("node_list", [])
    
    print(f'\n📋 Retrieved {len(retrieved_nodes)} Relevant Nodes:')
    print("-" * 60)
    for node_id in retrieved_nodes:
        if node_id in node_map:
            node = node_map[node_id]
            page_info = f"Page {node.get('page_index', 'N/A')}" if 'page_index' in node else "N/A"
            print(f"  • {node.get('title', 'Untitled')} [{page_info}] (ID: {node_id})")
    
    
    
    # Step 2: Extract context from retrieved nodes
    print("\n" + "="*60)
    print("STEP 2: Extract Context from Retrieved Nodes")
    print("="*60)
    
    step2_start = time.time()
    node_list = tree_search_result_json.get("node_list", [])
    
    print(f"\n⚙️  Extracting text from {len(node_list)} nodes...")
    relevant_content = "\n\n".join(
        node_map[node_id].get("text", "") 
        for node_id in node_list 
        if node_id in node_map
    )
    step2_time = time.time() - step2_start
    
    print(f"✓ Extracted {len(relevant_content)} characters ({step2_time:.2f}s)")
    print(f"\n📄 Context Preview (first 500 chars):\n")
    print("-" * 60)
    if relevant_content:
        preview = relevant_content[:500]
        print(preview + ("..." if len(relevant_content) > 500 else ""))
    else:
        print("⚠️  No content extracted.")
    
    # Step 3: Generate answer
    print("\n" + "="*60)
    print("STEP 3: Generate Answer from Context")
    print("="*60)
    
    answer_prompt = f"""Answer the question based on the context:

Question: {query}
Context: {relevant_content}

Provide a clear, concise answer based only on the context provided.
"""
    
    print(f"\n📝 Sending answer generation request ({len(answer_prompt)} chars)...")
    print(f"⏱️  Generating final answer...\n")
    
    step3_start = time.time()
    answer = llm_generate(answer_prompt, show_streaming=True)
    step3_time = time.time() - step3_start
    
    print(f"\n✓ Step 3 complete ({step3_time:.1f}s)")
    print(f"\n✅ Generated Answer:\n")
    print("-" * 60)
    print(answer)
    
    return answer, tree_search_result_json.get('thinking', '')


# Main execution
if __name__ == "__main__":
    # This will be called after tree generation
    # Example usage:
    # from pageindexTreeGeneration import generate_tree_from_pdf
    # tree, doc_id = generate_tree_from_pdf(pdf_url="...")
    # answer, reasoning = perform_reasoning_based_retrieval(tree, query="Your question here")
    pass