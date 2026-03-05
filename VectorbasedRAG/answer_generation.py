"""
LLM-based answer generation from retrieved chunks
"""
import json
import logging
import requests
from openai import AzureOpenAI
from dotenv import load_dotenv
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

# LLM configuration
PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3-vl:latest")


def initialize_llm():
    """Initialize LLM based on provider"""
    if PROVIDER == "azure":
        client = AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version="2024-06-01-preview",
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
        )
        return client, "azure"
    else:
        return None, "ollama"


def llm_generate(message, provider_type="ollama"):
    """Generate response from LLM"""
    if isinstance(message, str):
        message = [{"role": "user", "content": message}]
    
    if provider_type == "azure":
        client, _ = initialize_llm()
        deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o")
        resp = client.chat.completions.create(
            model=deployment_name,
            messages=message
        )
        return resp.choices[0].message.content
    
    else:  # ollama
        logger.info(f"🔄 Sending to Ollama: {message[-1]['content'][:50]}...")
        resp = requests.post(f"{OLLAMA_HOST}/api/chat", json={
            "model": OLLAMA_MODEL,
            "messages": message,
            "stream": False
        }, timeout=300)
        
        resp.raise_for_status()
        response_data = resp.json()
        return response_data["message"]["content"]


def generate_answer_from_chunks(query, retrieved_chunks, provider_type="ollama"):
    """
    Generate answer from retrieved chunks
    
    Args:
        query: Original user query
        retrieved_chunks: List of retrieved chunk results
        provider_type: LLM provider
    
    Returns:
        Generated answer and metadata
    """
    
    # Prepare context from chunks
    context_parts = []
    for chunk in retrieved_chunks:
        context_parts.append(f"[Chunk {chunk['chunk_id']} - Score: {chunk['similarity_score']:.3f}]\n{chunk['text']}")
    
    context = "\n\n---\n\n".join(context_parts)
    
    print(f"\n📄 Context prepared from {len(retrieved_chunks)} chunks")
    print(f"💾 Total context size: {len(context)} characters")
    
    # Create answer generation prompt
    answer_prompt = f"""Based on the provided context, answer the following question concisely and accurately.

Question: {query}

Context:
{context}

Answer:"""
    
    print(f"\n🤖 Generating answer with LLM...")
    print(f"📝 Prompt size: {len(answer_prompt)} characters")
    
    # Generate answer
    answer = llm_generate(answer_prompt, provider_type=provider_type)
    
    print(f"✅ Answer generated")
    
    return {
        "answer": answer,
        "query": query,
        "num_chunks_used": len(retrieved_chunks),
        "context_size": len(context),
        "prompt_size": len(answer_prompt),
        "chunks": retrieved_chunks
    }


if __name__ == "__main__":
    # Example usage
    query = "What are the conclusions?"
    chunks = [
        {
            "chunk_id": 0,
            "similarity_score": 0.9,
            "text": "The conclusions show..."
        }
    ]
    
    result = generate_answer_from_chunks(query, chunks)
    print(f"\n✅ Answer: {result['answer']}")
