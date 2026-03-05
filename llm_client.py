import openai

# Choose your preferred LLM for reasoning-based retrieval. In this example,we will try to use ollama based model to save cost.
import os
from openai import AzureOpenAI
import requests
from dotenv import load_dotenv
import json
import logging
import time
import sys

# Setup logging with timestamps
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

load_dotenv()

# ENV flag to switch provider
PROVIDER = os.getenv("LLM_PROVIDER") # "azure" or "ollama"
ENABLE_STREAMING = os.getenv("ENABLE_STREAMING", "true").lower() == "true"


if PROVIDER=="azure":
    client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-06-01-preview",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
    )
    DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o")
    logger.info(f"Using Azure OpenAI deployment {DEPLOYMENT_NAME}")


    def llm_generate(message) -> str:
        resp = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=message
        )
        return resp.choices[0].message.content


elif PROVIDER=="ollama":
    OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3-vl:latest")
    logger.info(f"Using Ollama model {OLLAMA_MODEL} at {OLLAMA_HOST}")

    def llm_generate(message, show_streaming=True) -> str:
        """
        Generate response from Ollama with real-time streaming.
        
        Args:
            message: User message (string or list of dicts)
            show_streaming: Show real-time token streaming
        
        Returns:
            Complete generated response
        """
        if isinstance(message, str):
            message = [{"role": "user", "content": message}]
        
        msg_preview = message[-1]['content'][:50].replace('\n', ' ')
        logger.info(f"🔄 Sending to Ollama: {msg_preview}...")
        print(f"\n📤 Request sent to Ollama model: {OLLAMA_MODEL}")
        print(f"⏳ Waiting for response...\n")
        
        start_time = time.time()
        token_count = 0
        
        try:
            resp = requests.post(f"{OLLAMA_HOST}/api/chat", json={
                "model": OLLAMA_MODEL,
                "messages": message,
                "stream": True
            }, stream=True, timeout=300)  # 5 minute timeout
            
            resp.raise_for_status()
            output = []
            
            if show_streaming:
                print("📝 Response: ", end="", flush=True)
            
            for line in resp.iter_lines():
                if line:
                    try:
                        data = json.loads(line.decode("utf-8"))
                        if "message" in data:
                            chunk = data["message"]["content"]
                            output.append(chunk)
                            token_count += 1
                            
                            if show_streaming:
                                sys.stdout.write(chunk)
                                sys.stdout.flush()
                        
                        if data.get("done", False):
                            elapsed = time.time() - start_time
                            logger.info(f"✅ Response complete: {token_count} tokens in {elapsed:.1f}s ({token_count/elapsed:.1f} tok/s)")
                            break
                    except json.JSONDecodeError:
                        logger.warning(f"Failed to decode line: {line}")
                        continue
            
            if show_streaming:
                print("\n")
            
            return "".join(output)
            
        except requests.exceptions.Timeout:
            logger.error(f"❌ Request timeout after 5 minutes")
            raise
        except requests.exceptions.ConnectionError:
            logger.error(f"❌ Connection error: Ollama not running at {OLLAMA_HOST}")
            raise

