# PageIndex Vectorless RAG Framework

A reasoning-based, vectorless RAG framework that performs document retrieval in two steps:
1. Generate a tree structure index of documents
2. Perform reasoning-based retrieval through tree search

## ✨ Features

- **No Vectors Needed**: Uses document structure and LLM reasoning for retrieval
- **No Chunking Required**: Documents organized into natural sections
- **Human-like Retrieval**: Simulates how experts navigate documents
- **Transparent Process**: Retrieval based on reasoning, not approximate semantic search

## 📋 Project Structure

```
vectorless/
├── llm_client.py                 # LLM provider setup (Azure/Ollama)
├── setup_pageindex.py            # PageIndex API client initialization
├── pageindexTreeGeneration.py    # PDF document tree generation
├── reasoning_based_retrival.py   # LLM-based tree search & answer generation
├── main.py                       # Complete workflow runner
├── .env.example                  # Environment variables template
└── README.md                     # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install pageindex python-dotenv openai requests
```

### 2. Configure Environment

Copy `.env.example` to `.env` and update with your credentials:

```bash
cp .env.example .env
```

#### Option A: Using Ollama (Free, Local)

```env
LLM_PROVIDER=ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=mistral

# Optional: PageIndex API key
PAGEINDEX_API_KEY=your_pageindex_api_key_here
```

**Install Ollama:**
- Download from: https://ollama.ai
- Pull a model: `ollama pull mistral`
- Start: `ollama serve`

#### Option B: Using Azure OpenAI

```env
LLM_PROVIDER=azure
AZURE_OPENAI_API_KEY=your_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o

# Required: PageIndex API key
PAGEINDEX_API_KEY=your_pageindex_api_key_here
```

**Get PageIndex API Key:**
- Sign up at: https://dash.pageindex.ai/api-keys
- Copy your API key to `.env`

### 3. Run the Complete Workflow

```bash
python main.py
```

## 📖 File Descriptions

### `llm_client.py`
Configures and manages LLM provider selection (Azure OpenAI or Ollama).

**Key Function:**
- `llm_generate(message)`: Sends prompts to the LLM and returns responses

**Configuration:**
- Reads `LLM_PROVIDER` from environment variables
- Handles both string and message list formats
- Supports streaming responses for Ollama

### `setup_pageindex.py`
Initializes the PageIndex API client for document indexing.

**Key Components:**
- `PAGEINDEX_API_KEY`: Your API credentials
- `pi_client`: PageIndexClient instance
- `utils`: PageIndex utility functions

**Usage:**
```python
from setup_pageindex import pi_client, utils
```

### `pageindexTreeGeneration.py`
Converts PDF documents into hierarchical tree structures.

**Key Function:**
- `generate_tree_from_pdf(pdf_url=None, pdf_path=None)`: 
  - Downloads PDF from URL or uses local file
  - Submits to PageIndex for tree generation
  - Polls until complete
  - Returns tree structure and document ID

**Example:**
```python
from pageindexTreeGeneration import generate_tree_from_pdf

tree, doc_id = generate_tree_from_pdf(
    pdf_url="https://arxiv.org/pdf/2501.12948.pdf"
)
```

### `reasoning_based_retrival.py`
Performs intelligent retrieval using LLM reasoning on the tree structure.

**Key Function:**
- `perform_reasoning_based_retrieval(tree, query)`:
  - Uses LLM to identify relevant nodes
  - Extracts context from selected nodes
  - Generates answers based on retrieved context
  - Returns answer and reasoning process

**Example:**
```python
from reasoning_based_retrival import perform_reasoning_based_retrieval

answer, reasoning = perform_reasoning_based_retrieval(
    tree, 
    query="What are the main conclusions?"
)
```

### `main.py`
Complete workflow combining all components.

## 🔄 Workflow Explanation

### Step 1: Tree Generation
```
PDF Document → PageIndex Service → Tree Structure
                                    (nodes with hierarchical relationships)
```

The tree organizes documents into natural sections:
- Each node has: ID, title, summary, text, page number
- Maintains hierarchical parent-child relationships
- Preserves document structure without artificial chunking

### Step 2: Reasoning-Based Retrieval
```
Query → LLM Reasoning → Relevant Nodes → Context Extraction → Answer Generation
        (uses tree)     (identified)     (from nodes)         (with LLM)
```

**Process:**
1. **Tree Search**: LLM analyzes tree structure and identifies relevant nodes
2. **Reasoning Display**: Shows LLM's reasoning about node relevance
3. **Context Extraction**: Combines text from selected nodes
4. **Answer Generation**: LLM generates answer from extracted context

## 📊 Example Output

```
🔍 Query: What are the conclusions in this document?

============================================================
STEP 1: Reasoning-Based Tree Search
============================================================

📝 Sending query to LLM for tree search...

💬 LLM Reasoning Process:
The document discusses key conclusions in sections labeled "Conclusion" 
and "Results". Nodes with IDs node_8, node_12, and node_15 are most 
relevant as they contain concluding remarks and future work.

📋 Retrieved Relevant Nodes:
  • Conclusions [Page 15] (ID: node_8)
  • Results Summary [Page 12] (ID: node_12)
  • Future Work [Page 18] (ID: node_15)

============================================================
STEP 2: Extract Context from Retrieved Nodes
============================================================

📄 Retrieved Context Summary (first 1000 chars):
[Context excerpt shown here...]

============================================================
STEP 3: Generate Answer from Context
============================================================

🤖 Generating answer with LLM...

✅ Generated Answer:
The document concludes that [answer based on retrieved context]...
```

## 🔧 Troubleshooting

### PageIndex API Key Not Set
```
⚠️  WARNING: PAGEINDEX_API_KEY not set. Please add it to .env file
```
**Solution**: Get key from https://dash.pageindex.ai/api-keys

### Ollama Not Running
```
requests.exceptions.ConnectionError: Connection refused
```
**Solution**: Start Ollama: `ollama serve`

### Tree Generation Timeout
- PageIndex may take time to process large PDFs
- Try again after a few minutes
- Check PageIndex dashboard for status

### Invalid JSON Response from LLM
- Ollama models sometimes struggle with strict JSON format
- Try a different model: `ollama pull neural-chat`
- Or switch to Azure OpenAI for more reliable responses

## 🎯 Advanced Usage

### Custom PDF Processing
```python
from pageindexTreeGeneration import generate_tree_from_pdf
from reasoning_based_retrival import perform_reasoning_based_retrieval

# Use local PDF
tree, doc_id = generate_tree_from_pdf(pdf_path="/path/to/document.pdf")

# Ask multiple questions
queries = [
    "What are the main findings?",
    "Who are the authors?",
    "What methodology was used?"
]

for query in queries:
    answer, reasoning = perform_reasoning_based_retrieval(tree, query)
    print(f"\nQ: {query}\nA: {answer}\n")
```

### Using Different LLM Models
Edit `.env`:
```env
OLLAMA_MODEL=neural-chat  # or: llama2, orca-mini, etc.
```

Pull new model:
```bash
ollama pull neural-chat
```

## 📚 Additional Resources

- **PageIndex Docs**: https://docs.pageindex.ai
- **PageIndex GitHub**: https://github.com/VectifyAI/PageIndex
- **Ollama Models**: https://ollama.ai/library
- **Azure OpenAI Docs**: https://learn.microsoft.com/en-us/azure/cognitive-services/openai/

## 📝 License

This project demonstrates the PageIndex vectorless RAG framework.

## 🤝 Support

For issues with:
- **PageIndex**: Check https://docs.pageindex.ai or contact PageIndex support
- **Ollama**: Visit https://ollama.ai
- **This Implementation**: Review the code comments and docstrings
