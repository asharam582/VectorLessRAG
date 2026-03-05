import os
import requests
import time
from setup_pageindex import pi_client, utils

# You can also use our GitHub repo to generate PageIndex tree
# https://github.com/VectifyAI/PageIndex

def generate_tree_from_pdf(pdf_url=None, pdf_path=None):
    """
    Generate PageIndex tree from a PDF document.
    
    Args:
        pdf_url: URL to download PDF from (e.g., arXiv)
        pdf_path: Local path to PDF file
    
    Returns:
        tree: PageIndex tree structure
        doc_id: Document ID for future reference
    """
    if pi_client is None:
        raise RuntimeError("PageIndex client not initialized. Please set PAGEINDEX_API_KEY.")
    
    # If URL provided, download the PDF
    if pdf_url and not pdf_path:
        pdf_path = os.path.join("data", pdf_url.split('/')[-1])
        os.makedirs(os.path.dirname(pdf_path), exist_ok=True)
        
        print(f"📥 Downloading from: {pdf_url}")
        response = requests.get(pdf_url)
        with open(pdf_path, "wb") as f:
            f.write(response.content)
        print(f"✓ Downloaded to: {pdf_path}")
    
    # Submit document to PageIndex
    print(f"\n📄 Submitting document to PageIndex...")
    doc_id = pi_client.submit_document(pdf_path)["doc_id"]
    print(f"✓ Document Submitted with ID: {doc_id}")
    
    # Poll for tree generation completion
    print(f"\n⏳ Waiting for tree generation...")
    max_attempts = 60
    attempt = 0
    while attempt < max_attempts:
        if pi_client.is_retrieval_ready(doc_id):
            print(f"✓ Tree generation complete!")
            tree = pi_client.get_tree(doc_id, node_summary=True)['result']
            print(f"\n📊 Document Tree Structure:")
            utils.print_tree(tree)
            return tree, doc_id
        
        attempt += 1
        if attempt < max_attempts:
            print(f"  Attempt {attempt}/{max_attempts}... waiting 5 seconds")
            time.sleep(5)
    
    print("⚠️  Tree generation timed out. Please try again later.")
    return None, doc_id


# Main execution
if __name__ == "__main__":
    # Example: Download and generate tree from arXiv paper
    pdf_url = "https://arxiv.org/pdf/2501.12948.pdf"
    tree, doc_id = generate_tree_from_pdf(pdf_url=pdf_url)