import os
from dotenv import load_dotenv
from pageindex import PageIndexClient
import pageindex.utils as utils

load_dotenv()

# Get your PageIndex API key from https://dash.pageindex.ai/api-keys
PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "YOUR_PAGEINDEX_API_KEY")

if PAGEINDEX_API_KEY == "YOUR_PAGEINDEX_API_KEY":
    print("⚠️  WARNING: PAGEINDEX_API_KEY not set. Please add it to .env file")
    print("Get your API key from: https://dash.pageindex.ai/api-keys")
    pi_client = None
else:
    pi_client = PageIndexClient(api_key=PAGEINDEX_API_KEY)
    print(f"✓ PageIndex client initialized")