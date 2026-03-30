import os

from dotenv import load_dotenv

# Initial setup
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")

if not OPENAI_API_KEY and not OPENAI_BASE_URL:
    raise ValueError(
        "Please set the OPENAI_API_KEY and OPENAI_BASE_URL environment variables."
    )
