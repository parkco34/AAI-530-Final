
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Locate the project root
PROJECT_ROOT = Path(__file__).resolve().parent

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env", override=True)

# Retrieve API configuration
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL")

# Validate configuration
if not API_KEY:
    raise ValueError("GEMINI_API_KEY is missing from .env")

if not MODEL_NAME:
    raise ValueError("GEMINI_MODEL is missing from .env")

# Initialize Gemini client
client = genai.Client(api_key=API_KEY)


# Function to load system prompts
def load_prompt(filename):
    prompt_path = PROJECT_ROOT / "prompts" / filename

    return prompt_path.read_text(encoding="utf-8")


if __name__ == "__main__":
    print("Configuration loaded successfully.")
    print(f"Model: {MODEL_NAME}")
