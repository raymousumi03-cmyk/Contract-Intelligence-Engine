
import os
from dotenv import load_dotenv
from google import genai

# Step 1: Load environment variables
load_dotenv()

# Step 2: Get API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# Step 3: Create Gemini client
client = genai.Client(api_key=api_key)

# Step 4: Send question to Gemini
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explain what a legal contract is in simple words."
)

# Step 5: Print response
print("\nGemini Response:")
print(response.text)
