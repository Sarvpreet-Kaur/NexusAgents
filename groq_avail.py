from groq import Groq
import os
from dotenv import load_dotenv
load_dotenv()

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
models = client.models.list()

print("\n=== AVAILABLE MODELS IN YOUR GROQ ACCOUNT ===\n")
for m in models.data:
    print("-", m.id)
