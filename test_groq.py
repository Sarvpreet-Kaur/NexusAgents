from groq import Groq
from dotenv import load_dotenv, find_dotenv
import os

print("dotenv path:", find_dotenv())
load_dotenv()  # loads .env file
print("Loaded key:", os.getenv("GROQ_KEY_LLM")) 

client = Groq(api_key=os.getenv("GROQ_KEY_LLM"))

response = client.chat.completions.create(
    model="llama-3.1-8b-instant",
    messages=[
        {"role": "user", "content": "Hello Groq!"}
    ],
)

print(response.choices[0].message.content)
