import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

try:
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content("Hello Gemini! Are you alive?")
    print("Key is valid. Gemini says:", response.text)
except Exception as e:
    print(" Invalid or wrong key:", e)
