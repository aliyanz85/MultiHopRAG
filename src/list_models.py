import os
import google.generativeai as genai

API_KEY = os.environ.get("GOOGLE_API_KEY", "")
if not API_KEY:
    print("Set GOOGLE_API_KEY environment variable first.")
    exit(1)

genai.configure(api_key=API_KEY)

print("Available models and supported methods:\n")
for m in genai.list_models():
    methods = ", ".join(m.supported_generation_methods)
    print(f"{m.name:<30}  supports -> {methods}")
