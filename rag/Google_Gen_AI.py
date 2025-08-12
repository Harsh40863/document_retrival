import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pathlib import Path

# Load .env
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise EnvironmentError("GOOGLE_API_KEY is missing!")

# ✅ This now uses google-generativeai Gemini SDK (not v1beta!)
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro-001",  # This exact string is required!
    temperature=0.5,
    google_api_key=GOOGLE_API_KEY
)

def generate_answer_with_google(query, summary, doc_name):
    context = f"From document '{doc_name}':\n{summary}\n"
    prompt = (
        f"You are a knowledgeable and thorough assistant. The user asked: '{query}'.\n\n"
        "Below is some document context that serves as your primary reference. "
        "Your task is to provide a comprehensive and well-reasoned answer that expands upon this context with your own domain expertise. "
        "Ensure your response is rich in detail, avoids mere repetition of the provided context, and brings in additional insights where relevant. "
        "Focus on clarity, completeness, and avoid restating the context unnecessarily.\n\n"
        f"{context}\nAnswer:"
    )
    
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content
    except Exception as e:
        return f"❌ Error generating response: {e}"

