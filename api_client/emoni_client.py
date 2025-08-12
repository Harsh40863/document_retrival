# api_clients/emioni_client.py
import requests

def query_emioni_api(query, summary, doc_name):
    payload = {
        "query": query,
        "summary": summary,
        "document": doc_name
    }

    try:
        response = requests.post("https://api.emioni.ai/your-endpoint", json=payload)
        response.raise_for_status()
        return response.json().get("answer", "No answer returned.")
    except Exception as e:
        print("Emioni API Error:", e)
        return "⚠️ Failed to get response from Emioni."
