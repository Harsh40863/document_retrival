from transformers import T5ForConditionalGeneration, T5Tokenizer

model_name = "google/flan-t5-base"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

def generate_answer_with_rag(query, summary, doc_name):
    prompt = (
        f"You are a highly knowledgeable assistant. Your task is to answer the following question using only the information provided below.\n\n"
        f"User Question: \"{query}\"\n\n"
        f"Context (extracted from the document titled \"{doc_name}\"):\n{summary}\n\n"
        "Important:\n"
        "- Do not change any names or details in the context. If the user's question specifically mentions 'Virat Kohli', "
        "ensure that your answer uses 'Virat Kohli' and does not invent other names.\n"
        "- If the context does not contain sufficient details (e.g., the age or other specifics), state: "
        "\"Insufficient context to answer this question.\"\n\n"
        "Answer:"
    )

    inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
    outputs = model.generate(
        **inputs,
        max_length=150,
        min_length=50,
        num_beams=6,
        temperature=0.3,
        early_stopping=True,
        no_repeat_ngram_size=3
    )
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    return answer
