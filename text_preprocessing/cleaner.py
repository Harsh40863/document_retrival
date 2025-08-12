# textpreprocessing/cleaner.py
import re
import nltk

# Download NLTK data if needed (this only runs once)
nltk.download('punkt', quiet=True)

def clean_text(text: str) -> str:
    """
    Clean the input text by normalizing spaces and removing unwanted characters.
    """
    # Normalize multiple spaces and newlines to a single space
    text = re.sub(r'\s+', ' ', text)
    # Optionally remove non-alphanumeric characters except punctuation
    text = re.sub(r'[^A-Za-z0-9.,;:!?() ]+', '', text)
    return text.strip()

if __name__ == "__main__":
    sample = "This   is a sample text!! With $$$ extra   characters."
    print("Cleaned text:", clean_text(sample))
