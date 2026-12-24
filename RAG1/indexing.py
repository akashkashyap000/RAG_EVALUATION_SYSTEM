from dotenv import load_dotenv
from pathlib import Path
from .file_reader import extract_paragraphs
from langchain_core.vectorstores import InMemoryVectorStore
# from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = InMemoryVectorStore(embedding)

chunks = extract_paragraphs("pdfs/Penguins.pdf")

vector_store.add_texts(texts=chunks)

print(f"Indexed {len(chunks)} chunks")