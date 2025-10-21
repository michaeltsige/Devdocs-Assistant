# override sqlite
import pysqlite3
import sys
sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")

# Imports
import os
import subprocess
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
import pickle
import time

# Vectorstore builder with Ollama
def build_vectorstore_ollama(
    data_dir: str,
    persist_dir: str,
    model_name="nomic-embed-text", 
    chunk_size=2000,
    chunk_overlap=150,
    batch_size=20,
    sleep_sec=0.5
):
    """
    Builds a Chroma vectorstore using Ollama embeddings.
    - Local embeddings → no quota limits
    - Automatically pulls the model if missing
    - Uses lightweight embeddings for Codespaces
    """

    print(f"Checking if model '{model_name}' is available...")
    installed_models = subprocess.run(["ollama", "list"], capture_output=True, text=True)
    if model_name not in installed_models.stdout:
        print(f"Model '{model_name}' not found locally. Pulling...")
        subprocess.run(["ollama", "pull", model_name], check=True)
        print(f"Model '{model_name}' downloaded successfully.")

    # ─── Read and concatenate .txt files ────────────────────────
    docs_text = ""
    for filename in os.listdir(data_dir):
        if filename.endswith(".txt"):
            path = os.path.join(data_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                docs_text += f.read() + "\n\n"
    if not docs_text.strip():
        raise ValueError("No .txt files found in data directory.")

    # Split text
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    texts = splitter.split_text(docs_text)
    print(f"Total chunks: {len(texts)}")

    # Use Ollama embeddings
    embeddings = OllamaEmbeddings(model=model_name)

    # Create Chroma directory
    os.makedirs(persist_dir, exist_ok=True)
    collection_name = "devdocs"

    # Cache for already embedded batches
    cache_file = os.path.join(persist_dir, "embedded_batches.pkl")
    if os.path.exists(cache_file):
        with open(cache_file, "rb") as f:
            embedded_indices = pickle.load(f)
        print(f"Resuming from cache, {len(embedded_indices)} batches already embedded")
    else:
        embedded_indices = set()

    # Batch embedding
    total_batches = ((len(texts) - 1) // batch_size) + 1
    for i in range(total_batches):
        if i in embedded_indices:
            continue
        batch = texts[i * batch_size:(i + 1) * batch_size]
        Chroma.from_texts(
            texts=batch,
            embedding=embeddings,
            persist_directory=persist_dir,
            collection_name=collection_name
        )
        print(f"Embedded batch {i + 1}/{total_batches}")
        embedded_indices.add(i)
        with open(cache_file, "wb") as f:
            pickle.dump(embedded_indices, f)
        time.sleep(sleep_sec)

    print(f"🎉 Vectorstore built and persisted to '{persist_dir}' with {len(texts)} chunks.")


# CLI
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join("data", "docs_clean"), help="Directory with .txt docs")
    parser.add_argument("--out", default="vectorstore", help="Where to persist Chroma files")
    parser.add_argument("--model", default="nomic-embed-text", help="Ollama model to use for embeddings")
    args = parser.parse_args()
    build_vectorstore_ollama(args.data, args.out, model_name=args.model)