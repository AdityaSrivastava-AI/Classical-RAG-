from sentence_transformers import SentenceTransformer
import faiss
import os
import pickle
import numpy as np

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class VectorStore:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatL2(dim)
        self.text_chunks = []

    def add(self, embeddings, chunks):
        self.index.add(embeddings)
        self.text_chunks.extend(chunks)

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "wb") as f:
            pickle.dump(self.text_chunks, f)

    def load(self, path: str):
        self.index = faiss.read_index(os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "rb") as f:
            self.text_chunks = pickle.load(f)


class RAGPipeline:
    def __init__(self, vectorstore_path: str):
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)

        self.vector_store = VectorStore(dim=384)
        self.vector_store.load(vectorstore_path)

    def retrieve(self, query: str, top_k: int = 3):
        query_embedding = self.embedder.encode(
            [query],
            convert_to_numpy=True
        )

        distances, indices = self.vector_store.index.search(
            query_embedding, top_k
        )

        return [self.vector_store.text_chunks[i] for i in indices[0]]

    def generate(self, query: str, context_chunks):
        import ollama  # 👈 IMPORT MOVED HERE (CRITICAL FIX)

        context = "\n\n".join(context_chunks)

        prompt = f"""
You are a helpful assistant.
Answer the question strictly using the context below.
If you don't find the context strictly say "i don't have ans to your query please post correct question".

Context:
{context}

Question:
{query}

Answer:
"""

        response = ollama.chat(
            model="phi:latest",
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.2}
        )

        output = response["message"]["content"].strip()

        # HARD STOP ENFORCEMENT
        if output.lower().startswith("i don't have ans to your query please post correct question"):
         return "i don't have ans to your query please post correct question"

         return output.split("\n")[0]



           