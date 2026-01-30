Classic RAG-Based PDF Question Answering System

A fully local, cost-free Retrieval-Augmented Generation (RAG) system that allows users to ask questions over PDF documents and receive grounded answers strictly based on the document content.
The system runs entirely offline, uses no paid APIs, and is optimized for low-memory environments.

Features

PDF-based Question Answering
Semantic Retrieval using FAISS
Context-aware responses using RAG
Local Lightweight LLM (Phi via Ollama)
Hallucination control (answers only from document context)
Runs fully offline
Optimized to work under ~1.5 GB RAM

System Architecture (High-Level)

PDF Documents
     
Text Extraction (PyMuPDF)
     
Chunking with Overlap
     
Embeddings (SentenceTransformers - MiniLM)
     
Vector Store (FAISS)
     
Semantic Retrieval (Top-K Chunks)
     
Local LLM (Phi via Ollama)
     
Final Answer


Tech Stack
Language: Python
Backend: FastAPI
PDF Parsing: PyMuPDF
Embeddings: SentenceTransformers (all-MiniLM-L6-v2)
Vector Database: FAISS (CPU)
LLM: Phi (via Ollama)

Package Manager: uv


Project Structure
classic-rag-pdf/
│
├── app/
│   ├── ingest.py      # PDF ingestion & embedding pipeline
│   ├── rag.py         # Retrieval + generation logic
│   └── main.py        # FastAPI application
│
├── data/
│   └── pdfs/          # PDF files to be ingested
│
├── vectorstore/
│   ├── index.faiss    # FAISS vector index
│   └── chunks.pkl     # Stored text chunks



How It Works
1️)Document Ingestion 

PDFs are placed inside data/pdfs/

Text is extracted and split into overlapping chunks

Each chunk is converted into an embedding

Embeddings are stored in a FAISS vector index

2️)Query-Time Retrieval 

User question is embedded

FAISS retrieves top-K relevant chunks

Retrieved context is passed to the LLM

LLM generates an answer strictly from the context
