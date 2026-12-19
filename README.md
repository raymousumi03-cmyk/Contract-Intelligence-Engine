<img width="1892" height="897" alt="Screenshot 2026-12-19 122152" src="https://github.com/user-attachments/assets/06d02868-4472-4f5b-84eb-ed2a7b3ba59f" />

# Contract Intelligence Engine

An AI-powered application that uses Retrieval-Augmented Generation (RAG) to analyze contract PDF documents and answer user questions with relevant source references.

## Project Overview

The Contract Intelligence Engine helps users understand contract documents by extracting relevant information and generating answers using Google Gemini.

## Features

- Upload contract PDF documents.
- Extract text from PDF files.
- Split documents into meaningful chunks.
- Generate text embeddings.
- Store embeddings in ChromaDB.
- Retrieve relevant contract information using semantic search.
- Generate answers using Google Gemini.
- Display source references such as page numbers, clauses, and paragraphs.

## Technologies Used

- Python
- Streamlit
- Google Gemini API
- ChromaDB
- Sentence Transformers
- PyMuPDF

## RAG Architecture

PDF Upload → Text Extraction → Chunking → Embeddings → ChromaDB → Retrieval → Gemini Answer Generation

## Project Structure

```text
Contract_Intelligence_Engine/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
│
├── src/
│   ├── document_loader.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   └── answer_generation.py
│
└── data/
    └── uploaded_contracts/
```

## Installation

1. Clone this repository.
2. Create a virtual environment.
3. Install dependencies:

   pip install -r requirements.txt
4. Create a `.env` file and add your Gemini API key:

   GEMINI_API_KEY=your_api_key
5. Run the application:

   streamlit run app.py


