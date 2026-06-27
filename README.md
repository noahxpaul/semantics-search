# 🔍 Semantic Search Engine (Module 7 Project)

A semantic search engine built with **ChromaDB**, **Sentence Transformers**, and **Streamlit** that allows users to search across a document collection using vector embeddings instead of keyword matching.

## 🚀 Features

- 📚 Document ingestion from `.txt` / `.md` files  
- ✂️ Configurable chunking strategy (size + overlap)  
- 🧠 Semantic search using embeddings (`all-MiniLM-L6-v2`)  
- 🗄️ Persistent vector storage with ChromaDB  
- 🎯 Ranked search results with similarity scoring  
- 🎛️ Streamlit UI with filters and controls  
- 🧪 Chunking experiment (compare retrieval performance)  
- 📊 Evaluation framework (precision & recall)


## 📁 Project Structure
semantic-search/
├── app.py # Streamlit UI
├── ingest.py # Load + chunk + embed + store
├── search.py # Query ChromaDB
├── evaluate.py # Precision/recall evaluation
├── docs/ # Source documents
├── chroma_data/ # Persistent vector DB
├── requirements.txt
└── README.md


## ⚙️ Setup Instructions

### 1. Create virtual environment
python -m venv venv
source venv/bin/activate   # Mac/Linux

Install dependencies:
pip install -r requirements.txt


📥 Step 1: Ingest Documents
Build the vector database:
python ingest.py --chunk-size 500 --overlap 100
Try different chunk sizes:
python ingest.py --chunk-size 200
python ingest.py --chunk-size 800

🔍 Step 2: Run the App
Start Streamlit:
streamlit run app.py
Open:
http://localhost:8501

🧪 Chunking Experiment
This project evaluates how chunk size impacts retrieval quality.
Tested configurations:
200 characters
500 characters (baseline)
800 characters

Method:
Re-index documents with each chunk size
Run 5 fixed test queries

Compare:
Top results
Relevance scores
Precision / Recall

Key insight:
Smaller chunks → better precision (more targeted matches)
Larger chunks → better context but lower precision

📊 Evaluation Metrics
Precision = relevant retrieved / retrieved
Recall = relevant retrieved / relevant total

Run evaluation:
python evaluate.py

🧠 Architecture
User Query
   ↓
SentenceTransformer Embedding
   ↓
ChromaDB Vector Search
   ↓
Ranked Similar Chunks
   ↓
Streamlit UI Display