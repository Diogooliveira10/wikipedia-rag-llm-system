# 🌐 Mini-RAG with Wikipedia – Intelligent Q&A System using LangChain + LangGraph

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?style=flat-square&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-LLM_Framework-green?style=flat-square)
![LangGraph](https://img.shields.io/badge/LangGraph-Stateful_AI-blueviolet?style=flat-square)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?style=flat-square&logo=openai)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

---

## 🧠 Overview

This project implements a Mini Retrieval-Augmented Generation (RAG) system using Wikipedia as a knowledge base, enabling contextual question answering powered by Large Language Models (LLMs).

The application simulates a real-world AI pipeline, combining:

- Dynamic knowledge ingestion from Wikipedia
- Semantic search with vector embeddings
- Context-aware response generation
- Stateful orchestration using LangGraph

> 💡 Although developed in an academic context, this project was designed and implemented with a production-oriented mindset, applying real-world AI engineering practices.

---

## 🚀 Objective

Build an intelligent system capable of:

- Retrieving relevant information from Wikipedia articles
- Transforming raw text into semantic embeddings
- Performing similarity-based search in a vector database
- Injecting contextual information into LLM prompts
- Generating precise, grounded answers with source citations

---

## 🎯 Key Features

### 🌐 Wikipedia as Knowledge Base

- Uses WikipediaLoader to dynamically fetch real-world content
- Supports multiple topics for contextual comparison

### 🔍 Semantic Search (RAG Core)

- Text chunking for fine-grained retrieval
- Embeddings generated with `mixedbread-ai/mxbai-embed-large-v1`
- Vector storage with ChromaDB

### 🧠 Context-Aware Generation

- Responses are grounded strictly on retrieved context
- Prevents hallucinations by enforcing context-based answers
- Includes source references for transparency

### 🔄 Stateful Orchestration (LangGraph)

- Graph-based execution pipeline
- Clear separation of:
  - Retrieval
  - Context construction
  - Response generation

---

## 🏗️ Architecture

```text
User Question
        ↓
Vector Search (ChromaDB)
        ↓
Relevant Chunks Retrieved
        ↓
Context Injection (Prompt Template)
        ↓
LLM (GPT-4o-mini via OpenAI)
        ↓
LangGraph (State Management)
        ↓
Final Answer with Citations
```

---

## 🛠️ Tech Stack

| Layer           | Technology                            | Role in the project             |
| --------------- | ------------------------------------- | ------------------------------- |
| Language        | Python                                | Application foundation          |
| LLM Integration | LangChain + OpenAI                    | Prompting & response generation |
| Orchestration   | LangGraph                             | Stateful workflow management    |
| Data Source     | WikipediaLoader (LangChain Community) | Knowledge ingestion             |
| Embeddings      | HuggingFace (`mxbai-embed-large-v1`)  | Semantic representation         |
| Vector Database | ChromaDB                              | Similarity search & retrieval   |
| Config          | python-dotenv                         | Environment variable management |

---

## ⚙️ How It Works

1. Wikipedia articles are loaded dynamically
2. Documents are split into semantic chunks
3. Embeddings are generated using Hugging Face models
4. Data is stored in a local Chroma vector database
5. A user query triggers a similarity search
6. Relevant context is injected into the prompt
7. The LLM generates a grounded response with citations

---

## 🚀 Getting Started

### Prerequisites

- Python 3.13+
- pip or conda
- API key

### 1. Clone and set up the environment

```bash
# Clone the repository
git clone https://github.com/Diogooliveira10/wikipedia-rag-llm-system
cd wikipedia-rag-llm-system

# Create virtual environment
python -m venv .venv

# Activate environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Activate environment (macOS/Linux)
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -U langchain langchain-core langchain-community
pip install langchain-openai langchain-huggingface langchain-chroma
pip install langgraph chromadb sentence-transformers wikipedia python-dotenv
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=sk-...
```

### 4. Run the application

```bash
python app.py
```

---

## 📂 Project Structure

```
.
├── app.py                # Main application (RAG + LangGraph pipeline)
├── chroma_wiki_db/       # Vector database (auto-generated)
├── .env                  # Environment variables (ignored)
├── .gitignore
└── README.md
Python
```

---

## 🎓 Academic Context

This project was developed as part of the:

- 🎓 Formação em Inteligência Artificial
- 📍 Offered by Instituto ECOA PUC-Rio in partnership with Serratec

It corresponds to a practical activity from:

- 📌 Módulo 2 – IA em Ação: RAG para Respostas Inteligentes
- 🧪 Atividade prática: Montando um Mini-RAG com LangChain e Wikipedia

---

## 👨‍💻 Author

Developed by **Diogo Oliveira**

💼 Full Stack Developer | AI & LLM Enthusiast

Building intelligent systems with LLMs, RAG architectures, and modern AI frameworks.

🔗 [LinkedIn](https://www.linkedin.com/in/diiogo-oliveira-dev/) |
💻 [GitHub](https://github.com/Diogooliveira10)

## 🧠 Final Notes

This project demonstrates:

- Understanding of RAG architectures
- Practical use of vector databases and embeddings
- Ability to design modular AI pipelines
- Experience with stateful orchestration (LangGraph)

> 🚀 A strong foundation for building scalable, real-world AI applications.
