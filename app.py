import os
from typing import TypedDict, List

from dotenv import load_dotenv

from langchain_community.document_loaders import WikipediaLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Initial setup
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")

if not OPENAI_API_KEY and not OPENAI_BASE_URL:
    raise ValueError(
        "Please set the OPENAI_API_KEY and OPENAI_BASE_URL environment variables."
    )

# Topic selection
TOPICS = [
    "Artificial Intelligence",
    "History of the Internet",
]

# Load Wikipedia articles
def load_wikipedia_docs(topics: List[str]):
    all_docs = []

    for topic in topics:
        loader = WikipediaLoader(
            query=topic,
            load_max_docs=1,
            lang="en"
        )
        docs = loader.load()

        for doc in docs:
            doc.metadata["topic"] = topic

        all_docs.extend(docs)

    return all_docs

# Split into chunks
def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )
    return splitter.split_documents(docs)

# Embeddings + Chroma
def build_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="mixedbread-ai/mxbai-embed-large-v1"
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_wiki_db",
        collection_name="mini_rag_wikipedia"
    )
    return vectorstore
