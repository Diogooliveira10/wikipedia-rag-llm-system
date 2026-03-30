import os
from typing import TypedDict, List

from dotenv import load_dotenv

from langchain_community.document_loaders import WikipediaLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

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

# Simple similarity test
def similarity_test(vectorstore, query: str):
    results = vectorstore.similarity_search(query, k=3)

    print("\n=== SIMILARITY TEST ===")
    print(f"Question: {query}\n")

    for i, doc in enumerate(results, start=1):
        source = doc.metadata.get("source", "Wikipedia")
        topic = doc.metadata.get("topic", "N/A")
        preview = doc.page_content[:300].replace("\n", " ")
        print(f"[{i}] Topic: {topic}")
        print(f"Source: {source}")
        print(f"Excerpt: {preview}...\n")

    return results

# LangGraph state
class GraphState(TypedDict):
    question: str
    retrieved_docs: list
    context: str
    answer: str

# Prompt
prompt = ChatPromptTemplate.from_template(
    """ 
You are an assistant that answers questions based ONLY on the provided context.

Rules:
- Answer clearly, objectively, and with factual precision.
- Do not infer beyond the context.
- If the answer is not in the context, explicitly say that you did not find that information.
- When the context mentions a date, event, person, or place related to the answer, include those details.
- At the end, include citations in the format: [Source 1], [Source 2].

Context:
{context}

Question:
{question}
"""
)

# LLM
def build_llm():
    return ChatOpenAI(
        model="gpt-4o-mini",
        api_key=OPENAI_API_KEY,
        temperature=0.2
    )

llm = build_llm()

# Vectorstore global
VECTORSTORE = None

# Graph nodes
def retrieve_node(state: GraphState) -> GraphState:
    question = state["question"]
    docs = VECTORSTORE.similarity_search(question, k=4)

    return {
        **state,
        "retrieved_docs": docs
    }


def build_context_node(state: GraphState) -> GraphState:
    docs = state["retrieved_docs"]

    context_parts = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "Wikipedia")
        topic = doc.metadata.get("topic", "N/A")

        context_parts.append(
            f"[Source {i}] Topic: {topic}\n"
            f"Origin: {source}\n"
            f"Content: {doc.page_content}\n"
        )

    context = "\n\n".join(context_parts)

    return {
        **state,
        "context": context
    }


def generate_answer_node(state: GraphState) -> GraphState:
    chain = prompt | llm

    response = chain.invoke({
        "question": state["question"],
        "context": state["context"]
    })

    return {
        **state,
        "answer": response.content
    }

# Build the graph
def build_graph():
    graph = StateGraph(GraphState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("build_context", build_context_node)
    graph.add_node("generate_answer", generate_answer_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "build_context")
    graph.add_edge("build_context", "generate_answer")
    graph.add_edge("generate_answer", END)

    return graph.compile()

# Main
def main():
    global VECTORSTORE

    print("Loading Wikipedia articles...")
    docs = load_wikipedia_docs(TOPICS)
    print(f"Documents loaded: {len(docs)}")

    print("Splitting documents into chunks...")
    chunks = split_docs(docs)
    print(f"Chunks generated: {len(chunks)}")

    print("Creating vector database with Chroma...")
    VECTORSTORE = build_vectorstore(chunks)
    print("Vector database ready.\n")

    # Simple similarity test
    similarity_test(VECTORSTORE, "When was the term Artificial Intelligence coined, and in what context did it first appear?")

    # Graph
    app = build_graph()

    # Test question
    question = "When was the term Artificial Intelligence coined, and in what context did it first appear?"
    print("\n=== RUNNING MINI-RAG ===")
    print(f"Question: {question}\n")

    result = app.invoke({
        "question": question,
        "retrieved_docs": [],
        "context": "",
        "answer": ""
    })

    print("=== FINAL ANSWER ===")
    print(result["answer"])


if __name__ == "__main__":
    main()
