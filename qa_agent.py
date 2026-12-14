from pathlib import Path
from typing import Any

from pypdf import PdfReader

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever

DOCS_DIR = "./docs"
DB_DIR = "./db"
CHAT_MODEL = "qwen3:4b-instruct"
EMBED_MODEL = "nomic-embed-text"
RETRIEVAL_K = 10
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80

SYSTEM_PROMPT = (
    "You are a precise question-answering assistant. "
    "Answer ONLY using facts present in the provided Context. "
    "When a question has multiple parts, answer each part using any relevant passage in the Context—facts do not need to appear in the same paragraph. "
    "Do NOT rely on outside knowledge or assume facts not written in the Context. "
    "If a fact is genuinely absent from the Context, state 'I do not know based on the provided documents' for that part."
)


def load_documents() -> list[Document]:
    docs = []
    for path in Path(DOCS_DIR).rglob("*"):
        if path.suffix.lower() in {".md", ".txt"}:
            docs.append(Document(
                page_content=path.read_text(encoding="utf-8", errors="ignore"),
                metadata={"source": str(path), "title": path.stem}
            ))
        elif path.suffix.lower() == ".pdf":
            text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
            docs.append(Document(
                page_content=text,
                metadata={"source": str(path), "title": path.stem}
            ))
    return docs


def build_indexed_chunks(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n---", "\n## ", "\n### ", "\n", ". ", " ", ""],
    )
    all_chunks: list[Document] = []
    for doc in docs:
        raw_splits = splitter.split_documents([doc])
        title = doc.metadata["title"]
        for idx, chunk in enumerate(raw_splits):
            chunk.page_content = f"[{title}]\n{chunk.page_content}"
            chunk.metadata["chunk_idx"] = idx
            all_chunks.append(chunk)
    return all_chunks


def get_retrievers():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    raw_docs = load_documents()
    chunks = build_indexed_chunks(raw_docs)

    chunk_lookup = {
        (c.metadata["source"], c.metadata["chunk_idx"]): c
        for c in chunks
    }

    if Path(DB_DIR).exists():
        print(f"Reusing existing vector DB in {DB_DIR}...")
        vs = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    else:
        print(f"Loaded {len(raw_docs)} documents -> {len(chunks)} contextual chunks. Building vectorstore...")
        vs = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=DB_DIR,
        )

    bm25 = BM25Retriever.from_documents(chunks)
    bm25.k = RETRIEVAL_K

    return vs, bm25, chunk_lookup


def expand_queries(llm: ChatOllama, query: str) -> list[str]:
    """Generates 2 keyword-rich search queries to bridge indirect wording (e.g., 'first appearance' -> character names)."""
    prompt = (
        "Generate 2 short keyword search queries to retrieve documents answering the question below. "
        "Include key character names, aliases, or movie titles directly. Output ONLY the 2 queries, one per line.\n\n"
        f"Question: {query}"
    )
    resp = llm.invoke(prompt).content.strip()
    extra = [line.strip("-•123. ") for line in resp.splitlines() if line.strip()][:2]
    return [query] + extra


def hybrid_window_search(
    vector_store, bm25, chunk_lookup: dict, queries: list[str], k: int = RETRIEVAL_K
) -> list[Document]:
    """Runs hybrid search across the original + expanded queries and expands top seeds with neighbor chunks."""
    seeds: list[Document] = []
    seen_keys = set()

    for q in queries:
        vector_docs = vector_store.similarity_search(q, k=k)
        keyword_docs = bm25.invoke(q)

        for v_doc, k_doc in zip(vector_docs, keyword_docs):
            for doc in (v_doc, k_doc):
                key = (doc.metadata["source"], doc.metadata["chunk_idx"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    seeds.append(doc)
                if len(seeds) >= k:
                    break
            if len(seeds) >= k:
                break
        if len(seeds) >= k:
            break

    expanded_keys = set()
    for seed in seeds:
        src = seed.metadata["source"]
        idx = seed.metadata["chunk_idx"]
        for neighbor_idx in (idx - 1, idx, idx + 1):
            if (src, neighbor_idx) in chunk_lookup:
                expanded_keys.add((src, neighbor_idx))

    return [chunk_lookup[key] for key in sorted(expanded_keys)]


class State(AgentState):
    context: list[Document]


class RetrieveDocumentsMiddleware(AgentMiddleware[State]):
    state_schema = State

    def __init__(self, vector_store, bm25, chunk_lookup, query_llm):
        self.vector_store = vector_store
        self.bm25 = bm25
        self.chunk_lookup = chunk_lookup
        self.query_llm = query_llm

    def before_model(self, state: State) -> dict[str, Any] | None:
        msg = state["messages"][-1]
        query = str(msg.content)

        queries = expand_queries(self.query_llm, query)
        docs = hybrid_window_search(
            self.vector_store, self.bm25, self.chunk_lookup, queries, k=RETRIEVAL_K
        )
        print(f"Expanded to {len(docs)} contextual window chunks. Sending to model...")

        context = "\n\n".join(
            f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
            for doc in docs
        )

        system_message = SystemMessage(
            content=f"{SYSTEM_PROMPT}\n\nContext:\n{context}"
        )

        return {
            "messages": [system_message],
            "context": docs,
        }


def build_agent(vector_store, bm25, chunk_lookup):
    model = ChatOllama(
        model=CHAT_MODEL,
        temperature=0,
        num_ctx=8192,
    )
    return create_agent(
        model=model,
        tools=[],
        middleware=[RetrieveDocumentsMiddleware(vector_store, bm25, chunk_lookup, model)],
        state_schema=State,
    )


def main():
    vector_store, bm25, chunk_lookup = get_retrievers()
    agent = build_agent(vector_store, bm25, chunk_lookup)

    print("\nReady! Ask questions about your documents.\n")

    while True:
        question = input("You: ").strip()
        if not question or question.lower() == "exit":
            break

        result = agent.invoke({
            "messages": [{"role": "user", "content": question}],
            "context": [],
        })

        print(f"\nAnswer: {result['messages'][-1].content}\n")
        print("Sources:")
        seen = set()
        for doc in result.get("context", []):
            source = doc.metadata.get("source", "unknown")
            if source not in seen:
                print("-", source)
                seen.add(source)
        print()


if __name__ == "__main__":
    main()