"""
rag/retriever.py - RAG Retriever for AI-FileFlow
Searches the FAISS index for relevant chunks,
then sends them to Claude API for a final answer.

Returns BOTH:
- 'sources' (filenames, for display)
- 'file_paths' / 'best_match_path' (full paths, for chaining in multi-step plans)
"""

import anthropic
import numpy as np
from pathlib import Path
from config import (
    ANTHROPIC_API_KEY,
    CLAUDE_MODEL,
    MAX_TOKENS,
    MAX_RETRIEVED_CHUNKS
)


class Retriever:

    def __init__(self, indexer):
        """
        indexer: an Indexer instance that already has a built/loaded index.
        """
        self.indexer = indexer
        self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # ============================================================
    # Search: find top-k relevant chunks
    # ============================================================
    def search(self, query: str, top_k: int = None) -> list:
        if not self.indexer.is_ready():
            return []

        top_k = top_k or MAX_RETRIEVED_CHUNKS

        query_embedding = self.indexer.embedding_model.encode(
            [query],
            convert_to_numpy=True
        ).astype("float32")

        distances, indices = self.indexer.index.search(query_embedding, top_k)

        # Build lookup by chunk_id (not list position)
        id_to_chunk = {c["chunk_id"]: c for c in self.indexer.chunks}

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            chunk = id_to_chunk.get(int(idx))
            if chunk is None:
                continue
            results.append({
                "text":        chunk["text"],
                "source":      chunk["source"],
                "source_name": Path(chunk["source"]).name,
                "chunk_id":    chunk["chunk_id"],
                "score":       float(dist)
            })

        return results

    # ============================================================
    # Ask: search + send to Claude for final answer
    # ============================================================
    def ask(self, question: str) -> dict:
        """
        Full RAG pipeline:
        1. Search for relevant chunks
        2. Build context from chunks
        3. Ask Claude for a final answer

        Returns:
        {
            "answer": str,
            "sources": list of filenames,        # for display in UI
            "file_paths": list of full paths,    # for multi_step chaining
            "best_match_path": str or None,      # the most relevant file
            "chunks_used": int
        }
        """
        # Step 1: retrieve relevant chunks
        chunks = self.search(question)

        if not chunks:
            return {
                "answer": "I couldn't find any relevant information in your files. "
                          "Make sure the folder is indexed first.",
                "sources": [],
                "file_paths": [],
                "best_match_path": None,
                "chunks_used": 0
            }

        # Step 2: build context string
        context_parts = []
        sources_seen = set()
        paths_seen = []          # keep order = relevance
        best_match_path = chunks[0]["source"]   # lowest L2 dist = best match

        for chunk in chunks:
            context_parts.append(
                f"[Source: {chunk['source']}]\n{chunk['text']}"
            )
            sources_seen.add(chunk["source_name"])
            if chunk["source"] not in paths_seen:
                paths_seen.append(chunk["source"])

        context = "\n\n---\n\n".join(context_parts)

        # Step 3: ask Claude
        prompt = f"""You are a helpful assistant answering questions about the user's files.

Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't have enough information in the indexed files."
Always state the exact file path shown after "Source:" in the context above
(not just the file name) when telling the user where you found the answer.

Be direct and concise. Do NOT add greetings ("Hello!"), closing remarks, or
offers to help further ("Is there anything else..."). Just answer the
question and state the file path — nothing before or after it.

Context from files:
{context}

Question: {question}

Answer:"""

        try:
            response = self.client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=MAX_TOKENS,
                messages=[{"role": "user", "content": prompt}]
            )

            answer = response.content[0].text.strip()

            return {
                "answer": answer,
                "sources": list(sources_seen),
                "file_paths": paths_seen,
                "best_match_path": best_match_path,
                "chunks_used": len(chunks)
            }

        except anthropic.AuthenticationError:
            return {
                "answer": "Authentication error. Check your ANTHROPIC_API_KEY.",
                "sources": [],
                "file_paths": [],
                "best_match_path": None,
                "chunks_used": 0
            }
        except anthropic.APIConnectionError:
            return {
                "answer": "Cannot connect to Anthropic API. Check your internet connection.",
                "sources": [],
                "file_paths": [],
                "best_match_path": None,
                "chunks_used": 0
            }
        except Exception as e:
            return {
                "answer": f"Unexpected error: {str(e)}",
                "sources": [],
                "file_paths": [],
                "best_match_path": None,
                "chunks_used": 0
            }

    # ============================================================
    # Quick check: is the index ready?
    # ============================================================
    def is_ready(self) -> bool:
        return self.indexer.is_ready()


# ============================================================
# Direct test
# ============================================================
if __name__ == "__main__":
    from config import DEFAULT_SANDBOX, ensure_sandbox_exists
    from rag.reader import FileReader
    from rag.indexer import Indexer

    ensure_sandbox_exists()

    # Create test files
    (DEFAULT_SANDBOX / "invoices.txt").write_text(
        "Invoice #1001 - Client: Ahmed Hassan - Amount: $500 - Date: 2024-01-15\n"
        "Invoice #1002 - Client: Sara Mohamed - Amount: $750 - Date: 2024-02-20\n"
        "Invoice #1003 - Client: Leen Ahmad - Amount: $1200 - Date: 2024-03-10",
        encoding="utf-8"
    )
    (DEFAULT_SANDBOX / "notes.txt").write_text(
        "Meeting notes - March 2024\n"
        "We discussed the new AI-FileFlow project features.\n"
        "Next steps: build the RAG engine and connect to Claude API.",
        encoding="utf-8"
    )

    # Build index
    reader = FileReader()
    results = reader.read_folder(DEFAULT_SANDBOX)

    indexer = Indexer()
    indexer.index_documents(results)
    indexer.build_index()

    # Test retriever
    retriever = Retriever(indexer)

    test_questions = [
        "How much did Leen Ahmad pay?",
        "What are the next steps from the meeting?",
        "Who are the clients in the invoices?",
    ]

    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"QUESTION  : {question}")
        result = retriever.ask(question)
        print(f"ANSWER    : {result['answer'][:120]}...")
        print(f"SOURCES   : {result['sources']}")
        print(f"FILE_PATHS: {result['file_paths']}")
        print(f"BEST_MATCH: {result['best_match_path']}")
        print(f"CHUNKS    : {result['chunks_used']}")

    # Cleanup
    (DEFAULT_SANDBOX / "invoices.txt").unlink()
    (DEFAULT_SANDBOX / "notes.txt").unlink()