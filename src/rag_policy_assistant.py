
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from src.llm_client import call_llm


BASE_DIR = Path(__file__).resolve().parent.parent
POLICY_DIR = BASE_DIR / "data" / "policies"

CHUNK_SIZE = 400
OVERLAP = 60
TOP_K = 3

FALLBACK = "I don't have enough information to answer that."
SIMILARITY_THRESHOLD = 0.32


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character chunks."""

    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Invalid chunk size or overlap.")

    chunks = []
    start = 0

    while start + overlap < len(text):
        end = min(start + size, len(text))

        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += size - overlap

    return chunks





def load_policy_chunks(size=CHUNK_SIZE, overlap=OVERLAP):
    """Read all policy files and create chunks with source metadata."""
    documents = []
    metadatas = []
    ids = []

    for file_path in sorted(POLICY_DIR.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")
        chunks = chunk_text(text, size, overlap)

        for number, chunk in enumerate(chunks, start=1):
            documents.append(chunk)
            metadatas.append({
                "source": file_path.name,
                "chunk": number
            })
            ids.append(f"{file_path.stem}_{number}")

    return documents, metadatas, ids


def create_collection(size=CHUNK_SIZE, overlap=OVERLAP):
    """Create an in-memory ChromaDB collection."""
    documents, metadatas, ids = load_policy_chunks(size, overlap)

    client = chromadb.Client()

    embedding_function = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    collection = client.create_collection(
    name=f"policies_{size}_{id(client)}",
    metadata={"hnsw:space": "cosine"},
    embedding_function=embedding_function
)

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    return client, collection


def retrieve(collection, question, top_k=TOP_K):
    """Retrieve relevant policy chunks and cosine similarity scores."""
    result = collection.query(
        query_texts=[question],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []

    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0]
    ):
        retrieved.append({
            "document": document,
            "source": metadata["source"],
            "chunk": metadata["chunk"],
            "similarity": 1 - distance
        })

    return retrieved

def answer_question(collection, question, top_k=TOP_K):
    """Answer using only retrieved policy context."""

    results = retrieve(collection, question, top_k)

    # Check threshold BEFORE calling the LLM
    if not results or results[0]["similarity"] < SIMILARITY_THRESHOLD:
        return FALLBACK, results

    context_parts = []

    for item in results:
        context_parts.append(
            f'[{item["source"]}]\n{item["document"]}'
        )

    context = "\n\n".join(context_parts)

    system_prompt = """
POLICY ASSISTANT

You must answer using only the retrieved policy context.
Do not use outside knowledge or invent policy rules.
If the answer is not available in the context, respond exactly:
I don't have enough information to answer that.
Keep the answer concise and factual.
"""

    user_prompt = f"""CONTEXT:
{context}

QUESTION:
{question}"""

    response = call_llm(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.0,
        max_tokens=250
    )

    answer = response.strip()

    return answer, results



def evaluate_retrieval(collection):
    evaluate_answers(collection)
    """Evaluate retrieval on all 16 policy evaluation questions."""

    import pandas as pd
    import re
    from mock_llm import STOP

    eval_path = BASE_DIR / "data" / "raw" / "policy_eval.csv"
    df = pd.read_csv(eval_path)

    top1_hits = 0
    top3_hits = 0
    answerable_scores = []
    unanswerable_scores = []

    print("\n========== RETRIEVAL EVALUATION ==========")

    for _, row in df.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]

        results = retrieve(collection, question, top_k=3)

        top1_source = results[0]["source"] if results else ""
        top1_similarity = results[0]["similarity"] if results else 0.0

        hit_at_3 = (
            any(item["source"] == expected_file for item in results)
            if pd.notna(expected_file) else False
        )

        if pd.notna(expected_file):
            if top1_source == expected_file:
                top1_hits += 1

            if hit_at_3:
                top3_hits += 1

            answerable_scores.append(top1_similarity)
        else:
            unanswerable_scores.append(top1_similarity)

        print("\nQuestion:", question)
        print("Expected:", expected_file)
        print("Top-1:", top1_source)
        print(f"Similarity: {top1_similarity:.4f}")
        print("Hit at 3:", hit_at_3)

    print("\n========== RETRIEVAL METRICS ==========")
    print("Answerable questions:", len(answerable_scores))
    print("Top-1 accuracy:", top1_hits, "/", len(answerable_scores))
    print("Top-3 accuracy:", top3_hits, "/", len(answerable_scores))

    if answerable_scores:
        print(
            "Answerable similarity range:",
            f"{min(answerable_scores):.4f} - {max(answerable_scores):.4f}"
        )
        print("Answerable mean:", round(sum(answerable_scores) / len(answerable_scores), 4))

    if unanswerable_scores:
        print(
            "Unanswerable similarity scores:",
            [round(score, 4) for score in unanswerable_scores]
        )

    # Keyword baseline
    print("\n========== KEYWORD BASELINE ==========")

    keyword_hits = 0

    policy_files = sorted(POLICY_DIR.glob("*.txt"))

    for _, row in df[df["expected_file"].notna()].iterrows():
        question_words = set(
            re.findall(r"[a-z]+", row["question"].lower())
        ) - STOP

        scores = {}

        for policy_file in policy_files:
            text = policy_file.read_text(encoding="utf-8").lower()
            policy_words = set(re.findall(r"[a-z]+", text)) - STOP
            scores[policy_file.name] = len(question_words & policy_words)

        best_file = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0])
        )[0][0]

        if best_file == row["expected_file"]:
            keyword_hits += 1

    print("Keyword baseline:", keyword_hits, "/", len(answerable_scores))












def compare_chunk_sizes():
    """Compare 200/30 and 400/60 chunk configurations."""

    import pandas as pd
    import re

    eval_path = BASE_DIR / "data" / "raw" / "policy_eval.csv"
    df = pd.read_csv(eval_path)
    df = df[df["expected_file"].notna()]

    configurations = [
        (200, 30),
        (400, 60)
    ]

    print("\n========== DETAILED CHUNK SIZE COMPARISON ==========")

    for size, overlap in configurations:
        client, collection = create_collection(
            size=size,
            overlap=overlap
        )

        retrieval_fact_hits = 0
        grounded_fact_hits = 0

        print(f"\nChunk size: {size}, Overlap: {overlap}")
        print("Total chunks:", collection.count())

        for _, row in df.iterrows():
            question = row["question"]
            expected_fact = str(row["expected_fact"])

            results = retrieve(collection, question, top_k=3)

            retrieved_text = " ".join(
                item["document"] for item in results
            )

            normalize = lambda text: re.sub(
                r"[^a-z0-9]+", " ", str(text).lower()
            ).strip()

            fact = normalize(expected_fact)

            if fact in normalize(retrieved_text):
                retrieval_fact_hits += 1

            grounded_answer, _ = answer_question(
                collection, question
            )

            if fact in normalize(grounded_answer):
                grounded_fact_hits += 1

        print(
            "Expected facts found in top-3 chunks:",
            retrieval_fact_hits, "/", len(df)
        )

        print(
            "Grounded answers containing expected facts:",
            grounded_fact_hits, "/", len(df)
        )

        del collection
        del client


def main():
    print("========== RAG POLICY ASSISTANT ==========")

    client, collection = create_collection()

    print("Policy files:", len(list(POLICY_DIR.glob("*.txt"))))
    print("Total chunks:", collection.count())
    evaluate_retrieval(collection)

    questions = [
        "How many days are allowed to reopen a closed account?",
        "How much does an add-on pack cost per month?",
        "When is a failed recharge amount returned?",
        "How much loyalty discount is available for a High risk subscriber with 12 months or more tenure?",
        "How quickly is a technician visit scheduled for Premium subscribers?",
        "What is the policy for international roaming?"
    ]

    print("\n========== POLICY QUESTION ANSWERS ==========")

    for question in questions:
        answer, results = answer_question(collection, question)

        print("\nQuestion:", question)
        print("Answer:", answer)
        print("Retrieved sources:")

        for item in results:
            print(
                f"  {item['source']} | "
                f"Chunk {item['chunk']} | "
                f"Similarity {item['similarity']:.4f}"
            )

def evaluate_answers(collection):
    """Evaluate grounded and ungrounded answers on all policy questions."""

    import pandas as pd

    eval_path = BASE_DIR / "data" / "raw" / "policy_eval.csv"
    df = pd.read_csv(eval_path)

    rows = []

    grounded_fact_hits = 0
    unanswerable_fallbacks = 0
    answerable_count = 0
    unanswerable_count = 0

    print("\n========== GROUNDED ANSWER EVALUATION ==========")

    for _, row in df.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        results = retrieve(collection, question, top_k=3)

        top1_source = results[0]["source"] if results else ""
        top1_similarity = results[0]["similarity"] if results else 0.0

        hit_at_3 = (
            any(item["source"] == expected_file for item in results)
            if pd.notna(expected_file) else False
        )

        # Grounded answer: apply similarity threshold
        grounded_answer, _ = answer_question(collection, question)

        # Ungrounded answer: deliberately use no retrieved context
        ungrounded_response = call_llm(
            [
                {
                    "role": "system",
                    "content": "POLICY ASSISTANT. Answer the question."
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            temperature=0.0,
            max_tokens=250
        )

        ungrounded_answer = ungrounded_response.strip()

        if pd.notna(expected_file):
            answerable_count += 1

            normalized_answer = grounded_answer.lower()
            normalized_fact = str(expected_fact).lower()

            if normalized_fact in normalized_answer:
                grounded_fact_hits += 1

        else:
            unanswerable_count += 1

            if grounded_answer == FALLBACK:
                unanswerable_fallbacks += 1

        rows.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": round(top1_similarity, 4),
            "hit_at_3": hit_at_3,
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer
        })

        print("\nQuestion:", question)
        print("Grounded answer:", grounded_answer)
        print("Ungrounded answer:", ungrounded_answer)

    output_path = BASE_DIR / "outputs" / "rag_eval.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "question",
        "expected_file",
        "top1_source",
        "top1_similarity",
        "hit_at_3",
        "grounded_answer",
        "ungrounded_answer"
    ]

    pd.DataFrame(rows, columns=columns).to_csv(
        output_path,
        index=False
    )

    print("\n========== FINAL ANSWER EVALUATION ==========")
    print(
        "Grounded answers containing expected fact:",
        grounded_fact_hits,
        "/", answerable_count
    )
    print(
        "Unanswerable questions correctly rejected:",
        unanswerable_fallbacks,
        "/", unanswerable_count
    )
    print("Saved evaluation to:", output_path)


    compare_chunk_sizes()


if __name__ == "__main__":
    main()
