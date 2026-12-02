import time
import chromadb

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

# Configuration
CONFIG = {
    "use_bm25": True,
    "use_reranker": True,
    "top_k": 5
}

# Load database
client = chromadb.PersistentClient(path="chroma_db")

collection = client.get_or_create_collection(
    name="company_documents"
)

# Load reranker only when needed
reranker = None


def get_reranker():
    global reranker

    if reranker is None:
        reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    return reranker


# Reciprocal Rank Fusion
def rrf(rankings, k=60):

    scores = {}

    for ranking in rankings:

        for rank, doc_id in enumerate(ranking, 1):

            scores[doc_id] = scores.get(doc_id, 0) + (
                1 / (k + rank)
            )

    return sorted(
        scores,
        key=scores.get,
        reverse=True
    )


# Search function
def search(question, config=CONFIG):

    if config["top_k"] < 1:
        raise ValueError("top_k must be at least 1")

    data = collection.get()

    ids = data["ids"]
    documents = data["documents"]
    metadata = data["metadatas"]

    if not documents:
        return []

    # Vector search
    vector_results = collection.query(
        query_texts=[question],
        n_results=min(50, len(documents))
    )

    vector_ids = vector_results["ids"][0]

    rankings = [vector_ids]

    # BM25 search
    if config["use_bm25"]:

        tokenized_docs = [
            doc.lower().split()
            for doc in documents
        ]

        bm25 = BM25Okapi(tokenized_docs)

        scores = bm25.get_scores(
            question.lower().split()
        )

        bm25_ids = [
            ids[i]
            for i in sorted(
                range(len(scores)),
                key=lambda i: scores[i],
                reverse=True
            )[:50]
        ]

        rankings.append(bm25_ids)

    # Combine results
    final_ids = rrf(rankings)

    lookup = {
        doc_id: {
            "text": doc,
            "metadata": meta
        }
        for doc_id, doc, meta in zip(
            ids, documents, metadata
        )
    }

    results = [
        {
            "id": doc_id,
            **lookup[doc_id]
        }
        for doc_id in final_ids[:50]
    ]

    # Cross encoder reranking
    if config["use_reranker"] and results:

        model = get_reranker()

        pairs = [
            [question, result["text"]]
            for result in results
        ]

        scores = model.predict(pairs)

        results = [
            result
            for score, result in sorted(
                zip(scores, results),
                key=lambda x: x[0],
                reverse=True
            )
        ]

    return results[:config["top_k"]]


# Ten simple test questions
QUESTIONS = [
    ("leave policy", "company_doc_1.txt"),
    ("salary payroll", "company_doc_2.txt"),
    ("attendance", "company_doc_3.txt"),
    ("password security", "company_doc_4.txt"),
    ("work from home", "company_doc_5.txt"),
    ("recruitment", "company_doc_6.txt"),
    ("employee training", "company_doc_7.txt"),
    ("customer complaints", "company_doc_8.txt"),
    ("data security", "company_doc_9.txt"),
    ("travel reimbursement", "company_doc_10.txt")
]


# Compare four configurations
def compare_configurations():

    configurations = [
        {
            "name": "Vector only",
            "use_bm25": False,
            "use_reranker": False,
            "top_k": 5
        },
        {
            "name": "Vector + Reranker",
            "use_bm25": False,
            "use_reranker": True,
            "top_k": 5
        },
        {
            "name": "Hybrid",
            "use_bm25": True,
            "use_reranker": False,
            "top_k": 5
        },
        {
            "name": "Hybrid + Reranker",
            "use_bm25": True,
            "use_reranker": True,
            "top_k": 5
        }
    ]

    print("\nCONFIGURATION RESULTS")
    print("-" * 60)

    for config in configurations:

        hits = 0
        total_time = 0

        for question, expected_file in QUESTIONS:

            start = time.time()

            results = search(question, config)

            total_time += time.time() - start

            found = any(
                result["metadata"]["file_name"] == expected_file
                for result in results
            )

            if found:
                hits += 1

        hit_rate = hits / len(QUESTIONS) * 100
        latency = total_time / len(QUESTIONS)

        print(
            config["name"],
            "| Hit@5:", round(hit_rate, 2), "%",
            "| Latency:", round(latency, 3), "seconds"
        )


if __name__ == "__main__":

    question = input("Enter your question: ")

    results = search(question)

    print("\nSEARCH RESULTS")

    for result in results:

        print("\nFile:", result["metadata"]["file_name"])
        print("Page:", result["metadata"]["page"])
        print("Text:", result["text"])

    compare_configurations()