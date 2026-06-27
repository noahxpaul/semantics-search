import argparse
from search import search


EVAL_SET = [
    {
        "query": "What is an API?",
        "relevant_sources": ["fastapi.txt"]
    },
    {
        "query": "How do databases store information?",
        "relevant_sources": ["sql-databases.txt"]
    },
    {
        "query": "What is semantic search?",
        "relevant_sources": ["embeddings-and-vectors.txt"]
    },
    {
        "query": "Explain Python basics",
        "relevant_sources": ["python-fundamentals.txt"]
    },
    {
        "query": "What is Streamlit used for?",
        "relevant_sources": ["streamlit.txt"]
    }
]


def precision_recall(retrieved_sources, relevant_sources):
    if not retrieved_sources:
        return 0.0, 0.0

    retrieved_set = set(retrieved_sources)
    relevant_set = set(relevant_sources)

    relevant_retrieved = len(retrieved_set & relevant_set)

    precision = relevant_retrieved / len(retrieved_set)
    recall = relevant_retrieved / len(relevant_set)

    return precision, recall


def evaluate(n_results=5, distance_threshold=None):

    total_precision = 0
    total_recall = 0

    print("\n📊 EVALUATION RESULTS\n")

    for item in EVAL_SET:

        results = search(
            item["query"],
            n_results=n_results,
            distance_threshold=distance_threshold
        )

        retrieved_sources = [r["source"] for r in results]

        precision, recall = precision_recall(
            retrieved_sources,
            item["relevant_sources"]
        )

        total_precision += precision
        total_recall += recall

        print(f"Query: {item['query']}")
        print(f"Precision: {precision:.2f} | Recall: {recall:.2f}")
        print("-" * 40)

    avg_precision = total_precision / len(EVAL_SET)
    avg_recall = total_recall / len(EVAL_SET)

    print("\n🔥 AVERAGES")
    print(f"Avg Precision: {avg_precision:.2f}")
    print(f"Avg Recall: {avg_recall:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-results", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=None)

    args = parser.parse_args()

    evaluate(
        n_results=args.n_results,
        distance_threshold=args.threshold
    )