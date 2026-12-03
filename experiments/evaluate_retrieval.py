import json

from pathlib import Path

from src.retrieval import retrieve_documents


DATASET_PATH = Path(
    "data/evaluation/questions.json"
)


def calculate_recall(retrieved_sources, relevant_sources):

    if not relevant_sources:
        return 0.0

    retrieved = set(retrieved_sources)

    relevant = set(relevant_sources)

    return len(retrieved & relevant) / len(relevant)


def calculate_precision(retrieved_sources, relevant_sources):

    if not retrieved_sources:
        return 0.0

    retrieved = set(retrieved_sources)

    relevant = set(relevant_sources)

    return len(retrieved & relevant) / len(retrieved)


def evaluate(strategy):

    with open(DATASET_PATH, "r", encoding="utf-8") as file:

        dataset = json.load(file)

    recall_scores = []

    precision_scores = []

    for item in dataset:

        question = item["question"]

        relevant_sources = item["relevant_sources"]

        docs = retrieve_documents(
            question,
            strategy=strategy
        )

        retrieved_sources = [
            doc.metadata.get("source")
            for doc in docs
        ]

        recall = calculate_recall(
            retrieved_sources,
            relevant_sources
        )

        precision = calculate_precision(
            retrieved_sources,
            relevant_sources
        )

        recall_scores.append(recall)

        precision_scores.append(precision)

        print("\nQuestion:", question)

        print("Retrieved:", retrieved_sources)

        print("Recall:", round(recall, 3))

        print("Precision:", round(precision, 3))

    print("\n===== FINAL RESULTS =====")

    print(
        "Strategy:",
        strategy
    )

    print(
        "Average Recall:",
        round(sum(recall_scores) / len(recall_scores), 3)
    )

    print(
        "Average Precision:",
        round(sum(precision_scores) / len(precision_scores), 3)
    )


if __name__ == "__main__":

    for strategy in ["similarity", "mmr"]:

        evaluate(strategy)