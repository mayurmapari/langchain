
import asyncio
import json
from pathlib import Path

import pandas as pd

from ragas.metrics.collections import (
    Faithfulness,
    ContextPrecision,
    ContextRecall,
    AnswerCorrectness,
)

from src.evaluator_config import (
    get_evaluator_llm,
    get_evaluator_embeddings,
)

from src.pipeline import run_rag


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_PATH = Path("data/evaluation/questions.json")
RESULT_PATH = Path("data/evaluation/ragas_results.csv")
ERROR_PATH = Path("data/evaluation/ragas_errors.csv")

MAX_QUESTIONS = 5


# --------------------------------------------------
# Load evaluation dataset
# --------------------------------------------------

def load_evaluation_questions():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation dataset is empty or invalid.")

    return questions


# --------------------------------------------------
# Extract answer text
# --------------------------------------------------

def extract_answer_text(answer):

    if isinstance(answer, str):
        return answer

    if isinstance(answer, list):

        text_parts = []

        for block in answer:

            if isinstance(block, str):
                text_parts.append(block)

            elif isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(block.get("text", ""))

        if text_parts:
            return "\n".join(text_parts)

    raise TypeError("RAG answer must contain valid text.")


# --------------------------------------------------
# Run RAG pipeline
# --------------------------------------------------

def collect_rag_outputs(evaluation_questions):

    outputs = []
    errors = []

    for index, item in enumerate(evaluation_questions):

        question = item["question"]
        expected_answer = item["expected_answer"]

        print(
            f"\nProcessing question {index + 1}/"
            f"{len(evaluation_questions)}"
        )

        print(f"Question: {question}")

        try:

            result = run_rag(question)

            answer = extract_answer_text(
                result.get("answer", "")
            )

            sources = result.get("sources", [])

            contexts = [
                source.get("content", "")
                for source in sources
                if source.get("content")
            ]

            outputs.append({
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": expected_answer,
            })

        except Exception as error:

            print(f"RAG error: {error}")

            errors.append({
                "question": question,
                "stage": "RAG",
                "error": str(error),
            })

    if errors:

        ERROR_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        pd.DataFrame(errors).to_csv(
            ERROR_PATH,
            index=False
        )

        print(f"\nErrors saved to: {ERROR_PATH}")

    if not outputs:
        raise RuntimeError("No questions were processed successfully.")

    return outputs, errors


# --------------------------------------------------
# Initialize RAGAS metrics
# --------------------------------------------------

def get_evaluation_metrics(evaluator_llm, evaluator_embeddings):

    return {
        "faithfulness": Faithfulness(
            llm=evaluator_llm
        ),

        "context_precision": ContextPrecision(
            llm=evaluator_llm
        ),

        "context_recall": ContextRecall(
            llm=evaluator_llm
        ),

        "answer_correctness": AnswerCorrectness(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
            weights=[1.0, 0.0],
        ),
    }


# --------------------------------------------------
# Evaluate one question
# --------------------------------------------------


async def evaluate_single_question(item, metrics):

    question = item["question"]
    answer = item["answer"]
    contexts = item["contexts"]
    reference = item["ground_truth"]

    result = {
        "question": question,
        "answer": answer,
        "ground_truth": reference,
        "retrieved_context_count": len(contexts),
    }

    metric_inputs = {
        "faithfulness": {
            "user_input": question,
            "response": answer,
            "retrieved_contexts": contexts,
        },

        "context_precision": {
            "user_input": question,
            "reference": reference,
            "retrieved_contexts": contexts,
        },

        "context_recall": {
            "user_input": question,
            "reference": reference,
            "retrieved_contexts": contexts,
        },

        "answer_correctness": {
            "user_input": question,
            "response": answer,
            "reference": reference,
        },
    }

    for metric_name, metric in metrics.items():

        try:

            if (
                not contexts
                and metric_name in [
                    "faithfulness",
                    "context_precision",
                    "context_recall",
                ]
            ):
                result[metric_name] = None
                print(f"{metric_name}: Skipped (no retrieved context)")
                continue

            score = await metric.ascore(
                **metric_inputs[metric_name]
            )

            result[metric_name] = score.value

            print(f"{metric_name}: {score.value:.4f}")

        except Exception as error:

            print(f"{metric_name} failed: {error}")

            result[metric_name] = None
            result[f"{metric_name}_error"] = str(error)

    return result


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

async def run_evaluation():

    print("\nLoading evaluation questions...")

    evaluation_questions = load_evaluation_questions()

    print(
        f"Total questions available: "
        f"{len(evaluation_questions)}"
    )

    if MAX_QUESTIONS is not None:
        evaluation_questions = evaluation_questions[:MAX_QUESTIONS]

    print(
        f"Questions selected: "
        f"{len(evaluation_questions)}"
    )

    # Run RAG
    print("\nRunning RAG pipeline...")

    outputs, errors = collect_rag_outputs(
        evaluation_questions
    )

    print(f"\nSuccessfully processed: {len(outputs)}")

    # Initialize evaluator
    print("\nInitializing Gemini evaluator...")

    evaluator_llm = get_evaluator_llm()

    evaluator_embeddings = get_evaluator_embeddings()

    # Initialize metrics
    metrics = get_evaluation_metrics(
        evaluator_llm,
        evaluator_embeddings
    )

    # Evaluate each question
    print("\nStarting RAGAS evaluation...")

    evaluation_results = []

    for index, item in enumerate(outputs):

        print(
            f"\nEvaluating question "
            f"{index + 1}/{len(outputs)}"
        )

        scores = await evaluate_single_question(
            item,
            metrics
        )

        evaluation_results.append(scores)

    # Save results
    results_df = pd.DataFrame(evaluation_results)

    RESULT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        RESULT_PATH,
        index=False
    )

    print(f"\nResults saved to: {RESULT_PATH}")

    # Display results
    print("\nQuestion-level results:")

    print(
        results_df.to_string(index=False)
    )

    # Calculate average scores
    metric_columns = [
        "context_precision",
        "context_recall",
        "faithfulness",
        "answer_correctness",
    ]

    print("\nAverage RAGAS scores:")

    for metric in metric_columns:

        if metric in results_df.columns:

            score = pd.to_numeric(
                results_df[metric],
                errors="coerce"
            ).mean()

            if pd.notna(score):
                print(f"{metric}: {score:.4f}")
            else:
                print(f"{metric}: No valid scores")

    print("\nEvaluation completed successfully.")


# --------------------------------------------------
# Entry point
# --------------------------------------------------

if __name__ == "__main__":
    asyncio.run(run_evaluation())
