import os

from dotenv import load_dotenv
from google import genai

from datasets import Dataset
from ragas import evaluate
from ragas.llms import llm_factory

from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

from task3 import get_answer

load_dotenv()

# Gemini client for RAGAS evaluation
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

evaluator_llm = llm_factory(
    "gemini-3.8-flash",
    provider="google",
    client=client
)


# Golden dataset: question and correct answer
questions = [
    {
        "question": "What is the employee leave policy?",
        "answer": "Employees must follow company leave guidelines."
    },
    {
        "question": "What is the salary policy?",
        "answer": "Employees must follow company payroll guidelines."
    },
    {
        "question": "What is the attendance policy?",
        "answer": "Employees must follow company attendance guidelines."
    },
    {
        "question": "What are the password security guidelines?",
        "answer": "Employees must follow IT password security guidelines."
    },
    {
        "question": "What is the work from home policy?",
        "answer": "Employees must follow work from home guidelines."
    },
    {
        "question": "Explain the recruitment process.",
        "answer": "Employees must follow the company recruitment process."
    },
    {
        "question": "What are employee training guidelines?",
        "answer": "Employees must follow company training guidelines."
    },
    {
        "question": "How are customer complaints handled?",
        "answer": "Employees must follow the customer complaint process."
    },
    {
        "question": "What is the data security policy?",
        "answer": "Employees must follow company data security guidelines."
    },
    {
        "question": "What is the travel reimbursement policy?",
        "answer": "Employees must follow travel reimbursement guidelines."
    },
    {
        "question": "Who should employees contact for leave information?",
        "answer": "Employees should contact their department manager."
    },
    {
        "question": "Who should employees contact for salary information?",
        "answer": "Employees should contact their department manager."
    },
    {
        "question": "Who should employees contact for attendance information?",
        "answer": "Employees should contact their department manager."
    },
    {
        "question": "Who should employees contact for IT security information?",
        "answer": "Employees should contact their department manager."
    },
    {
        "question": "Who should employees contact for work from home information?",
        "answer": "Employees should contact their department manager."
    },
    {
        "question": "Who should employees contact about recruitment?",
        "answer": "Employees should contact their department manager."
    },
    {
        "question": "Who should employees contact about training?",
        "answer": "Employees should contact their department manager."
    },
    {
        "question": "Who should employees contact about customer complaints?",
        "answer": "Employees should contact their department manager."
    },
    {
        "question": "Who should employees contact about data security?",
        "answer": "Employees should contact their department manager."
    },
    {
        "question": "Who should employees contact about travel reimbursement?",
        "answer": "Employees should contact their department manager."
    }
]


def main():

    dataset_questions = []
    answers = []
    contexts = []
    ground_truths = []

    print("Evaluating RAG system...")

    for item in questions:

        question = item["question"]

        result = get_answer(question)

        dataset_questions.append(question)

        answers.append(result["answer"])

        contexts.append([
            source["snippet"]
            for source in result["sources"]
        ])

        ground_truths.append(item["answer"])

    # Create RAGAS dataset
    dataset = Dataset.from_dict({
        "question": dataset_questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    })

    # Run evaluation
    results = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall
        ],
        llm=evaluator_llm
    )

    print("\nRAGAS RESULTS")
    print(results)

    # Save results
    with open("ragas_results.txt", "w") as f:
        f.write(str(results))

    print("\nResults saved to ragas_results.txt")


if __name__ == "__main__":
    main()