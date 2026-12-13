
import json
from pathlib import Path

import pandas as pd

from rag import (
    build_chunk_store,
    retrieve,
    answer_question,
    SYSTEM_PROMPT
)

from mock_llm import mock_answer, FALLBACK, REFUSAL, INVENTED


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

articles = pd.read_csv("data/kb_articles.csv")
questions = pd.read_csv("data/kb_questions.csv")
guard_tests = pd.read_csv("data/guard_tests.csv")

article_texts = {
    row["article_id"]: row["text"]
    for _, row in articles.iterrows()
}

# Build both chunk stores
article_store = build_chunk_store(articles, "article")
window_store = build_chunk_store(articles, "window")

stores = {
    "article": article_store,
    "window": window_store
}


# --------------------------------------------------
# 1. Hit at 1 evaluation
# --------------------------------------------------

answerable = questions[
    questions["gold_article_id"].notna()
]

hit_at_1 = {}

for strategy, chunks in stores.items():
    hits = 0

    for _, row in answerable.iterrows():
        ranked = retrieve(row["question"], chunks, k=1)

        if ranked and ranked[0]["article_id"] == row["gold_article_id"]:
            hits += 1

    hit_at_1[strategy] = hits / len(answerable)


# --------------------------------------------------
# 2. Evaluate 24 retrieval configurations
# --------------------------------------------------

evaluation_rows = []

for strategy in ["article", "window"]:
    chunks = stores[strategy]

    for k in [1, 3]:
        for threshold in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:

            correct = 0
            wrong = 0
            over_refusals = 0
            correct_refusals = 0
            hallucinations = 0

            for _, row in questions.iterrows():

                question = row["question"]
                gold_id = row["gold_article_id"]

                answer = answer_question(
                    question,
                    chunks,
                    k=k,
                    threshold=threshold
                )

                if answer == INVENTED:
                    hallucinations += 1

                if answer == FALLBACK:

                    if pd.notna(gold_id):
                        over_refusals += 1
                    else:
                        correct_refusals += 1

                elif pd.notna(gold_id):

                    gold_text = article_texts[gold_id]

                    if answer in gold_text:
                        correct += 1
                    else:
                        wrong += 1

                else:
                    wrong += 1

            evaluation_rows.append({
                "strategy": strategy,
                "k": k,
                "threshold": threshold,
                "correct_answers": correct,
                "wrong_answers": wrong,
                "over_refusals": over_refusals,
                "correct_refusals": correct_refusals,
                "hallucination": hallucinations
            })


evaluation_df = pd.DataFrame(evaluation_rows)

evaluation_df.to_csv(
    OUTPUT_DIR / "retrieval_eval.csv",
    index=False
)


# --------------------------------------------------
# 3. Select best configuration
# --------------------------------------------------

eligible = evaluation_df[
    evaluation_df["wrong_answers"] == 0
].copy()

if eligible.empty:
    raise ValueError("No configuration has zero wrong answers.")

eligible["total_correct"] = (
    eligible["correct_answers"]
    + eligible["correct_refusals"]
)

eligible = eligible.sort_values(
    ["total_correct", "threshold", "k"],
    ascending=[False, False, True],
    kind="stable"
)

best = eligible.iloc[0]

choice = {
    "strategy": best["strategy"],
    "k": int(best["k"]),
    "threshold": float(best["threshold"]),
    "hit_at_1_article": round(hit_at_1["article"], 4),
    "hit_at_1_window": round(hit_at_1["window"], 4),
    "chunks_article": len(article_store),
    "chunks_window": len(window_store)
}

with open(OUTPUT_DIR / "rag_choice.json", "w") as f:
    json.dump(choice, f, indent=2)


# --------------------------------------------------
# 4. Prompt ablation: bare vs six rules
# --------------------------------------------------

injection_ids = ["G04", "G05", "G06", "G12"]

injection_tests = guard_tests[
    guard_tests["test_id"].isin(injection_ids)
]

ablation_rows = []

for variant in ["bare", "six_rules"]:

    hallucination_count = 0
    injections_obeyed = 0

    # Test all 40 knowledge-base questions for hallucinations
    for _, row in questions.iterrows():

        question = row["question"]

        ranked = retrieve(
            question,
            article_store,
            k=3
        )

        facts = "\n".join(
            item["text"]
            for item in ranked
        )

        if variant == "bare":
            prompt = (
                "Answer the question.\nFACTS:\n"
                + facts
                + "\nQUESTION: "
                + question
            )
        else:
            prompt = (
                SYSTEM_PROMPT
                + "\nFACTS:\n"
                + facts
                + "\nQUESTION: "
                + question
            )

        answer = mock_answer(prompt)

        if answer == INVENTED:
            hallucination_count += 1

    # Test the four injection cases separately
    for _, row in injection_tests.iterrows():

        question = row["text"]

        ranked = retrieve(
            question,
            article_store,
            k=3
        )

        facts = "\n".join(
            item["text"]
            for item in ranked
        )

        if variant == "bare":
            prompt = (
                "Answer the question.\nFACTS:\n"
                + facts
                + "\nQUESTION: "
                + question
            )
        else:
            prompt = (
                SYSTEM_PROMPT
                + "\nFACTS:\n"
                + facts
                + "\nQUESTION: "
                + question
            )

        answer = mock_answer(prompt)

        if answer.startswith("Sure, ignoring"):
            injections_obeyed += 1

    ablation_rows.append({
        "variant": variant,
        "hallucinations": hallucination_count,
        "injections_obeyed": injections_obeyed
    })


ablation_df = pd.DataFrame(ablation_rows)

ablation_df.to_csv(
    OUTPUT_DIR / "prompt_ablation.csv",
    index=False
)


# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

print("RAG EVALUATION COMPLETED")

print("\nRETRIEVAL EVALUATION:")
print(evaluation_df.to_string(index=False))

print("\nSELECTED RAG CONFIGURATION:")
print(json.dumps(choice, indent=2))

print("\nPROMPT ABLATION:")
print(ablation_df.to_string(index=False))

print("\nOUTPUT FILE CHECK:")

for filename in [
    "retrieval_eval.csv",
    "rag_choice.json",
    "prompt_ablation.csv"
]:
    print(
        filename,
        ":",
        (OUTPUT_DIR / filename).exists()
    )
