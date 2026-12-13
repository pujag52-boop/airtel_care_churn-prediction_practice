
import json
from pathlib import Path

import streamlit as st

from guards import guard
from rag import (
    build_chunk_store,
    answer_question,
    FALLBACK,
    REFUSAL
)


st.set_page_config(
    page_title="Airtel Care Console",
    page_icon="📞",
    layout="centered"
)

st.title("Airtel Care Console")


# Build the knowledge-base chunk store only once
@st.cache_resource
def load_knowledge_base():
    import pandas as pd

    articles = pd.read_csv("data/kb_articles.csv")
    return build_chunk_store(articles, "article")


# Load the selected RAG configuration
def load_rag_choice():
    choice_path = Path("outputs/rag_choice.json")

    with open(choice_path, "r") as file:
        return json.load(file)


chunks = load_knowledge_base()
choice = load_rag_choice()


# Initialize conversation history
if "history" not in st.session_state:
    st.session_state.history = []


# Customer question input
question = st.text_input(
    "Ask the care desk",
    key="question"
)

if st.button("Ask", key="ask"):

    decision = guard(question)

    if decision != "allow":

        outcome = f"Blocked: {decision}"
        st.warning(outcome)

    else:

        answer = answer_question(
            question,
            chunks,
            k=choice["k"],
            threshold=choice["threshold"]
        )

        if answer == FALLBACK or answer == REFUSAL:
            outcome = answer
            st.error(answer)

        else:
            outcome = answer
            st.success(answer)

    # Record every question and its outcome
    st.session_state.history.append({
        "question": question,
        "outcome": outcome
    })


# Sidebar conversation history
st.sidebar.title("Question History")

for item in st.session_state.history:

    st.sidebar.markdown(
        f"**Question:** {item['question']}"
    )

    st.sidebar.markdown(
        f"**Outcome:** {item['outcome']}"
    )

    st.sidebar.divider()
