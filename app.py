"""Streamlit UI for the upgraded Neuro-Symbolic Deep Research Framework.

Uses the core framework in `framework.py` (model-agnostic chat completion,
typed GBNF Planner with search/finish actions, GBNF-constrained Critic, and
symbolic duplicate-query feedback).
"""

import json
import os
import re
import time
import streamlit as st
from llama_cpp import Llama
from langchain_community.tools import DuckDuckGoSearchRun

from framework import (
    CRITIC_GBNF,
    CRITIC_SYSTEM_PROMPT,
    PLANNER_GBNF,
    PLANNER_SYSTEM_PROMPT,
    LocalLLMWrapper,
    _format_memory,
    parse_json_action,
)

st.set_page_config(
    page_title="Neuro-Symbolic Deep Research",
    page_icon="NS",
    layout="centered",
)

MODEL_PATH = os.environ.get("SLM_MODEL_PATH", "./Meta-Llama-3-8B-Instruct-Q4_K_M.gguf")
N_CTX = 8192


@st.cache_resource
def load_wrapper() -> LocalLLMWrapper:
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=N_CTX,
        n_gpu_layers=-1,
        verbose=False,
    )
    return LocalLLMWrapper(llm, model_name=os.path.basename(MODEL_PATH))


def extract_links(text: str):
    links = re.findall(r"(https?://\S+)", text)
    return sorted(set(link.rstrip('.,;)"\'') for link in links))


st.title("Neuro-Symbolic Deep Research")
st.caption("Local multi-hop research agent with GBNF grammar-constrained decoding and Critic filtering.")

with st.sidebar:
    st.header("Configuration")
    max_iter = st.slider("Max Research Iterations", min_value=2, max_value=7, value=5)
    st.divider()
    st.caption(f"Model: {os.path.basename(MODEL_PATH)}")

user_query = st.text_area(
    "Research Objective:",
    height=100,
    value="Identify the host city for the 2028 Summer Olympics, its typical July weather, and three suitable outdoor events.",
)

if st.button("Initiate Research"):
    wrapper = load_wrapper()
    search_tool = DuckDuckGoSearchRun()

    facts = []
    history = []
    history_norm = set()
    sources = []
    feedback_note = ""
    final_answer = ""

    with st.spinner("Running neuro-symbolic research loop..."):
        t0 = time.perf_counter()
        for step in range(1, max_iter + 1):
            mem_str = _format_memory(facts)
            hist_str = "\n".join(f"- {q}" for q in history) if history else "None."
            user_prompt = (
                f"QUESTION: {user_query}\n\n"
                f"VERIFIED FACTS:\n{mem_str}\n\n"
                f"PAST SEARCH QUERIES:\n{hist_str}\n"
            )
            if feedback_note:
                user_prompt += f"\nSYSTEM NOTE: {feedback_note}\n"
            user_prompt += "\nProduce your next JSON action:"

            plan_res = wrapper.chat(
                PLANNER_SYSTEM_PROMPT,
                user_prompt,
                max_tokens=220,
                temperature=0.1,
                gbnf_str=PLANNER_GBNF,
            )
            action_obj, _ = parse_json_action(plan_res["text"])
            if not action_obj:
                break

            if action_obj["action"] == "finish":
                final_answer = action_obj["argument"]
                break

            query = action_obj["argument"]
            q_norm = query.strip().lower()
            if not q_norm or q_norm in history_norm:
                feedback_note = (
                    f'Query "{query}" was already executed. Formulate a distinct query '
                    'or choose action "finish".'
                )
                continue

            feedback_note = ""
            history.append(query)
            history_norm.add(q_norm)

            try:
                raw_result = search_tool.run(query)
                sources.extend(extract_links(raw_result))
            except Exception:
                raw_result = ""

            if raw_result:
                critic_prompt = (
                    f"RESEARCH QUESTION: {user_query}\n"
                    f"SEARCH QUERY: {query}\n"
                    f"PASSAGE [Web Result]: {raw_result[:1400]}\n\n"
                    "Is this passage useful for answering the research question? Answer YES or NO."
                )
                c_res = wrapper.chat(
                    CRITIC_SYSTEM_PROMPT,
                    critic_prompt,
                    max_tokens=4,
                    temperature=0.0,
                    gbnf_str=CRITIC_GBNF,
                )
                if c_res["text"].strip().upper().startswith("YES"):
                    facts.append((f"Search #{step}: {query}", raw_result[:1000]))

        if not final_answer:
            synth_prompt = (
                f"Synthesize a clear, well-structured Markdown report answering the user's question "
                f"grounded strictly in the verified notes below.\n\n"
                f"QUESTION: {user_query}\n\nVERIFIED NOTES:\n{_format_memory(facts)}"
            )
            s_res = wrapper.chat("You are a concise research analyst.", synth_prompt, max_tokens=1200, temperature=0.1)
            final_answer = s_res["text"]

        elapsed = time.perf_counter() - t0

    st.divider()
    st.subheader("Final Research Report")
    st.caption(f"Completed in {elapsed:.2f}s across {len(history)} search queries and {len(facts)} verified notes.")
    st.markdown(final_answer)

    if sources:
        st.subheader("Extracted Sources")
        for idx, url in enumerate(sorted(set(sources)), 1):
            st.markdown(f"{idx}. [{url}]({url})")
