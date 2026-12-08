"""
Neuro-Symbolic Research Agent Framework and Experimental Baselines.

Implements:
  1. Model-agnostic chat completion wrapper for llama-cpp-python (auto-handles
     each GGUF model's native chat template and system-role fallback).
  2. Deterministic BM25 local retriever over Wikipedia/multi-hop corpora for
     controlled, reproducible evaluation (plus optional web search adapter).
  3. Five comparable agent configurations:
       - react                : Bug-free Zero-Shot ReAct baseline (Thought/Action/Observation)
       - json_retry           : Unconstrained JSON prompting + up to 3 error-feedback retries
       - ablation_no_grammar  : Critic-Planner loop without GBNF constraints (1-shot JSON)
       - ablation_no_critic   : GBNF Planner + Loop Prevention without Critic filtering
       - full                 : Full Neuro-Symbolic Framework (GBNF Planner + GBNF Critic + Loop Prevention)
  4. Standard QA evaluation metrics (Exact Match, Token F1, Cover-EM),
     Critic precision/recall/F1 against gold supporting facts, and
     quantitative Reasoning Faithfulness diagnostics.
"""

from __future__ import annotations

import json
import math
import re
import string
import time
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# GBNF Grammars
# ---------------------------------------------------------------------------

PLANNER_GBNF = r"""
root      ::= "{" ws "\"rationale\"" ws ":" ws string "," ws "\"action\"" ws ":" ws action "," ws "\"argument\"" ws ":" ws string ws "}"
action    ::= "\"search\"" | "\"finish\""
string    ::= "\"" [^"\\\n\r]* "\""
ws        ::= [ \t]*
"""

CRITIC_GBNF = r"""
root ::= "YES" | "NO"
"""

SYNTH_GBNF = r"""
root      ::= "{" ws "\"answer\"" ws ":" ws string "," ws "\"explanation\"" ws ":" ws string ws "}"
string    ::= "\"" [^"\\\n\r]* "\""
ws        ::= [ \t]*
"""


# ---------------------------------------------------------------------------
# Retrieval Interface & Deterministic BM25 Retriever
# ---------------------------------------------------------------------------

@dataclass
class Passage:
    title: str
    text: str
    score: float = 0.0


def _tokenize_bm25(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Pure-Python BM25Okapi retriever over a corpus of (title, text) passages.

    Zero external dependency required (matches rank_bm25 BM25Okapi formula),
    100% deterministic, and fast over 500-2,000 Wikipedia passages.
    """

    def __init__(
        self,
        passages: List[Tuple[str, str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.passages: List[Tuple[str, str]] = passages
        self.k1 = k1
        self.b = b
        self.n_docs = len(passages)
        self.doc_freqs: List[Counter] = []
        self.doc_lens: List[int] = []
        df: Counter = Counter()

        for title, text in passages:
            # Index title with slight weight (repeated once) + body text
            tokens = _tokenize_bm25(title) * 2 + _tokenize_bm25(text)
            freq = Counter(tokens)
            self.doc_freqs.append(freq)
            self.doc_lens.append(len(tokens))
            for tok in freq:
                df[tok] += 1

        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.idf: Dict[str, float] = {}
        for tok, freq in df.items():
            # Standard Lucene/BM25Okapi positive IDF variant
            self.idf[tok] = math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))

    def search(self, query: str, top_k: int = 3) -> List[Passage]:
        q_tokens = _tokenize_bm25(query)
        if not q_tokens or self.n_docs == 0:
            return []

        scores: List[Tuple[float, int]] = []
        for idx, doc_freq in enumerate(self.doc_freqs):
            score = 0.0
            dl = self.doc_lens[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            for tok in q_tokens:
                tf = doc_freq.get(tok, 0)
                if tf > 0:
                    score += self.idf.get(tok, 0.0) * (tf * (self.k1 + 1.0)) / (tf + denom_base)
            if score > 0.0:
                scores.append((score, idx))

        scores.sort(key=lambda x: (-x[0], x[1]))
        results: List[Passage] = []
        for sc, idx in scores[:top_k]:
            title, text = self.passages[idx]
            results.append(Passage(title=title, text=text, score=round(sc, 4)))
        return results


# ---------------------------------------------------------------------------
# QA Evaluation Metrics (Standard HotpotQA / SQuAD Normalization)
# ---------------------------------------------------------------------------

def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""
    if not s:
        return ""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def exact_match_score(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def cover_em_score(prediction: str, ground_truth: str) -> float:
    """Returns 1.0 if normalized ground_truth appears as a substring/word span in prediction."""
    gt = normalize_answer(ground_truth)
    pred = normalize_answer(prediction)
    if not gt:
        return 0.0
    if gt in ("yes", "no"):
        # For binary answers, require first word or exact match to avoid false positives
        tokens = pred.split()
        return float(bool(tokens) and tokens[0] == gt)
    return float(gt in pred)


def token_f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# Model Wrapper (Chat Template Agnostic + Token/Latency Accounting)
# ---------------------------------------------------------------------------

class LocalLLMWrapper:
    """Wraps llama_cpp.Llama with automatic chat-template fallback & metrics."""

    def __init__(self, llm: Any, model_name: str = "") -> None:
        self.llm = llm
        self.model_name = model_name
        # Some models (Gemma-2, older Mistral templates) disallow explicit system role
        lname = model_name.lower()
        self.supports_system_role = not ("gemma" in lname or "mistral-7b-instruct-v0.2" in lname)

    def _make_grammar(self, gbnf_str: Optional[str]) -> Any:
        if not gbnf_str:
            return None
        from llama_cpp.llama_grammar import LlamaGrammar
        return LlamaGrammar.from_string(gbnf_str)

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.1,
        gbnf_str: Optional[str] = None,
        stop: Optional[List[str]] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        if self.supports_system_role and system_prompt:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        else:
            combined = f"{system_prompt}\n\n{user_prompt}".strip() if system_prompt else user_prompt
            messages = [{"role": "user", "content": combined}]

        kwargs: Dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
        }
        if stop:
            kwargs["stop"] = stop
        if gbnf_str:
            kwargs["grammar"] = self._make_grammar(gbnf_str)

        t0 = time.perf_counter()
        try:
            resp = self.llm.create_chat_completion(**kwargs)
        except Exception as exc:
            # Fallback if model chat template rejects system role
            if self.supports_system_role and system_prompt:
                self.supports_system_role = False
                combined = f"{system_prompt}\n\n{user_prompt}".strip()
                kwargs["messages"] = [{"role": "user", "content": combined}]
                if gbnf_str:
                    kwargs["grammar"] = self._make_grammar(gbnf_str)
                resp = self.llm.create_chat_completion(**kwargs)
            else:
                raise exc
        elapsed = time.perf_counter() - t0

        text = resp["choices"][0]["message"]["content"] or ""
        usage = resp.get("usage", {})
        return {
            "text": text,
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "latency_s": elapsed,
        }


# ---------------------------------------------------------------------------
# Parsing Utilities (for Unconstrained Baselines & ReAct)
# ---------------------------------------------------------------------------

def parse_json_action(raw_text: str) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    """Parse JSON action from LLM output (strips markdown code fences fairly)."""
    cleaned = raw_text.strip()
    # Strip ```json ... ``` wrappers if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        obj = json.loads(cleaned)
    except Exception as exc:
        return None, f"JSONDecodeError: {exc}"

    if not isinstance(obj, dict):
        return None, "Output JSON must be an object."

    for key in ("rationale", "action", "argument"):
        if key not in obj or not isinstance(obj[key], str):
            return None, f"Missing or non-string required key: '{key}'."

    action = obj["action"].strip().lower()
    if action not in ("search", "finish"):
        return None, f"Invalid action '{obj['action']}'; must be 'search' or 'finish'."

    return {
        "rationale": obj["rationale"].strip(),
        "action": action,
        "argument": obj["argument"].strip(),
    }, None


def parse_react_action(raw_text: str) -> Tuple[Optional[Tuple[str, str]], Optional[str]]:
    """Parse standard ReAct output: Action: Search[...] or Action: Finish[...]."""
    # Look for Action: Search[...] or Action: Finish[...]
    m = re.search(
        r"Action\s*:\s*(Search|Finish)\s*\[\s*(.*?)\s*\]",
        raw_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        act = m.group(1).strip().lower()
        arg = m.group(2).strip().strip('"').strip("'")
        if arg:
            return (act, arg), None
        return None, f"Empty argument for Action: {act}"

    # Also support LangChain-style Action / Action Input format
    m_act = re.search(r"Action\s*:\s*(Search|Finish)\b", raw_text, flags=re.IGNORECASE)
    m_inp = re.search(r"Action\s*Input\s*:\s*(.+)", raw_text, flags=re.IGNORECASE)
    if m_act and m_inp:
        act = m_act.group(1).strip().lower()
        arg = m_inp.group(1).strip().splitlines()[0].strip().strip('"').strip("'")
        if arg:
            return (act, arg), None

    return None, "Could not parse 'Action: Search[...]' or 'Action: Finish[...]'."


# ---------------------------------------------------------------------------
# Episode Trace & Result Structure
# ---------------------------------------------------------------------------

@dataclass
class CriticDecision:
    step: int
    query: str
    passage_title: str
    is_gold_supporting: bool
    verdict_yes: bool
    parse_valid: bool
    latency_s: float


@dataclass
class EpisodeResult:
    question_id: str
    dataset: str
    question: str
    gold_answer: str
    gold_titles: List[str]
    model: str
    method: str
    predicted_answer: str
    em: float
    f1: float
    cover_em: float
    completed: bool
    terminated_reason: str
    syntax_valid_turns: int
    total_planner_turns: int
    syntax_retries: int
    search_steps: int
    duplicate_queries: int
    facts_added: int
    gold_facts_retrieved: int
    gold_facts_retained: int
    critic_tp: int
    critic_fp: int
    critic_tn: int
    critic_fn: int
    critic_parse_errors: int
    faithfulness_contradictions: int
    faithfulness_checked_steps: int
    total_latency_s: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    trace: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

PLANNER_SYSTEM_PROMPT = (
    "You are an autonomous multi-hop research agent. "
    "Given a user question, verified facts gathered so far, and past search queries, "
    "decide your next step. "
    "As soon as VERIFIED FACTS contain enough evidence to answer the QUESTION, "
    'immediately choose action "finish" with the concise final answer instead of searching again. '
    "Respond with ONLY a valid JSON object containing exactly three string keys:\n"
    '  "rationale": brief explanation (1-2 sentences) of what is known and what is still needed,\n'
    '  "action": either "search" (to look up missing facts) or "finish" (when you can answer),\n'
    '  "argument": a concise keyword search query if action is "search", '
    'or the exact concise final answer (name, date, yes/no, or short phrase) if action is "finish".'
)

CRITIC_SYSTEM_PROMPT = (
    "You are a strict relevance verifier. "
    "Given a research question, a search query, and a retrieved Wikipedia passage, "
    "determine whether the passage contains factual information useful for answering "
    "the research question (directly or as an intermediate multi-hop bridge). "
    "Answer strictly YES or NO."
)

SYNTH_SYSTEM_PROMPT = (
    "You are a research synthesizer. Using the verified facts collected, "
    "answer the user's question concisely and accurately. "
    'Output ONLY a JSON object with keys "answer" (the exact concise answer: '
    'a name, entity, date, yes/no, or short phrase) and "explanation" (one brief sentence).'
)

REACT_SYSTEM_PROMPT = (
    "You are a multi-hop research agent using the ReAct format. "
    "At each turn, output a Thought followed by an Action. "
    "Valid actions are:\n"
    "  Action: Search[concise search query]\n"
    "  Action: Finish[exact concise final answer]\n"
    "Do NOT write 'Observation:' yourself; wait for the environment to provide it.\n"
    "Example:\n"
    "Thought: I need to find the director of the film.\n"
    "Action: Search[Inception film director]"
)

_FAILURE_RATIONALE_RE = re.compile(
    r"\b(previous\s+search(?:es)?\s+failed|no\s+information\s+found|no\s+relevant\s+(?:facts|results)|nothing\s+found|failed\s+to\s+find|search\s+failed)\b",
    flags=re.IGNORECASE,
)


def _format_memory(facts: List[Tuple[str, str]], max_chars: int = 4500) -> str:
    if not facts:
        return "None yet."
    lines: List[str] = []
    total = 0
    for title, text in facts:
        snippet = f"[{title}]: {text[:900]}"
        if total + len(snippet) > max_chars:
            break
        lines.append(snippet)
        total += len(snippet)
    return "\n".join(lines) if lines else "None yet."


# ---------------------------------------------------------------------------
# Core Agent Runner
# ---------------------------------------------------------------------------

def run_neuro_symbolic_episode(
    wrapper: LocalLLMWrapper,
    retriever: BM25Retriever,
    *,
    question_id: str,
    dataset: str,
    question: str,
    gold_answer: str,
    gold_titles: List[str],
    method: str,
    max_iter: int = 5,
    top_k: int = 3,
    max_retries: int = 3,
    seed: int = 42,
) -> EpisodeResult:
    """Run one episode for any of: full, ablation_no_critic, ablation_no_grammar, json_retry, react."""
    if method == "react":
        return _run_react_episode(
            wrapper=wrapper,
            retriever=retriever,
            question_id=question_id,
            dataset=dataset,
            question=question,
            gold_answer=gold_answer,
            gold_titles=gold_titles,
            max_iter=max_iter,
            top_k=top_k,
            seed=seed,
        )

    use_grammar = method in ("full", "ablation_no_critic")
    use_critic = method in ("full", "ablation_no_grammar", "json_retry")
    allow_retries = method == "json_retry"

    gold_title_set: Set[str] = {t.strip().lower() for t in gold_titles}
    facts: List[Tuple[str, str]] = []
    fact_titles_seen: Set[str] = set()
    history: List[str] = []
    history_norm: Set[str] = set()
    feedback_note: str = ""

    trace: List[Dict[str, Any]] = []
    syntax_valid_turns = 0
    total_planner_turns = 0
    syntax_retries = 0
    search_steps = 0
    duplicate_queries = 0
    gold_retrieved_set: Set[str] = set()
    gold_retained_set: Set[str] = set()
    critic_tp = critic_fp = critic_tn = critic_fn = critic_parse_errors = 0
    faithfulness_contradictions = 0
    faithfulness_checked_steps = 0
    last_step_added_fact = False

    total_latency_s = 0.0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0

    predicted_answer = ""
    completed = False
    terminated_reason = "max_iter_reached"

    for step in range(1, max_iter + 1):
        mem_str = _format_memory(facts)
        hist_str = "\n".join(f"- {q}" for q in history) if history else "None."
        user_prompt = (
            f"QUESTION: {question}\n\n"
            f"VERIFIED FACTS:\n{mem_str}\n\n"
            f"PAST SEARCH QUERIES:\n{hist_str}\n"
        )
        if feedback_note:
            user_prompt += f"\nSYSTEM NOTE: {feedback_note}\n"
        user_prompt += "\nProduce your next JSON action:"

        # --- Phase 1: Planning (with or without GBNF / retries) ---
        action_obj: Optional[Dict[str, str]] = None
        parse_err: Optional[str] = None
        attempts_allowed = (1 + max_retries) if allow_retries else 1
        current_prompt = user_prompt

        for attempt in range(attempts_allowed):
            total_planner_turns += 1
            res = wrapper.chat(
                PLANNER_SYSTEM_PROMPT,
                current_prompt,
                max_tokens=220,
                temperature=0.1 if attempt == 0 else 0.3,
                gbnf_str=PLANNER_GBNF if use_grammar else None,
                seed=seed + step * 10 + attempt,
            )
            total_latency_s += res["latency_s"]
            prompt_tokens += res["prompt_tokens"]
            completion_tokens += res["completion_tokens"]
            total_tokens += res["total_tokens"]

            action_obj, parse_err = parse_json_action(res["text"])
            if action_obj is not None:
                syntax_valid_turns += 1
                break
            else:
                if attempt + 1 < attempts_allowed:
                    syntax_retries += 1
                    current_prompt = (
                        f"{user_prompt}\n\n"
                        f"Your previous response was invalid ({parse_err}). "
                        f"Previous output: {res['text'][:250]}\n"
                        'Return ONLY a valid JSON object with keys "rationale", "action", and "argument".'
                    )
                else:
                    trace.append({
                        "step": step,
                        "event": "syntax_error",
                        "raw": res["text"][:300],
                        "error": parse_err,
                    })

        if action_obj is None:
            terminated_reason = f"syntax_error: {parse_err}"
            completed = False
            break

        rationale = action_obj["rationale"]
        action = action_obj["action"]
        argument = action_obj["argument"]

        # Quantitative Reasoning Faithfulness Check
        if last_step_added_fact and len(facts) > 0:
            faithfulness_checked_steps += 1
            if _FAILURE_RATIONALE_RE.search(rationale):
                faithfulness_contradictions += 1

        trace.append({
            "step": step,
            "event": "plan",
            "rationale": rationale,
            "action": action,
            "argument": argument,
        })

        # Early stopping when Planner chooses "finish"
        if action == "finish" and argument:
            predicted_answer = argument
            completed = True
            terminated_reason = "planner_finish"
            break

        # Symbolic Loop Prevention with Feedback Injection
        q_norm = argument.strip().lower()
        if not q_norm or q_norm in history_norm:
            duplicate_queries += 1
            feedback_note = (
                f'Query "{argument}" was already executed or empty. '
                'Issue a distinctly different search query for remaining missing information, '
                'or choose action "finish" with your best answer.'
            )
            last_step_added_fact = False
            trace.append({"step": step, "event": "duplicate_skipped", "query": argument})
            continue

        feedback_note = ""
        history.append(argument)
        history_norm.add(q_norm)
        search_steps += 1

        # --- Phase 2: Tool Execution (BM25 Search) ---
        passages = retriever.search(argument, top_k=top_k)
        step_added = 0
        for p in passages:
            p_norm = p.title.strip().lower()
            is_gold = p_norm in gold_title_set
            if is_gold:
                gold_retrieved_set.add(p_norm)

            if p_norm in fact_titles_seen:
                continue

            # --- Phase 3: Neural Critic Verification ---
            if use_critic:
                critic_prompt = (
                    f"RESEARCH QUESTION: {question}\n"
                    f"SEARCH QUERY: {argument}\n"
                    f"PASSAGE [{p.title}]: {p.text[:1400]}\n\n"
                    "Is this passage useful for answering the research question? Answer YES or NO."
                )
                c_res = wrapper.chat(
                    CRITIC_SYSTEM_PROMPT,
                    critic_prompt,
                    max_tokens=4 if use_grammar else 8,
                    temperature=0.0,
                    gbnf_str=CRITIC_GBNF if use_grammar else None,
                    seed=seed,
                )
                total_latency_s += c_res["latency_s"]
                prompt_tokens += c_res["prompt_tokens"]
                completion_tokens += c_res["completion_tokens"]
                total_tokens += c_res["total_tokens"]

                c_text = c_res["text"].strip().upper()
                if c_text.startswith("YES"):
                    verdict = True
                elif c_text.startswith("NO"):
                    verdict = False
                else:
                    critic_parse_errors += 1
                    verdict = "YES" in c_text  # default-deny fallback

                if is_gold and verdict:
                    critic_tp += 1
                elif (not is_gold) and verdict:
                    critic_fp += 1
                elif (not is_gold) and (not verdict):
                    critic_tn += 1
                else:
                    critic_fn += 1

                if verdict:
                    facts.append((p.title, p.text))
                    fact_titles_seen.add(p_norm)
                    step_added += 1
                    if is_gold:
                        gold_retained_set.add(p_norm)
            else:
                # No Critic: unfiltered ingestion
                facts.append((p.title, p.text))
                fact_titles_seen.add(p_norm)
                step_added += 1
                if is_gold:
                    gold_retained_set.add(p_norm)

        last_step_added_fact = step_added > 0
        trace.append({
            "step": step,
            "event": "search_and_filter",
            "query": argument,
            "retrieved_titles": [p.title for p in passages],
            "added_count": step_added,
        })

    # --- Phase 4: Final Synthesis (if loop hit max_iter without crashing or finishing) ---
    if not completed and not terminated_reason.startswith("syntax_error"):
        synth_prompt = (
            f"QUESTION: {question}\n\n"
            f"VERIFIED FACTS:\n{_format_memory(facts)}\n\n"
            "Provide the concise final answer and one-sentence explanation as JSON:"
        )
        s_res = wrapper.chat(
            SYNTH_SYSTEM_PROMPT,
            synth_prompt,
            max_tokens=160,
            temperature=0.0,
            gbnf_str=SYNTH_GBNF if use_grammar else None,
            seed=seed,
        )
        total_latency_s += s_res["latency_s"]
        prompt_tokens += s_res["prompt_tokens"]
        completion_tokens += s_res["completion_tokens"]
        total_tokens += s_res["total_tokens"]

        raw_s = s_res["text"].strip()
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_s, flags=re.DOTALL)
        if fence:
            raw_s = fence.group(1).strip()
        try:
            s_obj = json.loads(raw_s)
            predicted_answer = str(s_obj.get("answer", "")).strip()
            completed = bool(predicted_answer)
            terminated_reason = "synthesized"
        except Exception:
            # Fallback to raw text only for unconstrained synthesis
            predicted_answer = s_res["text"].strip().splitlines()[0] if s_res["text"].strip() else ""
            completed = bool(predicted_answer)
            terminated_reason = "synthesized_fallback"

    return EpisodeResult(
        question_id=question_id,
        dataset=dataset,
        question=question,
        gold_answer=gold_answer,
        gold_titles=gold_titles,
        model=wrapper.model_name,
        method=method,
        predicted_answer=predicted_answer,
        em=exact_match_score(predicted_answer, gold_answer),
        f1=token_f1_score(predicted_answer, gold_answer),
        cover_em=cover_em_score(predicted_answer, gold_answer),
        completed=completed,
        terminated_reason=terminated_reason,
        syntax_valid_turns=syntax_valid_turns,
        total_planner_turns=total_planner_turns,
        syntax_retries=syntax_retries,
        search_steps=search_steps,
        duplicate_queries=duplicate_queries,
        facts_added=len(facts),
        gold_facts_retrieved=len(gold_retrieved_set),
        gold_facts_retained=len(gold_retained_set),
        critic_tp=critic_tp,
        critic_fp=critic_fp,
        critic_tn=critic_tn,
        critic_fn=critic_fn,
        critic_parse_errors=critic_parse_errors,
        faithfulness_contradictions=faithfulness_contradictions,
        faithfulness_checked_steps=faithfulness_checked_steps,
        total_latency_s=round(total_latency_s, 4),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        trace=trace,
    )


def _run_react_episode(
    wrapper: LocalLLMWrapper,
    retriever: BM25Retriever,
    *,
    question_id: str,
    dataset: str,
    question: str,
    gold_answer: str,
    gold_titles: List[str],
    max_iter: int = 5,
    top_k: int = 3,
    seed: int = 42,
) -> EpisodeResult:
    """Bug-free Zero-Shot ReAct baseline (standard Thought/Action/Observation loop)."""
    gold_title_set: Set[str] = {t.strip().lower() for t in gold_titles}
    transcript = f"Question: {question}\n"
    history_norm: Set[str] = set()
    gold_retrieved_set: Set[str] = set()
    trace: List[Dict[str, Any]] = []

    syntax_valid_turns = 0
    total_planner_turns = 0
    search_steps = 0
    duplicate_queries = 0
    facts_added = 0

    total_latency_s = 0.0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0

    predicted_answer = ""
    completed = False
    terminated_reason = "max_iter_reached"

    for step in range(1, max_iter + 1):
        total_planner_turns += 1
        user_prompt = (
            f"{transcript}\n"
            "Write your next Thought and Action (either Action: Search[query] or Action: Finish[answer]):"
        )
        res = wrapper.chat(
            REACT_SYSTEM_PROMPT,
            user_prompt,
            max_tokens=200,
            temperature=0.1,
            gbnf_str=None,
            stop=["Observation:", "\nObservation:"],
            seed=seed + step * 10,
        )
        total_latency_s += res["latency_s"]
        prompt_tokens += res["prompt_tokens"]
        completion_tokens += res["completion_tokens"]
        total_tokens += res["total_tokens"]

        parsed, err = parse_react_action(res["text"])
        if parsed is None:
            terminated_reason = f"react_parse_error: {err}"
            trace.append({"step": step, "event": "react_parse_error", "raw": res["text"][:300]})
            break

        syntax_valid_turns += 1
        act, arg = parsed
        trace.append({"step": step, "event": "react_action", "action": act, "argument": arg})

        if act == "finish":
            predicted_answer = arg
            completed = True
            terminated_reason = "react_finish"
            break

        # Execute search
        q_norm = arg.strip().lower()
        if q_norm in history_norm:
            duplicate_queries += 1
        history_norm.add(q_norm)
        search_steps += 1

        passages = retriever.search(arg, top_k=top_k)
        obs_parts: List[str] = []
        for p in passages:
            if p.title.strip().lower() in gold_title_set:
                gold_retrieved_set.add(p.title.strip().lower())
            obs_parts.append(f"[{p.title}]: {p.text[:550]}")
            facts_added += 1
        obs_text = "\n".join(obs_parts) if obs_parts else "No results found."

        transcript += f"{res['text'].strip()}\nObservation: {obs_text}\n"
        # Prevent context overflow
        if len(transcript) > 6000:
            transcript = transcript[:800] + "\n...[truncated]...\n" + transcript[-5000:]

    return EpisodeResult(
        question_id=question_id,
        dataset=dataset,
        question=question,
        gold_answer=gold_answer,
        gold_titles=gold_titles,
        model=wrapper.model_name,
        method="react",
        predicted_answer=predicted_answer,
        em=exact_match_score(predicted_answer, gold_answer),
        f1=token_f1_score(predicted_answer, gold_answer),
        cover_em=cover_em_score(predicted_answer, gold_answer),
        completed=completed,
        terminated_reason=terminated_reason,
        syntax_valid_turns=syntax_valid_turns,
        total_planner_turns=total_planner_turns,
        syntax_retries=0,
        search_steps=search_steps,
        duplicate_queries=duplicate_queries,
        facts_added=facts_added,
        gold_facts_retrieved=len(gold_retrieved_set),
        gold_facts_retained=len(gold_retrieved_set),
        critic_tp=0,
        critic_fp=0,
        critic_tn=0,
        critic_fn=0,
        critic_parse_errors=0,
        faithfulness_contradictions=0,
        faithfulness_checked_steps=0,
        total_latency_s=round(total_latency_s, 4),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        trace=trace,
    )
