"""part_d.py -- Part D Tasks 1-4: Reliable LLM Client, Classification, Extraction, and RAG."""
import glob
import json
import os
import re
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import (
    LLMError,
    call_llm,
    get_client_stats,
    invoke_prompt_value,
    reset_client_stats,
)
from policy_rag import PolicyRetriever, answer_policy_question

RAW_DIR = os.path.join("data", "raw")
POL_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"
VALID_LABELS = ["billing", "signal", "plan_change", "cancellation"]


class TicketRecord(BaseModel):
    """Validated structured schema extracted from a free-text customer ticket."""

    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def demonstrate_llm_client() -> None:
    """Task 1: Demonstrate 401/404 handling, max_tokens truncation, stateless memory, and 429 retry."""
    print("=== TASK 1: LLM CLIENT DEMONSTRATIONS ===")

    # (a) Missing Authorization header -> 401; Wrong URL -> 404
    mock_llm.reset()
    reset_client_stats()
    try:
        call_llm(
            [{"role": "user", "content": "Hi"}],
            headers={"Content-Type": "application/json"},
        )
    except LLMError as exc:
        print(f"(a1) Missing Auth header status: {exc.status_code} ({exc})")

    try:
        call_llm(
            [{"role": "user", "content": "Hi"}],
            url="https://openrouter.ai/api/v1/wrong_endpoint",
        )
    except LLMError as exc:
        print(f"(a2) Wrong URL status: {exc.status_code} ({exc})")

    # (b) max_tokens=3 -> finish_reason="length"
    mock_llm.reset()
    reset_client_stats()
    short_reply = call_llm([{"role": "user", "content": "Hello"}], max_tokens=3)
    stats_b = get_client_stats()
    print(f"(b) max_tokens=3 reply={short_reply!r}, finish_reason={stats_b['last_finish_reason']}")

    # (c) Stateless memory check
    mock_llm.reset()
    reset_client_stats()
    no_mem = call_llm([{"role": "user", "content": "What is my name?"}])
    with_mem = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"(c1) Without history: {no_mem!r}")
    print(f"(c2) With history:    {with_mem!r}")

    # (d) 30 simple calls triggering 3 rate limits -> 33 total post() calls
    mock_llm.reset()
    reset_client_stats()
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}])
    stats_d = get_client_stats()
    print(
        f"(d) 30 calls completed: total_post_calls={stats_d['requests']}, "
        f"rate_limits_recovered={stats_d['retries']}"
    )
    assert stats_d["requests"] == 33 and stats_d["retries"] == 3


def run_ticket_classification() -> None:
    """Task 2: Compare weak, strong zero-shot, and few-shot classification prompts."""
    print("\n=== TASK 2: TICKET CLASSIFICATION ===")
    tickets_df = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    readable = tickets_df[tickets_df["text"].str.strip() != "..."].copy().reset_index(drop=True)
    examples_df = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    zero_sys = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage assistant. "
        "Classify the customer ticket into exactly one of the four allowed labels: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label and nothing else. Do not create or output any new labels."
    )
    examples_block = "\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}" for _, row in examples_df.iterrows()
    )
    few_sys = f"{zero_sys}\n\nExamples:\n{examples_block}"

    results = {}
    for name, sys_prompt in [("weak", weak_sys), ("zero_shot", zero_sys), ("few_shot", few_sys)]:
        mock_llm.reset()
        reset_client_stats()
        prompt = ChatPromptTemplate.from_messages([
            ("system", sys_prompt),
            ("human", "{ticket_text}"),
        ])
        chain = prompt | invoke_prompt_value | StrOutputParser()
        preds = [chain.invoke({"ticket_text": t}).strip() for t in readable["text"]]
        valid_count = sum(p in VALID_LABELS for p in preds)
        correct_count = sum(p == y for p, y in zip(preds, readable["true_category"]))
        stats = get_client_stats()
        results[name] = preds
        print(
            f"  {name:10s}: valid={valid_count}/{len(readable)}, "
            f"correct={correct_count}/{len(readable)} ({correct_count / len(readable) * 100:.2f}%), "
            f"rate_limits_recovered={stats['retries']}"
        )

    out_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": results["zero_shot"],
        "few_shot": results["few_shot"],
    })
    out_path = os.path.join(OUT_DIR, "ticket_classification.csv")
    out_df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out_df)} rows).")

    mistakes = readable[out_df["few_shot"] != out_df["true_category"]].copy()
    mistakes["predicted"] = out_df.loc[mistakes.index, "few_shot"]
    print("\nFew-shot misclassified tickets:")
    for _, row in mistakes.iterrows():
        print(f"  {row['ticket_id']} | true={row['true_category']} pred={row['predicted']} | {row['text']}")


def run_ticket_extraction() -> None:
    """Task 3: Validated structured extraction with PydanticOutputParser and retry loop."""
    print("\n=== TASK 3: STRUCTURED EXTRACTION & PYDANTIC VALIDATION ===")

    # Three hand-made Pydantic demonstrations
    r_coerce = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=False)
    print(f"Hand input 1 (urgency='3'): coerced urgency={r_coerce.urgency!r} (type={type(r_coerce.urgency).__name__})")
    for label, kwargs in [
        ("Hand input 2 (urgency=9)", {"subscriber_id": None, "category": "billing", "urgency": 9, "wants_refund": False}),
        ("Hand input 3 (category='refund')", {"subscriber_id": None, "category": "refund", "urgency": 2, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**kwargs)
        except ValidationError as exc:
            err = exc.errors()[0]
            print(f"{label}: ValidationError field={err['loc']}, type={err['type']}, msg={err['msg']}")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract structured fields from the support ticket.\n{format_instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets_df = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    role_map = {"system": "system", "human": "user", "ai": "assistant"}

    mock_llm.reset()
    reset_client_stats()

    records_out = []
    valid_1st, valid_retry, manual_review = 0, 0, 0
    fail_not_json_chatty, fail_not_json_unreadable = 0, 0
    fail_schema_urgency, fail_schema_category = 0, 0

    for _, row in tickets_df.iterrows():
        tid = row["ticket_id"]
        text = row["text"]
        pv = prompt.invoke({"ticket_text": text})
        messages = [
            {"role": role_map.get(m.type, m.type), "content": m.content}
            for m in pv.to_messages()
        ]

        parsed_obj = None
        attempts_used = 0
        for attempt in range(1, 4):  # 1 initial + up to 2 retries
            attempts_used = attempt
            raw_reply = call_llm(messages)
            try:
                parsed_obj = parser.parse(raw_reply)
                if attempt == 1:
                    valid_1st += 1
                else:
                    valid_retry += 1
                break
            except (OutputParserException, ValidationError) as exc:
                if attempt == 1:
                    if text.strip() == "...":
                        fail_not_json_unreadable += 1
                    else:
                        try:
                            data = json.loads(raw_reply)
                            if data.get("urgency") not in (1, 2, 3, 4, 5):
                                fail_schema_urgency += 1
                            else:
                                fail_schema_category += 1
                        except json.JSONDecodeError:
                            fail_not_json_chatty += 1
                messages.append({"role": "assistant", "content": raw_reply})
                messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

        if parsed_obj is None:
            manual_review += 1
            status = "manual_review"
            rec_json = None
        else:
            status = "valid"
            rec_json = json.loads(parsed_obj.model_dump_json())

        records_out.append({
            "ticket_id": tid,
            "status": status,
            "attempts": attempts_used,
            "record": rec_json,
        })

    out_path = os.path.join(OUT_DIR, "ticket_extractions.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for item in records_out:
            f.write(json.dumps(item) + "\n")

    stats = get_client_stats()
    valid_records = [r["record"] for r in records_out if r["status"] == "valid"]
    wants_refund_true = sum(1 for r in valid_records if r["wants_refund"] is True)
    null_sub_id = sum(1 for r in valid_records if r["subscriber_id"] is None)

    print(f"\nExtraction outcome counts (total {len(records_out)}):")
    print(f"  Valid on 1st attempt: {valid_1st}")
    print(f"  Valid after retry:    {valid_retry}")
    print(f"  manual_review:        {manual_review}")
    print(
        f"  First-attempt failures: {fail_not_json_chatty + fail_not_json_unreadable + fail_schema_urgency + fail_schema_category} "
        f"(not valid JSON: {fail_not_json_chatty} chatty + {fail_not_json_unreadable} unreadable; "
        f"schema errors: {fail_schema_urgency} urgency=7 + {fail_schema_category} invalid category)"
    )
    print(f"  Rate limits recovered: {stats['retries']}")
    print(f"  Among 146 valid: wants_refund=True -> {wants_refund_true}, subscriber_id=None -> {null_sub_id}")
    print(f"Wrote {out_path}.")


def keyword_baseline(question: str, policy_texts: dict[str, str]) -> str:
    """Select the policy file sharing the most non-stop lowercase words with the question."""
    q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    best_file = None
    best_overlap = -1
    for fname in sorted(policy_texts.keys()):
        f_words = set(re.findall(r"[a-z]+", policy_texts[fname].lower())) - mock_llm.STOP
        overlap = len(q_words & f_words)
        if overlap > best_overlap:
            best_overlap = overlap
            best_file = fname
    return best_file


def run_rag_evaluation() -> None:
    """Task 4: Chunk, embed, evaluate retrieval, calibrate threshold, and compare chunk sizes."""
    print("\n=== TASK 4: POLICY RAG EVALUATION ===")
    retriever_400 = PolicyRetriever(POL_DIR, size=400, overlap=60)
    print(f"Chunk counts (400/60): total={sum(retriever_400.chunk_counts.values())} -> {retriever_400.chunk_counts}")

    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv")).fillna("")
    policy_texts = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        with open(path, "r", encoding="utf-8") as f:
            policy_texts[os.path.basename(path)] = f.read()

    # Retrieval metrics
    ans_sims, unans_sims = [], []
    top1_hits, top3_hits, kw_hits = 0, 0, 0
    retrieval_cache = []

    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"]
        hits = retriever_400.retrieve(q, k=3)
        sources = [h["source"] for h in hits]
        top1_sim = hits[0]["similarity"]
        retrieval_cache.append((q, exp_file, row["expected_fact"], hits))

        if exp_file:
            ans_sims.append(top1_sim)
            if sources[0] == exp_file:
                top1_hits += 1
            if exp_file in sources:
                top3_hits += 1
            if keyword_baseline(q, policy_texts) == exp_file:
                kw_hits += 1
        else:
            unans_sims.append((q, top1_sim, sources[0]))

    print(f"Answerable (12): top-3 hits={top3_hits}/12, top-1 hits={top1_hits}/12, keyword baseline={kw_hits}/12")
    print(
        f"Answerable top-1 similarity range: {min(ans_sims):.3f} to {max(ans_sims):.3f} "
        f"(mean={sum(ans_sims)/len(ans_sims):.3f})"
    )
    print("Unanswerable top-1 similarities:")
    for q, s, src in unans_sims:
        print(f"  {s:.3f} (closest={src}) | {q}")

    max_unans = max(s for _, s, _ in unans_sims)
    min_ans = min(ans_sims)
    threshold = round((min_ans + max_unans) / 2, 3)
    margin = min_ans - max_unans
    print(f"Calibrated rejection threshold: {threshold:.3f} (margin between min_ans and max_unans: {margin:.3f})")

    # Run grounded and ungrounded QA
    mock_llm.reset()
    reset_client_stats()
    rag_rows = []
    grounded_fact_hits, unanswerable_fallbacks = 0, 0

    for q, exp_file, exp_fact, hits in retrieval_cache:
        g_ans, _ = answer_policy_question(q, retriever_400, threshold=threshold, grounded=True)
        u_ans, _ = answer_policy_question(q, retriever_400, threshold=threshold, grounded=False)
        hit3 = exp_file in [h["source"] for h in hits] if exp_file else False
        if exp_file:
            if exp_fact.lower() in g_ans.lower():
                grounded_fact_hits += 1
        else:
            if g_ans == "I don't have enough information to answer that.":
                unanswerable_fallbacks += 1
        rag_rows.append({
            "question": q,
            "expected_file": exp_file,
            "top1_source": hits[0]["source"],
            "top1_similarity": round(hits[0]["similarity"], 4),
            "hit_at_3": hit3,
            "grounded_answer": g_ans,
            "ungrounded_answer": u_ans,
        })

    rag_path = os.path.join(OUT_DIR, "rag_eval.csv")
    pd.DataFrame(rag_rows).to_csv(rag_path, index=False)
    print(f"Grounded answers containing expected fact: {grounded_fact_hits}/12")
    print(f"Unanswerable getting exact fallback: {unanswerable_fallbacks}/4")
    print(f"Wrote {rag_path} ({len(rag_rows)} rows).")

    # Chunk size comparison: 200 / 30
    retriever_200 = PolicyRetriever(POL_DIR, size=200, overlap=30)
    print(f"\nChunk counts (200/30): total={sum(retriever_200.chunk_counts.values())} -> {retriever_200.chunk_counts}")
    mock_llm.reset()
    reset_client_stats()
    fact_in_top3_200 = 0
    grounded_fact_200 = 0
    for _, row in eval_df[eval_df["expected_file"] != ""].iterrows():
        q = row["question"]
        exp_fact = row["expected_fact"]
        g_ans, hits = answer_policy_question(q, retriever_200, threshold=0.0, grounded=True)
        combined_top3 = " ".join(h["text"] for h in hits)
        if exp_fact.lower() in combined_top3.lower():
            fact_in_top3_200 += 1
        if exp_fact.lower() in g_ans.lower():
            grounded_fact_200 += 1
    print(f"200/30 results: expected fact in top-3 chunks={fact_in_top3_200}/12, grounded answers with fact={grounded_fact_200}/12")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    demonstrate_llm_client()
    run_ticket_classification()
    run_ticket_extraction()
    run_rag_evaluation()


if __name__ == "__main__":
    main()
