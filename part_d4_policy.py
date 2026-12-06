# PART D, TASK 4 - policy assistant (chunk -> store in ChromaDB -> retrieve -> answer)

import re

import chromadb
import pandas as pd
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

import mock_llm
from common import RAW_DIR, POLICY_DIR, OUTPUT_DIR, Report, clear_screen
from llm_client import call_llm, to_messages

EMBEDDING_MODEL = "all-MiniLM-L6-v2"      # free model, downloads once, then works offline
FALLBACK = "I don't have enough information to answer that."

GROUNDED_PROMPT = (
    "You are a POLICY ASSISTANT. Answer using only the CONTEXT given by the user. "
    f"If the context does not contain the answer, reply exactly: {FALLBACK}"
)
UNGROUNDED_PROMPT = "You are a POLICY ASSISTANT. Answer the question."

_model = None


def embed(texts):
    global _model
    if _model is None:                    # load the model only once
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model.encode(texts, normalize_embeddings=True).tolist()


def make_chunks(size, overlap):
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        start = 0
        while True:
            chunks.append({"id": f"{path.name}_{start}", "file": path.name, "text": text[start:start + size]})
            if start + size >= len(text):
                break
            start += size - overlap
    return chunks


def build_collection(size=400, overlap=60):
    chunks = make_chunks(size, overlap)
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))    # in memory
    collection = client.get_or_create_collection(
        name=f"policy_{size}", metadata={"hnsw:space": "cosine"}, embedding_function=None)
    collection.upsert(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"file": c["file"]} for c in chunks],
        embeddings=embed([c["text"] for c in chunks]))
    return collection, chunks


def retrieve(collection, question, top=3, only_file=None):
    # only_file : search inside one policy file only (metadata filter)
    where = {"file": only_file} if only_file else None
    found = collection.query(query_embeddings=embed([question]), n_results=top, where=where)
    results = []
    for text, meta, distance in zip(found["documents"][0], found["metadatas"][0], found["distances"][0]):
        results.append({"file": meta["file"], "text": text, "similarity": 1 - distance})
    return results


def make_context(results):
    return "\n\n".join(f"[{r['file']}]\n{r['text']}" for r in results)


def ask(system_prompt, results, question):
    user_text = f"CONTEXT:\n{make_context(results)}\n\nQUESTION: {question}"
    return call_llm(to_messages(system_prompt, user_text))


def keyword_search(chunks, question, top=3):
    # Simple baseline: count common words between question and chunk
    skip = {"the", "a", "an", "is", "of", "to", "for", "in", "on", "how", "what", "when", "who", "are",
            "do", "does", "i", "my", "be", "can", "and", "or", "it", "if", "me", "you", "will"}
    words = set(re.findall(r"[a-z]+", question.lower())) - skip
    scored = sorted(chunks, key=lambda c: len(words & set(re.findall(r"[a-z]+", c["text"].lower()))),
                    reverse=True)
    return scored[:top]


def evaluate_size(size, overlap, questions):
    collection, chunks = build_collection(size, overlap)
    all_results = [retrieve(collection, q) for q in questions["question"]]
    file_hits = fact_hits = 0
    for row, results in zip(questions.itertuples(), all_results):
        if row.expected_file:
            file_hits += row.expected_file in [r["file"] for r in results]
            fact_hits += any(row.expected_fact in r["text"] for r in results)
    return collection, chunks, all_results, file_hits, fact_hits


def main():
    clear_screen()
    report = Report("report_d4.txt")
    questions = pd.read_csv(RAW_DIR / "policy_eval.csv").fillna("")
    answerable_total = int((questions["expected_file"] != "").sum())

    collection, chunks, all_results, file_hits, fact_hits = evaluate_size(400, 60, questions)
    top_scores = [r[0]["similarity"] for r in all_results]
    answerable = [s for s, f in zip(top_scores, questions["expected_file"]) if f]
    unanswerable = [s for s, f in zip(top_scores, questions["expected_file"]) if not f]
    # Threshold = middle point between the two groups
    threshold = (min(answerable) + max(unanswerable)) / 2
    margin = min(answerable) - max(unanswerable)

    report.say("Embedding model:", EMBEDDING_MODEL)
    report.say("Chunks (size 400, overlap 60):", len(chunks))
    report.say(f"Correct file in top 3: {file_hits} of {answerable_total}")
    report.say(f"Fact present in top 3: {fact_hits} of {answerable_total}")
    report.say(f"Answerable top-1 similarity: {min(answerable):.3f} to {max(answerable):.3f}")
    report.say("Unanswerable top-1 similarity:", ", ".join(f"{s:.3f}" for s in unanswerable))
    report.say(f"Threshold: {threshold:.3f} (gap between groups {margin:.3f})")
    if margin <= 0:
        report.say("Warning: the two groups overlap, so one threshold cannot separate them perfectly.")

    keyword_hits = 0
    for row in questions.itertuples():
        if row.expected_file:
            keyword_hits += row.expected_file in [c["file"] for c in keyword_search(chunks, row.question)]
    report.say(f"Keyword baseline, correct file in top 3: {keyword_hits} of {answerable_total}")

    mock_llm.reset()
    rows = []
    for row, results in zip(questions.itertuples(), all_results):
        answered = results[0]["similarity"] >= threshold
        # Below threshold -> fallback sentence WITHOUT calling the model
        answer = ask(GROUNDED_PROMPT, results, row.question) if answered else FALLBACK
        rows.append({
            "question": row.question,
            "expected_file": row.expected_file,
            "expected_fact": row.expected_fact,
            "top1_file": results[0]["file"],
            "top1_similarity": round(results[0]["similarity"], 3),
            "file_in_top3": bool(row.expected_file) and row.expected_file in [r["file"] for r in results],
            "model_called": answered,
            "answer": answer,
            "fact_in_answer": bool(row.expected_fact) and row.expected_fact in answer,
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT_DIR / "rag_eval.csv", index=False)

    correct_facts = int(table["fact_in_answer"].sum())
    fallbacks = int(((table["expected_file"] == "") & (table["answer"] == FALLBACK)).sum())
    report.say(f"Grounded answers containing the fact: {correct_facts} of {answerable_total}")
    report.say(f"Unanswerable questions given the fallback: {fallbacks} of {len(questions) - answerable_total}")

    example = len(questions) - 1
    question = questions["question"].iloc[example]
    report.say("\nGrounded vs ungrounded for:", question)
    report.say("Grounded  :", table["answer"].iloc[example])
    report.say("Ungrounded:", ask(UNGROUNDED_PROMPT, all_results[example], question))

    _, small_chunks, _, small_files, small_facts = evaluate_size(200, 30, questions)
    report.say("\nSize | overlap | chunks | file in top 3 | fact in top 3")
    report.say(f" 400 |      60 | {len(chunks):6d} | {file_hits:13d} | {fact_hits}")
    report.say(f" 200 |      30 | {len(small_chunks):6d} | {small_files:13d} | {small_facts}")
    if small_facts < fact_hits:
        report.say("Conclusion: size 400 keeps the needed fact in the top 3 more often, so we keep 400.")
    elif small_facts > fact_hits:
        report.say("Conclusion: size 200 found more facts in this run. The main run still uses 400 as asked.")
    else:
        report.say("Conclusion: both sizes found the same number of facts. We keep 400 (fewer chunks).")
    report.save()


if __name__ == "__main__":
    main()
