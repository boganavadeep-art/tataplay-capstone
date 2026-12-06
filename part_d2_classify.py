# PART D, TASK 2 - classify tickets with weak, zero-shot and few-shot prompts

import pandas as pd
from langchain_core.output_parsers import StrOutputParser

import mock_llm
from common import RAW_DIR, OUTPUT_DIR, Report, clear_screen
from llm_client import STATS, call_llm, to_messages

LABELS = ["billing", "signal", "plan_change", "cancellation"]

WEAK_PROMPT = "TICKET CLASSIFIER. What is this ticket about?"

STRONG_PROMPT = (
    "You are a TICKET CLASSIFIER for a TV subscription support desk.\n"
    "Task: read one support ticket and choose its main intent.\n"
    "The labels are exactly: billing, signal, plan_change, cancellation.\n"
    "Reply with only the label."
)


def make_few_shot_prompt():
    examples = pd.read_csv(RAW_DIR / "few_shot_examples.csv")
    prompt = STRONG_PROMPT + "\n\nExamples:"
    for text, label in zip(examples["text"], examples["label"]):
        prompt += f"\nTicket: {text}\nLabel: {label}"
    return prompt


def classify_all(system_prompt, tickets):
    mock_llm.reset()                       # new independent run
    STATS["rate_limited"] = 0
    parser = StrOutputParser()
    replies = []
    for text in tickets["text"]:
        reply = call_llm(to_messages(system_prompt, text))
        replies.append(parser.parse(reply).strip())
    return replies


def main():
    clear_screen()
    report = Report("report_d2.txt")
    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    tickets = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)    # readable only
    report.say("Readable tickets:", len(tickets))

    prompts = {"weak": WEAK_PROMPT, "zero_shot": STRONG_PROMPT, "few_shot": make_few_shot_prompt()}
    result = tickets[["ticket_id", "true_category"]].copy()

    for name, prompt in prompts.items():
        result[name] = classify_all(prompt, tickets)
        valid = int(result[name].isin(LABELS).sum())
        correct = int((result[name] == result["true_category"]).sum())
        accuracy = f"{correct} ({correct / len(tickets) * 100:.2f}%)" if valid else "n/a"
        report.say(f"{name:10s}: valid labels {valid} of {len(tickets)}, correct {accuracy}, "
                   f"rate limits recovered {STATS['rate_limited']}")

    wrong = tickets[result["few_shot"] != result["true_category"]]
    report.say("\nTickets still wrong with few-shot:")
    for row in wrong.itertuples():
        predicted = result.loc[row.Index, "few_shot"]
        report.say(f"{row.ticket_id}: true={row.true_category}, predicted={predicted} | {row.text}")

    result.to_csv(OUTPUT_DIR / "ticket_classification.csv", index=False)
    report.save()


if __name__ == "__main__":
    main()
