# PART D, TASK 3 - extract fields from tickets and validate them with Pydantic

import json
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from common import RAW_DIR, OUTPUT_DIR, Report, clear_screen
from llm_client import STATS, call_llm, to_messages

MAX_VALIDATION_RETRIES = 2


class TicketRecord(BaseModel):
    subscriber_id: Optional[str]          # many tickets do not mention the ID, so it can be empty (null)
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


parser = PydanticOutputParser(pydantic_object=TicketRecord)

SYSTEM_PROMPT = (
    "You are a TICKET EXTRACTOR. Return one JSON object with these keys: subscriber_id, category, "
    "urgency (1 to 5), wants_refund (true or false). Reply with JSON only.\n\n"
    + parser.get_format_instructions()
)


def show_hand_made_examples(report):
    examples = [
        {"subscriber_id": "TP00001", "category": "billing", "urgency": "3", "wants_refund": True},
        {"subscriber_id": "TP00001", "category": "billing", "urgency": 9, "wants_refund": True},
        {"subscriber_id": "TP00001", "category": "refund", "urgency": 2, "wants_refund": False},
    ]
    for number, example in enumerate(examples, start=1):
        try:
            record = TicketRecord.model_validate(example)
            report.say(f"Input {number}: VALID, urgency became {record.urgency!r}")
        except ValidationError as error:
            for item in error.errors():
                report.say(f"Input {number}: FAILED, field={item['loc'][0]}, error type={item['type']}")


def extract(ticket_text):
    messages = to_messages(SYSTEM_PROMPT, ticket_text)
    for attempt in range(1, MAX_VALIDATION_RETRIES + 2):       # attempts 1, 2, 3
        reply = call_llm(messages)
        try:
            return parser.parse(reply), attempt
        except OutputParserException as error:
            problem = str(error).splitlines()[0][:200]
            messages = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": f"VALIDATION ERROR: {problem}. Send corrected JSON only."},
            ]
    return None, MAX_VALIDATION_RETRIES + 1


def main():
    clear_screen()
    report = Report("report_d3.txt")
    show_hand_made_examples(report)

    tickets = pd.read_csv(RAW_DIR / "tickets.csv")
    mock_llm.reset()
    STATS["rate_limited"] = 0
    valid_first = valid_one_retry = valid_two_retries = manual = 0
    lines = []

    for row in tickets.itertuples():
        record, attempts = extract(row.text)
        if record is None:
            manual += 1
        elif attempts == 1:
            valid_first += 1
        elif attempts == 2:
            valid_one_retry += 1
        else:
            valid_two_retries += 1
        lines.append(json.dumps({
            "ticket_id": row.ticket_id,
            "status": "manual_review" if record is None else "valid",
            "attempts": attempts,
            "record": None if record is None else record.model_dump(),
        }))

    (OUTPUT_DIR / "ticket_extractions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    report.say(f"\nTickets processed: {len(tickets)}")
    report.say(f"Valid first time: {valid_first}")
    report.say(f"Valid after one retry: {valid_one_retry}")
    report.say(f"Valid after two retries: {valid_two_retries}")
    report.say(f"manual_review: {manual}")
    report.say(f"First-attempt failures: {len(tickets) - valid_first}")
    report.say(f"Rate limits recovered: {STATS['rate_limited']}")
    report.save()


if __name__ == "__main__":
    main()
