# PART D, TASK 1 - demonstrations of the reliable client
# reset() is called before every demonstration

import mock_llm
from common import Report, clear_screen
from llm_client import LLMError, STATS, call_llm


def main():
    clear_screen()
    report = Report("report_d1.txt")
    hello = [{"role": "user", "content": "Hello"}]

    mock_llm.reset()
    try:
        call_llm(hello, use_auth=False)
    except LLMError as error:
        report.say("Demo 1 (no header)      ->", error)

    mock_llm.reset()
    try:
        call_llm(hello, url=mock_llm.URL + "/wrong")
    except LLMError as error:
        report.say("Demo 2 (wrong URL)      ->", error)

    mock_llm.reset()
    reply = call_llm(hello, max_tokens=3)
    report.say("Demo 3 (max_tokens=3)   -> finish_reason:", STATS["finish_reason"], "| reply:", reply)

    mock_llm.reset()
    first = {"role": "user", "content": "My name is Navadeep."}
    question = {"role": "user", "content": "What is my name?"}
    without_history = call_llm([question])
    with_history = call_llm([first, {"role": "assistant", "content": "Noted."}, question])
    report.say("Demo 4 (memory test)    -> without history:", without_history)
    report.say("                        -> with history   :", with_history)
    report.say("The model has no memory of its own. We must send old messages again.")

    mock_llm.reset()
    STATS["rate_limited"] = 0
    successful = 0
    for number in range(30):
        call_llm(hello)
        successful += 1
    report.say(f"Demo 5 (30 calls)       -> successful {successful}, rate limited {STATS['rate_limited']}, "
               f"total calls {successful + STATS['rate_limited']}")
    report.save()


if __name__ == "__main__":
    main()
