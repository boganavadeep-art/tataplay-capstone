# PART D - one reliable function to talk with the language model: call_llm()
# By default every call goes to the offline mock_llm.py (no key, no internet, no money)

import os
import time

from langchain_core.prompts import ChatPromptTemplate

import mock_llm

MODEL = "openai/gpt-4o-mini"
MAX_RETRIES = 3

# We count things here so that we can report them later
STATS = {"rate_limited": 0, "finish_reason": None}


class LLMError(Exception):
    pass


def send(url, headers, payload):
    # LLM_MODE=live switches to a real endpoint. The key is read from the computer, never written in code
    if os.getenv("LLM_MODE") == "live":
        import requests
        return requests.post(url, headers=headers, json=payload, timeout=60)
    return mock_llm.post(url, headers=headers, json=payload, timeout=60)


def call_llm(messages, max_tokens=300, temperature=0.0, url=mock_llm.URL, use_auth=True):
    headers = {"Content-Type": "application/json"}
    if use_auth:
        # The mock accepts any non-empty text after Bearer
        key = os.getenv("LLM_API_KEY", "") if os.getenv("LLM_MODE") == "live" else "offline-mock"
        headers["Authorization"] = f"Bearer {key}"
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}

    for attempt in range(MAX_RETRIES + 1):                 # 1 first try + 3 retries
        response = send(url, headers, payload)
        status = response.status_code

        if status == 200:
            choice = response.json()["choices"][0]
            STATS["finish_reason"] = choice["finish_reason"]
            if choice["finish_reason"] == "length":
                print("NOTE: finish_reason is 'length', so the reply was cut by max_tokens")
            return choice["message"]["content"]

        if status == 429:                                  # rate limit -> wait and try again
            STATS["rate_limited"] += 1
            if attempt < MAX_RETRIES:
                time.sleep(0.05 * (2 ** attempt))
                continue
            raise LLMError("429: still rate limited after 3 retries")

        # Other errors will not be solved by retrying, so stop immediately
        reasons = {400: "bad request, check model and messages",
                   401: "missing or wrong Authorization header",
                   404: "wrong URL"}
        raise LLMError(f"{status}: {reasons.get(status, 'unexpected error')}")


def to_messages(system_text, user_text):
    # LangChain prompt template -> list of dictionaries that the API understands
    template = ChatPromptTemplate.from_messages([("system", "{system_text}"), ("human", "{user_text}")])
    filled = template.format_messages(system_text=system_text, user_text=user_text)
    roles = {"system": "system", "human": "user"}
    return [{"role": roles[m.type], "content": m.content} for m in filled]
