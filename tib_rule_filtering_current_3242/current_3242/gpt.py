"""Small standard-library client for the Responses API used by both packages."""

import getpass
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_MODEL = "gpt-5.4-2026-03-05"
API_URL = "https://api.openai.com/v1/responses"


def api_key():
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        key = getpass.getpass("OpenAI API key (hidden): ").strip()
    if not key:
        raise SystemExit("An OpenAI API key is required for new GPT requests.")
    return key


def structured(model, key, name, instructions, source, schema, max_tokens=1800):
    payload = {
        "model": model, "instructions": instructions,
        "input": json.dumps(source, ensure_ascii=False), "store": False,
        "max_output_tokens": max_tokens,
        "text": {"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}},
    }
    if model == "gpt-5.4" or model.startswith("gpt-5.4-"):
        payload.update(reasoning={"effort": "none"}, temperature=0)
    request = Request(API_URL, data=json.dumps(payload).encode(), method="POST",
                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urlopen(request, timeout=120) as reply:
                result = json.load(reply)
            text = "".join(piece["text"] for item in result.get("output", [])
                           for piece in item.get("content", []) if piece.get("type") == "output_text")
            if not text or result.get("status") == "incomplete":
                raise ValueError(f"Incomplete or empty GPT response ({result.get('status')})")
            return json.loads(text), result.get("model", model)
        except HTTPError as exc:
            code = exc.code
            exc.close()
            if code not in (408, 409, 429, 500, 502, 503, 504) or attempt == 4:
                raise RuntimeError(f"OpenAI Responses API returned HTTP {code} for {model}") from None
        except (URLError, TimeoutError):
            if attempt == 4:
                raise RuntimeError("OpenAI request failed after five attempts") from None
        time.sleep(2 ** attempt)
    raise RuntimeError("OpenAI retries exhausted")
