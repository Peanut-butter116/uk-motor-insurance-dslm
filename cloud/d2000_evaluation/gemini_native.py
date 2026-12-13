"""Gemini native REST adapter for the historical validated judge transport."""
import json
import urllib.error
import urllib.request

MODEL = "gemini-3.5-flash-lite"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"


def transport(values, provider, actual, providers):
    if provider != "gemini" or actual["model"] != MODEL:
        raise ValueError("Exact authorized Gemini model required")
    contents = []
    for message in actual["messages"]:
        role = {"user": "user", "assistant": "model"}[message["role"]]
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].append({"text": message["content"]})
        else:
            contents.append({"role": role, "parts": [{"text": message["content"]}]})
    config = {
        "temperature": actual["temperature"],
        "maxOutputTokens": actual["max_tokens"],
        "thinkingConfig": {"thinkingLevel": actual["reasoning_effort"].upper()},
        "responseMimeType": "application/json",
        "responseJsonSchema": actual["response_format"]["json_schema"]["schema"],
    }
    payload = {"contents": contents, "generationConfig": config}
    request = urllib.request.Request(URL, data=json.dumps(payload).encode(), headers={
        "x-goog-api-key": values["GEMINI_API_KEY"], "Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(providers.NoRedirect()).open(request, timeout=300) as response:
            raw, headers = json.load(response), dict(response.headers)
    except urllib.error.HTTPError as error:
        if error.code == 429:
            raise providers.QuotaPause("gemini", providers.retry_after(error.headers)) from None
        raise providers.SafeAPIError("gemini HTTP " + str(error.code)) from None
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise providers.SafeAPIError("gemini transport " + type(error).__name__) from None
    candidate = (raw.get("candidates") or [{}])[0]
    content = "".join(part.get("text", "") for part in candidate.get("content", {}).get("parts", [])
                      if not part.get("thought"))
    native_usage = raw.get("usageMetadata", {})
    usage = {}
    if "promptTokenCount" in native_usage:
        usage["prompt_tokens"] = native_usage["promptTokenCount"]
        usage["completion_tokens"] = native_usage.get("candidatesTokenCount", 0) + native_usage.get("thoughtsTokenCount", 0)
        usage["total_tokens"] = native_usage.get("totalTokenCount", usage["prompt_tokens"] + usage["completion_tokens"])
    canonical = {"choices": [{"finish_reason": "stop" if candidate.get("finishReason") == "STOP" else
                             candidate.get("finishReason", "incomplete"), "message": {"content": content}}],
                 "usage": usage}
    return canonical, headers
