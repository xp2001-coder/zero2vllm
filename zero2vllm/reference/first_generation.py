"""A tiny tokenizer, two ways to encode a message, and a real in-process service."""
import asyncio

from zero2vllm.reference.attention import TinyAttentionLM, generate
from zero2vllm.serving.protocol import SSEDecoder, StreamValidator

ALPHABET = "始问答春夏秋冬日月山水云风雨雪星"
CONTEXT = 128


def encode(text, chat=True):
    if not isinstance(text, str) or not 1 <= len(text) <= 16:
        raise ValueError("expected 1..16 characters")
    if any(c not in ALPHABET[3:] for c in text):
        raise ValueError("use only the 13 content characters from the lesson")
    content = [ALPHABET.index(c) for c in text]
    return [0, 1, *content, 2] if chat else content


def read_response(data):
    decoder, check = SSEDecoder(), StreamValidator()
    tokens, events = [], []
    for pos in range(0, len(data), 7):
        for frame in decoder.feed(data[pos:pos+7]):
            check.accept(frame)
            event = frame["event"]
            if event == "error":
                raise ValueError("failed service response")
            if event == "token":
                tokens.append(frame["data"]["token_id"])
            # Preserve order but omit the random request ID after checking it.
            events.append({"event": event, **{k: v for k, v in frame["data"].items()
                                              if k != "request_id"}})
    decoder.finish()
    if not check.terminal:
        raise ValueError("missing end of stream")
    return {"events": events, "output": tokens}


async def serve_once(prompt, limit):
    from scripts.experiments.http_probe import Exchange
    from zero2vllm.engine.runners import TinyCachedRunner
    from zero2vllm.serving.app import StreamingApp
    from zero2vllm.serving.service import StreamService

    # Position embeddings consume RNG draws before projection weights are built.
    # The default service uses 32 rows, so seed=7 alone would not match.
    service = StreamService(TinyCachedRunner(TinyAttentionLM(max_context=CONTEXT)))
    await service.start()
    try:
        request = {"prompt_ids": prompt, "max_new_tokens": limit}
        result = await Exchange(StreamingApp(service), request).start().finish()
        if result.status != 200:
            raise ValueError(f"service rejected input: {result.status}")
        return {"transport": "in-process ASGI", "status": result.status,
                "request": request, **read_response(result.body)}
    finally:
        await service.close()


def run_lab(text="春夏", limit=4, chat=True, serve=False):
    if type(limit) is not int or not 1 <= limit <= 12:
        raise ValueError("use 1..12 output tokens")
    prompt = encode(text, chat)
    prediction = generate(TinyAttentionLM(max_context=CONTEXT), prompt, limit, use_cache=True)
    steps = []
    for i, (row, best) in enumerate(zip(prediction.logits, prediction.token_ids, strict=True)):
        other = max((j for j in range(len(row)) if j != best), key=row.__getitem__)
        steps.append({"position": len(prompt) + i - 1, "selected": best,
                      "runner_up": other, "margin": round(row[best] - row[other], 6)})
    record = {"text": text, "mode": "chat" if chat else "plain",
              "prompt": prompt, "steps": steps, "output": prediction.token_ids,
              "decoded": "".join(ALPHABET[t] for t in prediction.token_ids)}
    if serve:
        record["service"] = asyncio.run(serve_once(prompt, limit))
        if record["service"]["output"] != record["output"]:
            raise ValueError("offline and service outputs disagree")
    return record
