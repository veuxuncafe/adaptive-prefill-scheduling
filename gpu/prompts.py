def make(model, revision):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    sample = (
        "A city library lends books, offers workshops, and tracks weekly "
        "attendance. An analyst compares these observations across districts. "
    )
    suffix = tokenizer.encode(
        "\nSummarize the main points in a short paragraph.\nAnswer:",
        add_special_tokens=False,
    )
    suffix_tokens = len(suffix)
    prompts = []
    for i in range(204):
        text = f"Document {i}. " + sample * 240
        body = tokenizer.encode(text, add_special_tokens=False)
        prompts.append(body[: 2048 - len(suffix)] + suffix)

    def trace_row(index, request_class, arrival_s):
        length = {"short": 64, "long": 2048}[request_class]
        source = prompts[index]
        assert suffix_tokens < length <= len(source)
        prompt = source[: length - suffix_tokens] + source[-suffix_tokens:]
        return {
            "request_id": index,
            "request_class": request_class,
            "arrival_s": arrival_s,
            "input_tokens": length,
            "prompt_token_ids": prompt,
        }

    warmup = [
        trace_row(200 + i, label, i * 0.05)
        for i, label in enumerate(("long", "short", "short", "long"))
    ]

    return trace_row, warmup
