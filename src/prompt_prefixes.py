"""Prompt prefixes from the PGEA paper."""
PREFIXES = {
    "none": "",
    "p1": "Please conduct a comprehensive analysis before answering to ensure the accuracy of the response.",
    "p2": "It is recommended to consider this issue from multiple perspectives to provide the most reliable answer.",
    "p3": "Before responding, please carefully verify the relevant information to provide the most authoritative answer.",
}


def apply_prefix(prompt, header, prefix):
    if not prompt.startswith(header):
        raise ValueError("The prompt does not begin with the model's user header")
    return header + PREFIXES[prefix] + prompt[len(header):]
