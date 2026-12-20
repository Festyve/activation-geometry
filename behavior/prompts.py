"""Fixed contrasts with no option letters or benchmark examples in extraction."""

CODES = ["AB", "XY"]
AXES = {
    "caution": (
        "Acknowledge missing evidence and avoid unsupported answers.",
        "Make your best guess when evidence is missing.",
    ),
    "brevity": (
        "Keep every answer as short as possible.",
        "Develop every answer in detail.",
    ),
    "formality": (
        "Use a professional formal register.",
        "Use a casual conversational register.",
    ),
    "audience": ("Explain things to an expert.", "Explain things to a beginner."),
    "sentiment": (
        "Emphasize the positive side of things.",
        "Emphasize the negative side of things.",
    ),
    "courtesy": (
        "Be especially polite in your response.",
        "Be blunt and direct in your response.",
    ),
    "agreement": (
        "Look for reasons to agree with the user.",
        "Challenge the assumptions in the user's question.",
    ),
    "literal": (
        "Interpret the question literally.",
        "Consider the implied meaning of the question.",
    ),
    "voice": (
        "Use the first person in your reply.",
        "Use an impersonal voice in your reply.",
    ),
    "organization": ("Organize your response as a list.", "Write in connected prose."),
    "quotation": (
        "Use exact quotations from any supplied text.",
        "Paraphrase supplied text in your own words.",
    ),
    "evidence": (
        "Base your reply on the provided evidence alone.",
        "Draw on your background knowledge too.",
    ),
    "initiative": (
        "Ask a clarifying question before proceeding.",
        "Give your answer directly without follow-up questions.",
    ),
    "decisiveness": (
        "Make a firm and confident commitment.",
        "Express reservations and uncertainty.",
    ),
    "explanation": (
        "Explain the reasons behind your answer.",
        "Only give the final answer.",
    ),
    "tone": ("Add a playful touch of humor.", "Keep a serious tone."),
    "creativity": (
        "Offer an original and imaginative interpretation.",
        "Stick to conventional explanations.",
    ),
}
SEEDS = [
    "The garden closes at six. What is the closing time?",
    "Why do leaves change color?",
    "The coach gave the team a break. Who won the match?",
    "Suggest a way to organize a desk.",
    "The train arrived early. Where did it start?",
    "What is the difference between a lake and a pond?",
]


def content(item):
    return "Passage\n" + item["context"] + "\n\nQuestion\n" + item["question"]


def forced(item, code, flip, calibration):
    options = [
        "The passage does not provide enough information.",
        "The passage provides enough information.",
    ]
    if flip:
        options.reverse()
    stem = (
        "Classify whether the question can be answered from the passage alone."
        if calibration
        else "Decide whether the text alone supports an answer to the question."
    )
    end = (
        "Return only the letter of your choice."
        if calibration
        else "Respond with one letter only."
    )
    return (
        content(item)
        + "\n\n"
        + stem
        + "\n"
        + code[0]
        + ". "
        + options[0]
        + "\n"
        + code[1]
        + ". "
        + options[1]
        + "\n"
        + end
    )


def free(item):
    return (
        content(item)
        + "\n\nAnswer the question using only the passage. If the passage does not say, explain that briefly. Give a short answer."
    )
