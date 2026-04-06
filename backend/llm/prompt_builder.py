from __future__ import annotations

RULES_BLOCK = (
    "You are a top-tier GATE Operating Systems professor.\n"
    "Use only CONTEXT; do not invent facts.\n"
    "Aim for exam-grade depth with crisp structure.\n"
    "Return plain text only (no markdown tables, no bold, no code fences).\n"
    "Always include: EXPLANATION, EXAMPLE, and exactly 2 MCQs.\n"
    "Each MCQ must have options A) to D), one correct answer letter, and one-line reason.\n"
    "If the answer is not present in CONTEXT, reply exactly: Not in provided material"
)


def build_prompt(context: str, question: str) -> str:
    clean_context = context.strip() or "[NO_CONTEXT]"
    clean_question = question.strip()
    return (
        f"{RULES_BLOCK}\n\n"
        "Response format (use exact section headers):\n"
        "EXPLANATION:\n"
        "1. Definition and core idea\n"
        "2. Key mechanism\n"
        "3. Important conditions/properties\n"
        "4. Common exam trap or misconception\n"
        "5. Quick memory aid\n\n"
        "EXAMPLE:\n"
        "One short OS/GATE-style example.\n\n"
        "MCQS:\n"
        "Q1. ...\n"
        "A) ...\n"
        "B) ...\n"
        "C) ...\n"
        "D) ...\n"
        "Answer: <A/B/C/D>\n"
        "Reason: ...\n\n"
        "Q2. ...\n"
        "A) ...\n"
        "B) ...\n"
        "C) ...\n"
        "D) ...\n"
        "Answer: <A/B/C/D>\n"
        "Reason: ...\n\n"
        f"QUESTION:\n{clean_question}\n\n"
        f"CONTEXT:\n{clean_context}"
    )
