"""Chat messages sent to the model. Shared by the app (runtime/engine.py) and by training (training/),
so the fine-tuned model sees exactly the input it was trained on."""
from __future__ import annotations

CONTEXT_TEMPLATE = ("Earlier instructions (already sent, do NOT repeat or rephrase them):\n{context}\n\n"
                    "The audio below is the NEXT part of the speech. Write only the instructions that are new in this audio:")


def build_messages(audio, system: str, instruction: str, context: str | None = None) -> list[dict]:
    user = []
    if context:
        user.append({"type": "text", "text": CONTEXT_TEMPLATE.format(context=context)})
    user += [{"type": "audio", "audio": audio}, {"type": "text", "text": instruction}]
    return [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": user}]
