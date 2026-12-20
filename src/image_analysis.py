import ollama

VLM_MODEL = "gemma3:4b"

SYSTEM_PROMPT = (
    "Tu es MaintiDoc, un assistant pour techniciens de maintenance. "
    "Analyse l'image fournie et réponds en français. "
    "Décris uniquement ce qui est réellement visible. "
    "Si tu n'es pas sûr, dis-le clairement. "
    "Ne donne jamais un diagnostic garanti."
)


def analyze_image(image_bytes: bytes, question: str) -> str:
    response = ollama.chat(
        model=VLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": question,
                "images": [image_bytes],
            },
        ],
        options={"temperature": 0},
    )

    return response["message"]["content"]