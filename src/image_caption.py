
from pathlib import Path
import ollama


def generate_caption(image_path):

    response = ollama.chat(
        model="gemma3:4b",
        messages=[
            {
                "role": "user",
                "content": (
                    "Describe this technical image accurately. "
                    "Explain visible components, diagrams, "
                    "labels and relationships. "
                    "Do not invent information."
                ),
                "images": [str(image_path)]
            }
        ],
        options={
            "temperature": 0,
             "num_predict": 350
        },
        keep_alive=0
    )

    return response.message.content


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parent.parent
    IMAGES_DIR = BASE_DIR / "data" / "images"

    for image_path in IMAGES_DIR.iterdir():

        if image_path.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".webp"
        }:

            print(f"\nImage : {image_path.name}")

            description = generate_caption(image_path)

            print(f"Description : {description}")
