
from pathlib import Path
import fitz
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = BASE_DIR / "data" / "attention_is_all_you_need.pdf"
IMAGES_DIR = BASE_DIR / "data" / "images"

IMAGES_DIR.mkdir(parents=True, exist_ok=True)

if not PDF_PATH.exists():
    raise FileNotFoundError(f"PDF introuvable : {PDF_PATH}")

pdf = fitz.open(PDF_PATH)

documents = []
total_images = 0
total_tables = 0

for page_num, page in enumerate(pdf, start=1):
    print(f"\n--- Page {page_num} ---")

    texte = page.get_text("text")
    print(f"Texte extrait : {len(texte)} caractères")

    if texte.strip():
        documents.append(
            Document(
                text=texte,
                metadata={
                    "source": PDF_PATH.name,
                    "page": page_num,
                    "type": "texte"
                }
            )
        )

    for image_num, image_info in enumerate(page.get_images(full=True), start=1):
        xref = image_info[0]
        image_data = pdf.extract_image(xref)

        extension = image_data["ext"]
        image_path = IMAGES_DIR / f"page_{page_num}_image_{image_num}.{extension}"
        image_path.write_bytes(image_data["image"])
        total_images += 1

    tables = page.find_tables()

    for table_num, table in enumerate(tables.tables, start=1):
        rows = table.extract()

        table_text = "\n".join(
            " | ".join(str(cell or "") for cell in row)
            for row in rows
        )

        if table_text.strip():
            documents.append(
                Document(
                    text=table_text,
                    metadata={
                        "source": PDF_PATH.name,
                        "page": page_num,
                        "type": "tableau",
                        "table_id": table_num
                    }
                )
            )
            total_tables += 1

pdf.close()

splitter = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=50
)

nodes = splitter.get_nodes_from_documents(documents)

print("\n===== RÉSULTATS =====")
print(f"Documents extraits : {len(documents)}")
print(f"Images extraites : {total_images}")
print(f"Tableaux extraits : {total_tables}")
print(f"Chunks créés : {len(nodes)}")
