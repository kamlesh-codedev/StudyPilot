import json

from chunker import chunk_pages
from pdf_extractor import extract_pdf
from text_cleaner import clean_pages


def main() -> None:
    extracted = extract_pdf("studypilot_text_only_test.pdf")
    cleaned = clean_pages(extracted)
    chunks = chunk_pages(cleaned, document_id=1)

    print("=== EXTRACTED ===")
    print(json.dumps(extracted, indent=2, ensure_ascii=False))

    print("\n=== CLEANED ===")
    print(json.dumps(cleaned, indent=2, ensure_ascii=False))

    print("\n=== CHUNKS ===")
    print(json.dumps(chunks, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()