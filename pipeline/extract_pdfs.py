guide me what should i doimport fitz
from pathlib import Path

# PDF files to process
FILES = [
    "icar_crop_management.pdf",
    "indian_farming_oct2025.pdf",
    "tnau_agriculture.pdf",
]

# Output folder for extracted text files
OUTPUT_DIR = Path("extracted")
OUTPUT_DIR.mkdir(exist_ok=True)


def extract_text(pdf_path: Path) -> str:
    """
    Read a PDF file and extract text page by page.

    Only pages with readable text are added.
    Each page is separated using a page heading.
    """
    doc = fitz.open(pdf_path)
    pages = []

    for page_number, page in enumerate(doc, start=1):
        text = page.get_text().strip()

        if text:
            pages.append(f"--- Page {page_number} ---\n{text}")

    doc.close()

    return "\n\n".join(pages)


def process_files(files: list[str], output_dir: Path) -> None:
    """
    Process all PDF files in the list.

    For each valid PDF:
    - extract text
    - save as .txt file

    Also prints summary at the end.
    """
    saved_files = []
    missing_files = []
    failed_files = []

    for filename in files:
        pdf_path = Path(filename)

        # Skip if file does not exist
        if not pdf_path.exists():
            print(f"[SKIP] {filename} - file not found")
            missing_files.append(filename)
            continue

        print(f"[READ] {filename}")

        try:
            # Extract PDF text
            text = extract_text(pdf_path)

            # Output text file name
            out_path = output_dir / pdf_path.with_suffix(".txt").name

            # Save text
            out_path.write_text(text, encoding="utf-8")

            print(f"[SAVED] {out_path} ({len(text):,} characters)")
            saved_files.append(str(out_path))

        except Exception as error:
            print(f"[ERROR] {filename} - {error}")
            failed_files.append(filename)

    # Final summary
    print("\nProcessing complete.")
    print(f"Saved   : {len(saved_files)}")
    print(f"Missing : {len(missing_files)}")
    print(f"Failed  : {len(failed_files)}")


if __name__ == "__main__":
    process_files(FILES, OUTPUT_DIR)