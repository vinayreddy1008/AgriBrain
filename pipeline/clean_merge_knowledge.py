import re
from pathlib import Path

# Folder containing extracted text files
SRC = Path("extracted")

# Final cleaned merged corpus
OUT = Path("../sample_data/agri_clean_corpus.txt")

# Text cleaning rules
# Compiled once for better speed
PATTERNS = [
    # Remove page markers like --- Page 1 ---
    (re.compile(r"---\s*Page\s*\d+\s*---"), " "),

    # Remove web links
    (re.compile(r"https?://\S+"), " "),

    # Remove repeated symbols
    (re.compile(r"[_=><|~•*]+"), " "),

    # Keep readable characters only
    (re.compile(r"[^A-Za-z0-9(),.%:/;\-\n ]+"), " "),

    # Remove extra spaces except new lines
    (re.compile(r"[^\S\n]+"), " "),

    # Reduce many blank lines to two
    (re.compile(r"\n{3,}"), "\n\n"),
]


def clean(text: str) -> str:
    """
    Apply all cleaning rules to text.
    """
    for pattern, replacement in PATTERNS:
        text = pattern.sub(replacement, text)

    return text.strip()


def build_corpus(src: Path, out: Path) -> None:
    """
    Read all text files from source folder,
    clean them, merge them into one final corpus,
    and save the result.
    """
    files = sorted(src.glob("*.txt"))

    if not files:
        print(f"No text files found in '{src}'.")
        return

    merged_parts = []

    for file in files:
        print(f"[READ] {file.name}")

        try:
            raw_text = file.read_text(
                encoding="utf-8",
                errors="ignore"
            )

            cleaned_text = clean(raw_text)

            if cleaned_text:
                merged_parts.append(cleaned_text)
                print(f"[OK] {len(cleaned_text):,} characters")
            else:
                print("[SKIP] Empty after cleaning")

        except Exception as error:
            print(f"[ERROR] {file.name} - {error}")

    # Join all cleaned files
    final_text = "\n\n".join(merged_parts)

    # Save final corpus
    out.write_text(final_text, encoding="utf-8")

    # Summary
    print("\nSaved successfully")
    print(f"Output file : {out}")
    print(f"Files used  : {len(merged_parts)}/{len(files)}")
    print(f"Characters  : {len(final_text):,}")
    print(f"Words       : {len(final_text.split()):,}")


if __name__ == "__main__":
    build_corpus(SRC, OUT)
