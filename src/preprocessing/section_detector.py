import re
import sys
import os


SECTION_PATTERNS = [
    (r"Item\s*1\.\s*Business", "Business"),
    (r"Item\s*1A\.\s*Risk Factors", "Risk Factors"),
    (r"Item\s*1B\.\s*Unresolved Staff Comments", "Unresolved Staff Comments"),
    (r"Item\s*2\.\s*Properties", "Properties"),
    (r"Item\s*3\.\s*Legal Proceedings", "Legal Proceedings"),
    (r"Item\s*4\.\s*Mine Safety Disclosures", "Mine Safety Disclosures"),
    (r"Item\s*5\.\s*Market for Registrant", "Market for Registrant"),
    (r"Item\s*7\.\s*Management", "Management's Discussion and Analysis"),
    (r"Item\s*7A\.\s*Quantitative and Qualitative", "Quantitative and Qualitative Disclosures"),
    (r"Item\s*8\.\s*Financial Statements", "Financial Statements"),
    (r"Item\s*9\.\s*Changes in and Disagreements", "Changes in and Disagreements"),
    (r"Item\s*9A\.\s*Controls and Procedures", "Controls and Procedures"),
    (r"Item\s*9B\.\s*Other Information", "Other Information"),
    (r"Item\s*10\.\s*Directors", "Directors"),
    (r"Item\s*11\.\s*Executive Compensation", "Executive Compensation"),
    (r"Item\s*12\.\s*Security Ownership", "Security Ownership"),
    (r"Item\s*13\.\s*Certain Relationships", "Certain Relationships"),
    (r"Item\s*14\.\s*Principal Accountant Fees", "Principal Accountant Fees"),
]


def detect_item_section(text):
    """
    Detect an Item heading.
    Search a larger portion of the page because
    PDF headers can push the heading downward.
    """

    beginning = text[:3000]

    for pattern, section_name in SECTION_PATTERNS:
        if re.search(pattern, beginning, flags=re.IGNORECASE):
            return section_name

    return None


def detect_note(text):
    """
    Detect a financial statement note heading.
    Supports hyphen (-), en-dash (–), and em-dash (—).
    Requires heading to start near a line boundary to avoid matching
    mid-sentence narrative cross-references (e.g. 'See Note 5...').
    """
    beginning = text[:3000]

    match = re.search(
        r"(?:^|\n)\s*Note\s+(\d+)\s*[–—\-]\s*([^\n]{3,100})",
        beginning,
        flags=re.IGNORECASE
    )

    if match:
        note_number = match.group(1)
        note_title = match.group(2).strip()

        # Ignore if note_title is a narrative cross-reference rather than a true heading
        if not re.search(r"^(?:for|of|see|refer)\b", note_title, re.IGNORECASE):
            return f"Note {note_number} - {note_title}"

    return None


def assign_sections(pages):

    assigned_pages = []

    current_section = "Front Matter"

    for page in pages:

        page_number = page["page"]
        text = page["text"]

        # First three pages contain cover / table of contents
        if page_number <= 3:
            section = "Front Matter"

        else:

            # Check for financial statement note
            note_section = detect_note(text)

            # Check for Item section
            item_section = detect_item_section(text)

            if note_section:
                current_section = note_section

            elif item_section:
                current_section = item_section

            section = current_section

        assigned_pages.append({
            "page": page_number,
            "section": section,
            "text": text
        })

    return assigned_pages


if __name__ == "__main__":

    # Add src folder to Python path
    src_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )

    sys.path.insert(0, src_path)

    from ingestion.pdf_loader import extract_text_from_pdf

    pdf_path = "data/raw/Apple/Apple_2023_10K.pdf"

    pages = extract_text_from_pdf(pdf_path)

    assigned_pages = assign_sections(pages)

    print("Total pages:", len(assigned_pages))

    print("\n----- PAGE → SECTION -----\n")

    for page in assigned_pages:
        print(
            f"Page {page['page']:2d} → {page['section']}"
        )