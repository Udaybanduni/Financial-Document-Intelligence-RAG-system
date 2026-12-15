import pymupdf


def extract_text_from_pdf(pdf_path):
    document = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")

        pages.append({
            "page": page_number,
            "text": text
        })

    document.close()

    return pages


if __name__ == "__main__":
    pdf_path = "data/raw/Apple/Apple_2023_10K.pdf"

    pages = extract_text_from_pdf(pdf_path)

    print("Total pages:", len(pages))

    print("\n----- FIRST PAGE -----\n")
    print(pages[0]["text"])