
import fitz
import re
import unicodedata


def clean_text(text):

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("\u00ad", "")

    text = re.sub(
        r"(\w)-\n(\w)",
        r"\1\2",
        text
    )

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


def extract_pdf(
    pdf_bytes,
    filename,
    document_id
):

    pages = []

    with fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    ) as document:

        total_pages = len(document)

        for page_number, page in enumerate(
            document,
            start=1
        ):

            text = page.get_text(sort=True)

            text = clean_text(text)

            if text:

                pages.append({

                    "document_id": document_id,

                    "filename": filename,

                    "page": page_number,

                    "text": text

                })

    return {

        "document_id": document_id,

        "filename": filename,

        "total_pages": total_pages,

        "pages": pages,

        "total_words": sum(
            len(page["text"].split())
            for page in pages
        )

    }
