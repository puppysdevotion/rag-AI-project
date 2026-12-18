"""Read normalized policies, preserving page, provision and table row locators."""
import json
import re
from src.schemas import DocumentChunk


def split_policy(path, content, size, overlap, strategy, window):
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < chunk_size")
    header, body = content.split(" -->", 1)
    meta = json.loads(header.removeprefix("<!-- policy "))
    parts = re.split(r"<!-- page (\d+) -->", body)
    chunks = []
    section = "正文"
    article = ""
    table_id = 0
    previous = ""

    def emit(text, **extra):
        idx = len(chunks) + 1
        chunks.append(DocumentChunk(f"{path.stem}__c{idx:03d}", path.stem, path.name,
                                    section, page, f"【{meta['title']} · {section}】\n{text}",
                                    {**meta, "strategy": strategy, "article": article, **extra}))

    for number, body in zip(parts[1::2], parts[2::2]):
        page = int(number)
        if strategy == "fixed":
            plain = re.sub(r"(?m)^## .*\n", "", body).strip()
            for fragment in window(plain, size, overlap):
                emit(fragment)
            continue
        buffer = ""
        for paragraph in body.strip().split("\n\n") + [""]:
            paragraph = paragraph.strip()
            structural = paragraph.startswith(("## ", "|"))
            if buffer and (structural or not paragraph or len(buffer) + len(paragraph) + 2 > size):
                for fragment in window(buffer, size, overlap):
                    emit(fragment)
                buffer = ""
            if paragraph.startswith("## "):
                section = paragraph[3:]
                article = section if re.fullmatch(r"第.+条", section) else ""
            elif paragraph.startswith("|"):
                lines = paragraph.splitlines()
                table_id += 1
                for idx, row in enumerate(lines[2:], 1):
                    emit(previous[-160:] + "\n" + "\n".join([*lines[:2], row]),
                         table_id=table_id, table_row=idx, table_header=lines[0])
            elif paragraph:
                buffer = (buffer + "\n\n" + paragraph).strip()
                previous = paragraph
    return chunks

