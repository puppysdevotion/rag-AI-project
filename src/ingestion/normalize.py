"""Convert the selected official snapshots to UTF-8 Markdown, with provenance."""
import hashlib
import json
import re
from pathlib import Path
import pymupdf
from bs4 import BeautifulSoup

from src.ingestion.fetch_policies import BASE, CACHE

RAW = Path("data/raw")
ARTICLE = re.compile(r"^(第\s*[〇零一二三四五六七八九十百\d\s]+\s*[条章])")
ITEM = re.compile(r"^([一二三四五六七八九十]+、.{1,32})$")


def render_paragraph(text):
    match = ARTICLE.match(text)
    if match:
        label = re.sub(r"\s+", "", match[1])
        return "## " + label + "\n\n" + text
    if ITEM.match(text):
        return "## " + text + "\n\n" + text
    return text


def html_body(soup):
    blocks = []
    for node in soup.select_one(".v_news_content").select("p, table"):
        if node.find_parent("table"):
            continue
        if node.name == "table":
            rows = []
            for tr in node.select("tr"):
                cells = tr.find_all(["td", "th"], recursive=False)
                if any(int(c.get("colspan", 1)) > 1 or int(c.get("rowspan", 1)) > 1 for c in cells):
                    raise ValueError("Merged cells require manual review")
                rows.append([c.get_text(strip=True).replace("|", "｜") for c in cells])
            if rows:
                rows.insert(1, ["---"] * len(rows[0]))
                blocks.append("\n".join("| " + " | ".join(row) + " |" for row in rows))
        else:
            for br in node.select("br"):
                br.replace_with("\n")
            for line in node.get_text().splitlines():
                line = re.sub(r"\s+", " ", line).strip()
                if line:
                    blocks.append(render_paragraph(line))
    return "\n\n".join(blocks)


def write_doc(path, title, date, pages):
    meta = dict(title=title, source_url=BASE + path.relative_to(CACHE).as_posix(),
                source_filename=path.name, published=date,
                locator="pdf" if path.suffix == ".pdf" else "html",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    body = ["<!-- policy " + json.dumps(meta, ensure_ascii=False) + " -->", "# " + title]
    for page, content in enumerate(pages, 1):
        if not content.strip():
            raise ValueError(f"Empty page in {path}")
        body.extend([f"<!-- page {page} -->", content])
    filename = re.sub(r'[\\/:*?"<>|]', "_", title)
    (RAW / (filename + ".md")).write_text("\n\n".join(body) + "\n", encoding="utf8")


def main():
    for path in sorted(CACHE.glob("info/*/*.htm")):
        if path.stem in {"23854", "25174", "25754"}:
            continue
        soup = BeautifulSoup(path.read_bytes(), "html.parser", from_encoding="utf8")
        title = soup.title.get_text(strip=True).removesuffix("-西安电子科技大学杭州研究院")
        date = re.search(r"发布时间[：:]\s*(\d{4}-\d\d-\d\d)", soup.get_text())
        write_doc(path, title, date[1], [html_body(soup)])
    path = next(CACHE.glob("*fuhegongzuozanxingbanfa.pdf"))
    pages = []
    with pymupdf.open(path) as doc:
        for page in doc:
            lines = [line.strip() for line in page.get_text(sort=True).splitlines()]
            text = "".join(line for line in lines if line and not re.fullmatch(r"[—－-]?\s*\d+\s*[—－-]?", line))
            paras = re.split(r"(?=第[一二三四五六七八九十百]+条\s)", text)
            pages.append("\n\n".join(render_paragraph(p) for p in paras if p))
    write_doc(path, "西安电子科技大学研究生学位授予复核工作暂行办法", "2026-04-07", pages)


if __name__ == "__main__":
    main()

