"""文档解析、清洗与切分模块（成员2负责后续迭代优化）"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, List, Tuple

from src.schemas import DocumentChunk


def clean_text(text: str) -> str:
    """基础文本清洗：统一换行符、去除多余空白"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_raw_file(file_path: Path) -> List[Tuple[int, str]]:
    """读取单个原始文档，返回 [(page_num, page_text), ...]。
    MVP 支持 .md / .txt，若安装 pypdf / fitz 可自动支持 .pdf（成员2可继续增强表格解析）。
    """
    suffix = file_path.suffix.lower()
    if suffix in {".md", ".txt"}:
        content = file_path.read_text(encoding="utf-8")
        return [(1, clean_text(content))]

    if suffix == ".pdf":
        try:
            import fitz  # PyMuPDF

            pages: List[Tuple[int, str]] = []
            with fitz.open(file_path) as doc:
                for idx, page in enumerate(doc, start=1):
                    pages.append((idx, clean_text(page.get_text("text"))))
            return pages
        except ImportError:
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(file_path))
                return [
                    (idx, clean_text(p.extract_text() or ""))
                    for idx, p in enumerate(reader.pages, start=1)
                ]
            except ImportError as exc:
                raise ImportError(
                    f"读取 PDF 需要安装 pymupdf 或 pypdf: {file_path}"
                ) from exc

    return []


def _split_by_fixed_window(
    text: str, chunk_size: int, chunk_overlap: int
) -> List[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    chunks: List[str] = []
    step = max(1, chunk_size - chunk_overlap)
    for start in range(0, len(text), step):
        part = text[start : start + chunk_size].strip()
        if part:
            chunks.append(part)
        if start + chunk_size >= len(text):
            break
    return chunks


def _split_markdown_sections(text: str) -> List[Tuple[str, str]]:
    """按 Markdown 标题（# / ## / ###）切分，保留章节标题元数据"""
    lines = text.split("\n")
    sections: List[Tuple[str, List[str]]] = []
    current_title = "正文"
    current_lines: List[str] = []

    for line in lines:
        m = re.match(r"^(#{1,3})\s+(.+)$", line.strip())
        if m:
            if current_lines:
                sections.append((current_title, current_lines))
            current_title = m.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_title, current_lines))

    return [
        (title, "\n".join(body).strip())
        for title, body in sections
        if "\n".join(body).strip()
    ]


def chunk_document(
    file_path: Path,
    chunk_size: int = 400,
    chunk_overlap: int = 60,
    strategy: str = "section",
) -> List[DocumentChunk]:
    """将单个文件切分为 DocumentChunk 列表"""
    doc_id = file_path.stem
    doc_name = file_path.name
    if file_path.suffix.lower() == '.md':
        content = file_path.read_text(encoding='utf-8-sig')
        if content.startswith('<!-- policy '):
            from src.ingestion.policy_chunks import split_policy
            return split_policy(file_path, content, chunk_size, chunk_overlap, strategy, _split_by_fixed_window)
    pages = load_raw_file(file_path)
    result: List[DocumentChunk] = []
    chunk_idx = 0

    for page_num, page_text in pages:
        if not page_text:
            continue

        if strategy == "section":
            sections = _split_markdown_sections(page_text)
        else:
            sections = [("正文", page_text)]

        for section_title, section_body in sections:
            # 优先按段落拼接，超长再滑窗切分
            paragraphs = [p.strip() for p in section_body.split("\n\n") if p.strip()]
            buffer = ""
            sub_chunks: List[str] = []

            for para in paragraphs:
                candidate = f"{buffer}\n\n{para}".strip() if buffer else para
                if len(candidate) <= chunk_size:
                    buffer = candidate
                else:
                    if buffer:
                        sub_chunks.append(buffer)
                    if len(para) <= chunk_size:
                        buffer = para
                    else:
                        sub_chunks.extend(
                            _split_by_fixed_window(para, chunk_size, chunk_overlap)
                        )
                        buffer = ""
            if buffer:
                sub_chunks.append(buffer)

            for text_part in sub_chunks:
                chunk_idx += 1
                result.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}__c{chunk_idx:03d}",
                        doc_id=doc_id,
                        doc_name=doc_name,
                        section=section_title,
                        page=page_num,
                        text=f"【{section_title}】\n{text_part}",
                        metadata={"strategy": strategy},
                    )
                )
    return result


def ingest_directory(
    raw_dir: Path,
    output_path: Path,
    chunk_size: int = 400,
    chunk_overlap: int = 60,
    strategy: str = "section",
) -> List[DocumentChunk]:
    """扫描目录中全部支持文档，切分并保存为 chunks.jsonl"""
    supported = {".md", ".txt", ".pdf"}
    files = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in supported
    )
    all_chunks: List[DocumentChunk] = []
    for f in files:
        all_chunks.extend(
            chunk_document(
                f,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                strategy=strategy,
            )
        )

    save_chunks(all_chunks, output_path)
    return all_chunks


def save_chunks(chunks: Iterable[DocumentChunk], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(chunks_path: Path) -> List[DocumentChunk]:
    chunks: List[DocumentChunk] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(DocumentChunk.from_dict(json.loads(line)))
    return chunks
