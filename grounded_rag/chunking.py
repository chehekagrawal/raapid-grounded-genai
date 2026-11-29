"""Document loading and section-aware chunking.

Strategy (rationale in docs/ARCHITECTURE_NOTE.md):
1. Split on document structure first (markdown "## " headings = SOAP / policy sections),
   so a chunk never straddles two sections (e.g. "Plan" text leaking into "Assessment").
2. Inside a section, pack whole sentences into windows of ~110 words (~150 tokens), with a
   1-sentence overlap so qualifiers and negations ("denies...", "rule out...") stay attached
   to the statement they modify.
3. Every chunk carries a contextual header (doc title + section) that is embedded with the
   chunk and shown to the model, so a small chunk is still self-describing.
4. Sentences longer than the hard cap are split on word boundaries, so no single chunk can
   blow the context budget. Documents of any length are therefore safe to ingest: the
   retriever only ever sends the top-k chunks within a token budget.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .text import split_sentences


@dataclass
class Document:
    doc_id: str
    title: str
    doc_type: str
    text: str
    metadata: dict = field(default_factory=dict)

    @property
    def patient_id(self) -> str | None:
        return self.metadata.get("patient_id")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    doc_type: str
    section: str
    text: str
    position: int
    metadata: dict = field(default_factory=dict)

    @property
    def patient_id(self) -> str | None:
        return self.metadata.get("patient_id")

    @property
    def header(self) -> str:
        return f"{self.title} > {self.section}"

    @property
    def embedding_text(self) -> str:
        return f"{self.header}\n{self.text}"


_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def parse_document(path: Path) -> Document:
    raw = path.read_text(encoding="utf-8")
    meta: dict = {}
    body = raw
    m = _FRONTMATTER_RE.match(raw)
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        body = raw[m.end():]
    doc_id = meta.get("doc_id", path.stem)
    return Document(
        doc_id=doc_id,
        title=meta.get("title", doc_id),
        doc_type=meta.get("doc_type", "unknown"),
        text=body.strip(),
        metadata=meta,
    )


def load_corpus(corpus_dir: Path) -> list[Document]:
    docs = [parse_document(p) for p in sorted(Path(corpus_dir).glob("*.md"))]
    if not docs:
        raise FileNotFoundError(f"No .md documents found in {corpus_dir}")
    ids = [d.doc_id for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate doc_id values in corpus")
    return docs


def _split_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current_title, buf = "Preamble", []
    for line in text.splitlines():
        h = re.match(r"^#{1,6}\s+(.*)$", line)
        if h:
            if any(b.strip() for b in buf):
                sections.append((current_title, "\n".join(buf).strip()))
            current_title, buf = h.group(1).strip(), []
        else:
            buf.append(line)
    if any(b.strip() for b in buf):
        sections.append((current_title, "\n".join(buf).strip()))
    return sections


def _hard_split(sentence: str, max_words: int) -> list[str]:
    words = sentence.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def chunk_document(doc: Document, target_words: int = 110, overlap_sentences: int = 1, max_words: int = 180,
                   min_words: int = 20) -> list[Chunk]:
    chunks: list[Chunk] = []
    position = 0
    for section_title, section_text in _split_sections(doc.text):
        sentences: list[str] = []
        for s in split_sentences(section_text):
            sentences.extend(_hard_split(s, max_words) if len(s.split()) > max_words else [s])

        window: list[str] = []
        i = 0
        while i < len(sentences):
            window.append(sentences[i])
            words = sum(len(s.split()) for s in window)
            is_last = i == len(sentences) - 1
            if words >= target_words or is_last:
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}#c{position}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        doc_type=doc.doc_type,
                        section=section_title,
                        text=" ".join(window),
                        position=position,
                        metadata=dict(doc.metadata),
                    )
                )
                position += 1
                # carry the trailing sentence(s) into the next window as overlap
                window = window[-overlap_sentences:] if (overlap_sentences and not is_last) else []
                # avoid an infinite loop when overlap alone already exceeds the target
                if window and sum(len(s.split()) for s in window) >= target_words:
                    window = []
            i += 1
    return _merge_small(chunks, doc, min_words=min_words, max_words=max_words)


def _merge_small(chunks: list[Chunk], doc: Document, min_words: int, max_words: int) -> list[Chunk]:
    """Fold tiny chunks (boilerplate banners, 1-line sections like 'Reason for Visit' or
    'Attestation') into their neighbour so they do not occupy top-k slots on their own and
    still keep their information retrievable. Never merges past max_words."""
    if min_words <= 0 or len(chunks) < 2:
        return chunks
    merged: list[Chunk] = []
    pending: Chunk | None = None
    for c in chunks:
        if pending is not None:
            combined = len(pending.text.split()) + len(c.text.split())
            if combined <= max_words:
                c = Chunk(c.chunk_id, c.doc_id, c.title, c.doc_type, f"{pending.section} + {c.section}",
                          f"{pending.text} {c.text}", c.position, c.metadata)
            else:
                merged.append(pending)
            pending = None
        if len(c.text.split()) < min_words:
            pending = c
        else:
            merged.append(c)
    if pending is not None:
        if merged and len(merged[-1].text.split()) + len(pending.text.split()) <= max_words:
            last = merged.pop()
            pending = Chunk(last.chunk_id, last.doc_id, last.title, last.doc_type,
                            f"{last.section} + {pending.section}", f"{last.text} {pending.text}",
                            last.position, last.metadata)
        merged.append(pending)
    # re-number so ids stay dense and stable: doc#c0..cN
    return [Chunk(f"{doc.doc_id}#c{i}", c.doc_id, c.title, c.doc_type, c.section, c.text, i, c.metadata)
            for i, c in enumerate(merged)]


def chunk_corpus(docs: list[Document], **kwargs) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, **kwargs))
    return out
