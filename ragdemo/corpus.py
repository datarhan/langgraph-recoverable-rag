"""Load the Markdown handbook and cut it into one chunk per section."""
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<doc_id>#<section number>", section 0 is the text under the title
    doc_id: str    # file name without ".md"
    title: str
    heading: str   # "" for section 0
    text: str

    def as_dict(self) -> dict:
        return asdict(self)


def split_document(doc_id: str, markdown: str) -> list[Chunk]:
    title, sections = "", [["", []]]
    for line in markdown.splitlines():
        if line.startswith("# ") and not title:
            title = line[2:].strip()
        elif line.startswith("## "):
            sections.append([line[3:].strip(), []])
        else:
            sections[-1][1].append(line)
    chunks = []
    for number, (heading, lines) in enumerate(sections):
        body = "\n".join(lines).strip()
        if body:
            chunks.append(Chunk(f"{doc_id}#{number}", doc_id, title, heading, body))
    return chunks


def load_chunks(corpus_dir: Path) -> list[Chunk]:
    chunks = []
    for path in sorted(corpus_dir.glob("*.md")):
        chunks.extend(split_document(path.stem, path.read_text(encoding="utf-8")))
    return chunks
