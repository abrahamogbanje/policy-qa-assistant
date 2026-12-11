"""Split each policy .md file into one chunk per '## N. Heading' section."""
import re
from dataclasses import dataclass
from pathlib import Path

SECTION_RE = re.compile(r"^## (\d+)\.\s*(.+?)\s*$", re.M)
TITLE_RE = re.compile(r"^# (.+?)\s*$", re.M)


@dataclass(frozen=True)
class Chunk:
    doc_id: str      # file name without .md (contract: citations[].doc_id)
    doc_title: str
    section: str     # top-level number as a string, e.g. "4"
    heading: str
    text: str        # exact section body, untouched (used for quote validation)

    @property
    def embed_text(self) -> str:
        # Title + heading give the embedding model context the body may lack.
        return f"{self.doc_title} - {self.heading}\n{self.text}"


def load_chunks(policy_dir: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(policy_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        t = TITLE_RE.search(raw)
        title = t.group(1) if t else path.stem
        matches = list(SECTION_RE.finditer(raw))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
            body = raw[m.end():end].strip()
            chunks.append(Chunk(path.stem, title, m.group(1), m.group(2), body))
    return chunks


if __name__ == "__main__":
    import sys
    cs = load_chunks(sys.argv[1] if len(sys.argv) > 1 else "policies")
    print(f"{len(cs)} chunks from {len({c.doc_id for c in cs})} documents")
    for c in cs:
        print(f"{c.doc_id}#{c.section:<2} {c.heading:<28} {len(c.text.split()):>3} words")
