"""Load the PEPs, strip reStructuredText markup, and cut them into chunks.

Chunks follow section boundaries. Each one carries a header such as
"PEP 584 - Add Union Operators To dict > Specification" so that a passage which
never names its own topic can still be found.
"""
import re
from dataclasses import dataclass
from pathlib import Path

CORPUS = Path(__file__).resolve().parent.parent / "data" / "corpus"
UNDERLINE = re.compile(r"^([=\-~'^\"`#*+.])\1{2,}\s*$")


@dataclass(frozen=True)
class Chunk:
    id: str
    pep: int
    title: str
    section: str
    body: str

    @property
    def header(self) -> str:
        return f"PEP {self.pep} - {self.title} > {self.section}"


def clean(text: str) -> str:
    """Remove RST markup but keep the words and the code."""
    text = re.sub(r":pep:`([^`<]+?)\s*<[^`]*>`", r"\1", text, flags=re.S)
    text = re.sub(r":pep:`(\d+)`", r"PEP \1", text)
    text = re.sub(r":[a-z:]+:`~?([^`<]+?)(?:\s*<[^`]*>)?`", r"\1", text)
    text = re.sub(r"``(.+?)``", r"\1", text, flags=re.S)          # inline code
    text = re.sub(r"`([^`<]+?)\s*<[^`]*>`__?", r"\1", text)       # links
    text = re.sub(r"`([^`\n]+)`__?", r"\1", text)
    text = re.sub(r"\[#?[\w-]+\]_", "", text)                     # footnotes
    text = re.sub(r"^\.\. _.*$", "", text, flags=re.M)            # link targets
    text = re.sub(r"^\s*\.\. (code-block|code|note|figure|list-table)::.*$", "", text, flags=re.M)
    text = re.sub(r"^\s+:[\w-]+:.*$", "", text, flags=re.M)       # directive options
    text = re.sub(r"\*\*(\S[^*\n]*\S)\*\*", r"\1", text)          # bold
    text = re.sub(r"(?<![\w*])\*([A-Za-z][^*\n]*[A-Za-z])\*(?![\w*])", r"\1", text)
    return re.sub(r"::$", ":", text, flags=re.M)


def normalise(text: str) -> str:
    """Whitespace- and case-insensitive form, used to look for evidence quotes."""
    return re.sub(r"\s+", " ", text).strip().lower()


def sections(raw: str):
    """Yield (heading, text) pairs. The PEP's metadata header is skipped."""
    lines = raw.split("\n")
    start = next(i for i, line in enumerate(lines) if not line.strip())
    heading, buf = "Preamble", []
    i = start
    while i < len(lines):
        is_heading = (
            i + 1 < len(lines)
            and lines[i].strip()
            and not lines[i].startswith(" ")
            and UNDERLINE.match(lines[i + 1])
            and len(lines[i + 1].strip()) >= len(lines[i].strip()) - 2
            and not UNDERLINE.match(lines[i])
        )
        if is_heading:
            yield heading, "\n".join(buf)
            heading, buf = clean(lines[i].strip()), []
            i += 2
        else:
            if not UNDERLINE.match(lines[i]):
                buf.append(lines[i])
            i += 1
    yield heading, "\n".join(buf)


def pack(text: str, max_words: int):
    """Greedily join paragraphs up to max_words, repeating a short last paragraph.

    A paragraph longer than max_words is cut at line breaks.
    """
    blocks = []
    for block in re.split(r"\n\s*\n", text):
        lines, count = [], 0
        for line in block.rstrip().split("\n"):
            n = len(line.split())
            if lines and count + n > max_words:
                blocks.append("\n".join(lines))
                lines, count = [], 0
            lines.append(line)
            count += n
        if "".join(lines).strip():
            blocks.append("\n".join(lines))

    current, size = [], 0
    for block in blocks:
        n = len(block.split())
        if current and size + n > max_words:
            yield "\n\n".join(current)
            last = current[-1]
            keep = len(last.split()) <= max_words // 4 and len(last.split()) + n <= max_words
            current = [last] if keep else []
            size = len(last.split()) if keep else 0
        current.append(block)
        size += n
    if current:
        yield "\n\n".join(current)


SKIP = {"copyright", "references", "footnotes", "acknowledgements", "acknowledgments"}


def load_chunks(max_words: int = 200) -> list[Chunk]:
    chunks = []
    for path in sorted(CORPUS.glob("pep-*.rst")):
        raw = path.read_text(encoding="utf-8")
        pep = int(path.stem.split("-")[1])
        title = clean(re.search(r"^Title: (.+)$", raw, re.M).group(1))
        n = 0
        for heading, text in sections(raw):
            if heading.lower() in SKIP:
                continue
            for body in pack(clean(text), max_words):
                if len(body.split()) < 5:
                    continue
                chunks.append(Chunk(f"pep{pep}-{n}", pep, title, heading, body))
                n += 1
    return chunks
