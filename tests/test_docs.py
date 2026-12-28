"""Check the links used by the repository guides without fetching external URLs."""

from pathlib import Path
import re
import unittest
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r'\]\(([^)\s]+)\)|(?:href|src)="([^"]+)"')


def anchors(text):
    for heading in re.findall(r"^#{1,6} (.+)$", text, re.M):
        yield re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")


class DocumentationTests(unittest.TestCase):
    def test_local_links(self):
        pages = list(ROOT.glob("*.md"))
        for directory in ("docs", "examples", ".github"):
            pages.extend((ROOT / directory).rglob("*.md"))
        contents = {page: page.read_text(encoding="utf-8") for page in pages}
        sections = {page: set(anchors(text)) for page, text in contents.items()}
        errors = []
        for page, text in contents.items():
            for match in LINK.finditer(text):
                href = match[1] or match[2]
                link = urlsplit(href)
                if link.scheme or link.netloc:
                    continue
                dest = (page.parent / unquote(link.path)).resolve() if link.path else page
                if (
                    not dest.is_relative_to(ROOT)
                    or not dest.exists()
                    or (link.fragment and dest in sections and unquote(link.fragment) not in sections[dest])
                ):
                    errors.append(f"{page.relative_to(ROOT)} -> {href}")
        self.assertFalse(errors, "\n".join(errors))
