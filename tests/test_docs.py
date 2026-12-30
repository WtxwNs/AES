import csv
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest
import yaml
from bs4 import BeautifulSoup
from markdown_it import MarkdownIt


ROOT = Path(__file__).resolve().parents[1]
PAGES = [folder / name for folder in (ROOT, ROOT / "docs", ROOT / "benchmarks")
         for name in ("README.md", "README.zh-CN.md")]


@cache
def page(path):
    parser = MarkdownIt("commonmark", {"html": True}).enable("table")
    return BeautifulSoup(parser.render(path.read_text(encoding="utf-8")), "html.parser")


@pytest.mark.parametrize("source", PAGES, ids=[str(p.relative_to(ROOT)) for p in PAGES])
def test_local_navigation(source):
    doc = page(source)
    links = [a["href"] for a in doc.select("a[href]")]
    other = "README.md" if source.name == "README.zh-CN.md" else "README.zh-CN.md"
    assert other in links
    for link in links:
        url = urlsplit(link)
        if url.scheme:
            assert url.scheme == "https"
            continue
        target = (source.parent / unquote(url.path)).resolve() if url.path else source
        assert target.is_relative_to(ROOT) and target.exists(), (source, link)
        if url.fragment:
            headings = page(target).select("h1,h2,h3,h4")
            ids = {h.get_text(strip=True).lower().replace(" ", "-") for h in headings}
            assert unquote(url.fragment) in ids, (source, link)


@pytest.mark.parametrize("filename", ["README.md", "README.zh-CN.md"])
def test_homepage_numbers_and_citation(filename):
    with (ROOT / "benchmarks/results/auc.csv").open(encoding="utf-8") as f:
        scores = list(csv.DictReader(f))
    doc = page(ROOT / filename)
    rows = doc.find("table").select("tbody tr")
    assert len(rows) == len(scores) == 4
    for tr, score in zip(rows, scores, strict=True):
        algorithm, _, baseline, aes, gain = [cell.get_text(strip=True) for cell in tr.select("td")]
        assert algorithm == score["algorithm"]
        assert baseline == f"{float(score['default_auc_M']):.2f}"
        assert aes == f"{float(score['aes_auc_M']):.2f}"
        assert gain == f"{float(score['gain_pct']):+.2f}%"
    cite = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))["preferred-citation"]
    bibtex = doc.select_one("code.language-bibtex").get_text()
    assert cite["title"] in bibtex and cite["url"] in bibtex
    assert len(doc.select("code.language-mermaid")) == 1
    assert all(img.get("alt") for img in doc.find_all("img"))
