"""Prepare the static showcase and its linked assets for GitHub Pages.

Run from any directory: python scripts/prepare_site.py
Only local files linked from index.html and bundled fonts are published.
"""
from html.parser import HTMLParser
from pathlib import Path
import shutil
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / '_site'


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files = set()

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key not in ('href', 'src') or not value:
                continue
            url = urlsplit(value)
            if url.scheme or url.netloc or not url.path:
                continue
            source = (ROOT / unquote(url.path)).resolve()
            source.relative_to(ROOT)
            if not source.is_file():
                raise FileNotFoundError(source)
            self.files.add(source)


def main():
    links = Links()
    links.feed((ROOT / 'index.html').read_text(encoding='utf-8'))
    files = links.files | {ROOT / 'index.html'}
    files.update(p for p in (ROOT / 'assets').rglob('*') if p.is_file())
    # The output is a fixed generated folder within this checkout.
    assert OUTPUT.resolve().parent == ROOT
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    for source in sorted(files):
        target = OUTPUT / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (OUTPUT / '.nojekyll').touch()
    print(f'Prepared {len(files)} files in {OUTPUT}')


if __name__ == '__main__':
    main()
