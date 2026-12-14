#!/usr/bin/env python3
"""One National Library item to a complete, ordered page inventory. Standard library only.

    nb_inventory.py ITEM --out DIR [--alto] [--images WIDTH] [--id ID --work W --edition E --family F]

ITEM is an NB item id (32 hex), a URN (URN:NBN:no-nb_digibok_...) or an nb.no/items URL.

Writes into DIR:
    item.json, manifest.json   the catalogue record and IIIF manifest as served
    inventory.json             one row per scan in manifest order, gaps included: the input for
                               Smart OCR's export_pages.py and limbic.evidence
    alto/<stem>.xml            with --alto: NB's own OCR per page
    lines.jsonl                with --alto: ordered text lines per page, with coordinates
    images/<stem>.jpg          with --images: page images at that pixel width ("full" for native)

A page that NB refuses or that returns nothing keeps its row with `failure`; the script then exits 1.
Rerunning fetches only what is missing. NB's OCR is a locator, never the reading: check the image.
Scan numbers are one-based manifest order. The viewer's ?page= is zero-based, and a printed page
number is whatever the canvas label says, or null: never derive one from the other.
"""
import argparse, hashlib, json, re, sys, time, urllib.error, urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = 'https://api.nb.no/catalog/v1'
AGENT = 'nb-inventory/1.0'


def get(url, tries=3):
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise
            error = e
        except OSError as e:
            error = e
        time.sleep(2 * (attempt + 1))
    raise error


def item_key(text):
    m = re.search(r'URN:NBN:[\w-]+', text) or re.search(r'\b[0-9a-f]{32}\b', text)
    if not m:
        sys.exit('Expected an NB item id, a URN or an nb.no/items URL')
    return m.group(0)


def alto_lines(xml):
    """Text lines in file order with their coordinates. Hyphenation is left as printed."""
    out = []
    for line in ET.fromstring(xml).iter():
        if line.tag.rsplit('}', 1)[-1] != 'TextLine':
            continue
        words = [c.attrib.get('CONTENT', '') for c in line if c.tag.rsplit('}', 1)[-1] == 'String']
        text = ' '.join(w for w in words if w).strip()
        if text:
            out.append(dict(line=line.attrib.get('ID'), text=text,
                            **{k.lower(): int(float(line.attrib[k])) for k in ('HPOS', 'VPOS', 'WIDTH', 'HEIGHT')
                               if line.attrib.get(k)}))
    return out


def rows(item, manifest):
    """One inventory row per canvas, in order."""
    sesam = item['id']
    for index, canvas in enumerate(manifest['sequences'][0]['canvases']):
        stem = canvas['@id'].rsplit('/', 1)[-1].rsplit('_', 1)[-1]
        label = str(canvas.get('label') or '').strip()
        also = canvas.get('@seeAlso') or {}
        yield dict(scan=index + 1, stem=f'{index + 1:04d}-{stem}', printed=label if label not in ('', '-') else None,
                   canvas=canvas['@id'], viewer=f'https://www.nb.no/items/{sesam}?page={index}',
                   image=canvas['images'][0]['resource']['service']['@id'] if canvas.get('images') else None,
                   alto=also.get('@id') if also.get('format') == 'application/alto+xml' else None)


def fetch_to(url, path, check=None):
    """Download once. Returns None, or the reason the page has no file."""
    if path.exists() and path.stat().st_size > 100:
        return None
    try:
        data = get(url)
    except urllib.error.HTTPError as e:
        return f'NB refused ({e.code})'
    except OSError as e:
        return f'fetch failed ({e})'
    if len(data) < 100 or (check and not check(data)):
        return 'empty or unexpected response'
    path.write_bytes(data)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('item')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--alto', action='store_true')
    ap.add_argument('--images', metavar='WIDTH', help='pixel width, or "full"')
    ap.add_argument('--workers', type=int, default=6)
    for name in ('id', 'work', 'edition', 'family'):
        ap.add_argument('--' + name)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    item = json.loads(get(f'{API}/items/{item_key(a.item)}'))
    (a.out / 'item.json').write_bytes(json.dumps(item, ensure_ascii=False, indent=1).encode())
    access, meta = item.get('accessInfo', {}), item.get('metadata', {})
    urn = (meta.get('identifiers') or {}).get('urn') or item['id']
    source = dict(id=a.id or urn.rsplit('_', 1)[-1], work=a.work or meta.get('title'),
                  edition=a.edition or (meta.get('originInfo') or {}).get('issued'), family=a.family or a.id or urn,
                  access={'EVERYWHERE': 'public'}.get(access.get('accessAllowedFrom'), 'private'),
                  uri=urn, nb_item=item['id'], nb_access=access)
    try:
        raw = get(f'{API}/iiif/{item["id"]}/manifest')
    except urllib.error.HTTPError as e:
        source.update(expected=None, pages=[], failure=f'manifest refused ({e.code}); access is {access.get("accessAllowedFrom")}')
        (a.out / 'inventory.json').write_text(json.dumps(source, ensure_ascii=False, indent=1))
        sys.exit(source['failure'])
    (a.out / 'manifest.json').write_bytes(raw)
    pages = list(rows(item, json.loads(raw)))

    def one(page):
        if a.alto:
            if not page['alto']:
                page['failure'] = 'no ALTO for this scan'
            else:
                path = a.out / 'alto' / (page['stem'] + '.xml')
                reason = fetch_to(page['alto'], path, lambda d: d.lstrip().startswith(b'<'))
                if reason:
                    page['failure'] = 'ALTO: ' + reason
                else:
                    page['alto_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        if a.images and page['image']:
            size = 'full' if a.images == 'full' else f'{int(a.images)},'
            path = a.out / 'images' / (page['stem'] + '.jpg')
            reason = fetch_to(f'{page["image"]}/full/{size}/0/native.jpg', path, lambda d: d[:2] == b'\xff\xd8')
            if reason:
                page['failure'] = 'image: ' + reason
            else:
                page['image_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        return page

    for folder in (['alto'] if a.alto else []) + (['images'] if a.images else []):
        (a.out / folder).mkdir(exist_ok=True)
    with ThreadPoolExecutor(a.workers) as pool:
        pages = list(pool.map(one, pages))
    if a.alto:
        with open(a.out / 'lines.jsonl', 'w', encoding='utf8') as f:
            for page in pages:
                path = a.out / 'alto' / (page['stem'] + '.xml')
                if path.exists():
                    for n, line in enumerate(alto_lines(path.read_bytes()), 1):
                        f.write(json.dumps(dict(scan=page['scan'], n=n, **line), ensure_ascii=False) + '\n')
    source.update(expected=len(pages), pages=pages)
    (a.out / 'inventory.json').write_text(json.dumps(source, ensure_ascii=False, indent=1), encoding='utf8')
    failed = [p['scan'] for p in pages if p.get('failure')]
    print(json.dumps(dict(source=source['id'], access=access.get('accessAllowedFrom'), scans=len(pages),
                          printed_labels=sum(p['printed'] is not None for p in pages), failed=len(failed),
                          first_failed=failed[:10]), ensure_ascii=False))
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
