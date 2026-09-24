"""Read a report and check each supplied DOI against Crossref metadata.

This is a bibliographic check, not verification of every claim or figure.
The input Word document is never modified.
"""
import argparse
import concurrent.futures
import json
import re
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}

def check(entry):
    match = re.search(r'10\.\d{4,9}/[^\s]+', entry)
    item = {'supplied': entry, 'status': 'NO DOI IN ENTRY'}
    if not match:
        return item
    doi = match.group().rstrip('.,;)')
    item['doi'] = doi
    try:
        request = urllib.request.Request('https://api.crossref.org/works/' + urllib.parse.quote(doi, safe='/'), headers={'User-Agent': 'FingerprintReportBibliographyReview/1.0'})
        with urllib.request.urlopen(request, timeout=20) as response:
            m = json.load(response)['message']
        item.update(status='METADATA FOUND; CHECK CLAIM SEPARATELY', title=m.get('title'), authors=m.get('author'), published=m.get('published'), venue=m.get('container-title'), volume=m.get('volume'), issue=m.get('issue'), page=m.get('page'), url=m.get('URL'))
    except Exception as error:
        item['status'] = 'NOT VERIFIED: ' + str(error)
    return item

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('report')
    parser.add_argument('--out', default='outputs/report_review')
    parser.add_argument('--lookup', action='store_true')
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.report) as archive:
        root = ET.fromstring(archive.read('word/document.xml'))
        body = root.find('w:body', NS)
        lines = [' '.join(t.text or '' for t in n.findall('.//w:t', NS)) for n in body]
        start = lines.index('References')
        finish = next((i for i in range(start+1, len(lines)) if lines[i].startswith('Appendix')), len(lines))
        refs = [line for line in lines[start+1:finish] if line.strip()]
        comments = []
        if 'word/comments.xml' in archive.namelist():
            comments = [' '.join(n.itertext()) for n in ET.fromstring(archive.read('word/comments.xml'))]
        (out/'report_extracted.txt').write_text('\n'.join(lines), encoding='utf-8')
        (out/'report_comments.json').write_text(json.dumps(comments, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.lookup:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            checked = list(pool.map(check, refs))
    else:
        checked = [{'supplied': r, 'status': 'NOT CHECKED'} for r in refs]
    (out/'reference_metadata.json').write_text(json.dumps(checked, ensure_ascii=False, indent=2), encoding='utf-8')
    for i, entry in enumerate(checked,1):
        print(i, entry['status'], ascii(entry.get('title', entry['supplied'][:80])))

if __name__ == '__main__':
    main()
