from pathlib import Path
import zipfile, xml.etree.ElementTree as ET, json, posixpath

source=Path('C:/Users/jiany/Downloads/Image Processing.pptx')
out=Path(__file__).resolve().parents[1]/'outputs'/'slide_review'
out.mkdir(parents=True,exist_ok=True)
ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main','p':'http://schemas.openxmlformats.org/presentationml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
rows=[]
with zipfile.ZipFile(source) as z:
    rels=ET.fromstring(z.read('ppt/_rels/presentation.xml.rels'))
    targets={r.attrib['Id']:posixpath.normpath('ppt/'+r.attrib['Target']) for r in rels}
    pres=ET.fromstring(z.read('ppt/presentation.xml'))
    for i,s in enumerate(pres.findall('p:sldIdLst/p:sldId',ns),1):
        path=targets[s.attrib['{'+ns['r']+'}id']]
        root=ET.fromstring(z.read(path))
        paras=[''.join(p.itertext()) for p in []]
        paras=[''.join(t.text or '' for t in p.findall('.//a:t',ns)) for p in root.findall('.//a:p',ns)]
        row={'slide':i,'path':path,'text':[p for p in paras if p],'pictures':len(root.findall('.//p:pic',ns))}
        rows.append(row)
    thumbs=[n for n in z.namelist() if n.startswith('docProps/thumbnail')]
    for n in thumbs:(out/Path(n).name).write_bytes(z.read(n))
(out/'slides_text.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
for r in rows:
    print('\nSLIDE',r['slide'],'PICTURES',r['pictures'])
    print('\n'.join(r['text']))
