"""Generate teaching illustrations and named-image evidence for report review.

No enhancement defaults or algorithms are changed. Chapter 2 illustrations
are constructed teaching examples, not experimental fingerprint results.
"""
import csv
import hashlib
import json
import re
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fes import pipeline
from fes.config import DEFAULT_CONFIG, PipelineConfig
from fes.evaluation import quality
from fes.modules import m1_preprocess as m1
from fes.reporting import report, flowchart

OUT = ROOT/'outputs/report_review'
OUT.mkdir(parents=True, exist_ok=True)
FVC = Path(r'C:\Users\jiany\Desktop\FVC2004')
CASES = [('DB1_B','107_2'),('DB1_B','106_5'),('DB1_B','109_8'),
         ('DB2_B','110_5'),('DB2_B','106_3'),('DB2_B','102_3'),
         ('DB3_B','110_3'),('DB3_B','109_5'),('DB3_B','110_1'),
         ('DB4_B','101_4'),('DB4_B','102_4'),('DB4_B','104_1')]
plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})

def save(fig, name, note):
    fig.text(.5,.012,note,ha='center',va='bottom',fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.96))
    fig.savefig(OUT/name,dpi=190,facecolor='white')
    plt.close(fig)

def show(ax,img,title):
    if img.ndim==3: img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    ax.imshow(img,cmap='gray',vmin=0,vmax=255); ax.set_title(title); ax.axis('off')

def teaching():
    # Deterministic intensities and shapes, with no added noise or FVC image.
    img=np.tile(np.linspace(95,140,320,dtype=np.uint8),(220,1))
    cv2.rectangle(img,(35,50),(130,165),112,-1)
    cv2.circle(img,(225,110),52,127,-1)
    outputs=[img,cv2.equalizeHist(img),cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(img)]
    fig,axs=plt.subplots(2,3,figsize=(11,6))
    for i,(im,label) in enumerate(zip(outputs,['Low-contrast teaching image','Global histogram equalisation','CLAHE: clip 2, tiles 8 x 8'])):
        show(axs[0,i],im,label)
        axs[1,i].hist(im.ravel(),bins=256,range=(0,256),color=['#64748b','#2563eb','#0f766e'][i])
        axs[1,i].set(xlim=(0,255),xlabel='Grey level (dark to light)',ylabel='Number of pixels')
    save(fig,'chapter2_histogram_equalisation.png','Constructed teaching example; not an FVC result. HE and CLAHE are not in the enhancement pipeline.')
    binary=np.zeros((180,240),np.uint8)
    cv2.ellipse(binary,(120,90),(64,76),0,0,360,255,-1)
    grey=np.where(binary>0,65,220).astype(np.uint8)
    _,mask=cv2.threshold(grey,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    edge= cv2.cvtColor(grey,cv2.COLOR_GRAY2BGR)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(edge,contours,-1,(0,160,0),2)
    fig,axs=plt.subplots(1,3,figsize=(10,3.6))
    for ax,im,label in zip(axs,[grey,mask,edge],['Greyscale objects','Otsu foreground mask','Contour of selected region']): show(ax,im,label)
    save(fig,'chapter2_segmentation.png','Constructed teaching example. White mask pixels select the object; this is not a fingerprint evaluation.')

def write_rows(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def main():
    code={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'fes').rglob('*.py')}
    teaching()
    selected=list(csv.DictReader((ROOT/'outputs/table_4_10_best_settings.csv').open(encoding='utf-8-sig')))
    defaults=[]; comparisons=[]; results={}; manifest=[]
    for db,name in CASES:
        source=FVC/db/(name+'.tif')
        r=pipeline.run_file(str(source),want_stages=True)
        q=quality.before_after(r['input'],r['enhanced'],r['mask'])
        support,coverage=pipeline.faithfulness(r)
        row={'database':db,'image':name,**q,'ridge_support_pct':support,'ridge_coverage_pct':coverage,'unrecoverable_pct':r['region_stats']['unrecoverable_pct']}
        defaults.append(row); results[(db,name)]=r
        spec=next(x for x in selected if x['Image']==db.replace('_B','')+' '+name)['Best settings, all six values']
        m=re.fullmatch(r'Kernel (\d+) / Envelope ([\d.]+) / Block (\d+) / Denoise auto \([\d.]+\) / Growth (\d+) / Threshold ([\d.]+)',spec)
        if not m: raise ValueError(spec)
        k,s,b,g,t=m.groups()
        tune=DEFAULT_CONFIG.tunables.replace(gabor_kernel=int(k),gabor_sigma=float(s),block_size=int(b),segment_grow=int(g),unrecoverable_amplitude=float(t))
        rr=pipeline.run_file(str(source),PipelineConfig(tunables=tune))
        qq=quality.before_after(rr['input'],rr['enhanced'],rr['mask'])
        ss,cc=pipeline.faithfulness(rr)
        comparisons.append({'database':db,'image':name,**asdict(tune),'automatic_h_used':m1.automatic_strength(rr['noise_sigma']),
            'support_default_pct':support,'support_selected_pct':ss,'support_delta_pp':ss-support,
            'coverage_default_pct':coverage,'coverage_selected_pct':cc,'coverage_delta_pp':cc-coverage,
            'ocl_default':q['ocl_after'],'ocl_selected':qq['ocl_after'],'ocl_delta':qq['ocl_after']-q['ocl_after']})
        manifest.append({'image':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'default_settings':asdict(DEFAULT_CONFIG.tunables),'selected_settings':asdict(tune)})
        print('Measured',db,name,flush=True)
    write_rows('twelve_default_verified.csv',defaults)
    write_rows('table_4_10_rechecked.csv',comparisons)
    summary=[]
    for key in quality.METRICS:
        before=float(np.mean([x[key+'_before'] for x in defaults])); after=float(np.mean([x[key+'_after'] for x in defaults]))
        summary.append({'metric':key,'mean_before':before,'mean_after':after,'delta':after-before,'n_images':len(defaults)})
    write_rows('twelve_default_summary.csv',summary)
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for ax,(db,name) in zip(axs.ravel(),[CASES[0],CASES[3],CASES[6],CASES[9]]):
        raw=cv2.imread(str(FVC/db/(name+'.tif')),0)
        show(ax,raw,f'{db} / {name}.tif\nNative {raw.shape[1]} x {raw.shape[0]} pixels')
    save(fig,'chapter3_dataset_examples.png','Actual source images, no added noise. Each panel fits its own axes; apparent sizes are not physical-size comparisons.')
    r=results[CASES[0]]; image=r['input']; padding=r['padding'];valid=r['valid']
    filled=m1._fill_padding(image,padding,valid)
    median=m1.switching_median(filled,padding)
    nlm=m1.nlm_denoise(median,m1.automatic_strength(m1.estimate_noise_sigma(median,valid)))
    panels=[(image,'Calibrated input'),(median,'Switching median'),(nlm,'Non-Local Means'),(r['preprocessed'],'Contrast stretching'),(r['normalised'],'Normalised (display 0-255)'),(valid,'Valid capture mask')]
    fig,axs=plt.subplots(2,3,figsize=(12,7))
    for ax,(im,label) in zip(axs.ravel(),panels):show(ax,im,label)
    save(fig,'chapter3_preprocessing.png','Actual run: DB1_B / 107_2.tif, application defaults. Subtle visual differences are not proof that a step is unnecessary.')
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,(im,label) in zip(axs,[(r['input'],'Input'),(r['mask'],'Detected foreground'),(pipeline.region_overlay(r),'Region classification')]):show(ax,im,label)
    save(fig,'chapter3_segmentation.png','Actual run: DB1_B / 107_2.tif. Green = well-defined; orange = retained/recoverable; dark = excluded or background.')
    fig,axs=plt.subplots(1,3,figsize=(13,4.5))
    for ax,key,label in zip(axs,['ocl','coherence','valid_ridge_area_pct'],['Orientation certainty (higher desired)','Orientation coherence (higher desired)','Valid ridge area % (higher desired)']):
        x=np.arange(12);ax.bar(x-.2,[r[key+'_before'] for r in defaults],.4,label='Before',color='#94a3b8');ax.bar(x+.2,[r[key+'_after'] for r in defaults],.4,label='After',color='#2563eb')
        ax.set_xticks(x,[d.replace('_B','')+' '+n for d,n in CASES],rotation=90,fontsize=7)
        ax.set_title(label,fontsize=10);ax.set_ylim(0,100 if key.endswith('_pct') else 1);ax.legend(fontsize=8)
    save(fig,'chapter4_default_comparison.png','Measured on the twelve named images. Higher quality scores do not prove correct ridges. Source: twelve_default_verified.csv.')
    for db in ['DB1_B','DB2_B','DB3_B','DB4_B']:
        fig,axs=plt.subplots(3,4,figsize=(12,10))
        for i,(_,name) in enumerate([c for c in CASES if c[0]==db]):
            r=results[(db,name)]; overlay,_=pipeline.validation_overlay(r)
            for ax,(im,label) in zip(axs[i],[(r['input'],name+' input'),(r['enhanced'],'Enhanced greyscale'),(r['binary'],'Binary ridge map'),(overlay,'Approximate overlap')]):show(ax,im,label)
        save(fig,f'chapter4_cases_{db}.png',f'{db}: actual default runs. Green overlap is a heuristic, not ground-truth validation.')
    r=results[CASES[0]];ov,agreement=pipeline.validation_overlay(r)
    report.export_single(r,'DB1_B 107_2',str(OUT/'example_export.pdf'),ov,agreement,quality.before_after(r['input'],r['enhanced'],r['mask']))
    flowchart.write(str(OUT))
    final_code={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'fes').rglob('*.py')}
    if final_code != code:
        raise RuntimeError('Code changed during the run; rerun for a consistent manifest')
    (OUT/'run_manifest.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'code_sha256':code,'runs':manifest},indent=2),encoding='utf-8')
    print('Assets and raw CSVs saved:',OUT,flush=True)

if __name__=='__main__':main()
