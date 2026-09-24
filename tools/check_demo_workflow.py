"""Exercise the current presentation path and save named-image measurements."""
import csv
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fes import pipeline
from fes.config import DEFAULT_CONFIG, PipelineConfig
from fes.evaluation import quality
from fes.modules import m1_preprocess as m1
from fes.reporting import report,flowchart
from fes.ui.desktop import PipelineApp

OUT=ROOT/'outputs/report_review';OUT.mkdir(parents=True,exist_ok=True)
FVC=Path(r'C:\Users\jiany\Desktop\FVC2004')

def descendants(w):
    for c in w.winfo_children():
        yield c
        yield from descendants(c)

def main():
    cases=[('DB1_B','107_2','Default',{}),('DB1_B','107_2','Envelope 2',{'gabor_sigma':2.0}),
           ('DB1_B','107_2','Threshold 15',{'unrecoverable_amplitude':15.0}),
           ('DB3_B','110_3','Second image default',{})]
    rows=[]; saved={}
    for db,name,label,change in cases:
        tune=DEFAULT_CONFIG.tunables.replace(**change)
        p=FVC/db/(name+'.tif')
        r=pipeline.run_file(str(p),PipelineConfig(tunables=tune),want_stages=True)
        q=quality.before_after(r['input'],r['enhanced'],r['mask']);s,c=pipeline.faithfulness(r)
        rows.append({'database':db,'image':name,'demo_state':label,**asdict(tune),
                     'h_used':m1.automatic_strength(r['noise_sigma']),**q,
                     'support_pct':s,'coverage_pct':c,'unrecoverable_pct':r['region_stats']['unrecoverable_pct'],
                     'retention_rule_pass':r['region_stats']['accepted'],'sensor_dpi':r['calibration']['sensor_dpi']})
        saved[label]=(str(p),r,q)
        print('Demo state checked:',label,flush=True)
    with (OUT/'demo_readings_verified.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    # This check validates widget preservation and the 0/Auto transition;
    # it does not claim that every possible screen resolution was inspected.
    root=tk.Tk();root.withdraw();app=PipelineApp(root)
    path,r,q=saved['Default'];app._apply_result(path,r,q);root.update_idletasks()
    text='\n'.join(str(w.cget('text')) for w in descendants(app.readings) if isinstance(w,(tk.Label,ttk.Label)))
    for required in ['Ridge support','Ridge coverage','Orientation certainty','Orientation coherence','Gabor response','Valid ridge area']:
        assert required in text, required
    for hidden in ['Ridge spacing','Measured directly','Noise level','Denoise strength used','Impulse flagged','Print area','Retention rule']:
        assert hidden not in text, hidden
    pdf_labels=[row[0] for row in report._readings(r,q)]
    assert len(pdf_labels)==6 and 'Ridge support' in pdf_labels and 'Ridge coverage' in pdf_labels
    assert len(r['stages'])==4 and app.process_view.image and app.output_view.image
    auto=next(w for w in descendants(root) if isinstance(w,ttk.Button) and w.cget('text')=='Auto')
    minus=next(w for w in auto.master.winfo_children() if isinstance(w,ttk.Button) and w.cget('text')=='−')
    # Avoid scheduling a live worker during this deterministic widget check.
    app._image_path=None
    minus.invoke();assert app._tunables.denoise_strength==0.0
    auto.invoke();assert app._tunables.denoise_strength is None
    app._apply_result(path,r,q);root.update_idletasks()
    assert app.process_view.image and app.output_view.image
    root.destroy()
    assert saved['Second image default'][1]['calibration']['sensor_dpi']==512
    ov,a=pipeline.validation_overlay(r)
    report.export_single(r,'DB1_B 107_2 default',str(OUT/'example_export.pdf'),ov,a,q)
    flowchart.write(str(OUT))
    checks={'named_demo_states':4,'readings_preserved':True,'process_and_outputs_present':True,
            'manual_zero_and_auto_distinct':True,'FVC2004_DB3_dpi':512,
            'note':'No object detection in presentation or PDF. No acceptance-accuracy claim.'}
    (OUT/'demo_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print('Demo checks passed',flush=True)

if __name__=='__main__':main()
