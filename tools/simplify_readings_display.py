"""One-off scoped display edit; processing and metric calculations stay intact."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=root/'fes/ui/desktop.py'
s=p.read_text(encoding='utf-8')
start=s.index('        stats = result["region_stats"]',s.index('    def _render_readings'))
end=s.index('        try:\n            support, coverage',start)
s=s[:start]+'        groups = []\n'+s[end:]
s=s.replace('("Faithfulness (read as a pair)", [','("Ridge overlap (read together)", [')
s=s.replace('f"{agreement:.0f}% of drawn ridges are supported", size)', '"Approximate overlap with input evidence", size)')
s=s.replace('                 f"Overlay agreement: {agreement:.1f}%. This is an approximate "','                 f"This is an approximate "')
s=s.replace('panels = [self._captioned(image, title, caption, self._STEP_PANEL)\n                  for title, image, caption in result["stages"]]', 'panels = [self._captioned(image, title, report.PROCESS_CAPTIONS[index],\n                                  self._STEP_PANEL)\n                  for index, (title, image, _caption) in enumerate(result["stages"])]')
p.write_text(s,encoding='utf-8')
p=root/'fes/reporting/report.py'
s=p.read_text(encoding='utf-8')
start=s.index('    from ..config import DEFAULT_CONFIG',s.index('def _readings'))
end=s.index('    try:\n        support, coverage',start)
s=s[:start]+'    rows = []\n'+s[end:]
start=s.index('    """Every reading,',s.index('def _readings'))
end=s.index('    from .. import pipeline',start)
s=s[:start]+'    """Evaluation metrics only, shared by PDF and saved readings."""\n'+s[end:]
s=s.replace('_ACCENT = "#0369A1"','_ACCENT = "#0369A1"\n\n# Display-only stage captions shared with the GUI.\nPROCESS_CAPTIONS = (\n    "Noise reduction and normalisation",\n    "Estimated local ridge direction",\n    "Estimated local ridge spacing",\n    "Regions selected for enhancement",\n)')
s=s.replace('panels += [(title, image, caption) for title, image, caption in stages]', 'panels += [(title, image, PROCESS_CAPTIONS[index])\n               for index, (title, image, _caption) in enumerate(stages)]')
start=s.index('    stats = result["region_stats"]',s.index('def _page_regions'))
end=s.index('    pdf.savefig(figure)',start)
s=s[:start]+'''    figure.text(0.5, 0.16,
                "The region map shows where the system retained or excluded content.\\n"
                "These are estimated labels. The rule can also exclude visible ridges.",
                ha="center", fontsize=9, color=_MUTED)
'''+s[end:]
s=s.replace('                stats = result["region_stats"]\n                _show(axes[row * 2 + 1][column], result["binary"],\n                      f"{result[\'wavelength\']:.1f} px  ·  "\n                      f"{stats[\'well_defined_pct\']:.0f}% well-defined")','                _show(axes[row * 2 + 1][column], result["binary"],\n                      "Binary ridge map")')
p.write_text(s,encoding='utf-8')
p=root/'tools/check_demo_workflow.py'
s=p.read_text(encoding='utf-8')
s=s.replace("['Ridge spacing','Impulse flagged','Retention rule','Ridge support','Ridge coverage','Orientation certainty','Orientation coherence','Gabor response','Valid ridge area']", "['Ridge support','Ridge coverage','Orientation certainty','Orientation coherence','Gabor response','Valid ridge area']")
needle="        assert required in text, required\n"
s=s.replace(needle,needle+"    for hidden in ['Ridge spacing','Measured directly','Noise level','Denoise strength used','Impulse flagged','Print area','Retention rule']:\n        assert hidden not in text, hidden\n    pdf_labels=[row[0] for row in report._readings(r,q)]\n    assert len(pdf_labels)==6 and 'Ridge support' in pdf_labels and 'Ridge coverage' in pdf_labels\n")
p.write_text(s,encoding='utf-8')
print('Updated GUI, PDF display and matching regression checks')
