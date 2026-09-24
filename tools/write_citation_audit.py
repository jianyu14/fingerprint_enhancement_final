"""Format the saved reference checks; does not infer source/figure validity."""
import json
from pathlib import Path

out = Path(__file__).resolve().parents[1] / 'outputs' / 'report_review'
items = json.loads((out / 'reference_metadata.json').read_text(encoding='utf-8'))
notes = {
'Almehmadi': 'Publisher source located separately, but it concerns liveness/willingness. Do not treat it as the original enhancement method. Exact dry/wet figure attribution is not verified.',
'Blomeke': 'Relevant to skin characteristics. Metadata query was rate-limited; original paper located separately. Exact copied figure not verified.',
'Donoho': 'Correct title: Ideal spatial adaptation by wavelet shrinkage (not via). Wavelet literature only, not an active pipeline stage.',
'Gonzalez': 'Keep the fourth-edition book, 2018. Italicise the book title only under the lecturer rule. Supports general theory, not the project-specific parameter values.',
'Greenberg': 'Use the 2002 journal version consistently: DOI 10.1006/rtim.2001.0283. Do not mix its authors/pages with the earlier conference paper.',
'Hashem': 'Publisher source located separately. Biometric key generation is not the original source of mean/variance normalisation. Copied normalisation figure needs a page-level check.',
'Hong': 'Core method. Describe the current segmentation/classification as an adaptation, not an exact reproduction of the paper classifier.',
'Hsieh': 'Wavelet enhancement is relevant literature, but is not used by the current pipeline. Check the exact publisher record before final formatting.',
'Immerk': 'Noise estimation, not the denoising operation. NLM is a separate stage.',
'Maio': 'Primary source for FVC2004. DB4 is synthetic. Do not call every database live-scan.',
'Mehmet': 'Stack Overflow is an informal explanation. Prefer Gonzalez and Woods for Fourier theory; do not treat a forum answer as experimental fingerprint evidence.',
'Mohana': 'Publisher paper located separately. Its SIFT application does not establish the current pipeline algorithm. Exact copied Gaussian illustration not verified.',
'Msiza': 'Publication existence is supported by an institutional record; full primary article and copied figure have not been checked. Do not claim complete source verification.',
'Otsu': 'Original threshold-selection source; not the only application of Otsu. Correct OPSU to Otsu. Current pipeline uses it for segmentation, not final ridge binarisation.',
'Ozkaya': 'Faces-from-fingerprints paper; exact anatomy illustration attribution needs checking.',
'Patriciu': 'Repair URL to https://doi.org/10.4316/AECE.2014.04014 . Fourier frequency estimation is an alternative, not the implemented x-signature estimator.',
'Priesnitz': 'Touchless acquisition review. Do not apply touchless-specific claims to every capture type.',
"Prime Minister": 'Generic home-page citation is inadequate. Use the exact official MADANI page and its actual date; do not invent a publication date.',
'Sherlock': 'Directional Fourier filtering is an alternative. Retain the complete original authors and pages; automated metadata can be incomplete.',
'Schuch': 'Check online-versus-issue year consistently. The supplied 2018 issue citation can be retained. Exact HE/CLAHE illustration attribution is not verified.',
'Scikit': 'Official documentation can support a software illustration. It is not evidence that this project uses wavelet denoising.',
'Sun': 'Supports detail-preserving median methods. The project thresholds and selective conditions must still be described as implementation choices.',
'Suzuki': 'Correct second author from be, K. to Abe, K. Some machine-readable metadata contains this name error.',
'Tabassi, E., Wilson': 'Original NFIQ source. Do not confuse the older model with NFIQ 2 or a project-specific formula.',
'Tabassi, E., Olsen': 'NFIQ 2 report. A hook in code is not a measured score; report only actual external-tool runs.',
'Watson': 'Add the direct NIST publication page for NISTIR 5493. FFT literature only.',
'Yang, G.': 'Restore the missing K in K-Means Based Fingerprint Segmentation with Sensor Interoperability. No k-means classifier is used in the current segmentation.',
'Zou': 'Paper uses orientation-field-based NLM. Do not imply standard OpenCV NLM implements that full fingerprint-specific adaptation.',
'Zuiderveld': 'CLAHE book chapter. Italicise Graphics gems IV as book title. Reviewed alternative, not active enhancement stage.'}
lines = ['# Citation audit', '',
'Scope: each supplied bibliography entry is listed below. DOI metadata verifies a record, not every statement or copied image. Figure-to-source page matching is not complete. Do not describe this as a fully verified set of figure attributions.', '',
'Formatting required by the lecturer: one alphabetical list; no italic in-text citations; italic book titles only. Follow that local rule consistently.', '',
'| No. | Supplied reference | Record check | Action / scope |', '|---|---|---|---|']
for i,r in enumerate(items,1):
    supplied=r['supplied'].strip().replace('|','/').replace('\n',' ')
    note=next((v for k,v in notes.items() if supplied.lower().startswith(k.lower())), 'Use for the specific method reviewed. Metadata alone does not establish that the paper supports every nearby claim or copied figure.')
    status=r.get('status','NOT VERIFIED').replace('|','/')
    if r.get('doi'): status += ' — [DOI](https://doi.org/'+r['doi']+')'
    lines.append(f'| {i} | {supplied} | {status} | {note} |')
lines += ['', '## Missing or unresolved in-text sources', '',
'| Citation / material | Required action |', '|---|---|',
'| Lim, Jiang and Yau (2002) | Add Fingerprint quality and validity analysis, ICIP, vol. I, pp. 469–472. [DOI](https://doi.org/10.1109/ICIP.2002.1038062). Supports OCL; do not attribute every project aggregation detail to it. |',
'| Shen, Kot and Koo (2001) | Add Quality measures of fingerprint images, AVBPA, LNCS 2091, pp. 266–271. [DOI](https://doi.org/10.1007/3-540-45344-X_39). State implementation settings separately. |',
'| United Nations (2015) | Add the [2030 Agenda resolution](https://digitallibrary.un.org/record/3923923/files/A_RES_70_1-EN.pdf) if SDGs are discussed. |',
'| Korzynska et al. (2013) | [Primary article](https://pmc.ncbi.nlm.nih.gov/articles/PMC3656801/) concerns tissue-image thresholding. Useful general example only; do not present it as fingerprint evidence. |',
'| Zhang et al. (2023) | Exact source is ambiguous. NOT VERIFIED. Identify title, authors and source figure before retaining. |',
'| Aleezah (2025) | Informal morphology source; exact image provenance is unresolved. Prefer the textbook and an original illustration. |',
'| Yamil (2022) | Informal morphology post appears under Yamil Guevara; verify author/date and original figure, or replace with textbook-supported original illustration. |',
'| Yoon (2014) | Exact NFIQ figure source unresolved. NOT VERIFIED. Do not retain an unsupported model formula. |',
'| Makarov (2012) | [Thesis located](https://www2.imm.dtu.dk/pubdb/edoc/imm6348.pdf), Fingerprint Quality Estimation Using Self-Organizing Maps. Exact image/page not verified. |',
'| Olsen et al. (2016) | Exact source/year for the figure unresolved. Do not silently substitute a different-year paper. |',
'| NIST (2012) | Exact clarity illustration/report version unresolved. Add a precise document and page or replace it. |',
'| Jabatan Penerangan Malaysia (2023) | Add exact official source of retained graphic; a caption alone is not a bibliography entry. |', '',
'## Useful primary links', '',
'- [Gonzalez and Woods, fourth-edition book information](https://www.imageprocessingplace.com/DIP-4E/dip4e_main_page.htm)',
'- [Hong, Wan and Jain, original enhancement paper](https://biometrics.cse.msu.edu/Publications/Fingerprint/MSU-CPS-97-35fenhance.pdf)',
'- [FVC2004 paper](https://biometrics.cse.msu.edu/Publications/Fingerprint/FVC/Maioetal_FVC2004_ICBA04.pdf)',
'- [Zuiderveld CLAHE chapter](https://www.cse.unr.edu/~bebis/CS474/StudentPaperPresentations/Constrast-Limited%20Adaptive%20Histogram%20Enhancement.pdf)',
'- [NIST FFT comparison publication](https://www.nist.gov/publications/comparison-fft-fingerprint-filtering-methods-neural-network-classification)', '',
'## Figure audit rule', '',
'For each borrowed image, record source title, page, original figure number and whether it is reproduced or adapted. A relevant paper title is not enough. Replace untraceable illustrations with the supplied original teaching examples where suitable. Number images according to their final position in the chapter.']
(out/'CITATION_AUDIT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Reference entries listed:',len(items))
