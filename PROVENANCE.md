# Data sources and release history

## Image collections

| Collection | Accessed copy | Original source | Analytic scope |
|---|---|---|---|
| ISIC 2019 | [Kaggle, alifshahariar](https://www.kaggle.com/datasets/alifshahariar/isic-2019-dataset-full) | [2019 Challenge files](https://challenge.isic-archive.com/data/) | 25,331 labelled training IDs. 2,084 lacked lesion identifiers and 20 validation near-duplicates were excluded. 18,514 training and 4,713 evaluation images remained. |
| Derm7pt | [Kaggle, menakamohanakumar](https://www.kaggle.com/datasets/menakamohanakumar/derm7pt) | [Seven-point checklist](https://derm.cs.sfu.ca/) | 1,011 cases, one dermoscopic image per case, with 294 positive and 717 negative cases. |
| PH2 | [Kaggle, spacesurfer](https://www.kaggle.com/datasets/spacesurfer/ph2-dataset) | [University of Porto](https://www.fc.up.pt/addi/ph2%20database.html) | 200 dermoscopic images including 80 common nevi, 80 atypical nevi and 40 melanomas. |

ISIC source inventory records KaggleHub version 2 during preparation. The training notebook points to a Kaggle mount. Derm7pt paths name release_v0. PH2 uses the clinical markers in PH2_dataset.xlsx. The external Kaggle snapshot numbers have not been independently verified. The archive confirms the selected populations.

The [ISIC data page](https://challenge.isic-archive.com/data/) specifies attribution and citation requirements. Credit for BCN_20000 belongs to the Department of Dermatology, Hospital Clínic de Barcelona. HAM10000 is credited to the ViDIR Group at the Medical University of Vienna, Department of Dermatology. MSK is credited to Anonymous. See [Tschandl et al.](https://doi.org/10.1038/sdata.2018.161), [Codella et al.](https://arxiv.org/abs/1710.05006) and [Codella et al.](https://arxiv.org/abs/1902.03368). Also see [Derm7pt](https://github.com/jeremykawahara/derm7pt) and [Mendonça et al.](https://pubmed.ncbi.nlm.nih.gov/24110966/).

## Optional source check

Run the comparison locally on extracted directories. Supply one collection per root. For instance:

```sh
python compare_sources.py isic OFFICIAL_ROOT MIRROR_ROOT private_checks
```

The options are isic, derm7pt and ph2. The script selects the labelled ISIC training subset by ground-truth IDs, the Derm7pt derm field by case, and the PH2 dermoscopic BMPs by case. It checks SHA-256 per original file, paired diagnoses and the ISIC lesion ID or Derm7pt image path. Decoded RGB comparisons are diagnostic only. The separate historical signature compares sorted ID, diagnosis and relevant metadata tuples to the original analysis manifests, excluding ISIC entries without lesion IDs. It does not hash historical raw photographs. The two summary flags answer different questions. Investigate any false flag before claiming identity. Keep the private manifests outside version control.

## Reproduction history

The original recovery record locates the hair source at cell index 20 of Untitled0.ipynb. The generator digest is recorded in protocol/generator_recovery_lock.json. The restoration note records regeneration of time-stamped locks after a runtime interruption before training. The training notebook subsequently patched the generator loader during migration. The following SHA-256 digests were checked against the corresponding historical records or saved output logs.

| File | SHA-256 |
|---|---|
| analysis_pipeline.py | bcba1d25782f5770fbe629b1d0281f87a4bfde29b343c731bec7cacdb87bcea5 |
| deterministic_evaluation_solver.py | 37451d50afa7dcd8052a00d53cccb853d3ce658adbdd65bc1ce66c14b67fc5d3 |
| mdca_v1_1_generator.py | 8a50a7599fcf1fc85913b2c4a186638479f49b049e230eb3b71745a6780b2600 |
| recovered_original_hair_generator.py | 32be8092c85458bed31a547f2ba6c57c3e1c2cf257d7cb0f76bd28eebc7b26c2 |
| train_one_model.py | 1ed04738923f842bc70a688913163df557049099d11f612f4d5fec51b7735d68 |
| train_one_model_kaggle.py | 08192f693391fa48c7a28dad28f9dc410f7de64fb6078857bbea64be3e54fee2 |
| FINAL_LOCKED_EXPERIMENT_PROTOCOL.json | b63d371be37db7369f0a454dfbfc229b507d793a8cebb106d9003dbab0cf8155 |

## Revision record

The original repository snapshot was the GitHub source archive at commit `198b4e8fc2c4c46c596ac39a839dbf2df4a23c15`. Its 12 notebook sources are preserved under the names in the [notebook index](notebooks/README.md). The primary analysis is included once. The training notebook, implementation files, protocol records and model-level results came from the study's saved research materials. Notebook outputs and attachments were removed, including the external visual review panels.

The source comparisons were reported as complete by the study team. This distribution contains no official-versus-mirror comparison reports. It makes no assertion of byte identity with historical image files. The metadata signatures in the comparison script are derived from study records.

For the revised natural-hair analysis, the 4,713 retained identifiers, lesion IDs and binary labels were checked against the reversed evaluation manifest in the private study records. Per-model counts in `data/natural_counts.csv` were computed from the binary clean predictions and coverage strata. Counts were checked against the 30 models' clean sensitivity and specificity using the private inputs. The public script repeats the sensitivity check. The grid search and detector lock document model selection on the manual spot check, not independent detector validation.
