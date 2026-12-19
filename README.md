# Quantifying Shortcut Reliance in Dermoscopic Deep Learning: A Controlled Dose-Response Study of Artifact–Label Association

**Manuscript authors**  Tejas Sheshadri K, Amirthalakshmi T. M. and Rahul S. G.

Department of Electronics and Communication Engineering, Amrita School of Engineering, Amrita Vishwa Vidyapeetham, Chennai

How does a classifier change when synthetic hair becomes more predictive of the diagnostic label? The study varied this association across six levels while keeping overall artifact prevalence at 50%. Five ResNet-18 models were trained per level. The analysis compares clean images with controlled interventions and examines generalization across artifacts, architectures and datasets.

## Reproduce the revised results

Run these commands in the extracted repository root with Python 3.12 in a fresh virtual environment. The analysis uses a CPU, model summaries and aggregate counts. It requires neither patient photographs nor trained weights.

```sh
python verify.py
python -m pip install -r requirements.txt
python verify.py --rebuild
```

The first command checks the file manifest and notebook outputs. The third runs the scripts in a temporary directory, compares seven tables with the saved results and checks five PNG/PDF figure pairs. It reports rendering differences separately because fonts and platforms can affect the figure files.

To regenerate the tracked tables and figures in place, run `python aggregate_natural.py`, then `python natural.py`, then `python rebuild.py`. These commands overwrite derived files. Run the manifest check on a fresh copy first.

## Where to find each result

| Question | Inputs and analysis | Results |
|---|---|---|
| Does reliance rise with the association level? | [30 models](data/30_models.csv) and [rebuild.py](rebuild.py) | [Means](means.csv), [lack-of-fit tests](lack_of_fit.csv), [Figure 2](figures/Figure2.pdf) |
| How does classification change under each evaluation condition? | Clean, matched, neutral and reversed assignments | [24 condition summaries](performance_summary.csv), [design](figures/Figure1.pdf) |
| Are the attribution results robust? | Integration, randomization, spatial and baseline checks in [data](data/) | [Figure 3](figures/Figure3.pdf) |
| How do artifact geometry, architecture and natural hair affect the results? | [Control results](artifact_comparison.csv), ConvNeXt-Tiny and [aggregate counts](data/natural_counts.csv) | [Natural-hair tests](natural_tests.csv), [Figure 4](figures/Figure4.pdf) |
| Does the response transfer to other datasets? | [Derm7pt](data/T2_4_Derm7pt_external_endpoints_final_epoch15.csv) and [PH2](data/PH2.csv) | [Figure 5](figures/Figure5.pdf) |

The primary response increased monotonically across levels. Lack-of-fit tests reject both simple linear and quadratic descriptions of the primary endpoints. The fitted lines in Figure 2 are descriptive. A non-significant test does not establish equivalence.

### Natural-hair analysis

After removing 20 validation near-duplicates, 4,713 evaluation images remained. The split used the median estimated coverage across all retained images, with ties allocated to the high group. Sensitivity uses only positive cases. High coverage had 991 positive cases among 2,359 images and low coverage had 861 among 2,354. The group totals repeat once per model. Do not sum those denominators across models.

[aggregate_natural.py](aggregate_natural.py) reconstructs each high-minus-low contrast from true-positive counts and checks pooled sensitivity. [natural.py](natural.py) tests the association with the synthetic logit shift across the 30 models. The adjusted rank correlation was 0.1323 (permutation p = 0.4825). This observational analysis supersedes the preliminary 4,733-image analysis. The detector grid and selection record are in [protocol](protocol/).

## Scope and data access

- [Provenance and dataset access](PROVENANCE.md) describes the original sources, Kaggle copies, exclusions, attribution and optional comparisons. This package excludes clinical photographs, individual prediction matrices, private manifests and model weights.
- [Notebook index](notebooks/README.md) maps the original notebooks to the new names. Read setup cells before running historical code. Some cells install dependencies, reset working directories or display source images. Keep reruns private and clear outputs before sharing.
- [Training and analysis source](source/) and [protocol records](protocol/) document the historical workflow. Training requires the original input preparation, assignments, caches, GPU environment and additional dependencies. The Python 3.12 requirements cover the summary workflow and optional source comparisons. The historical training environment is documented separately.
- The summary workflow does not retrain networks, recompute image-level predictions or reconstruct manual annotations. Historical protocol hashes refer to the original files and environments. [SHA256SUMS.txt](SHA256SUMS.txt) covers this distribution.

## Citation and permissions

The [original v1.0.0 archive](https://doi.org/10.5281/zenodo.23199832) predates this revision. The [all-versions DOI](https://doi.org/10.5281/zenodo.23199831) identifies the project. For exact reproducibility, cite the specific release used or record the Git commit for an unreleased revision.

Dataset access and reuse are governed by the respective providers. This package does not grant permission to redistribute their images.
