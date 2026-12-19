# Notebook index

The 12 notebooks in the table retain all 800 original cells in order from commit `198b4e8fc2c4c46c596ac39a839dbf2df4a23c15`. File names changed. Outputs, execution counts and environment metadata have been cleared. The training notebook was recovered separately from the study materials.

Use [the statistical workflow](../README.md) for the revised paper. The notebooks below document earlier experiments. They contain Kaggle paths, cached-state assumptions, package installs and, in some cases, removal of temporary directories. Read the relevant cells first and use an isolated workspace with private inputs. Do not run all cells as a batch. T2.4 displays clinical comparisons when run. Clear all outputs before sharing.

| Current notebook | Original filename | Cells |
|---|---|---:|
| [02_primary_analysis](02_primary_analysis.ipynb) | `isic-kaggle-analysis (3).ipynb` | 21 |
| [T1_1_endpoint_redundancy](T1_1_endpoint_redundancy.ipynb) | `t1-1-endpoint-redundancy-audit (4).ipynb` | 12 |
| [T1_2_dose_response_shape](T1_2_dose_response_shape.ipynb) | `t1-2-dose-response-shape-audit (5).ipynb` | 6 |
| [T1_3_cross_endpoint](T1_3_cross_endpoint.ipynb) | `t1-3-cross-endpoint-mechanistic-audit (5).ipynb` | 5 |
| [T1_4a_attribution_checks](T1_4a_attribution_checks.ipynb) | `t1-4-a (3).ipynb` | 59 |
| [T1_4b_spatial_controls](T1_4b_spatial_controls.ipynb) | `t1-4-b (3).ipynb` | 72 |
| [T1_4c_black_baseline](T1_4c_black_baseline.ipynb) | `t1-4c-black-baseline-sensitivity-final (2).ipynb` | 32 |
| [T1_5_matched_dark_control](T1_5_matched_dark_control.ipynb) | `t1-5.ipynb` | 278 |
| [T1_6_replicate_variability](T1_6_replicate_variability.ipynb) | `notebookbf35063bec (3).ipynb` | 13 |
| [T1_7_power](T1_7_power.ipynb) | `t1-7gfvugvuhh (3).ipynb` | 10 |
| [T2_1_convnext](T2_1_convnext.ipynb) | `t2-1-exp (8).ipynb` | 137 |
| [T2_4_external_evaluation](T2_4_external_evaluation.ipynb) | `T2.4.ipynb` | 155 |

## Additional material

- [01_train](01_train.ipynb) documents the training workflow. It requires prepared inputs, GPU resources and the original environment.
- [Natural-hair analysis](../natural_analysis.ipynb) runs the model-level tests from the repository root after the count aggregation step. The 4,733-image pilot is superseded. Use the 4,713-image analysis for reporting.
- T1.2 contains exploratory fits. Use [lack_of_fit.csv](../lack_of_fit.csv) for the revised tests. A monotone relationship alone does not establish a linear or quadratic response.
