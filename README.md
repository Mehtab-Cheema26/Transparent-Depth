# Mask-Aware Metric Depth Grounding for Transparent Objects

CSC 478 code and experiment records for studying whether transparent-object
masks improve metric depth grounding without task-specific network training.
Grounding DINO/SAM 2.1 generate masks; DA3 Mono supplies depth; global
alignment or AnchorD uses retained sensor measurements. The final report
is maintained and submitted separately, with no report LaTeX in this repository.

## Run and verify

For new mask or Depth Pro image inference, use the [supported runtime and model
loading guide](SECURITY.md). Historical GPU inference runners are retired because
their frozen dependencies have known vulnerabilities. Saved results remain
available for offline verification; new inference writes separate outputs.

See [REPRODUCING.md](REPRODUCING.md) for dependencies, commands and validation
limits. Raw datasets, model weights, environments and full lab depth arrays
are excluded from Git. Preserve the existing manifests and saved outputs.

| Execution guide | Purpose |
|---|---|
| [Data acquisition](docs/running/DATA.md) | Download and verify the fixed TransCG inputs |
| [Corrected depth runs](docs/running/CORRECTED_DEPTH.md) | Corrected-unit smoke gate, pilot execution and resume |
| [Pipeline timing](docs/running/TIMING.md) | Reproduce the recorded timing with the identified source versions |

## Results

| Evidence | Location |
|---|---|
| Pilot prompt/dilation comparison | [Segmentation scores](results/predicted_masks/prompt_dilation_comparison.csv) |
| Frozen 52-scene expansion | [Mask quality](results/expanded_52/MASK_QUALITY.md) |
| Empty/partial-mask diagnostics | [Findings and traces](results/mask_diagnostics/pilot_20261128T212040Z_402198/FINDINGS.md) |
| Corrected L515 depth | [Results and verification](results/transcg_metric_l515_v1/README.md) |
| Retained controlled D435 pilot | [Original pilot records](results/anchord_pilot_v1/README.md) |
| ClearGrasp masks | [Mask quality](results/predicted_masks/cleargrasp_glass_dilate3/MASK_QUALITY.md) |
| ClearGrasp depth | [Results](results/cleargrasp_results/README.md) |
| Depth Pro comparison | [Results](results/depthpro/README.md) |
| Exploratory backgrounds | [Labels, baseline tables and limitations](results/background_analysis_v1/README.md) |
| Corrected timing | [Records](results/pipeline_timing_corrected_v1/README.md) |
| Depth/cloud examples | [Illustrations](results/qualitative_corrected_v1/README.md) |

Historical L515 depth values and uncontrolled AnchorD comparisons are
superseded. Use the corrected results above. TransCG depth uses development
scenes; the 39 new scenes evaluate segmentation only. Protocols and recorded
reports remain unchanged because verification uses their original fingerprints.

## Layout

- `code/`: acquisition, inference, grounding, analysis and verification/tests.
- `manifest.json`, `cleargrasp_manifest.json`, `manifests/`: fixed frame selections.
- `masks/`: predicted PNGs and their generation metadata.
- `results/`: numerical records, result summaries, diagnostics and provenance.
- `controls/`: frozen protocols, control cases and preservation hashes.
- `calibration/`: released camera intrinsics and provenance.
- `docs/running/`: the three detailed execution guides above.
- `reports/`: scientific figures and their guide, without report source.
- `requirements-lab.txt`, `setup_lab.sh`: lab setup entry points.
