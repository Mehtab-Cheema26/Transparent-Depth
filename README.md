# Mask-Aware Metric Depth Grounding for Transparent Objects

CSC 478 code and experiment records for studying whether transparent-object
masks improve metric depth grounding without task-specific network training.
Grounding DINO and SAM 2.1 generate masks; Depth Anything 3 (DA3 Mono) and
Depth Pro supply depth priors; global alignment or AnchorD grounds predictions
to retained sensor measurements. The final report is maintained and submitted
separately, with no report LaTeX in this repository.

## TL;DR & Key Findings

Masking helps when the depth sensor is heavily corrupted on glass (TransCG L515
under global alignment), but does not reliably help everywhere and hurts
AnchorD on ClearGrasp D415/D435. Across all tested groups, aligned DA3 Mono
outperforms aligned Depth Pro.

| Area | Headline result |
| --- | --- |
| Zero-shot masks (39 unseen TransCG scenes, 780 frames) | **34.58% mean IoU** (72.82% precision, 36.16% recall, 160 empty); D435 39.80% vs. L515 29.35% ([details](results/expanded_52/MASK_QUALITY.md)) |
| TransCG L515 depth (76 dev frames, corrected units) | Global alignment glass MAE drops **5.155 → 3.817 cm** (−1.338 cm, 95% CI [−1.903, −0.827]); AnchorD radius-3 mask is inconclusive: 3.660 → 3.462 cm (−0.197 cm, [−0.426, +0.016]) ([details](results/transcg_metric_l515_v1/README.md)) |
| ClearGrasp real frames (286 frames, D415/D435) | Unmasked AnchorD (1.64 cm) beats unmasked global (2.37 cm); hiding masked sensor readings worsens AnchorD by **+0.69 cm** ([+0.57, +0.82]) ([details](results/cleargrasp_results/README.md)) |
| Depth Pro vs. DA3 Mono (same frames/masks) | Unaligned Depth Pro has 23–64 cm MAE on these close-range scenes; after sensor alignment, **DA3 Mono beats Depth Pro** across all 5 camera/dataset groups ([details](results/depthpro/README.md)) |

![Corrected L515 paired comparisons with uncertainty](results/transcg_metric_l515_v1/corrected_l515_comparisons.png)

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
