# Benchmark data

## Current paper figures

| File | Measurements |
|---|---|
| [PAPER_MATCHED_1080.csv](PAPER_MATCHED_1080.csv) | Interpolated means at 0.010 bpp in log rate. Empty cells have no compatible bracketing points. Warping error is recorded without the display multiplier. |
| [PAPER_EWARP_1080.csv](PAPER_EWARP_1080.csv) | Complete benchmark means over 95 adjacent pairs per sequence, common-view rate and reconstruction-flow warping error |
| [PAPER_RD_1080.csv](PAPER_RD_1080.csv) | Native 1080p spatial points, with method and rate provenance |
| [PAPER_GNVC_VD.csv](PAPER_GNVC_VD.csv) | Supplied GNVC-VD points at 1080p |
| [PAPER_YODA_FID.csv](PAPER_YODA_FID.csv) | YoDA FID points digitized from the authors' Fig. 6 at 1080p |
| [PAPER_RD_720_RESIZED.csv](PAPER_RD_720_RESIZED.csv) | Bicubic-antialiased 1280×720 measurements |
| [PAPER_RUNTIME_H800.csv](PAPER_RUNTIME_H800.csv) | H800 timing for the 96-frame BQTerrace workload and timing type |
| [PAPER_RIFT_DECODER_BREAKDOWN.csv](PAPER_RIFT_DECODER_BREAKDOWN.csv) | RIFT decoding components by QP |
| [PAPER_QUALITATIVE_POINTS.csv](PAPER_QUALITATIVE_POINTS.csv) | Eight-method comparison rates, crop protocol and perceptual metrics |
| [PAPER_RGI_PARAMETERS.csv](PAPER_RGI_PARAMETERS.csv) | Restoration head parameter counts and checkpoint checksum |

VVC rate–distortion curves are published points. The VTM-17.0 images in
the eight-method gallery are local runs. The YoDA FID sampling protocol is
unspecified by its source. LPIPS-VGG and LPIPS-Alex are distinct series.
RIFT temporal comparisons use the shared 1888×1080 view and include GOP
boundaries. [Figure and video provenance](../rebuttal/ASSETS.json).

## Historical release tables

[DATASET_METRICS.csv](DATASET_METRICS.csv) contains 24 dataset/resolution/QP
aggregates for HEVC-B, UVG and MCL-JCV at 720p and 1080p. The evaluation covers
42 videos, four QPs and 336 video/resolution/QP cases.
The [evaluation specification](../TESTING.md) defines geometry, metrics and rate.

### Historical rate–distortion figure

The red solid curves in `assets/rd_perceptual_1080p.png` are RIFT measurements.
Dashed 1080p baseline curves are digitized published figure data, including GLC
on UVG. They retain the papers' original protocols and rate conventions.

[PLOTTED_POINTS.csv](PLOTTED_POINTS.csv) records the plotted values, method,
metric, dataset, resolution, rate kind and source. Its provenance labels identify
RIFT evaluation, baseline evaluation or published figures with figure/page
references. Published curves are not local reproductions. Points are not
smoothed, extrapolated or synthesized.

Regenerate the figure with `python scripts/plot_benchmarks.py`.

## Qualitative examples

Each method uses its own lowest-rate point. GLC rates marked with a star are
official entropy estimates; RIFT rates are actual rANS payload rates.
These examples are not matched-bitrate comparisons.

See [interactive comparisons](../comparisons/README.md) for frame indices,
shared crop coordinates and lossless images.
