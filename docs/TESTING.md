# Evaluation protocol

## Datasets and temporal structure

Evaluate HEVC-B (5 videos), UVG (7) and MCL-JCV (30) at four QPs.
The reported 720p and 1080p results cover 336 video/resolution/QP cases.

Encode and score the first 96 real frames in GOPs of 25, 25, 25 and 21 frames.
The final GOP is encoded at its actual length without repeated tail frames.

## Paper figures and spatial geometry

- 1080p: reflect-pad 1920×1080 RGB to 1920×1088 for coding; score the
  reconstructed 1920×1080 crop.
- 720p paper curves: resize the source to 1280×720 with bicubic antialiasing.
- 1080p temporal and qualitative comparisons: score the shared 1888×1080
  view using source columns `[16,1904)`. The temporal curves use all 95
  adjacent pairs, including the transitions after frames 25, 50 and 75.

## Rate and quality

RIFT reports actual rANS payload bits. The paper's 1080p spatial curves
divide by the number of encoded frames and the 1920×1080 scored area.
Temporal and eight-method comparisons use the 1888×1080 area. The captions
identify supplemental examples that use padded-canvas rates. External
curves retain their published or estimated accounting.

Compute PSNR, LPIPS-VGG, LPIPS-Alex and DISTS on floating-point reconstructions.
Preview videos are for visualization and are not used for scoring.

Patch FID uses 256×256 patches from the regular and 128-pixel-offset grids.
Pool feature statistics over each dataset before computing FID.

## Released evaluator commands

```bash
python scripts/final.py evaluate --devices 0,1,2,3,4,5 \
  --resolutions 720 1080 --output outputs/evaluation
python scripts/final.py speed --devices 0 --output outputs/speed
```

Evaluation resumes at completed QPs after validating the checkpoint, input,
protocol and result files. Timing separates VAE encoding, entropy encoding and
decoding, conditioning, DiT/restoration and VAE decoding. The timing workload is
one 25-frame Beauty GOP and should be reported separately from dataset-wide
quality results.

The released 720p command uses the historical center-crop protocol (1280×736
coding canvas and 1280×720 scored crop), and the historical CSV uses coded
canvas rates. For the paper's resized-source 720p curves and 96-frame
BQTerrace timing, use the corresponding archived records.
[Benchmark data and provenance](benchmarks/README.md).
