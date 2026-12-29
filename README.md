<div align="center">

# RIFT
### Residual-Informed Flow Transfer for One-Step Generative Video Compression

<p align="center">
Qizhe Wang<sup>1</sup> ·
Jiaye Fu<sup>2</sup> ·
Feng Ye<sup>3</sup> ·
Qi Mao<sup>4</sup> ·
<a href="mailto:luofalei@xiaohongshu.com" title="luofalei@xiaohongshu.com">Falei Luo</a><sup>5</sup> ·
Chuanmin Jia<sup>3</sup> ·
Siwei Ma<sup>1</sup> ·
Jiaqi Zhang<sup>1†</sup>
</p>

<p align="center">
<sup>1</sup> School of Computer Science, Peking University<br>
<sup>2</sup> School of Electronic and Computer Engineering, Peking University<br>
<sup>3</sup> Wangxuan Institute of Computer Technology, Peking University<br>
<sup>4</sup> School of Information and Communication Engineering, Communication University of China<br>
<sup>5</sup> Xiaohongshu
</p>

<p align="center"><sub>† Corresponding author.</sub></p>

**Learned latent compression · residual-informed restoration · one DiT forward per GOP**

<p><b><a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/">Project website</a> &nbsp; · &nbsp; <a href="https://arxiv.org/abs/2611.01791">Earlier preprint</a> &nbsp; · &nbsp; <a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/#video">Video</a> &nbsp; · &nbsp; <a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/#results">Results</a> &nbsp; · &nbsp; <a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/">Compare frames</a></b></p>

**English** | [简体中文](README.zh-CN.md)

</div>

## Overview

RIFT transfers a pretrained video flow prior to residuals produced by actual coding. Visually similar decoded latents across QPs can require differently oriented corrections. RIFT uses decoder-visible evidence to form a spatiotemporal restoration proposal in one DiT evaluation per GOP.

- A QP lookup supplies the flow timestep. A rate token and pooled latent tokens supply the cross-attention context.
- Temporal reliability biases self-attention. Local latent modulation enters before patch embedding.
- The DiT supplies the initial direction and magnitude. The Residual Geometry Inducer uses multi-scale error and local full-band RMS estimates to refine the direction and calibrate the gain before frozen VAE reconstruction.

![RIFT framework](docs/project/figure1.png)

<details><summary>RGI components</summary>

![RGI component structure](docs/project/figure2.png)

</details>

[Architecture and conditioning paths](docs/FRAMEWORK.md) · [Regional quantization](docs/CODEC_QUANTIZATION.md)

## Interactive comparisons

**[Open the interactive viewer →](https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/)**

Click a scene below, then drag the two dividers to compare **Original / GLC / RIFT**. Switch to **GLC / RIFT**, view the full frame or shared detail crop, and open lossless 1080p images. Mouse, touch and keyboard controls are supported. The README previews are static; the sliders run on the linked GitHub Pages site.

<table>
<tr>
<td width="50%" align="center">
<a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/#bosphorus"><img src="assets/comparison_bosphorus.png" width="560" alt="Bosphorus: Original, GLC, RIFT"></a><br>
<strong>Bosphorus</strong> · UVG · Frame 66<br>
<sub>Original / GLC / RIFT · Click to drag</sub>
</td>
<td width="50%" align="center">
<a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/#mcl12"><img src="assets/comparison_mcl12.png" width="560" alt="City skyline: Original, GLC, RIFT"></a><br>
<strong>City skyline</strong> · MCL-JCV · Frame 41<br>
<sub>Original / GLC / RIFT · Click to drag</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
<a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/#mcl03"><img src="assets/comparison_mcl03.png" width="560" alt="Gilded interior: Original, GLC, RIFT"></a><br>
<strong>Gilded interior</strong> · MCL-JCV · Frame 89<br>
<sub>Original / GLC / RIFT · Click to drag</sub>
</td>
<td width="50%" align="center">
<a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/#bqterrace"><img src="assets/comparison_bqterrace.png" width="560" alt="BQTerrace: Original, GLC, RIFT"></a><br>
<strong>BQTerrace</strong> · HEVC-B · Frame 0<br>
<sub>Original / GLC / RIFT · Click to drag</sub>
</td>
</tr>
</table>

The gallery presents four qualitative examples. Each method uses its own lowest-rate point; GLC rates are entropy estimates and RIFT rates are actual rANS payload rates. [Source, frame and crop metadata](docs/comparisons/PROVENANCE.json).

<details>
<summary><strong>Original paper comparison panel</strong></summary>

![Qualitative comparison on UVG Bosphorus and HEVC-B BQTerrace](assets/qualitative.png)

The original sequence-bpp and displayed-frame LPIPS labels are retained. Each method uses its own lowest-rate point; starred rates are entropy estimates. The panel illustrates visual behavior rather than equal-rate performance.

</details>

## Visual results

[Paper figures and comparison video](https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/rebuttal/) · [Rate–distortion plots](https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/rebuttal/#rd) · [Eight-method comparisons](https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/rebuttal/#stills)

[![Current 1080p perceptual rate–distortion plots](docs/rebuttal/media/rd-perceptual-1080p.png)](https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/rebuttal/#rd)

## Benchmarks

The QP63 rows below come from the 1080p and resized-source 720p curves in the current manuscript. [Benchmark data and provenance](docs/benchmarks/README.md) · [Evaluation protocols](docs/TESTING.md)

| Resolution | Dataset | Videos | bpp | PSNR ↑ | LPIPS-VGG ↓ | DISTS ↓ | Patch FID ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p | HEVC-B | 5 | 0.006247 | 26.1360 | 0.3042 | 0.0725 | 26.9219 |
| 1080p | UVG | 7 | 0.005329 | 28.9444 | 0.2734 | 0.0792 | 25.9373 |
| 1080p | MCL-JCV | 30 | 0.005415 | 28.0211 | 0.2946 | 0.0932 | 15.2820 |
| 720p | HEVC-B | 5 | 0.007078 | 25.4002 | 0.2714 | 0.0702 | 34.2786 |
| 720p | UVG | 7 | 0.005981 | 27.9999 | 0.2492 | 0.0766 | 29.2159 |
| 720p | MCL-JCV | 30 | 0.006243 | 27.3362 | 0.2672 | 0.0875 | 19.7422 |

The spatial 1080p curves use native-resolution scoring. The 720p curves use bicubic antialias resizing of the source. The 1080p temporal comparison uses all 95 adjacent frame pairs in the common 1888×1080 view, including GOP boundaries.

## Quick start

### 1. Install

```bash
git clone https://github.com/qzwamg-web/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION.git
cd RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION
conda create -n rift python=3.10 -y
conda activate rift
# Install a CUDA-compatible PyTorch / torchvision stack first.
python -m pip install -e ".[metrics]"
python -m pip install pybind11 ninja einops easydict safetensors \
  diffusers transformers tokenizers ftfy opencv-python-headless \
  torchmetrics torch-fidelity scipy av
(cd third_party/DCVC/src/cpp && python setup.py build_ext --inplace)
python scripts/final.py --help
```

`requirements-lock.txt` records the observed research environment, including CUDA-specific packages; adapt PyTorch wheels to your hardware. [Installation guide](docs/INSTALL.md).

### 2. Prepare model and data resources

Training and inference require the RIFT checkpoint, pretrained backbone, VAE, codec initializers and dataset indices. **Model weights are not included, and public download links are not yet available.** See [required resources](docs/ASSETS.md).

```bash
export RAQVC_ARTIFACTS=/path/to/resources
# Keep the supplied model/data bundle layout under this directory.
# Configure codec weight paths in configs/codec.yaml.
# The evaluation manifest uses paths relative to the repository.
ln -s /path/to/video_datasets data
python scripts/final.py preflight
```

The checkpoint contains trained codec, conditioning, restoration and LoRA parameters; its matching backbone and VAE are required.

### 3. Run

```bash
# Check the training pipeline and checkpoint save/reload.
python scripts/final.py smoke --devices 0 --output outputs/smoke

# Fine-tune RIFT; --batch is per GPU.
python scripts/final.py train --devices 0,1,2,3,4,5 \
  --steps 512 --batch 1 --evaluate-after \
  --output outputs/joint

# Resume with the same original training configuration.
python scripts/final.py resume --devices 0,1,2,3,4,5 \
  --steps 512 --batch 1 --evaluate-after \
  --output outputs/joint

# Resumable 42-video evaluation; separate runtime measurements.
python scripts/final.py evaluate --devices 0 --resolutions 720 1080 --output outputs/evaluation
python scripts/final.py speed --devices 0 --output outputs/speed
```

The reference 512-pixel training configuration requires approximately **75 GiB** of GPU memory. Run the smoke check before selecting a batch size. These commands fine-tune an existing checkpoint. See [training configuration](docs/TRAINING.md).

The connection-head ablation uses `scripts/train_headless.py` and `scripts/evaluate_headless.py` with its corresponding checkpoint format.

## Repository layout

```text
raqvc/
  backbone/       Wan DiT, VAE and decoder-side conditioning
  codec/          I/P transforms, regional quantization and entropy coding
  training/       Shared restoration endpoint, objectives and parameter groups
  data/           Video and 256/512 latent-cache loaders
  metrics/        Spatial, temporal and distributional perceptual metrics
scripts/final.py  preflight · smoke · train · resume · evaluate · speed
configs/          Codec configuration and 42-video evaluation manifest
docs/             Reproduction contracts, assets, benchmarks and interactive viewer
assets/           Original paper figures, visual comparisons and R–D figure
third_party/      Vendored DCVC/Wan sources with upstream notices
```

## Documentation

| Topic | Reference |
|---|---|
| Installation | [docs/INSTALL.md](docs/INSTALL.md) |
| Model and dataset assets | [docs/ASSETS.md](docs/ASSETS.md) |
| Architecture | [docs/FRAMEWORK.md](docs/FRAMEWORK.md) |
| Training and learning rates | [docs/TRAINING.md](docs/TRAINING.md) |
| Video and metric protocol | [docs/TESTING.md](docs/TESTING.md) |
| Interactive viewer | [Live comparison gallery](https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/) · [Source](docs/comparisons/README.md) |
| Benchmark provenance | [docs/benchmarks/README.md](docs/benchmarks/README.md) |
| Quantization | [docs/CODEC_QUANTIZATION.md](docs/CODEC_QUANTIZATION.md) |
| Third-party attribution | [third_party/VERSIONS.md](third_party/VERSIONS.md) |

## Citation

If you find this work useful, please cite:

```bibtex
@misc{wang2026rift,
  title = {RIFT: Residual-Informed Flow Transfer for One-Step Generative Video Compression},
  author = {Qizhe Wang and Jiaye Fu and Feng Ye and Qi Mao and Falei Luo and Chuanmin Jia and Siwei Ma and Jiaqi Zhang},
  year = {2026},
  note = {Project repository},
  url = {https://github.com/qzwamg-web/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION}
}
```

This entry cites the project. For the earlier arXiv version, use the author list on its [record](https://arxiv.org/abs/2611.01791). For code questions, please [open an issue](https://github.com/qzwamg-web/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/issues).

## Acknowledgments and licensing

RIFT uses components from DCVC and Wan2.2. Their licenses and notices are included in [third_party](third_party/VERSIONS.md). Package licensing information is specified in [pyproject.toml](pyproject.toml).

[Report an issue](https://github.com/qzwamg-web/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/issues).
