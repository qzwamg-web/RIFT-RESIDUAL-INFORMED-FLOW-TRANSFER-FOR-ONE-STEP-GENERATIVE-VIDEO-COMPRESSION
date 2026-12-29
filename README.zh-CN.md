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
<sup>5</sup> Xiaohongshu (小红书)
</p>

<p align="center"><sub>† 通讯作者。</sub></p>

**残差信息引导的一步生成式视频压缩**

<p><b><a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/">项目主页</a> &nbsp; · &nbsp; <a href="https://arxiv.org/abs/2611.01791">早期预印本</a> &nbsp; · &nbsp; <a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/#video">视频对比</a> &nbsp; · &nbsp; <a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/#results">实验数据</a> &nbsp; · &nbsp; <a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/">交互对比</a></b></p>

[English](README.md) | **简体中文**

</div>

## 方法概览

RIFT 将预训练视频流模型迁移到实际压缩残差。相近的解码 latent 在不同 QP 下仍可能需要不同方向的修复。RIFT 用码流侧可见的证据，在每个 GOP 的一次 DiT 前向中形成时空修复提议。

- QP 查表用于时间嵌入。码率 token 与池化 latent token 用于 cross-attention。
- 时序可靠度调节 self-attention，局部 latent 调制在 patch embedding 前注入。
- DiT 给出初始方向与幅度。RGI 根据多尺度误差和局部 full-band RMS 细调方向、校准增益，再由冻结的 VAE 解码器重建。

![RIFT 架构](docs/project/figure1.png)

<details><summary>RGI 模块细节</summary>

![RGI 模块细节](docs/project/figure2.png)

</details>

[架构与四条条件路径](docs/FRAMEWORK.md) · [区域量化](docs/CODEC_QUANTIZATION.md)

## 交互对比

**[打开可拖动对比页 →](https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/)**

点击下方任意样例，即可拖动两条分割线查看**原图 / GLC / RIFT**。支持切换 **GLC / RIFT** 双图对比、查看全帧或相同位置的细节裁剪，以及打开无损 1080p 图片。鼠标、手机触摸和键盘均可操作。README 内为静态预览，实际拖动控件运行在链接的 GitHub Pages 页面中。

<table>
<tr>
<td width="50%" align="center">
<a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/#bosphorus"><img src="assets/comparison_bosphorus.png" width="560" alt="Bosphorus: Original, GLC, RIFT"></a><br>
<strong>Bosphorus</strong> · UVG · Frame 66<br>
<sub>Original / GLC / RIFT · 点击打开拖动对比</sub>
</td>
<td width="50%" align="center">
<a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/#mcl12"><img src="assets/comparison_mcl12.png" width="560" alt="City skyline: Original, GLC, RIFT"></a><br>
<strong>City skyline</strong> · MCL-JCV · Frame 41<br>
<sub>Original / GLC / RIFT · 点击打开拖动对比</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
<a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/#mcl03"><img src="assets/comparison_mcl03.png" width="560" alt="Gilded interior: Original, GLC, RIFT"></a><br>
<strong>Gilded interior</strong> · MCL-JCV · Frame 89<br>
<sub>Original / GLC / RIFT · 点击打开拖动对比</sub>
</td>
<td width="50%" align="center">
<a href="https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/#bqterrace"><img src="assets/comparison_bqterrace.png" width="560" alt="BQTerrace: Original, GLC, RIFT"></a><br>
<strong>BQTerrace</strong> · HEVC-B · Frame 0<br>
<sub>Original / GLC / RIFT · 点击打开拖动对比</sub>
</td>
</tr>
</table>

四组样例展示相同帧、相同区域的重建效果。各方法使用自身最低码率点；GLC 标注熵估计码率，RIFT 标注真实 rANS payload 码率。[来源、帧号与裁剪记录](docs/comparisons/PROVENANCE.json)。

<details>
<summary><strong>原始论文对比面板</strong></summary>

![UVG Bosphorus 与 HEVC-B BQTerrace 原始对比图](assets/qualitative.png)

图中标注序列 bpp 和展示帧 LPIPS。各方法使用自身最低码率点；星号码率为熵估计值。[素材来源与哈希](assets/PROVENANCE.json)。

</details>

## 可视化结果

[查看论文图表与视频](https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/rebuttal/) · [码率与画质曲线](https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/rebuttal/#rd) · [八方法对比](https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/rebuttal/#stills)

[![当前 1080p 感知码率–失真曲线](docs/rebuttal/media/rd-perceptual-1080p.png)](https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/rebuttal/#rd)

## 实验结果

下表列出当前论文 QP63 的示例点，1080p 与放缩后 720p 采用各自的实验协议。[数据和来源](docs/benchmarks/README.md) · [测试口径](docs/TESTING.md)

| 分辨率 | 数据集 | 视频数 | bpp | PSNR ↑ | LPIPS-VGG ↓ | DISTS ↓ | Patch FID ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p | HEVC-B | 5 | 0.006247 | 26.1360 | 0.3042 | 0.0725 | 26.9219 |
| 1080p | UVG | 7 | 0.005329 | 28.9444 | 0.2734 | 0.0792 | 25.9373 |
| 1080p | MCL-JCV | 30 | 0.005415 | 28.0211 | 0.2946 | 0.0932 | 15.2820 |
| 720p | HEVC-B | 5 | 0.007078 | 25.4002 | 0.2714 | 0.0702 | 34.2786 |
| 720p | UVG | 7 | 0.005981 | 27.9999 | 0.2492 | 0.0766 | 29.2159 |
| 720p | MCL-JCV | 30 | 0.006243 | 27.3362 | 0.2672 | 0.0875 | 19.7422 |

1080p 空间曲线对应原始画面大小。720p 曲线对源视频先做双三次抗混叠放缩。1080p 时序对比在 1888×1080 共同视野中计算 95 对邻帧，包含 GOP 边界。

## 快速开始

### 1. 安装

```bash
git clone https://github.com/qzwamg-web/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION.git
cd RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION
conda create -n rift python=3.10 -y
conda activate rift
# 先安装与本机 CUDA 匹配的 PyTorch / torchvision。
python -m pip install -e ".[metrics]"
python -m pip install pybind11 ninja einops easydict safetensors \
  diffusers transformers tokenizers ftfy opencv-python-headless \
  torchmetrics torch-fidelity scipy av
(cd third_party/DCVC/src/cpp && python setup.py build_ext --inplace)
python scripts/final.py --help
```

`requirements-lock.txt` 是原研究环境的版本快照，含 CUDA 相关包；需要按硬件选择对应的 PyTorch 安装包。[安装说明](docs/INSTALL.md)。

### 2. 准备模型与数据

训练和推理需要 RIFT checkpoint、预训练骨干、VAE、codec 初始化权重及数据索引。**权重未包含在仓库中，目前尚无公开下载链接。** 所需组件见[资源说明](docs/ASSETS.md)。

```bash
export RAQVC_ARTIFACTS=/path/to/resources
# 按所提供模型与数据资源包的目录结构放置文件。
# 在 configs/codec.yaml 中配置 codec 权重路径。
# 评测清单中的视频路径相对于仓库目录。
ln -s /path/to/video_datasets data
python scripts/final.py preflight
```

checkpoint 包含训练后的 codec、条件适配、恢复模块和 LoRA 参数，并依赖匹配的骨干及 VAE 权重。

### 3. 训练与测试

```bash
# 单卡真实 512/T7 smoke，覆盖保存与重载。
python scripts/final.py smoke --devices 0 --output outputs/smoke

# 对 RIFT 进行联合微调；batch 是每卡 batch。
python scripts/final.py train --devices 0,1,2,3,4,5 \
  --steps 512 --batch 1 --evaluate-after \
  --output outputs/joint

# 保留原训练参数，恢复此框架生成的断点。
python scripts/final.py resume --devices 0,1,2,3,4,5 \
  --steps 512 --batch 1 --evaluate-after \
  --output outputs/joint

# 可恢复的 42 视频评测；独立计时。
python scripts/final.py evaluate --devices 0 --resolutions 720 1080 --output outputs/evaluation
python scripts/final.py speed --devices 0 --output outputs/speed
```

512 像素的参考训练配置需要约 **75 GiB** 显存。建议先运行 smoke，再确定 batch。上述命令用于基于已有 checkpoint 的微调；训练配置见[训练说明](docs/TRAINING.md)。

无连接头消融使用 `scripts/train_headless.py` 和 `scripts/evaluate_headless.py` 独立加载。

## 文档

| 内容 | 入口 |
|---|---|
| 安装 | [INSTALL.md](docs/INSTALL.md) |
| 模型、数据与路径 | [ASSETS.md](docs/ASSETS.md) |
| 架构与恢复端 | [FRAMEWORK.md](docs/FRAMEWORK.md) |
| 训练课程与学习率 | [TRAINING.md](docs/TRAINING.md) |
| 视频及指标协议 | [TESTING.md](docs/TESTING.md) |
| 可拖动对比页 | [在线查看](https://qzwamg-web.github.io/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/comparisons/) · [页面源码](docs/comparisons/README.md) |
| 图表与结果来源 | [benchmarks/README.md](docs/benchmarks/README.md) |
| 第三方来源 | [VERSIONS.md](third_party/VERSIONS.md) |

## 引用

如果本项目对您的研究有帮助，请引用：

```bibtex
@misc{wang2026rift,
  title = {RIFT: Residual-Informed Flow Transfer for One-Step Generative Video Compression},
  author = {Qizhe Wang and Jiaye Fu and Feng Ye and Qi Mao and Falei Luo and Chuanmin Jia and Siwei Ma and Jiaqi Zhang},
  year = {2026},
  note = {Project repository},
  url = {https://github.com/qzwamg-web/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION}
}
```

此条目用于引用本项目。引用早期预印本时，请使用 [arXiv 页面](https://arxiv.org/abs/2611.01791)上的作者名单。代码问题请提交 [GitHub Issue](https://github.com/qzwamg-web/RIFT-RESIDUAL-INFORMED-FLOW-TRANSFER-FOR-ONE-STEP-GENERATIVE-VIDEO-COMPRESSION/issues)。

## 致谢与许可

RIFT 使用 DCVC 和 Wan2.2 的部分组件；相应许可证和声明见 [third_party](third_party/VERSIONS.md)。项目许可信息见 [pyproject.toml](pyproject.toml)。
