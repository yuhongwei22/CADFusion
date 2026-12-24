<div align="center">

# Recovering Degradations with Generative Models: A Consistency-Aware Distillation Network for Infrared and Visible Image Fusion

Hongwei Yu<sup>1,2,\*</sup>, Daoqing Zha<sup>2,\*</sup>, Jiawei Li<sup>2,†</sup>, Yudong Zhang<sup>3</sup>, Xiaowen Zhang<sup>2</sup>, Yancheng Bai<sup>1,†,‡</sup>, Lei Sun<sup>1</sup>

<sup>1</sup>Amap, Alibaba Group &nbsp; <sup>2</sup>University of Science and Technology Beijing &nbsp; <sup>3</sup>Ling Team, Ant Group

<sup>\*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding authors &nbsp; <sup>‡</sup>Project lead

[![AAAI 2027 Oral](https://img.shields.io/badge/AAAI%202027-Oral-8A2BE2)](https://aaai.org/conference/aaai/aaai-27/)
[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.14148)
[![PDF](https://img.shields.io/badge/PDF-with%20supplementary-red)](AAAI27_CADFusion.pdf)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-ffcc4d)](https://huggingface.co/EchoSerein/CADFusion)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

[🛠️ Installation](#️-installation) • [🤗 Weights](#-pretrained-weights) • [🚀 Inference](#-inference) • [📊 Results](#-results) • [📝 Citation](#-citation)

</div>

This is the official inference code of **CADFusion**.

## 📖 Overview

CADFusion fuses infrared and visible images captured under degradations such as blur, haze, rain, noise
and stripes. It treats degraded fusion as conditional generation: during training, a large image-editing
model guides a lightweight student network through distillation, and both share the same target to reduce
content drift. An efficient-aggregation block (EAB) merges the tokens of the two modalities at low cost.
Only the student network is needed at inference.

![Framework of CADFusion](assets/framework.png)

<details>
<summary>Abstract</summary>

Infrared and visible image fusion (IVIF) is capable of providing high-quality fusion results for real-world complex environments. Current approaches further develop dedicated strategies for more challenging degradation scenarios. However, they typically introduce priors of particular degradation to guide restoration, thereby limiting the ability to produce robust fusion results under different degradations. Generative models can alleviate this dependence by learning scene distributions, but unconstrained generation may introduce content inconsistent with source images. To handle these issues, we propose a consistency-aware distillation network with generative models for the degraded IVIF task, termed CADFusion. The central insight of our approach lies in exploiting generative capabilities to learn latent distributions for achieving fusion images. We establish this generation–fusion paradigm by formulating a distillation pipeline. Multimodal generative models provide image-conditioned guidance during distillation, which helps reduce content drift while enriching the details of fused images. Furthermore, the efficient-aggregation block (EAB) can capture salient fusion tokens with low cost. Extensive experiments under various degradations on two datasets demonstrate that our method produces visually appealing fused images and exhibits favorable performance on down-stream tasks.

</details>

## 🛠️ Installation

```bash
conda create -n cadfusion python=3.10 -y
conda activate cadfusion
pip install -r requirements.txt
```

## 🤗 Pretrained Weights

| Model | Resolution (H x W) | Download | Local path |
| --- | --- | --- | --- |
| CADFusion (MSRS) | 480 x 640 | [cadfusion_msrs.bin](https://huggingface.co/EchoSerein/CADFusion/resolve/main/cadfusion_msrs.bin) | `checkpoints/cadfusion_msrs.bin` |
| CADFusion (M3FD) | 768 x 1024 | [cadfusion_m3fd.bin](https://huggingface.co/EchoSerein/CADFusion/resolve/main/cadfusion_m3fd.bin) | `checkpoints/cadfusion_m3fd.bin` |

The VAE and Qwen2.5-VL encoder come from [Qwen/Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit)
and are downloaded on the first run. To use a local copy, pass its folder with `--base_model`.

## 🚀 Inference

A single image pair:

```bash
python infer.py \
    --vis path/to/vis.png --ir path/to/ir.png --output results \
    --checkpoint checkpoints/cadfusion_msrs.bin \
    --prompt_vis "Original output; Remove the haze degradation;" \
    --prompt_ir "Original output; Remove the stripe noise degradation;"
```

Two folders whose images have the same file names:

```bash
python infer.py \
    --vis path/to/vis --ir path/to/ir --output results \
    --checkpoint checkpoints/cadfusion_m3fd.bin --height 768 --width 1024 \
    --prompt_vis "Original output; Remove the haze degradation;" \
    --prompt_ir "Original output; Remove the noise degradation;"
```

The prompts name the degradation in each image: `blur4`, `haze`, `rain` or `noise` for visible images,
`noise` or `stripe noise` for infrared images. Two can be combined, for example
`"Original output; Remove the haze degradation; Remove the rain degradation;"`. The default,
`"Original output;"`, names none. Sampling uses 30 steps by default (`--steps`); set `--seed` for
repeatable results.

## 📊 Results

![Qualitative comparison](assets/fusion.png)

## 📝 Citation

```bibtex
@inproceedings{yu2027cadfusion,
  title     = {Recovering Degradations with Generative Models: A Consistency-Aware Distillation Network for Infrared and Visible Image Fusion},
  author    = {Yu, Hongwei and Zha, Daoqing and Li, Jiawei and Zhang, Yudong and Zhang, Xiaowen and Bai, Yancheng and Sun, Lei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 🙏 Acknowledgements

This project builds on [X2Edit](https://github.com/OPPO-Mente-Lab/X2Edit),
[Qwen-Image](https://github.com/QwenLM/Qwen-Image) and
[diffusers](https://github.com/huggingface/diffusers). We thank the authors for their work.

## 📄 License

Released under the [Apache License 2.0](LICENSE).
