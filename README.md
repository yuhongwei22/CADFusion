# CADFusion

## Recovering Degradations with Generative Models: A Consistency-Aware Distillation Network for Infrared and Visible Image Fusion

**Hongwei Yu\*, Daoqing Zha\*, Jiawei Li, Yudong Zhang, Xiaowen Zhang, Yancheng Bai, Lei Sun**  
\* Equal contribution.

**Amap, Alibaba Group · University of Science and Technology Beijing · Ling Team, Ant Group**

[**Read the paper (PDF)**](./AAAI27_CADFusion.pdf) · [**Download PDF**](../../raw/refs/heads/main/AAAI27_CADFusion.pdf)

CADFusion uses a consistency-aware generative distillation pipeline to fuse infrared and visible images under diverse degradation conditions, preserving scene content while recovering useful details.

## Abstract

Infrared and visible image fusion (IVIF) is capable of providing high-quality fusion results for real-world complex environments. Current approaches further develop dedicated strategies for more challenging degradation scenarios. However, they typically introduce priors of particular degradation to guide restoration, thereby limiting the ability to produce robust fusion results under different degradations. Generative models can alleviate this dependence by learning scene distributions, but unconstrained generation may introduce content inconsistent with source images. To handle these issues, we propose a consistency-aware distillation network with generative models for the degraded IVIF task, termed CADFusion. The central insight of our approach lies in exploiting generative capabilities to learn latent distributions for achieving fusion images. We establish this generation–fusion paradigm by formulating a distillation pipeline. Multimodal generative models provide image-conditioned guidance during distillation, which helps reduce content drift while enriching the details of fused images. Furthermore, the efficient-aggregation block (EAB) can capture salient fusion tokens with low cost. Extensive experiments under various degradations on two datasets demonstrate that our method produces visually appealing fused images and exhibits favorable performance on down-stream tasks.

## Repository contents

- [Paper](./AAAI27_CADFusion.pdf): full paper, including supplementary material.
- This repository currently hosts the paper. Source code and model weights are not included.
