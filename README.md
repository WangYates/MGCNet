<h1 align="center">MGCNet</h1>

<h2 align="center">
  Multi-Granularity Collaborative Learning<br>
  for Detail-Preserving Camouflaged Object Detection
</h2>

<p align="center">
  Ye Wang, Sumin Shen, Yanteng Zhang<sup>*</sup>, Yueyuan Zheng,<br>
  Yuxiang Wei, Xin Liu, and Jagath C. Rajapakse<sup>*</sup>
</p>

<p align="center">
  <sup>*</sup> Corresponding authors
</p>

<p align="center">
  <strong>Accepted by IEEE Transactions on Multimedia (TMM)</strong>
</p>

<p align="center">
  <a href="https://doi.org/10.1109/TMM.2026.3755571"><img src="https://img.shields.io/badge/IEEE%20TMM-Accepted-00629B" alt="Accepted by IEEE TMM"></a>
  <img src="https://img.shields.io/badge/Task-Camouflaged%20Object%20Detection-287D64" alt="Camouflaged Object Detection">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-555555" alt="MIT License"></a>
</p>

<p align="center">
  <a href="https://doi.org/10.1109/TMM.2026.3755571">Paper</a> &middot;
  <a href="#overview">Overview</a> &middot;
  <a href="#method">Method</a> &middot;
  <a href="#code">Code</a> &middot;
  <a href="#citation">Citation</a>
</p>

---

## Overview

This repository provides the official implementation of **MGCNet: Multi-Granularity Collaborative Learning for Detail-Preserving Camouflaged Object Detection**.

Camouflaged objects often share appearance with their surroundings, making it difficult to recover both complete object regions and fine boundaries. **MGCNet** addresses this challenge through multi-granularity collaborative learning, combining selective global representations, adaptive cross-level fusion, and structured region-level reasoning.

> **Global context, cross-level collaboration, and region-aware detail preservation.**

## Method

| Component | Role |
| :--- | :--- |
| **Dynamic Sparse Attention Mechanism** | Suppresses redundant responses and emphasizes informative regions in high-level features. |
| **Adaptive Cross-level Feature Fusion Module** | Performs content-aware multi-scale aggregation to bridge semantic gaps across feature hierarchies. |
| **Region-Aware Graph Modeling Module** | Models long-range contextual dependencies and propagates region-level representations to refine boundaries and fine structures. |

The paper evaluates MGCNet on five COD benchmarks and further studies its generalization to salient object detection, polyp segmentation, and industrial defect detection.

## Code

**The training code is now available.**

| File | Description |
| :--- | :--- |
| [train.py](train.py) | Training entry point |
| [Model.py](Model.py) | Model implementation |
| [dataset.py](dataset.py) | Dataset loading |
| [loss.py](loss.py) | Loss functions |
| [test.py](test.py) | Prediction entry point |
| [eval.py](eval.py) | Evaluation entry point |

The released scripts retain local dataset and checkpoint paths. Update these paths for your environment before running; pretrained weights and datasets are not included in this repository.

## Citation

If you find this work useful, please cite:

```bibtex
@article{wang2026mgcnet,
  title   = {MGCNet: Multi-Granularity Collaborative Learning for
             Detail-Preserving Camouflaged Object Detection},
  author  = {Ye Wang and Sumin Shen and Yanteng Zhang and Yueyuan Zheng
             and Yuxiang Wei and Xin Liu and Jagath C. Rajapakse},
  journal = {IEEE Transactions on Multimedia},
  year    = {2026},
  doi     = {10.1109/TMM.2026.3755571}
}
```

## License

The code is distributed under the [MIT License](LICENSE).
