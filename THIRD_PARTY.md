# Source Provenance and Third-Party Notices

This repository contains the unified training and 4-step inference implementation for **VDOT** (CVPR 2026) and **VDOT++** (`arXiv:2610.03221`), integrating components from several upstream open-source projects:

- **`vdotpp/backends/t2v`**: T2V and I2V distillation backend adapted from [Wan2.1](https://github.com/Wan-Video/Wan2.1) (Apache-2.0) and [Self-Forcing](https://github.com/guandeh17/Self-Forcing) (Apache-2.0). Original copyright headers are retained.
- **`vdotpp/backends/vace`**: Condition-based multi-task distillation backend adapted from [VACE](https://github.com/ali-vilab/VACE) and Self-Forcing. The upstream VACE license notice (CC BY-NC-SA 4.0) is preserved at [`vdotpp/backends/vace/LICENSE.md`](vdotpp/backends/vace/LICENSE.md).
- **`vdotpp/third_party/wan21`**: Standalone inference runtime adapted from [Wan2.1](https://github.com/Wan-Video/Wan2.1) (base revision `9737cba9c1c3c4d04b33fcad41c111989865d315`). Its Apache-2.0 license text is preserved at [`vdotpp/third_party/wan21/LICENSE.txt`](vdotpp/third_party/wan21/LICENSE.txt).

Model weights and external datasets are subject to their respective upstream licenses and terms of use. In particular, redistribution or commercial use of components derived from VACE must comply with CC BY-NC-SA 4.0.
