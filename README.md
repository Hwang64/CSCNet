# CSCNet: Contextual Style Coherence Network for X-Ray Prohibited Item Image Synthesis

This repository provides the official implementation of **CSCNet**, a deep learning framework designed for synthesizing high-quality X-ray images of prohibited items. CSCNet addresses the challenges of style inconsistency and boundary artifacts common in traditional Threat Image Projection (TIP).

## 🌟 Key Features
- **Style Fusion Module (SFM):** Aligns the style of foreground prohibited items with diverse background baggage using Gram matrix-based statistics and SVD weighting.
- **Mask Partial Convolution (MPConv):** Eliminates boundary artifacts and improves contextual coherence at the edges of inserted objects.
- **High Efficiency:** Optimized architecture achieving ~45 FPS inference speed on a single GPU.
- **Unsupervised Pipeline:** Trained using an adversarial pipeline with "Fake Ground Truth" guidance, requiring no paired real-world data.

---

## 📁 Project Structure
```text
cscnet/
├── configs/          # Configuration files (YAML)
├── models/           # Generator, Discriminator, SFM, MPConv
├── losses/           # GAN loss, TV Regularization
├── data/             # Dataset loaders and Affine Augmentation
├── engine/           # Trainer and Evaluator logic
├── utils/            # Metrics (FID, PSNR, SSIM) and Loggers
├── train.py          # Main entry point for training
└── test.py           # Inference script
