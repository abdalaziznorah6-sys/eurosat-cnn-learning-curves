# How Much Data Does a CNN Need?

**A learning-curve and data-augmentation study on EuroSAT satellite images**

*CSC 462 Machine Learning, King Saud University, Fall 2026*

## Overview

Does more training data always make a CNN better, and does data augmentation help most when data is scarce?

We trained a CNN from scratch on the **EuroSAT RGB** dataset (27,000 satellite images, 10 land-use classes). We varied the training set from 5% to 100% of the data and compared training with and without augmentation. That gave **30 controlled runs**: 5 sizes × 2 conditions × 3 seeds.

## Key results

| Metric | Without augmentation | With augmentation |
|---|---|---|
| Validation error at 5% (810 images) | 22.84% | 23.15% |
| Validation error at 100% (16,200 images) | 5.15% ± 0.66 | 5.28% ± 0.89 |
| **Test accuracy** (5,400 held-out images) | **95.78%** | 94.83% |

- **More data helped a lot.** Validation error dropped by about 17.7 points from 810 to 16,200 images, but the gains are flattening.
- **Our prediction was close.** A power-law fit, `error(m) = a·m^(-b) + c`, used only the 5–50% runs. It predicted the 100% error to within **0.16 points** (A) and **0.04 points** (B), and both results fell inside the bootstrap ranges.
- **Augmentation did not help, which contradicts our hypothesis.** Flips and 90° rotations clearly helped only at 10%. One likely reason is that overhead satellite images have no natural orientation, so the dataset already covers many orientations.
- **The next step is a bigger model.** At full data, the remaining error leans towards bias, so more model capacity should help more than more of the same data.

## Model

This is a VGG-style CNN trained from random weights, with no pretraining.

- Input: 64 × 64 × 3
- 3 convolutional blocks with 32, 64 and 128 filters. Each block has two 3×3 convolutions, each followed by BatchNorm and ReLU, then 2×2 max pooling.
- Global average pooling → Dense(128) → Dropout(0.3) → Softmax(10)
- **305,706 trainable parameters**
- Adam (lr = 0.001), batch size 64, up to 50 epochs, and early stopping on validation loss

## Experimental design

- **Nested, stratified subsets** of 5%, 10%, 25% and 50%, plus the full set. Each larger subset only adds images, so differences come from the amount of data, not from which images were drawn.
- **One fixed validation set** for all runs, so the results can be compared directly.
- **3 seeds per configuration.** Results are reported as mean ± SD.
- The **test set was used only once**, for final evaluation.

### Debugging Batch Normalization on small datasets

On small subsets, validation accuracy was far below training accuracy. We traced this to BatchNorm moving statistics updating too slowly when there are only 13 batches per epoch. To fix it we:

1. Set BN momentum to 0.9
2. Added a 10-epoch warm-up before early stopping can trigger
3. Added a BN calibration step after training, using training data only

These fixes raised validation accuracy in our test from **61% to about 71%**.

## Error analysis

The most common confusion was **Herbaceous Vegetation → Permanent Crop**, likely because the two have similar colours and textures. **River → Highway** errors also appeared, likely because both look like linear shapes. The low 64×64 resolution likely adds to these errors.

## Skills demonstrated

- Designing controlled ML experiments: fixed seeds, stratified nested subsets, repeated runs
- Building and training CNNs in TensorFlow/Keras
- Diagnosing training problems such as BatchNorm statistics
- Analysing bias and variance with learning curves
- Fitting a power law and estimating uncertainty with the bootstrap
- Reporting results honestly, including a hypothesis that was not supported

## Limitations and future work

- Only one dataset, one model and 3 seeds. GPU non-determinism causes differences of up to about 3 points between runs.
- Planned next steps: more seeds with deterministic training, an equal training budget across sizes, a higher-capacity model, and appearance-based augmentations such as brightness, contrast and crops.

## Repository contents

| File | Description |
|---|---|
| `EuroSAT.ipynb` | Full experiment code (Google Colab) |
| `462_CNN_Report.pdf` | Final report |
| `CNN_presentation.pptx` | Project presentation |

## Team

Rahaf Alowini · Sarah Almohareb · Norah AlRashidi · Layan Almalki

## References

1. P. Helber et al., "EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification," *IEEE JSTARS*, 2019.
2. K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," *ICLR*, 2015.
3. J. Hestness et al., "Deep learning scaling is predictable, empirically," arXiv:1712.00409, 2017.
4. X. Yu et al., "Deep learning in remote sensing scene classification: A data augmentation enhanced CNN framework," *GIScience & Remote Sensing*, 2017.

Dataset: [EuroSAT RGB on Hugging Face](https://huggingface.co/datasets/timm/eurosat-rgb)
