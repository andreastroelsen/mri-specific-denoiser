# Boosting MRI denoising beyond general-purpose image denoisers with MR-specific training

Code and weights for the six denoisers from our ISMRM 2027 abstract *Boosting MRI denoising beyond general-purpose
image denoisers with MR-specific training*.

All six are the same network trained with the same recipe; they differ only in their training data:

| Model | Trained on |
|---|---|
| P | photographs (LSDIR + COCO, grey) with simulated noise |
| S | real scans (M4Raw train split), self-supervised (Recorrupted-to-Recorrupted, R2R) |
| PS | photographs with a simulated MR phase, and 70% of the steps R2R on the scans |
| PC | colour photographs as three contrasts of one scene: the input and two guides |
| SC | the scans with the same slice in the two other M4Raw contrasts as guides, R2R |
| PSC | PC's photographs with a simulated MR phase, and 70% of the steps SC's scans |

## Install

```bash
git clone https://github.com/andreastroelsen/mri-specific-denoiser.git
cd mri-specific-denoiser
pip install -r requirements.txt
mkdir -p weights
for m in P S PS PC SC PSC; do
  curl -L -o weights/$m-model.pt \
    https://github.com/andreastroelsen/mri-specific-denoiser/releases/download/v1.0/$m-model.pt
done
```

## Use

The models denoise the matched-filter combined complex image of a slice in SNR units (noise std 1 in the real and
in the imaginary part). `mrdenoiser.coils` makes it from the coil images of a fully sampled scan:

```python
import numpy as np
from mrdenoiser import Denoiser, coils, guides

# coil images of one scan: (slices, coils, H, W) complex
psi = coils.estimate_psi(coil_images)            # one noise covariance per scan, from the air around the object
d = Denoiser("weights/PS-model.pt")
for s in range(len(coil_images)):
    m = coils.combine(coil_images[s], psi)       # m["x"]: complex image, SNR units; m["gain"]: back to RSS scale
    y = d(m["x"])                                # denoised complex image
    image = np.abs(y) * m["gain"]                # denoised magnitude on the root-sum-of-squares scale
```

PC, SC and PSC also take the same slice in two other contrasts of the session, each combined with its own scan's
noise covariance (order: T1 -> T2, FLAIR; T2 -> T1, FLAIR; FLAIR -> T1, T2; None for a missing one):

```python
y = d(x, guides=[guides.prepare(x, x_a), guides.prepare(x, x_b)])
```

For M4Raw files, `mrdenoiser.m4raw.coil_images(path)` gives the coil images from the measured k-space columns.

## Train

Download LSDIR (train set), COCO 2017 train and M4Raw (multicoil train split), and the phase model weights
(`phase_model.pt` in the release), then build the training data into one folder and train:

```bash
python scripts/build_photo_banks.py colour --lsdir LSDIR/train --out DATA
python scripts/build_photo_banks.py grey --lsdir LSDIR/train --coco COCO/train2017 --out DATA
python scripts/build_m4raw_banks.py --m4raw M4Raw/multicoil_train --out DATA
python scripts/build_phase_bank.py --bank DATA/lsdir_grey.npy   --weights phase_model.pt --out DATA/phase_lsdir_grey.npy   --seed 0
python scripts/build_phase_bank.py --bank DATA/coco_grey.npy    --weights phase_model.pt --out DATA/phase_coco_grey.npy    --seed 1
python scripts/build_phase_bank.py --bank DATA/lsdir_colour.npy --weights phase_model.pt --out DATA/phase_lsdir_colour.npy --seed 1

python -m mrdenoiser.train.train --model PSC --data DATA --out runs/PSC
```

Each model trains for 80,000 steps (about 11 hours on one H100) and writes `runs/<model>/model.pt`, which
`Denoiser` reads. The phase banks are only needed for PS and PSC.

## Data

The models were trained on M4Raw [1], LSDIR [2] and COCO [3] images; the phase model on M4Raw [1] and fastMRI [4, 5, 6].

Data used in the preparation of the phase model were obtained from the NYU fastMRI Initiative database
(fastmri.med.nyu.edu) [4, 5]. As such, NYU fastMRI investigators provided data but did not participate in analysis or
writing of this work. A listing of NYU fastMRI investigators, subject to updates, can be found at: fastmri.med.nyu.edu.
The primary goal of fastMRI is to test whether machine learning can aid in the reconstruction of medical images.

1. Lyu, M., Mei, L., Huang, S. et al. M4Raw: A multi-contrast, multi-repetition, multi-channel MRI k-space dataset for
   low-field MRI research. Sci Data 10, 264 (2023). https://doi.org/10.1038/s41597-023-02181-4
2. Li, Y., Zhang, K., Liang, J., Cao, J., Liu, C., Gong, R., Zhang, Y., Tang, H., Liu, Y., Demandolx, D., Ranjan, R.,
   Timofte, R., Van Gool, L. LSDIR: A large scale dataset for image restoration. Proceedings of the IEEE/CVF Conference
   on Computer Vision and Pattern Recognition, 1775-1787 (2023).
3. Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., Zitnick, C. L. Microsoft COCO:
   Common Objects in Context. ECCV 2014, 740-755. https://arxiv.org/abs/1405.0312
4. Knoll F, Zbontar J, Sriram A, et al. fastMRI: A Publicly Available Raw k-Space and DICOM Dataset of Knee Images for
   Accelerated MR Image Reconstruction Using Machine Learning. Radiol Artif Intell. 2020 Jan 29;2(1):e190007.
   doi: 10.1148/ryai.2020190007
5. Zbontar J, Knoll F, Sriram A, et al. fastMRI: An Open Dataset and Benchmarks for Accelerated MRI.
   https://arxiv.org/abs/1811.08839 (2018).
6. Tibrewala R, Dutt T, Tong A, Ginocchio L, Lattanzi R, et al. FastMRI Prostate: A public, biparametric MRI dataset to
   advance machine learning for prostate cancer imaging. Sci Data. 2024 Apr 20;11(1):404.
   doi: 10.1038/s41597-024-03252-w
