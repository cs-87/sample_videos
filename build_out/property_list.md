I want you to write a very accurate Python project for analysing the robustness of image/video properties against camera capture.

Goal
====
Given

1. an original synthetic video
2. its corresponding camera captured video

extract a very large set of statistics that can later be used to determine which image properties survive camera capture best.

This project is NOT a watermarking project.

It is purely an analysis framework.

The videos represent the same content.
For now they are already perfectly aligned frame-by-frame.
Design the code so alignment can easily be added later.

-------------------------------------------------------
Project Requirements
-------------------------------------------------------


Code quality:
- modular
- object oriented where appropriate
- fully typed
- documented
- no notebook code
- no duplicated logic

Output:
JSON (human readable)

One JSON file per video pair.

The JSON should contain every statistic grouped by category.

-------------------------------------------------------
Input
-------------------------------------------------------

python analyze.py \
    --original original.mp4 \
    --captured captured.mp4 \
    --output result.json

-------------------------------------------------------
For every frame compute
-------------------------------------------------------

1. Pixel statistics

- mean
- median
- variance
- std
- rms
- min
- max
- dynamic range
- percentiles
- histogram
- histogram entropy
- histogram skewness
- histogram kurtosis
- local histogram stability

-------------------------------------------------------

2. Local patch statistics

Patch sizes

8
16
32
64
128

For every patch

- mean
- variance
- std
- entropy
- median
- MAD
- contrast
- dynamic range
- histogram
- energy

-------------------------------------------------------

3. Gradient

Compute

- Sobel
- Scharr
- Prewitt
- Roberts

For each compute

- magnitude
- orientation
- histogram
- variance
- edge density
- edge continuity
- edge orientation histogram
- edge strength histogram

-------------------------------------------------------

4. Second derivative

- Laplacian
- Laplacian variance
- Hessian
- Hessian eigenvalues
- curvature
- ridge response
- valley response

-------------------------------------------------------

5. FFT

Compute

- FFT magnitude
- FFT phase

Measure

- radial energy profile
- angular energy profile
- low frequency energy
- middle frequency energy
- high frequency energy
- power spectrum
- spectral centroid
- entropy
- flatness
- rolloff

-------------------------------------------------------

6. DCT

Block DCT

Store

- DC
- AC
- energy per coefficient
- variance per coefficient
- zigzag profile
- low frequency energy
- mid frequency energy
- high frequency energy
- histogram
- entropy

-------------------------------------------------------

7. DWT

Use wavelet db2.

Levels

1
2
3
4

For every level and every band

LL
LH
HL
HH

Compute

- mean
- variance
- energy
- entropy
- histogram
- skewness
- kurtosis
- correlation

-------------------------------------------------------

8. DWT followed by DCT

Use level-2 LL.

Apply block DCT.

Compute same statistics as DCT.

-------------------------------------------------------

9. Wavelet packet

For every node

- energy
- entropy
- variance
- correlation

-------------------------------------------------------

10. Texture

LBP

- histogram
- uniform
- rotation invariant

GLCM

- contrast
- correlation
- homogeneity
- ASM
- energy
- entropy
- dissimilarity

Haralick

All features

Gabor

- mean
- variance

Laws texture

Fractal dimension

LPQ

-------------------------------------------------------

11. Blur

- Laplacian variance
- Tenengrad
- Brenner
- SMD
- FFT blur
- edge width
- MTF estimate

-------------------------------------------------------

12. Noise

Estimate

- Gaussian variance
- Poisson
- Shot
- Read noise

Measure

- PSD
- variance
- SNR
- local noise

-------------------------------------------------------

13. Temporal

- frame mean stability
- frame variance stability
- temporal FFT
- motion magnitude
- motion direction
- optical flow consistency
- temporal entropy
- temporal gradients

-------------------------------------------------------

14. Saliency

Compute

- saliency map
- local importance
- attention map

-------------------------------------------------------

15. Alternative transforms

Compute

- Fourier Mellin
- Radon
- Log Polar
- Curvelet
- Contourlet
- Shearlet
- Steerable Pyramid

Store coefficient statistics.

-------------------------------------------------------

16. Robustness maps

For every pixel and every patch

Store maps for

- intensity
- gradient
- FFT
- DCT
- DWT
- texture
- blur
- noise

-------------------------------------------------------

Comparison

For every statistic compute similarity between original and captured.

Whenever meaningful compute

- absolute difference
- relative difference
- RMSE
- normalized RMSE
- Pearson correlation
- cosine similarity

Store both original values and captured values.

Do not rank anything.

This program is ONLY responsible for extracting statistics.

Design so new extractors can easily be plugged in.