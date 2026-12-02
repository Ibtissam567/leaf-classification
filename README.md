#  Leaf Classification with Convolutional Neural Networks

**Author:** Ibtissam EDDADSI — ENSEM Nancy, Digital Systems Engineering (Autonomous Systems track)

Academic project carried out during the second year of the engineering
program at ENSEM, focusing on image classification using Convolutional
Neural Networks (CNNs).

##  Project Overview

The objective of this project is to design and evaluate CNN architectures
for classifying images of tree leaves.

Two classification problems were investigated:

- **4-class classification** — 620 images
- **32-class classification** — 4,955 images

The main objective was to achieve a test accuracy above 75%.

##  Approach

The images were resized to 175 × 175 pixels and normalized between 0 and 1.

The dataset was divided into:

- 70% training
- 20% validation
- 10% test

Several CNN architectures were progressively tested, increasing the
network depth and number of filters. Dropout regularization was also
introduced to reduce overfitting.

##  Results

| Model | Classes | Test Accuracy | Training Time |
|---|---:|---:|---:|
| Simple CNN | 4 | **96.8%** | 24.05 s |
| Architecture 1 | 32 | **81.2%** | 222.41 s |
| Architecture 2 | 32 | **90.1%** | 294.93 s |
| Architecture 3 + Dropout | 32 | **91.5%** | 313.67 s |

The final architecture achieved **91.5% test accuracy** on the
32-class classification problem, significantly exceeding the target
accuracy of 75%.

## Final CNN Architecture

The final model uses:

Conv2D(20) → MaxPooling →  
Conv2D(30) → MaxPooling →  
Conv2D(40) → MaxPooling →  
Conv2D(60) → MaxPooling →  
Flatten → Dense(128) → Dropout(0.42) → Dense(32)

## Usage

Before running the scripts, place the datasets in the `data/` directory according to the structure described in [`data/README.md`](data/README.md).

## Project Structure

```text
leaf-classification/
│
├── .gitignore
├── README.md
├── requirements.txt
│
├── src/
│   ├── Code4Classes.py
│   └── Code32Classes.py
│
├── report/
│   ├── rapport.pdf
│   └── latex/
│       ├── rapport.tex
│       └── figures/
│
└── data/
    └── README.md
```
## Report

The complete academic report describing the methodology, CNN architectures, experiments and results is available here:

[Academic Project Report (PDF)](report/rapport.pdf) — LaTeX sources in [`report/latex/`](report/latex/) (compile with `xelatex rapport.tex`).

