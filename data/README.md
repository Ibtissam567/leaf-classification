# Dataset

This directory is used to store the datasets required for the leaf classification experiments.

The original datasets used for this project are **not included in this repository**.

If you want to reproduce the experiments, you can use your own leaf image datasets, provided that they follow the directory structure described below.

## Expected Directory Structure

### 4-Class Dataset

The dataset must contain **4 classes**, with one directory for each class:

```text
data/
└── 4classes/
    └── Leaf/
        ├── class_1/
        │   ├── image1.jpg
        │   ├── image2.jpg
        │   └── ...
        │
        ├── class_2/
        │   ├── image1.jpg
        │   ├── image2.jpg
        │   └── ...
        │
        ├── class_3/
        │   ├── image1.jpg
        │   ├── image2.jpg
        │   └── ...
        │
        └── class_4/
            ├── image1.jpg
            ├── image2.jpg
            └── ...
```

Each subdirectory represents one class.

The number of images per class does not have to be identical to the original dataset. The important requirement is that the dataset contains **4 class directories**.

### 32-Class Dataset

The dataset must contain **32 classes**, with one directory for each class:

```text
data/
└── 32classes/
    └── Imagors/
        ├── class_1/
        │   ├── image1.jpg
        │   ├── image2.jpg
        │   └── ...
        │
        ├── class_2/
        │   ├── image1.jpg
        │   ├── image2.jpg
        │   └── ...
        │
        ├── ...
        │
        └── class_32/
            ├── image1.jpg
            ├── image2.jpg
            └── ...
```

Each subdirectory represents one class.

The number of images per class can vary depending on the dataset used.

## Image Requirements

The images should represent **tree leaves** and can be stored in common image formats such as:

* `.jpg`
* `.jpeg`
* `.png`

The Python scripts automatically resize the images to **175 × 175 pixels** during dataset loading.

The original images do not therefore need to have a resolution of 175 × 175 pixels.

## Dataset Used in This Project

For reference, the original experiments were conducted using:

* A **4-class dataset** containing 620 images.
* A **32-class dataset** containing 4,955 images.

These numbers describe the datasets used for the experiments in this project and are **not requirements** for reproducing the code.

## Important

Keras uses the directory structure to automatically assign class labels.

Therefore:

* Each class must have its own directory.
* All images belonging to the same class must be stored in the corresponding directory.
* The number of images can vary between classes.
* The dataset must contain the expected number of classes for the selected experiment.

The datasets are intentionally not included in the repository.

