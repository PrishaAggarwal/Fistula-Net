# FistulaNet: Deep Learning-Based MRI Analysis of Perianal Fistula

FistulaNet is an ongoing research project exploring the use of deep learning and medical image processing for MRI-based analysis of perianal fistulas.

The project aims to develop a pipeline that combines MRI preprocessing, fistula classification, quantitative feature extraction, and healing-time prediction to support research into perianal fistula diagnosis and treatment planning.

**Project Status:** Research in Progress

## Overview

Perianal fistulas can be challenging to analyze because their anatomical structures and trajectories vary across patients. MRI provides valuable information for evaluating these structures.

FistulaNet explores how medical image processing and deep learning can be used to analyze MRI data and investigate the potential for automated fistula classification and quantitative assessment.

The broader research objective is to connect MRI-derived features with clinical outcomes, including healing time.

## Research Objectives

* Develop a preprocessing pipeline for MRI data.
* Investigate deep learning approaches for four-class fistula classification.
* Generate patient-level predictions from multiple MRI slices.
* Explore quantitative MRI feature extraction.
* Investigate the relationship between imaging features and healing-time prediction.

These objectives represent the broader project direction; individual components are at different stages of development.

## Methodology

### 1. MRI Preprocessing

The preprocessing workflow developed for the hospital MRI dataset includes:

* DICOM-to-NIfTI conversion.
* Anisotropic diffusion denoising to reduce noise while preserving anatomical boundaries.
* Intensity clipping and normalization.
* Anatomy-aware MRI slice selection.
* Conversion of selected slices into standardized 2D images for classification.

### 2. Classification Dataset Preparation

A separate labelled dataset is used for developing and evaluating the four-class classification pipeline.

The documented preparation workflow includes:

* Image preprocessing and resizing.
* Case-level training and validation splitting.
* Data augmentation on training images.
* Class weighting to address class imbalance.

Case-level splitting is used to reduce the risk of information leakage between training and validation sets.

### 3. Deep Learning-Based Classification

Multiple CNN architectures have been investigated for classifying fistula types.

The experiments include transfer learning with pretrained architectures, including VGG-16, adapted to the four-class classification task.

### 4. Patient-Level Prediction

Rather than relying on a single MRI slice, the documented prediction pipeline aggregates classification scores across multiple selected slices to generate a patient-level prediction.

This approach is intended to make better use of the available imaging information.

### 5. Future Research Directions

The broader FistulaNet pipeline aims to investigate:

* MRI-based quantitative feature extraction.
* Fistula and abscess region analysis.
* Integration of imaging features with clinical information.
* Healing-time prediction using relevant quantitative features.

These components remain subject to ongoing implementation, evaluation, and research validation.

## Dataset

The project has involved two distinct data sources:

* **Hospital MRI dataset:** Clinical MRI data used for developing the preprocessing workflow and investigating its application to hospital imaging.
* **Labelled classification dataset:** A separate dataset used to develop and evaluate the four-class classification pipeline.

The hospital dataset does not have ground-truth fistula-type labels for direct classification evaluation. Clinical review and appropriate validation are therefore important before drawing conclusions about performance on this dataset.

Patient data and other restricted research materials are not distributed through this repository.

## Technology Stack

The project involves:

* Python
* Medical image preprocessing
* Deep learning and convolutional neural networks
* Transfer learning
* MRI data processing
* Image classification and prediction aggregation

Additional implementation details will be documented as the research progresses and their disclosure is approved.

## Research Status and Code Availability

FistulaNet is an ongoing research project, and the implementation and evaluation workflows are still being developed.

The complete research implementation is not being released as a public research release at this stage while the work and manuscript preparation are ongoing.

The repository is intended to provide an overview of the project's objectives and methodology. Public availability of implementation details may be updated as the research progresses and the necessary approvals are obtained.

## Disclaimer

FistulaNet is a research project and is not a clinically validated diagnostic system. Its outputs should not be used as a substitute for professional medical assessment or clinical decision-making.

## Acknowledgment

This work involves research into the application of deep learning and medical image processing to perianal fistula MRI analysis.
