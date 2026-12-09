# RSNA Knee Radiology Pipeline 

## Introduction

This project is an ML pipeline for classifying radiology images for the 2026 RSNA radiology competition (Knee Abnormality Detection).

## Data Overview

The task was to build a model which, given several radiology series, is able to identify which of 12 abnormalities a patient has.

The competition dataset consisted of 4,407 training studies knee MRI studies each consisting of ~100 patients including
a free-text written report and up to 6 different types of scans (by direction and fat sensitive or not) for a total of 570 GB. 
Of these studies, only 58 have radiologist binary labels for all 12 abnormalities (we call these "gold").

About half the studies contained labels on whether it was the patients left or right knees, and most had fewer than 6 full scans
(some had more, but most lacked non-fluid sensitive)

## Cleaning + Preprocessing


### Cleaning

A unique part of this challenge was the lack of binary labels on each of the training studies provided.

This task is of course well-suited for LLMs and similar large NLPs. Multiple techniques were tried, ranging from fine-tuning a decision 
model to running a small swarm of Qwens to check each other's work, but none of them beat naively having frontier models label the data.
A swarm of Claude Haiku 5.5 models on medium effort were able to attain an 89.7% accuracy on the gold studies, and were then used to
label the rest of the unlabled data. 

### Preprocessing

The preprocessing of the series consisted of three steps: normalization, flipping, and (for each slice individually) cropping.

The pixel mappings in each series were normalized to reflect their relative brightness from the 99th percentile the brightest pixel, 
rather than the raw values.

Since the datasets consisted of both left and right knees, it is necessary that one side was flipped such that the model doesn't need
to learn two different orientations. For this, a simple vision classification model was trained on the ~2,000 studies that had the 
side labeled, and was able to achieve ~99.7% accuracy.

Lastly, whitespace was cropped out, and the images were resized to 384 x 384 for the core pipeline.

## Model Architecture

Once the images have been cropped and flipped (and for training data have the affine rotations applied) and the series trimmed, 
the pipeline follows a relatively simple pattern. 

Every slice (regardless of its series) is vectorized into a 768-dimensional vector. Each series then has a learned bidirectional
pass on a shared LSTM model which shrinks the vectors into 512 dimensions. Then an attention-weighted average is taken of all the
vectors in each sequence, and all 6 512-dimensional vectors are concatenated together before going through a single linear layer
and a sigmoidal activation. 

In the cases where an entire series is missing, a learned placeholder vector is concatenated in place of the feature vector.

![model image](media/model_diagram.png)

### Training

The final training was done in two stages: first the vision model was fine-tuned directly on each slice using a temporary linear head
which took only a single feature vector and a series-type embedding (such that the head knew what type of scan it was looking at). After 
the fine-tuning, each image was vectorized and the rest of the pipeline was trained using 5 folds (each containing equal parts of
the gold studies).

## Results

The final model scores 0.924 on the public test set and 0.914 on the private set on Kaggle, and 0.90 on the 58 gold studies. Lateral OA, 
PF OA and Synovitis each score significantly lower in accuracy (~0.75) than the rest of the labels (all >0.92).

## Comparisons + Conclusions

The biggest gap between this model and the winners' was in almost every case the accuracy of the NLP labeling. To my surprise, most 
of the winning submissions used frontier models on some of the highest efforts to label each of the studies. "Team Kangaroo's" winning
submission achieved a 94.3% accuracy on the gold studies (compared to my 88.7%). They were able to attain a higher accuracy not just
due to model strength, but primarily due to the way in which they labeled the data: instead of merely prompting the models to return
their predictions on each report, they made the agents report evidence for their stated stances, and then ran a loop for a supervising
model to keep refining the agent prompts.

The other major difference between my approach and the winning submissions was that they used targeted ROI cropping (in the case of
1st place, diluting a simple ROI model from Codex labels)

Aside from those two portions differences were minor or seemingly subjective (MLP vs one linear layer, avg of classification as
opposed to concatenation beforehand, etc.).

In hindsight, the major change that I would make is definitely putting more time into the labeling portion; the accuracy of the model on
the gold studies is effectively a ceiling for how well the model could perform. I think the best approach for this would actually be to 
run a supervising agent on a loop over an open-source decision model, and not only have it refine the prompts, but also potentially fine 
tune the underlying model as well (if its <8B or so parameters).

### Sources/Inspiration

[Original MRNet Paper](https://pubmed.ncbi.nlm.nih.gov/30481176/)

[RSNA Kaggle 2024 1st place](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/writeups/avengers-1st-place-solution)

[RSNA Kaggle 2024 2nd place](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/writeups/ianpan-kevin-yuji-bartley-2nd-place-solution)

[Stanford CS231n "Deep Learning For Computer Vision"](https://cs231n.github.io/)

[Deep multiple instance learning original paper (for LTSM + attention)](https://arxiv.org/pdf/1802.04712)