# CIFAR-100 Classifier

**Live demo:** https://cifar100-classifier-j.streamlit.app/

Image classification on CIFAR-100 (100 classes, 32x32 images) with PyTorch. Covers data loading, two models, training on CPU and GPU, evaluation with error analysis and prediction on your own photos.

## Results

| Model | Top-1 accuracy | Top-5 accuracy |
|---|---|---|
| SimpleCNN (20 epochs, CPU) | 63.65% | 88.62% |
| SmallResNet (30 epochs, GPU T4) | 73.97% | 93.07% |
| SmallResNet + Cutout, MixUp, label smoothing (40 epochs, GPU T4) | 75.63% | not measured |

Random guessing would give 1%.

![Training curves](assets/curves_simple.png)

![Per-class accuracy](assets/class_accuracy_simple.png)

![Mistakes](assets/mistakes_simple.png)

SmallResNet is about 10 points better than SimpleCNN but overfits (97.5% train vs 73.9% test). Stronger regularization added about 1.7 points. Typical confusions: girl/woman, maple/oak tree, seal/otter, plate/bowl.

## Project structure

    src/
      dataset.py       data loading, normalization, augmentation
      model.py         SimpleCNN and SmallResNet
      train.py         training
      evaluate.py      metrics, plots, error analysis
      predict.py       prediction for your own image
      show_samples.py  sample images
    dashboard/         Streamlit results page (no torch needed)

## Installation

    git clone https://github.com/om-mmdv/cifar100-classifier.git
    cd cifar100-classifier
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt

## Usage

    python -m src.train --model simple --epochs 20
    python -m src.evaluate --model simple
    python -m src.predict photo.jpg --model simple
    streamlit run dashboard/app.py

## Limitations

- Only the 100 CIFAR-100 classes: any other object is forced into one of them.
- Images are 32x32, so fine detail is lost.
- Model weights are not in the repository.
- Top-5 accuracy was not measured for the regularized ResNet.
