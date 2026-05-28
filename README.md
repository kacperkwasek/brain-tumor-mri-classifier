# Brain Tumor MRI Classifier

[![Hugging Face Spaces](https://img.shields.io/badge/🤗%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/kacperkwasek/mribrainapp)

**Demo:** [https://huggingface.co/spaces/kacperkwasek/mribrainapp](https://huggingface.co/spaces/kacperkwasek/mribrainapp)

Aplikacja webowa do klasyfikacji obrazów MRI mózgu z wykorzystaniem sieci ResNet50 i wizualizacji GradCAM.

> **Informacja:** Narzędzie ma wyłącznie charakter demonstracyjny i edukacyjny. Nie stanowi narzędzia diagnostycznego ani klinicznego i nie powinno być wykorzystywane do podejmowania decyzji medycznych.

---

## Opis projektu

Projekt inżynierski zrealizowany na Uniwersytecie Vizja (Warszawa, 2026). Obejmuje pełny cykl budowy modelu uczenia maszynowego: eksplorację danych, preprocessing, trening trzema metodami (From Scratch, Feature Extraction, Fine-Tuning), ewaluację oraz wdrożenie jako aplikacja Flask.

Najlepszy model (Fine-Tuning) osiągnął **dokładność 99,08%** na zbiorze testowym.

---

## Klasyfikowane kategorie

- Glejak (Glioma)
- Oponiak (Meningioma)
- Guz przysadki (Pituitary)
- Brak guza (No Tumor)

---

## Technologie

- Python 3.x
- PyTorch + Torchvision (ResNet50)
- Flask
- OpenCV
- Pillow
- HTML / CSS / JavaScript

---

## Struktura projektu

```
.
├── flask
│   ├── app.py                       # Aplikacja Flask
│   ├── gradcam.py                   # Wizualizacja GradCAM
│   ├── models
│   │   └── finetuning.pth           # Wagi modelu (nie dołączone do repo - patrz niżej)
│   ├── requirements-flask.txt       # Zależności aplikacji webowej
│   ├── static
│   │   ├── css
│   │   │   └── style.css
│   │   ├── images
│   │   ├── js
│   │   │   └── script.js
│   │   └── uploads                  # Katalog na przesyłane obrazy (tworzony automatycznie)
│   └── templates
│       ├── index.html
│       └── result.html
└── jupyter
    ├── artifacts
    │   ├── extraction.pkl
    │   ├── finetuning.pkl
    │   └── scratch.pkl
    ├── data                         # Zbiór danych MRI (nie dołączony do repo)
    ├── models
    │   ├── extraction.pth
    │   ├── finetuning.pth
    │   ├── model_config.json        # Konfiguracja klas i rozmiaru wejścia
    │   └── scratch.pth
    ├── outputs
    │   ├── artifacts
    │   │   ├── extraction.pkl
    │   │   ├── finetuning.pkl
    │   │   └── scratch.pkl
    │   ├── plots
    │   │   ├── class_distribution.png
    │   │   ├── comparison_table.png
    │   │   ├── confusion_matrices_comparison.png
    │   │   ├── gradcam_comparison.png
    │   │   ├── learning_curves_comparison.png
    │   │   ├── processing_pipeline.png
    │   │   ├── sample_images.png
    │   │   ├── sample_prediction.png
    │   │   └── split_distribution.png
    │   └── plots.zip
    ├── PracaInzynierska.ipynb       # Notebook treningowy
    └── requirements-jupyter.txt     # Zależności notebooka treningowego
```

---

## Instrukcja uruchomienia

### 1. Klonowanie repozytorium

```bash
git clone https://github.com/kacperkwasek/brain-tumor-mri-classifier.git
cd brain-tumor-mri-classifier
```

### 2. Tworzenie wirtualnego środowiska (zalecane)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Instalacja zależności

Do uruchomienia aplikacji webowej:

```bash
pip install -r flask/requirements-flask.txt
```

Do uruchomienia notebooka treningowego:

```bash
pip install -r jupyter/requirements-jupyter.txt
```

### 4. Pobranie wag modelu

Wagi modeli nie są dołączone do repozytorium ze względu na rozmiar. Masz dwie opcje:

**Opcja A - Pobierz gotowe wagi z GitHub Releases (zalecane):**

Przejdź do zakładki [Releases](https://github.com/kacperkwasek/brain-tumor-mri-classifier/releases) i pobierz paczkę. Zawiera wagi wszystkich trzech metod treningu oraz artefakty i wykresy:

- `flask/models/finetuning.pth` - do uruchomienia aplikacji webowej
- `jupyter/models/finetuning.pth` - Fine-Tuning
- `jupyter/models/extraction.pth` - Feature Extraction
- `jupyter/models/scratch.pth` - Trening od podstaw
- `jupyter/artifacts/` - pliki `.pkl` z historią treningu
- `jupyter/outputs/plots/` - wykresy i wizualizacje

**Opcja B - Trenuj własny model:**

- Pobierz zbiór danych z [Kaggle - Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- Umieść dane w katalogu `jupyter/data/`
- Otwórz i uruchom notebook `jupyter/PracaInzynierska.ipynb`
- Wagi zostaną zapisane automatycznie do katalogu `jupyter/models/`

### 5. Uruchomienie aplikacji

```bash
cd flask
python app.py
```

Otwórz przeglądarkę i przejdź pod adres: `http://localhost:5000`

---

## Jak działa aplikacja

1. Użytkownik przesyła obraz MRI mózgu (JPG/PNG, maks. 16 MB)
2. Obraz jest skalowany do 224x224 px i normalizowany według statystyk ImageNet
3. Model ResNet50 (fine-tuning) wykonuje inferencję i zwraca prawdopodobieństwa klas
4. Wizualizacja GradCAM wskazuje obszary obrazu, które miały największy wpływ na predykcję
5. Wyniki są wyświetlane na stronie rezultatów

---

## Wyniki treningu

| Metoda             | Dokładność | F1-Score | Najlepsza epoka | Czas (s) |
|--------------------|------------|----------|-----------------|----------|
| Trening od podstaw | 96,80%     | 0,9680   | 32              | 1665,0   |
| Feature Extraction | 85,20%     | 0,8489   | 14              | 511,4    |
| Fine-Tuning        | 99,08%     | 0,9908   | 10              | 743,8    |

Trening przeprowadzono na: AMD Ryzen 5 7600, 32 GB RAM, NVIDIA GeForce RTX 4060 (8 GB VRAM), CUDA.

---

## Autor

**Kacper Kwasek** (nr albumu: 42927)  
Promotor: mgr inż. Marcin Kacprowicz  
Informatyka, studia niestacjonarne - Uniwersytet Vizja, Warszawa 2026

---

## Bibliografia

- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks*, ICCV 2017
- Nickparvar M., [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset), Kaggle 2024
