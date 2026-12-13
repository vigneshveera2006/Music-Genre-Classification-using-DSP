# 🎵 Music Genre Classification Using Digital Signal Processing (DSP)

## 📌 Project Overview

This project focuses on **Music Genre Classification using Digital Signal Processing (DSP) and MATLAB**.

The system analyzes audio signals, extracts meaningful features using DSP techniques, and uses these features to classify music into different genres.

The project demonstrates the application of signal processing and machine learning techniques in audio analysis and automated music genre recognition.

## 🎯 Objectives

- Analyze audio signals using MATLAB.
- Apply Digital Signal Processing techniques to music signals.
- Extract relevant audio features.
- Train a machine learning model for genre classification.
- Predict the genre of an unknown music sample.

## 🛠️ Technologies Used

- **MATLAB** – Audio processing and implementation.
- **Digital Signal Processing (DSP)** – Audio feature extraction and analysis.
- **Machine Learning** – Music genre classification.
- **Kaggle** – Dataset source.

## 📂 Project Structure

```text
DSP/
│
├── genres/
│   ├── blues/
│   ├── classical/
│   ├── country/
│   ├── disco/
│   ├── hiphop/
│   ├── jazz/
│   ├── metal/
│   ├── pop/
│   ├── reggae/
│   └── rock/
│
├── extractFeatures.m
├── segregate_dataset.m
├── train_genre_classifier.m
├── predict_genre.m
│
├── raggae.mp3
├── rock.mp3
│
└── README.md
```

## ⚙️ Project Workflow

1. **Dataset Collection:** Obtain music samples from the GTZAN Music Genre Classification dataset.
2. **Dataset Segregation:** Organize audio samples according to their respective genres.
3. **Feature Extraction:** Extract relevant characteristics from audio signals using DSP techniques.
4. **Model Training:** Train a machine learning classifier using the extracted features.
5. **Genre Prediction:** Analyze an input audio sample and predict its music genre.

## 📄 MATLAB Files

| File | Description |
|---|---|
| `segregate_dataset.m` | Organizes the music dataset. |
| `extractFeatures.m` | Extracts audio features using DSP techniques. |
| `train_genre_classifier.m` | Trains the genre classification model. |
| `predict_genre.m` | Predicts the genre of an input audio file. |

## 📊 Dataset – GTZAN Music Genre Classification

This project uses the **GTZAN Dataset – Music Genre Classification**, obtained from Kaggle.

**Dataset:** GTZAN Dataset – Music Genre Classification

**Author:** Andrada Olteanu

**Source:** [Kaggle – GTZAN Dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)

### Dataset Information

- Total audio tracks: 1,000
- Number of genres: 10
- Tracks per genre: 100
- Duration per track: 30 seconds

### Music Genres

1. Blues
2. Classical
3. Country
4. Disco
5. Hip-Hop
6. Jazz
7. Metal
8. Pop
9. Reggae
10. Rock

The dataset also provides Mel spectrogram representations and pre-extracted audio features.

## 🚀 How to Run

1. Clone this repository:

   ```bash
   git clone https://github.com/vigneshveera2006/Music-Genre-Classification-using-DSP.git
   ```

2. Open MATLAB.

3. Navigate to the downloaded project directory.

4. Ensure the dataset is available in the appropriate folder structure.

5. Execute the MATLAB scripts in the required order:

   - `segregate_dataset.m`
   - `extractFeatures.m`
   - `train_genre_classifier.m`
   - `predict_genre.m`

6. Provide an audio sample to test the genre prediction system.

## 🎓 Learning Outcomes

- Understanding practical applications of Digital Signal Processing.
- Audio signal analysis using MATLAB.
- Feature extraction from music signals.
- Understanding machine learning-based classification.
- Applying DSP concepts to real-world audio processing problems.

## 👨‍💻 Author

**Vignesh V**

Electronics and Communication Engineering (ECE)  
VIT Chennai

---

⭐ If you find this project interesting, feel free to explore the repository!
