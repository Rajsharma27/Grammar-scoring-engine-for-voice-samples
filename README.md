# Grammar Scoring Using Voice Samples

## Project Overview
This project automatically scores English grammar proficiency from audio recordings using a hybrid approach that combines speech-to-text transcription, natural language processing (NLP), and machine learning. The scoring system evaluates speakers on a scale of 0-5 based on various linguistic features extracted from their speech.

## Table of Contents
- [Features](#features)
- [Technologies Used](#technologies-used)
- [Project Architecture](#project-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Feature Engineering](#feature-engineering)
- [Models](#models)
- [Results](#results)
- [Dataset](#dataset)

## Features
- **Audio Preprocessing**: Normalization, resampling, and silence trimming
- **Speech-to-Text**: Automatic transcription using OpenAI Whisper
- **Text Cleaning**: Remove disfluencies, fillers, and normalize text
- **Grammar Analysis**: Multi-dimensional feature extraction
- **Deep Learning**: Fine-tuned DistilBERT for regression
- **Ensemble Methods**: Combined RF, LightGBM, and Ridge models
- **End-to-End Pipeline**: From raw audio to grammar score

## Technologies Used

### Core Libraries
- **Whisper** - OpenAI's speech recognition model
- **DistilBERT** - Transformer model for text analysis
- **Librosa** - Audio processing and feature extraction
- **Spacy** - NLP and linguistic analysis
- **LanguageTool** - Grammar error detection

### Machine Learning
- **Scikit-learn** - Traditional ML models
- **LightGBM** - Gradient boosting
- **Transformers** (HuggingFace) - Deep learning models
- **PyTorch** - Neural network framework

### Data Processing
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **NLTK** - Natural language toolkit

## Project Architecture

### Pipeline Stages

1. **Audio Preprocessing**
   - Load audio files with Librosa
   - Resample to 16kHz standard
   - Normalize volume
   - Trim silence (top_db=25)

2. **Speech-to-Text Transcription**
   - Use Whisper Base model
   - Transcribe English audio to text
   - Generate raw transcripts

3. **Text Cleaning**
   - Remove common fillers (uh, um, like, you know, etc.)
   - Normalize casing
   - Clean punctuation spacing
   - Collapse multiple spaces

4. **Feature Extraction**
   - Grammar error count (LanguageTool)
   - Average sentence length
   - POS tag diversity
   - Word count
   - Grammar errors per word
   - GEC (Grammar Error Correction) edits
   - GEC edit rate

5. **Model Training & Prediction**
   - Traditional ML ensemble
   - Fine-tuned DistilBERT
   - Final predictions (0-5 scale)

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)
- 8GB+ RAM

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd "Grammar Scoring using voice samples"

# Install required packages
pip install openai-whisper
pip install nltk scikit-learn pandas tqdm
pip install language_tool_python
pip install spacy
pip install transformers datasets
pip install lightgbm
pip install librosa soundfile
pip install plotly

# Download spaCy model
python -m spacy download en_core_web_sm

# Download NLTK data
python -c "import nltk; nltk.download('punkt')"
```

## Usage

### Running the Notebook

1. **Prepare Data**
   - Place training audio files in `dataset/audios_train/`
   - Place test audio files in `dataset/audios_test/`
   - Ensure `train.csv` and `test.csv` are in `dataset/`

2. **Execute Pipeline**
   ```python
   # Run cells sequentially in the notebook
   # The pipeline will:
   # - Preprocess audio files
   # - Generate transcripts
   # - Extract features
   # - Train models
   # - Generate predictions
   ```

3. **Output**
   - Processed audio: `processed_audio/`
   - Feature CSVs: `train_features_enhanced.csv`, `train_gec_features.csv`
   - Final submission: `submission.csv`

### Key Functions

```python
# Audio preprocessing
preprocess_audio(file_path, save_path, sr=16000)

# Transcript cleaning
clean_transcript(text)

# Tokenization for BERT
tokenize(batch)
```

## Feature Engineering

### Extracted Features

| Feature | Description | Purpose |
|---------|-------------|---------|
| `grammar_errors` | Count of grammar mistakes (LanguageTool) | Primary grammar indicator |
| `avg_sentence_length` | Average words per sentence | Complexity measure |
| `pos_diversity` | Unique POS tags count | Linguistic variety |
| `word_count` | Total words in transcript | Length normalization |
| `grammar_errors_per_word` | Error density | Normalized error rate |
| `gec_edits` | Corrections by GEC model | Deep grammar issues |
| `gec_edit_rate` | Edit density | Normalized correction rate |

### Feature Computation Pipeline

1. **Grammar Errors**: LanguageTool API checks for mistakes
2. **Sentence Analysis**: Spacy parses sentence boundaries
3. **POS Tagging**: Extract and count unique part-of-speech tags
4. **GEC Features**: Use `hassaanik/grammar-correction-model` to generate corrected text and compute edit distance

## Models

### 1. Ensemble Model (Traditional ML)

**Components:**
- Random Forest Regressor (100 estimators)
- LightGBM Regressor (100 estimators)
- Ridge Regression (α=1.0)

**Method:** Simple averaging of predictions

### 2. DistilBERT Fine-tuned Model

**Architecture:**
- Base: `distilbert-base-uncased`
- Task: Sequence regression (num_labels=1)
- Input: Tokenized cleaned transcripts (max_length=128)

**Training Configuration:**
```python
- Learning rate: 2e-5
- Batch size: 4 (train), 8 (eval)
- Epochs: 10
- Weight decay: 0.01
- Optimizer: AdamW (default)
```

### 3. Hybrid Approach

Final predictions use DistilBERT output:
- Round to nearest integer
- Clip to valid range [0, 5]

## Results

### Evaluation Metrics

- **MAE (Mean Absolute Error)**: Measures average prediction error
- **RMSE (Root Mean Squared Error)**: Penalizes larger errors
- **Pearson Correlation**: Measures linear relationship between predicted and actual scores

### Model Performance

*(Note: Specific metrics should be added after training)*

Example output format:
```
📊 Final MAE: X.XXX
📉 Final RMSE: X.XXX
🔗 Final Pearson r: X.XXX
```

## Dataset

### Structure

**Training Data:**
- Audio files: `dataset/audios_train/*.wav`
- Labels: `dataset/train.csv`
  - Columns: `filename`, `label` (0-5 scale)

**Test Data:**
- Audio files: `dataset/audios_test/*.wav`
- Metadata: `dataset/test.csv`
  - Columns: `filename`

### Data Flow

```
Raw Audio → Preprocessed Audio → Transcripts → 
Cleaned Text → Features → Model → Predictions
```

## Project Structure

```
Grammar Scoring using voice samples/
├── shl-assessment-raj-sharma.ipynb  # Main notebook
├── README.md                         # This file
├── dataset/
│   ├── audios_train/                # Training audio files
│   ├── audios_test/                 # Test audio files
│   ├── train.csv                    # Training labels
│   └── test.csv                     # Test metadata
├── processed_audio/                 # Preprocessed training audio
├── processed_test_audio/            # Preprocessed test audio
└── working/                         # Intermediate outputs
    ├── train_with_transcripts.csv
    ├── train_cleaned.csv
    ├── train_features.csv
    ├── train_features_enhanced.csv
    ├── train_gec_features.csv
    ├── train_all_features.csv
    ├── test_cleaned.csv
    └── submission.csv
```

## Key Insights

1. **Multi-modal Approach**: Combining acoustic processing, NLP, and deep learning provides robust grammar assessment
2. **Feature Engineering**: Linguistic features (POS diversity, sentence structure) complement error counts
3. **Transfer Learning**: Pre-trained DistilBERT captures semantic patterns in speech transcripts
4. **Grammar Correction**: Using GEC models as feature generators provides deep linguistic insights

## Future Improvements

- [ ] Experiment with larger Whisper models (medium, large)
- [ ] Add prosodic features (pitch, speaking rate, pauses)
- [ ] Implement cross-validation for robust evaluation
- [ ] Try other transformer architectures (BERT, RoBERTa)
- [ ] Incorporate speaker diarization for multi-speaker scenarios
- [ ] Add confidence scores for predictions
- [ ] Implement real-time scoring API

## Dependencies Version Notes

- Whisper: Requires FFmpeg for audio processing
- LanguageTool: Uses remote server (https://api.languagetool.org)
- CUDA: GPU support recommended for faster training
- Spacy model: `en_core_web_sm` for English NLP

## License

[Specify your license here]

## Author

Raj Sharma

## Acknowledgments

- OpenAI Whisper team for the transcription model
- HuggingFace for transformer implementations
- SHL for the assessment dataset
- Language Tool developers for grammar checking API

---

**Note**: This project was developed as part of an SHL assessment focusing on automated grammar evaluation from audio samples.
