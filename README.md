# IIT Madras Speech - Uyghur ASR Challenge

## Competition Overview

- **Competition:** NPPE-2: Uyghur Automatic Speech Recognition Challenge  
- **Participant ID:** 21f2000400  
- **Final Rank:** 78/93 (Bottom 16%)  
- **Final Score:** 0.42668 (Character Error Rate)  
- **Model Used:** Whisper (Fine-tuned)  

## Problem Statement

Build a high-performing ASR system for transcribing audio clips in the **Uyghur language**, a low-resource Turkic language. The competition provided over 23 hours of Uyghur speech data with complete freedom to use any models, compute resources, or external data.

**Challenge:** Uyghur is a low-resource language with limited computational resources and standardization challenges.

## Dataset Statistics

- **Training Data:** 23+ hours of Uyghur speech
- **Test Set:** Audio files requiring transcription
- **Language:** Uyghur (Turkic language family)
- **Script:** Latin-based transcription

## Approach

### 1. Model Selection: Whisper Fine-tuning

```python
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# Load base Whisper model for fine-tuning
processor = WhisperProcessor.from_pretrained("openai/whisper-base")
model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base")
```

### 2. Enhanced Text Normalization

```python
def enhanced_normalize(text):
    """Enhanced normalization for Uyghur transcriptions"""
    # Common character fixes for Uyghur in Latin script
    char_fixes = {
        'c': 'ch',  # Common substitution
        'x': 'sh',  # Another common one
        'q': 'k',   # Sometimes confused
        'w': 'v',   # Common substitution
        'j': 'zh',  # Another pattern
    }
    
    # Apply fixes at word boundaries
    for old, new in char_fixes.items():
        text = re.sub(rf'\\b{old}\\b', new, text)
    
    return text.strip()
```

### 3. Multi-Strategy Generation

Implemented multiple generation strategies with fallback mechanisms:

- **High Quality:** Beam search with `num_beams=3`
- **Balanced:** Moderate beam search with `num_beams=2`  
- **Fast Fallback:** Greedy decoding for difficult samples

### 4. Audio Preprocessing Pipeline

```python
# Enhanced audio processing
audio, _ = librosa.load(audio_path, sr=16000, mono=True)

# Handle variable length audio
if len(audio) > 30 * 16000:
    audio = audio[:30 * 16000]  # Truncate long audio
elif len(audio) < 1 * 16000:
    # Pad short audio
    padding = np.zeros(1 * 16000 - len(audio))
    audio = np.concatenate([audio, padding])

# Normalization and noise reduction
if np.max(np.abs(audio)) > 0:
    audio = audio / np.max(np.abs(audio)) * 0.95
```

## Results Analysis

### Performance Metrics
- **Character Error Rate (CER):** 0.42668
- **Rank:** 78/93 participants
- **Success Rate:** Variable (~60-80% non-empty predictions)

### Key Challenges Encountered

1. **Model Mismatch Issues:** Problems with quantized models and version compatibility
2. **Character Set Inconsistencies:** Removed important script characters during preprocessing  
3. **Limited Training Data:** 23 hours insufficient for robust low-resource ASR
4. **Language-Specific Challenges:** Uyghur linguistic features not well captured

### Error Analysis

**Primary Issues:**
- Model quantization problems leading to degraded performance
- Overly aggressive text normalization removing crucial characters
- Insufficient domain adaptation for Uyghur phonetics
- Poor handling of code-switching and dialectal variations

## Competition Context

### Top Performers (CER < 0.05)
- **1st Place:** 0.03020 CER (21F3001511)
- **Top 10 Average:** ~0.04 CER
- Likely used sophisticated fine-tuning with proper Uyghur linguistic resources

### Performance Gap Analysis
- **Target CER:** ~0.05 (top 10 performance)
- **Achieved CER:** 0.42668  
- **Performance Gap:** ~8.5x worse than top performers

## Critical Technical Issues

### 1. Model Configuration Problems
```python
# ISSUE: Quantization and model compatibility
# Led to significant performance degradation
```

### 2. Text Processing Errors  
```python
# ISSUE: Removed important script characters
# Affected transcription accuracy significantly
```

### 3. Limited Language Adaptation
- No Uyghur-specific phonetic modeling
- Insufficient training data utilization
- Poor handling of language-specific features

## Lessons Learned

1. **Model Consistency:** Maintain consistent model versions and quantization settings
2. **Language-Specific Processing:** Preserve important script characters and linguistic features
3. **Data Utilization:** Better leverage of training data through proper fine-tuning strategies
4. **Evaluation Methodology:** More rigorous validation during development

## Future Improvements

### 1. Technical Fixes
- **Proper Model Configuration:** Avoid quantization issues
- **Preserve Script Integrity:** Maintain all necessary Uyghur characters
- **Advanced Fine-tuning:** Implement LoRA/QLoRA properly

### 2. Linguistic Enhancements
- **Phonetic Modeling:** Uyghur-specific acoustic adaptations
- **Language Resources:** Utilize external Uyghur linguistic databases
- **Multi-dialect Support:** Handle regional variations better

### 3. Training Strategy
- **Data Augmentation:** Synthetic audio generation
- **Transfer Learning:** Better initialization from multilingual models
- **Curriculum Learning:** Progressive training difficulty

## Technical Stack

- **Framework:** PyTorch, HuggingFace Transformers
- **Base Model:** OpenAI Whisper
- **Audio Processing:** librosa, scipy
- **Hardware:** CPU-based inference (stability focus)

## Repository Structure

```
IIT-Madras-Speech-Uyghur-ASR-Challenge/
├── NPPE2.ipynb                 # Main solution notebook
├── README.md                   # This file
├── requirements.txt            # Dependencies
├── models/                     # Trained model artifacts
│   └── ultra_fast_whisper_1.5hour_final/
├── data/                       # Data files (not included)
│   ├── train/
│   ├── test.csv
│   └── sample.csv
└── outputs/
    └── enhanced_submission_*.csv
```

## Key Contributions

1. **Multi-Strategy Generation:** Multiple generation approaches with fallback
2. **Enhanced Audio Processing:** Comprehensive preprocessing pipeline  
3. **Uyghur-Specific Normalization:** Language-aware text processing
4. **Robust Error Handling:** Graceful failure management

## Critical Mistakes to Avoid

1. **Model Quantization Issues:** Maintain model consistency
2. **Script Character Removal:** Preserve linguistic integrity
3. **Insufficient Validation:** Test thoroughly during development
4. **Poor Resource Utilization:** Leverage all available training data

---

*This solution demonstrates the challenges in low-resource ASR development. While the final performance was below expectations due to technical issues, the approach provides a foundation for future improvements in Uyghur speech recognition.*