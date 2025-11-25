# NILM (Non-Intrusive Load Monitoring) Project

A deep learning-based Non-Intrusive Load Monitoring (NILM) system for appliance-level energy disaggregation using Seq2Point CNN architecture.

## 🎯 Project Overview

This project implements a state-of-the-art NILM system that can identify individual appliance energy consumption from aggregate household power readings. The system uses a Seq2Point Convolutional Neural Network trained on real and synthetic data.

### Key Features

- ✅ **Seq2Point CNN Architecture**: 4-layer convolutional network with batch normalization
- ✅ **Multi-appliance Detection**: Simultaneously detects 6 appliances (boiler, washing machine, hob, oven, fridge, hob_2)
- ✅ **Synthetic Data Generation**: Augments training data with realistic synthetic samples
- ✅ **Hysteresis-based Labeling**: Prevents flickering in appliance state detection
- ✅ **7-Day Training Window**: Uses one full consecutive week of training data
- ✅ **Google Colab Support**: Train on free GPUs with provided notebook

## 📁 Project Structure

```
.
├── a_preprocessing_merging.py          # Step 1: Merge CSV files by date
├── b_preprocessing_splitting.py        # Step 2: Split, normalize, and create windows
├── c_synthetic_data_generation.py      # Step 3: Generate synthetic training data
├── d_seq2point_hyperparameter_optimization.py  # Step 4: Optimize model hyperparameters
├── e_seq2point_training.py            # Step 5: Train the model
├── f_seq2point_testing.py             # Step 6: Test and evaluate
├── threshold_analysis_hysteresis.py    # Analyze optimal thresholds
├── convert_thresholds_to_scaled.py     # Convert thresholds for scaled data
├── NILM_Training_Colab.ipynb          # Google Colab training notebook
├── training_set/                       # Raw training data (not in repo)
├── testing_set/                        # Raw testing data (not in repo)
└── models/                             # Trained model weights (not in repo)
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- TensorFlow 2.x
- NumPy, Pandas, Scikit-learn, Matplotlib

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME

# Install dependencies
pip install tensorflow numpy pandas scikit-learn matplotlib
```

### Data Preparation

1. Place your raw data in `training_set/` and `testing_set/` folders
2. Data should be organized as: `training_set/appliance_name/YYYY-MM-DD.csv`
3. Each CSV should have columns: `ts` (timestamp) and `power` (watts)

### Training Pipeline

```bash
# Step 1: Merge training data (7 consecutive days)
python a_preprocessing_merging.py

# Step 2: Create training windows and labels
python b_preprocessing_splitting.py

# Step 3: Generate synthetic data (optional but recommended)
python c_synthetic_data_generation.py

# Step 4: Train the model
python e_seq2point_training.py --mode augmented

# Step 5: Test the model
python f_seq2point_testing.py
```

### Training on Google Colab (Recommended)

For faster training with free GPUs:

1. Upload `NILM_Training_Colab.ipynb` to [Google Colab](https://colab.research.google.com)
2. Enable GPU: `Runtime → Change runtime type → GPU`
3. Upload your preprocessed `.npy` files from `model_arrays/`
4. Run all cells

**Training time comparison:**
- CPU (laptop): ~2-3 hours
- GPU (Colab T4): ~10-20 minutes ⚡

## 📊 Model Architecture

The Seq2Point model uses:
- **Input**: 299-second sliding window of aggregate power
- **4 Conv1D layers** with increasing filters: [24, 40, 64, 80]
- **Kernel sizes**: [11, 9, 7, 5] for multi-scale feature extraction
- **Batch Normalization** after each conv layer
- **Dropout**: Progressive (0.1, 0.15, 0.2, 0.2)
- **Dense layer**: 384 units
- **Output**: 6 sigmoid outputs (binary state per appliance)

## 🎯 Performance

Trained with:
- **Training data**: 7 consecutive days (June 1-7, 2025)
- **Validation split**: 80-20 (5.6 days train, 1.4 days validation)
- **Synthetic augmentation**: Balanced dataset with realistic patterns
- **Metrics**: Binary cross-entropy, accuracy, F1-score

## 📈 Training Modes

The system supports three training modes:

1. **Real Data Only** (`--mode real`): Train on actual sensor data
2. **Synthetic Data Only** (`--mode synthetic`): Train on generated data
3. **Augmented** (`--mode augmented`): Combine real + synthetic (recommended)

## 🔧 Hyperparameter Optimization

Run hyperparameter search:

```bash
python d_seq2point_hyperparameter_optimization.py
```

Optimizes:
- Number of filters per layer
- Kernel sizes
- Dense layer units
- Dropout rates
- Learning rate

## 📝 Configuration

Key parameters in `e_seq2point_training.py`:

```python
SEQUENCE_LENGTH = 299    # Input window size (seconds)
NUM_EPOCHS = 50          # Training epochs
BATCH_SIZE = 512         # Batch size
LEARNING_RATE = 0.001    # Adam optimizer learning rate
```

## 🧪 Testing and Evaluation

The testing script provides:
- Per-appliance F1 scores
- Confusion matrices
- Precision/Recall metrics
- Visual predictions vs ground truth
- State transition analysis

## 📦 Data Files

**Not included in repository** (too large):
- Raw CSV files (`training_set/`, `testing_set/`)
- Preprocessed arrays (`model_arrays/*.npy`)
- Trained model weights (`models/*.h5`)
- Merged CSV files (`merged_*.csv`)

These should be generated locally or downloaded separately.

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is provided as-is for educational and research purposes.

## 🙏 Acknowledgments

- Seq2Point architecture inspired by NILM research
- Training data from household energy monitoring systems
- Built with TensorFlow/Keras

## 📧 Contact

For questions or issues, please open a GitHub issue.

---

**Note**: This is a research/educational project. Model performance depends heavily on the quality and quantity of training data.
