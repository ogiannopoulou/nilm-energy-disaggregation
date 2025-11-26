# NILM (Non-Intrusive Load Monitoring) Project

A deep learning-based Non-Intrusive Load Monitoring (NILM) system for appliance-level energy disaggregation using Seq2Point CNN architecture.

## 🎯 Project Overview

This project implements a  NILM system that can identify individual appliance energy consumption from aggregate household power readings. The system uses a Seq2Point Convolutional Neural Network trained on real and synthetic data.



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


Trained with:
- **Training data**: 7 consecutive days (June 1-7, 2025)
- **Validation split**: 80-20 (5.6 days train, 1.4 days validation)
- **Synthetic augmentation**: Balanced dataset with realistic patterns
- **Metrics**: Binary cross-entropy, accuracy, F1-score



## 📦 Data Files

**Not included in repository** (too large):
- Raw CSV files (`training_set/`, `testing_set/`)
- Preprocessed arrays (`model_arrays/*.npy`)
- Trained model weights (`models/*.h5`)
- Merged CSV files (`merged_*.csv`)

These should be generated locally or downloaded separately.



## 📄 License

Please cite if you use it!


## 📧 Contact

For questions or issues, please open a GitHub issue.

---

**Note**: This is a research/educational project. Model performance depends heavily on the quality and quantity of training data.
