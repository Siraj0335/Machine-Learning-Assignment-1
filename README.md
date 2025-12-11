# Taming Imbalanced Data: Class Weights vs Resampling with Random Forests

A comprehensive tutorial demonstrating how to handle severely imbalanced classification problems using Random Forest classifiers. This project compares different imbalance-handling strategies on the Credit Card Fraud Detection dataset.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results](#results)
- [Key Insights](#key-insights)
- [Project Structure](#project-structure)
- [Technologies Used](#technologies-used)
- [Author](#author)

## 🎯 Overview

This project addresses the critical challenge of imbalanced classification in machine learning. Using the Credit Card Fraud dataset (where fraudulent transactions represent only 0.17% of all transactions), we explore and compare multiple strategies to improve fraud detection:

- **Baseline Random Forest** (no imbalance handling)
- **Class Weight Balancing** (`class_weight='balanced'`)
- **Random Oversampling**
- **Random Undersampling**
- **Threshold Tuning** using Precision-Recall curves

The goal is not just to achieve high accuracy, but to understand how different imbalance-handling strategies affect recall, precision, and F1-score for the minority (fraud) class.

## ✨ Features

- **Comprehensive Comparison**: Side-by-side evaluation of 4 different imbalance-handling strategies
- **Visual Analytics**: 
  - Confusion matrices with clear, visible annotations
  - ROC curves comparison
  - Precision-Recall curves for threshold tuning
  - Class distribution visualizations
- **Threshold Optimization**: Automatic threshold tuning using Precision-Recall curves to maximize F1-score
- **Detailed Metrics**: Accuracy, Precision, Recall, F1-score, and ROC-AUC for all models
- **Production-Ready Code**: Well-documented functions and error handling

## 📊 Dataset

**Credit Card Fraud Detection Dataset**
- **Source**: TensorFlow Datasets
- **Size**: 284,807 transactions
- **Features**: 30 features (V1-V28 are PCA-transformed, plus Time and Amount)
- **Class Distribution**:
  - Legitimate (0): 284,315 (99.83%)
  - Fraudulent (1): 492 (0.17%)

The dataset is automatically downloaded from the URL specified in the notebook.

## 🚀 Installation

### Prerequisites

- Python 3.7 or higher
- pip or conda package manager

### Setup

1. Clone this repository:
```bash
git clone <repository-url>
cd <repository-name>
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

Or using conda:
```bash
conda install --file requirements.txt
```

## 💻 Usage

1. Open the Jupyter notebook:
```bash
jupyter notebook "Sri Vinay Code.ipynb"
```

2. Run all cells sequentially (Cell → Run All)

3. The notebook will:
   - Download the dataset automatically
   - Train 4 different models
   - Generate visualizations
   - Display comprehensive metrics and comparisons

### Key Functions

- `metrics_dict()`: Calculates and returns key performance metrics
- `plot_conf_mat()`: Creates confusion matrices with visible annotations
- `show_class_balance()`: Visualizes class distribution

## 🔬 Methodology

### 1. Baseline Model
- Random Forest with default settings
- No imbalance handling
- Serves as a baseline for comparison

### 2. Class Weight Balancing
- Uses `class_weight='balanced'` parameter
- Automatically adjusts weights inversely proportional to class frequencies
- No data modification required

### 3. Random Oversampling
- Duplicates minority class samples to match majority class
- Uses `RandomOverSampler` from imbalanced-learn
- Training set becomes balanced (1:1 ratio)

### 4. Random Undersampling
- Randomly removes majority class samples to match minority class
- Uses `RandomUnderSampler` from imbalanced-learn
- Training set becomes balanced but smaller

### 5. Threshold Tuning
- Uses Precision-Recall curve to find optimal threshold
- Maximizes F1-score for the fraud class
- Allows trade-off between precision and recall

## 📈 Results

### Model Comparison Summary

| Model | Accuracy | Precision (Fraud) | Recall (Fraud) | F1 (Fraud) | ROC-AUC |
|-------|----------|-------------------|----------------|------------|---------|
| Baseline RF | 0.9996 | 0.9419 | 0.8265 | 0.8804 | ~0.97 |
| RF + Class Weight | 0.9995 | 0.9610 | 0.7551 | 0.8457 | ~0.97 |
| RF + Oversampling | 0.9996 | 0.9506 | 0.7857 | 0.8603 | ~0.97 |
| RF + Undersampling | 0.9641 | 0.0423 | **0.9184** | 0.0809 | **0.9780** |
| RF + Oversampling (Tuned) | 0.9996 | 0.8925 | 0.8469 | **0.8691** | ~0.97 |

### Key Findings

- **Best Recall**: Undersampling achieves 91.84% recall but with very low precision (4.23%)
- **Best F1-Score**: Baseline RF and tuned oversampling model achieve the best balance
- **Best ROC-AUC**: Undersampling achieves the highest ROC-AUC (0.9780)
- **Threshold Tuning**: Improves F1-score by adjusting the decision threshold from 0.5 to 0.3

## 💡 Key Insights

1. **Accuracy is Misleading**: All models achieve >96% accuracy, but this doesn't reflect performance on the minority class
2. **Trade-offs Exist**: Higher recall often comes at the cost of lower precision (more false positives)
3. **Undersampling**: Achieves highest recall but creates many false positives, making it impractical for production
4. **Oversampling**: Provides a good balance between precision and recall
5. **Threshold Tuning**: Can significantly improve model performance without retraining
6. **Class Weights**: Simple and effective, requiring no data preprocessing

## 📁 Project Structure

```
.
├── Sri Vinay Code.ipynb    # Main Jupyter notebook
├── README.md               # This file
├── requirements.txt        # Python dependencies
├── .gitignore             # Git ignore rules
└── LICENSE                # License file
```

## 🛠 Technologies Used

- **Python 3.x**
- **NumPy**: Numerical computations
- **Pandas**: Data manipulation and analysis
- **Scikit-learn**: Machine learning models and metrics
  - RandomForestClassifier
  - train_test_split
  - Classification metrics
- **Imbalanced-learn**: Resampling techniques
  - RandomOverSampler
  - RandomUnderSampler
- **Matplotlib**: Plotting and visualization
- **Seaborn**: Statistical data visualization
- **Jupyter Notebook**: Interactive development environment

## 👤 Author

**Sri Vinay Theeparti**

- Course: Machine Learning & Neural Networks
- Semester: 2, 2025
- Institution: University of [Your University]

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Credit Card Fraud dataset provided by TensorFlow
- Scikit-learn and imbalanced-learn communities
- Course instructors and teaching materials

## 📚 References

- Scikit-learn Documentation: https://scikit-learn.org/
- Imbalanced-learn Documentation: https://imbalanced-learn.org/
- Credit Card Fraud Detection Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

---

**Note**: This project is part of an academic assignment. For questions or suggestions, please open an issue or contact the author.

