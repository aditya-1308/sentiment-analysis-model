# Machine Learning Classification Pipeline

This repository contains a dual-model machine learning pipeline built to tackle both structured data classification and natural language processing tasks. It implements a custom Naive Bayes classifier from scratch to predict water potability based on chemical metrics, demonstrating foundational statistical modeling. Additionally, it integrates a fine-tuned DistilBERT model utilizing Hugging Face Transformers for sentiment polarity classification on the Amazon reviews dataset.

## Core Tech Stack
* **Language:** Python 3
* **Machine Learning Libraries:** PyTorch, Transformers (Hugging Face), Datasets
* **Data Processing & Analysis:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **Environment:** Jupyter Notebooks

## Project Structure
* `src/`: Contains all modularized Python scripts.
  * `naive_bayes_classifier.py`: Core Naive Bayes implementation.
  * `naive_bayes_inference.py`: Inference script for water potability prediction.
  * `naive_bayes_evaluation.py`: Evaluation pipeline for the custom classifier.
  * `bert_trainer.py`: Fine-tuning script for the DistilBERT model.
  * `bert_evaluation.py`: Evaluation and metrics generation for the transformer model.
* `notebooks/`: Exploratory data analysis and model experimentation notebooks for both tasks.
* `data/`: Directory for housing required datasets (e.g., `water_portability.csv`). *Note: Data files are excluded from version control.*

## Getting Started

### Prerequisites
Ensure you have Python installed along with the required dependencies. It is recommended to use a virtual environment.

```bash
pip install pandas numpy torch transformers datasets matplotlib seaborn
```

### Execution

1. **Water Potability Prediction (Naive Bayes):**
   Ensure your dataset (`water_portability.csv`) is correctly placed as required by the scripts.
   ```bash
   python src/naive_bayes_inference.py
   ```

2. **Amazon Polarity Classification (DistilBERT):**
   Execute the evaluation script to automatically pull the dataset via Hugging Face and evaluate the model's accuracy.
   ```bash
   python src/bert_evaluation.py
   ```
