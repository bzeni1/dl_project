# Deep Learning Class (VITMMA19) Project Work 

### Project Information

- **Selected Topic**: Legal Text Decoder
- **Student Name**: Benedek Zentai
- **Aiming for +1 Mark**: No

### Problem Description

General Terms and Conditions (Általános Szerződési Feltételek in Hungarian) classification on a scale 1-5, where data is labelled by various course students

- **1** — Nagyon nehezen érthető (Particularly difficult to understand)
- **2** — Nehezen érthető (Difficult to understand)
- **3** — Többé-kevésbé érthető (More-or-Less understandable)
- **4** — Érthető (Understandable)
- **5** — Könnyen érthető (Easy to understand)


### Docker Instructions

This project is containerized using Docker. Follow the instructions below to build and run the solution.

#### Build

Run the following command in the root directory of the repository to build the Docker image:

```bash
docker build -t dl-project .
```

#### Run

To run the solution, use the following command. 

**To capture the logs for submission (required), redirect the output to a file:**

```bash
docker run -v "$(pwd)/data:/app/data" -v "$(pwd)/out:/app/out" dl-project > log/run.log 2>&1

```

*   The container is configured to run every step (data preprocessing, training, evaluation, inference).

#### Model and training
- Using HuBERT transformer as a base encoder with 12 transformer layers.
- Lower encoder layers are frozen (last 8) mainly due to cpu limitations
- Classification head follows as: Linear --> GELU --> Dropout
- Total parameters around ~111M (both frozen and trainable parameters are logged)

- Maximum sequence length: 256
- Number of epochs: 6 (early stopping implemented)
- Learning rate: 3e-6
- Batch Size: 8
- AdamW optimizer with separate learning rates for Encoder and Classification head
- Loss function by Cross-entropy loss and class weighting (also added label smoothing)
- Early stopping (based on val. acc) for regularization and stability
- Checkpointing by saving best model automatically (also based on val. acc)

#### Evaluation
- Exact accuracy
- Within-1 accuracy
- Within-2 accuracy
- Per-class precision, recall, F1 score

#### Visual outputs (below)

- Training curves
![Training Curves](out/eval/training_curves.png)

- Confusion Matrix (validation)
![Confusion Matrix val](out/eval/confusion_matrix_validation.png)

- Confusion Matrix (test)
![Confusion Matrix test](out/eval/confusion_matrix_test.png)

#### Results
The trained HuBERT model beats the baseline model in accuracy. Both training and validation loss decrease monotonically across epochs, with no divergence between the curves. Validation loss remains consistently lower than training loss, suggesting good generalization rather than memorization.

Training accuracy improves steadily from a low initial value and approaches the validation accuracy by the final epoch. Validation accuracy increases early, plateaus around epochs 3–4, and shows a slight dip at the end, but remains close to training accuracy. Overall, the final performance stabilizes at ~45% accuracy, indicating moderate predictive capability for this 5-class problem.

Across both the validation and test confusion matrices, the model shows a clear, consistent classification pattern rather than random behavior. Predictions are concentrated along the diagonal for the higher-index classes, especially T5, which is classified reliably in both dataset. For the lower and middle classes (T1–T4), misclassifications are systematic rather than erratic. Errors tend to occur between neighboring or higher classes, suggesting an ordinal or progression-type confusion: earlier classes are frequently pushed toward later predictions (e.g. T2 → P3/P4, T3 → P4/P5). This pattern appears in both validation and test matrices.

These results should be interpreted in light of training constraints. Due to limited computational resources and CPU-based training, the model capacity, number of epochs, and hyperparameter exploration were necessarily restricted. As a result, the current performance likely underestimates the model’s full potential.

### File Structure and Functions

The repository is structured as follows:

- **`src/`**: Contains the source code for the machine learning pipeline.
    - `01-data-preprocessing.py`: Data download, cleaning and csv preparation Saves train and test csv (where test is data from certain students) and original data from zip url by students to /data/final and /data/original.
    - `02-training.py`: Fine tuning the HuBERT model. Saves training history csv and best model.pt to /out/model.
    - `03-evaluation.py`: Evaluating the trained model on test data and generating metrics. Saves conf matrices plots and training loss curves to /out/eval.
    - `04-inference.py`: Running the model on unseen, new texts to generate predictions.
    - `config.py`: Configuration file containing hyperparameters (e.g., epochs) and paths.
    - `utils.py`: Logger implementation.

- **`notebook/`**: Contains Jupyter notebooks for analysis and experimentation.
    - `01-data-exploration.ipynb`: Initial exploratory data analysis (EDA) and visualization.
    - `02-label-analysis.ipynb`: Analyzing the distribution and properties of the target labels needed for the project.
    - `baseline.ipynb`: Baseline model for the problem. We aim to beat its accuracy by training a higher level model especially suited for the task. (TF-IDF + Linear SVM).

- **`log/`**: Contains log files.
    - `run.log`: Example log file showing the output of a successful training run. Contains log for all the py files in order (preprocessing, training, evaluation, inference).

- **`out/`**: Contains log files.
    - **`eval`**: 
        - `training_curves.png`: Loss monitoring during training
        - `confusion_matrix_test.png`: Confusion Matrix on Test data
        - `confusion_matrix_validation.png`: Confusion Matrix on Validation data

- **Root Directory**:
    - `Dockerfile`: Configuration file for building the Docker image with the necessary environment and dependencies.
    - `requirements.txt`: List of Python dependencies required for the project.
    - `run.sh`: Determining the pipeline.
    - `README.md`: Project documentation and instructions.

