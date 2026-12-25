# Predictive Maintenance Using Machine Learning (IT7207)

## Project overview
This student capstone uses the **AI4I 2020 Predictive Maintenance** dataset to classify machine failure (0 = no failure, 1 = failure). It uses data preprocessing, a Random Forest classifier, model evaluation, and an attempted AWS SageMaker deployment.

## Dataset and citation
AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository. DOI: https://doi.org/10.24432/C5HS5C (CC BY 4.0). The dataset is synthetic and does **not** predict the number of days until a failure.

The six raw inputs are Type, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], and Tool wear [min]. The target is Machine failure. Identifier fields and failure-mode indicators are not used as model features.

## GitHub Repository
Repository:
https://github.com/ReemAlmahmood/Predictive_Maintenance_ML
Commit ID: 8e201b0

## Main files

- `05_Dataset/ai4i2020.csv`: Original AI4I 2020 dataset.
- `01_Data_Preparation/01_Data_Preparation.ipynb`: Feature selection, encoding, splitting, and scaling.
- `02_Model_Training/02_Model_Training.ipynb`: Random Forest model training and evaluation.
- `03_AWS_Deployment/03_AWS_Deployment_GitHub_Clean.ipynb`: AWS SageMaker deployment attempt; endpoint creation was blocked by IAM permissions.
- `04_Testing_Evaluation/04_Testing_Evaluation.ipynb`: Local model testing and evaluation.
- `01_Data_Preparation/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`: Processed training and testing datasets.
- `06_Model_Artifacts/scaler.joblib`, `feature_columns.joblib`: Saved preprocessing artifacts.
- `06_Model_Artifacts/random_forest_model.joblib`: Saved trained Random Forest model.
- `04_Testing_Evaluation/phase5_evaluation_results.csv`, `phase5_confusion_matrix.png`: Evaluation results.
- `predict.py`, `example_input.json`, `test_predict.py`: Local inference and tests.
- `requirements.txt`: Python dependencies.
- `data_dictionary.md`: Dataset feature descriptions.

## Setup
Use Python 3.10 where possible. The project deployment notebook documents a **scikit-learn 1.2.2** compatible environment; serialized models may require the original compatible scikit-learn version. Install packages:

```bash
python -m pip install -r requirements.txt
```

If loading the model fails due to a version mismatch, recreate it by running `01_Data_Preparation.ipynb` and `02_Model_Training.ipynb` with the dataset in the same working directory. The notebooks save files to the current working directory.

## Train and evaluate
1. The original dataset is stored in `05_Dataset/ai4i2020.csv`.
2. Open `01_Data_Preparation/01_Data_Preparation.ipynb`. To rerun it, make sure its dataset path points to `05_Dataset/ai4i2020.csv`, or place a working copy of the CSV in the notebook's expected location.
3. Run the data preparation notebook in order. It creates the training/testing datasets and preprocessing artifacts.
4. Open `02_Model_Training/02_Model_Training.ipynb`. Make sure it can access the prepared datasets and preprocessing files before running it. It trains a Random Forest with 100 trees, `random_state=42`, and balanced class weights.
5. The saved model and preprocessing files are provided in `06_Model_Artifacts/`.
6. Review `04_Testing_Evaluation/04_Testing_Evaluation.ipynb` and the evaluation results in the same folder. The notebook expects `random_forest_deploy.joblib`, a deployment-compatible retrained artifact that is not included in this repository. The provided `predict.py` uses `random_forest_model.joblib` instead.


## Local prediction

The trained model and preprocessing artifacts are stored in `06_Model_Artifacts/`. Before running `predict.py`, ensure that the script's model, scaler, and feature-column paths point to this folder. The inference commands below are intended to run from the repository's main directory.
The example client accepts **raw**, unscaled machine readings and applies the saved scaler and one-hot encoding before inference.

```bash
python predict.py --input example_input.json
python -m unittest test_predict.py
```

The input JSON uses `type`, `air_temperature_k`, `process_temperature_k`, `rotational_speed_rpm`, `torque_nm`, and `tool_wear_min`. Predictions return a class and model version label. This is a local inference example, **not a live SageMaker endpoint**.

## Results
Held-out test set: 2,000 rows. Recorded accuracy: 0.9800; failure precision: 0.9667; failure recall: 0.4265; failure F1: 0.5918. Confusion matrix: [[1931, 1], [39, 29]]. High overall accuracy does not imply strong failure detection: the model misses 39 of 68 failures in the test set.

## AWS deployment status and cleanup
The model was packaged and uploaded to Amazon S3 during the AWS lab. A real-time SageMaker endpoint could not be created because of AWS Academy IAM permission restrictions. A SageMaker Batch Transform job (`predictive-maintenance-batch-test-01`) was submitted but **failed**: the model container did not respond successfully to the `/ping` health check. Therefore, **cloud-hosted inference was not completed**. Local/Jupyter inference was successfully used as an alternative for testing predictions.

During resource cleanup, the attempt to stop the SageMaker notebook instance (`MyNotebook`) returned an `AccessDeniedException` for `sagemaker:StopNotebookInstance`; the instance was still shown as `InService` at the time of the check. An AWS Academy administrator/tutor should verify and stop any remaining resources. Do not claim that a live endpoint or a successful Batch Transform job exists.

## Limitations
Synthetic dataset; class imbalance; low failure recall; no time-to-failure estimate; AWS endpoint unavailable and Batch Transform unsuccessful in this lab. The example validation checks format and finite numeric inputs but does not establish engineering-safe operating ranges. Model files from untrusted sources should never be loaded with joblib/pickle.

## Privacy and reproducibility
Do not publish AWS credentials, session tokens, private account details, or sensitive notebook outputs. Review all notebooks before publishing, especially the AWS deployment notebook. The deployment notebook contains AWS Academy account-specific role and bucket identifiers (not secret keys). For use in another AWS account, update those values or replace them with environment variables/configuration. The repository should not contain your student ID.
