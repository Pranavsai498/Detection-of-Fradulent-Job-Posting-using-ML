# Detection of Fraudulent Job Posting using Machine Learning

This project uses machine learning to detect whether a job posting is real or fraudulent. It trains a text-and-metadata based classification model using job posting details such as title, company profile, description, requirements, benefits, employment type, education, experience, and other posting features.

## Project Overview

Fake job postings can mislead job seekers and expose them to scams. This project helps identify suspicious job advertisements by analyzing posting content and structured job attributes. The model uses text processing, feature engineering, and logistic regression to classify postings as real or fake.

## Features

- Data preprocessing for missing values and inconsistent fields
- Exploratory Data Analysis report
- Feature engineering from job descriptions and metadata
- TF-IDF vectorization for text-based features
- Logistic Regression classification model
- Class weighting to handle imbalanced data
- Model saving using Joblib
- Single job posting prediction from manual inputs or command-line arguments
- Optional OCR support to extract job details from an image

## Dataset

The project uses a fake job postings dataset containing job-related fields such as:

- Title
- Location
- Department
- Salary range
- Company profile
- Description
- Requirements
- Benefits
- Employment type
- Required experience
- Required education
- Industry
- Function
- Fraudulent label

The target column is `fraudulent`, where:

- `0` means real job posting
- `1` means fake job posting

## Project Structure

```text
.
├── main.py
├── predict_one.py
├── feature_engineering.py
├── data_preprocessing_standalone.py
├── eda_standalone.py
├── feature_engineering_standalone.py
├── eda_summary_separate.txt
├── requirements.txt
├── fake_job_postings.csv
├── fake_job_postings_engineered.csv
└── final_complete_fake_job_model.pkl
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Pillow
- PyTesseract

## Installation

Clone the repository:

```bash
git clone https://github.com/Pranavsai498/Detection-of-Fradulent-Job-Posting-using-ML.git
cd Detection-of-Fradulent-Job-Posting-using-ML
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

Run the training script:

```bash
python main.py
```

This script:

- Loads the engineered dataset
- Splits the data into train, validation, and test sets
- Tunes selected hyperparameters
- Trains the final model
- Prints accuracy, classification report, and confusion matrix
- Saves the trained model as `final_complete_fake_job_model.pkl`

## Predict a Job Posting

Run the prediction script:

```bash
python predict_one.py
```

You can enter job details manually when prompted.

You can also pass job details through command-line arguments:

```bash
python predict_one.py --title "Data Entry Operator" --location "Remote" --description "Earn money quickly from home with no experience" --requirements "Basic computer knowledge" --employment-type "Part-time" --telecommuting 1
```

Example output:

```text
Prediction: Fake job posting
Fraud probability: 82.45%
```

## Image-Based Prediction

The project also supports extracting job posting text from an image using OCR:

```bash
python predict_one.py --image path/to/job_posting_image.png
```

For image input, install Tesseract OCR on your system and make sure it is available in your PATH.

## Model Approach

The model combines multiple feature types:

- TF-IDF features from combined job posting text
- One-hot encoded categorical features
- Binary features such as telecommuting, company logo, and screening questions
- Engineered numeric features such as description length, requirements length, salary availability, suspicious keyword score, and company profile length

The final classifier is a Logistic Regression model trained with balanced class weights to better handle the small number of fraudulent postings.

## Results

The model evaluates performance using:

- Accuracy
- F1-score
- Classification report
- Confusion matrix

Because fraudulent postings are less common than real postings, F1-score and class-wise recall are important metrics for judging model quality.

## Future Improvements

- Add more advanced NLP models
- Build a web interface for easy job posting checks
- Improve OCR field extraction
- Add more suspicious keyword and pattern-based features
- Deploy the model as an API

## Author

Pranav Sai
