import pandas as pd
from pathlib import Path


def main():
    base_dir = Path(__file__).resolve().parent
    input_file = base_dir / "fake_job_postings.csv"
    output_file = base_dir / "fake_job_postings_preprocessed_separate.csv"

    text_columns = [
        "title",
        "location",
        "department",
        "salary_range",
        "company_profile",
        "description",
        "requirements",
        "benefits",
        "industry",
        "function",
    ]

    categorical_columns = [
        "employment_type",
        "required_experience",
        "required_education",
    ]

    binary_columns = [
        "telecommuting",
        "has_company_logo",
        "has_questions",
    ]

    data = pd.read_csv(input_file)
    for column in text_columns:
        if column not in data.columns:
            data[column] = ""
        data[column] = data[column].fillna("").astype(str)
    for column in categorical_columns:
        if column not in data.columns:
            data[column] = "Unknown"
        data[column] = data[column].fillna("Unknown").astype(str)
    for column in binary_columns:
        if column not in data.columns:
            data[column] = 0
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0).astype(int)
    if "fraudulent" in data.columns:
        data["fraudulent"] = pd.to_numeric(data["fraudulent"], errors="coerce").fillna(0).astype(int)
    data = data.drop_duplicates()
    if "job_id" in data.columns:
        data = data.drop(columns=["job_id"])
    data.to_csv(output_file, index=False)
    print("Data preprocessing completed successfully.")
    print("Input file:", input_file)
    print("Output file:", output_file)
    print("Final shape:", data.shape)


if __name__ == "__main__":
    main()
