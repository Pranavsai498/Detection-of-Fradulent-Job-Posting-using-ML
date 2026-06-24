import pandas as pd

TEXT_COLUMNS = [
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

CATEGORICAL_COLUMNS = [
    "employment_type",
    "required_experience",
    "required_education",
]

BINARY_COLUMNS = [
    "telecommuting",
    "has_company_logo",
    "has_questions",
]

ENGINEERED_NUMERIC_COLUMNS = [
    "desc_length",
    "req_length",
    "suspicious_score",
    "has_salary",
    "company_profile_length",
]

MODEL_FEATURE_COLUMNS = ["combined_text"] + CATEGORICAL_COLUMNS + BINARY_COLUMNS + ENGINEERED_NUMERIC_COLUMNS

SUSPICIOUS_WORDS = ["earn", "money", "quick", "home", "no experience", "easy"]


def count_suspicious_keywords(text):
    lowered_text = str(text).lower()
    return sum(keyword in lowered_text for keyword in SUSPICIOUS_WORDS)


def add_engineered_features(dataframe):
    data = dataframe.copy()

    for column in TEXT_COLUMNS:
        if column not in data.columns:
            data[column] = ""
        data[column] = data[column].fillna("").astype(str)

    for column in CATEGORICAL_COLUMNS:
        if column not in data.columns:
            data[column] = "Unknown"
        data[column] = data[column].fillna("Unknown").astype(str)

    for column in BINARY_COLUMNS:
        if column not in data.columns:
            data[column] = 0
        data[column] = pd.to_numeric(data[column], errors="coerce").fillna(0).astype(int)

    data["desc_length"] = data["description"].str.len()
    data["req_length"] = data["requirements"].str.len()
    data["suspicious_score"] = data["description"].apply(count_suspicious_keywords)
    data["has_salary"] = data["salary_range"].str.strip().ne("").astype(int)
    data["company_profile_length"] = data["company_profile"].str.len()
    data["combined_text"] = data[TEXT_COLUMNS].agg(" ".join, axis=1).str.strip()

    return data


def prepare_model_input(dataframe):
    engineered_data = add_engineered_features(dataframe)
    return engineered_data[MODEL_FEATURE_COLUMNS].copy()
