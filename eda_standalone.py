import pandas as pd
from pathlib import Path

from feature_engineering import add_engineered_features


def main():
    base_dir = Path(__file__).resolve().parent
    input_file = base_dir / "fake_job_postings.csv"
    output_file = base_dir / "eda_summary_separate.txt"

    categorical_columns = [
        "employment_type",
        "required_experience",
        "required_education",
    ]

    numeric_columns = [
        "telecommuting",
        "has_company_logo",
        "has_questions",
        "fraudulent",
        "desc_length",
        "req_length",
        "suspicious_score",
        "has_salary",
        "company_profile_length",
    ]

    data = pd.read_csv(input_file)
    data_for_summary = add_engineered_features(data)

    report_lines = []

    report_lines.append("EDA REPORT")
    report_lines.append("")
    report_lines.append("1. Dataset shape")
    report_lines.append("Rows: " + str(data.shape[0]))
    report_lines.append("Columns: " + str(data.shape[1]))
    report_lines.append("")

    report_lines.append("2. Column names")
    for column in data.columns:
        report_lines.append("- " + column)
    report_lines.append("")

    report_lines.append("3. Missing values")
    missing_values = data.isnull().sum()
    for column in data.columns:
        report_lines.append(column + ": " + str(int(missing_values[column])))
    report_lines.append("")

    report_lines.append("4. Duplicate rows")
    duplicate_count = int(data.duplicated().sum())
    report_lines.append("Duplicate rows: " + str(duplicate_count))
    report_lines.append("")

    report_lines.append("5. Class distribution")
    if "fraudulent" in data.columns:
        class_counts = data["fraudulent"].value_counts(dropna=False).sort_index()
        total_rows = len(data)

        for value, count in class_counts.items():
            percentage = round((count / total_rows) * 100, 2)
            line = "fraudulent = " + str(value) + ": " + str(int(count)) + " rows (" + str(percentage) + "%)"
            report_lines.append(line)
    else:
        report_lines.append("fraudulent column not found")
    report_lines.append("")

    report_lines.append("6. Top categorical values")
    for column in categorical_columns:
        report_lines.append(column + ":")

        if column in data.columns:
            top_values = data[column].fillna("Unknown").value_counts().head(5)
            for value, count in top_values.items():
                report_lines.append("  " + str(value) + " = " + str(int(count)))
        else:
            report_lines.append("  Column not found")

        report_lines.append("")

    report_lines.append("7. Numeric summary")
    for column in numeric_columns:
        if column in data_for_summary.columns:
            values = pd.to_numeric(data_for_summary[column], errors="coerce")
            report_lines.append(column + ":")
            report_lines.append("  min = " + str(values.min()))
            report_lines.append("  max = " + str(values.max()))
            report_lines.append("  mean = " + str(round(values.mean(), 2)))
            report_lines.append("")

    with open(output_file, "w", encoding="utf-8") as file:
        for line in report_lines:
            file.write(line + "\n")

    print("EDA completed successfully.")
    print("Input file:", input_file)
    print("Output file:", output_file)


if __name__ == "__main__":
    main()
