import pandas as pd
from pathlib import Path

from feature_engineering import add_engineered_features


def main():
    base_dir = Path(__file__).resolve().parent
    input_file = base_dir / "fake_job_postings.csv"
    output_file = base_dir / "fake_job_postings_engineered.csv"

    data = pd.read_csv(input_file)
    data = add_engineered_features(data)
    data.to_csv(output_file, index=False)

    print("Feature engineering completed successfully.")
    print("Input file:", input_file)
    print("Output file:", output_file)
    print("New columns created:")
    print("- desc_length")
    print("- req_length")
    print("- company_profile_length")
    print("- has_salary")
    print("- suspicious_score")
    print("- combined_text")


if __name__ == "__main__":
    main()
