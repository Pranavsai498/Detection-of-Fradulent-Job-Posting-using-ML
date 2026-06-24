"""Predict whether a job posting is fake or real."""

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

import joblib
import pandas as pd

from feature_engineering import prepare_model_input
try:
    from PIL import Image
    import pytesseract
except ImportError:
    Image = None
    pytesseract = None
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "final_complete_fake_job_model.pkl"
COMMON_TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]
DEFAULT_JOB_FIELDS = {
    "title": "",
    "location": "",
    "department": "",
    "salary_range": "",
    "company_profile": "",
    "description": "",
    "requirements": "",
    "benefits": "",
    "industry": "",
    "function": "",
    "employment_type": "Unknown",
    "required_experience": "Unknown",
    "required_education": "Unknown",
    "telecommuting": 0,
    "has_company_logo": 0,
    "has_questions": 0,
}
STRUCTURED_ARGUMENT_FIELDS = tuple(DEFAULT_JOB_FIELDS)
OCR_PREVIEW_FIELDS = (
    "title",
    "location",
    "salary_range",
    "employment_type",
    "required_experience",
    "required_education",
)
REMOTE_MARKERS = ("remote", "work from home", "wfh", "telecommute")

SINGLE_LINE_FIELD_ALIASES = {
    "location": {"location"},
    "department": {"department", "team"},
    "salary_range": {"salary", "salary range", "compensation"},
    "employment_type": {"employment type", "job type", "type"},
    "required_experience": {"required experience", "experience", "experience level"},
    "required_education": {"required education", "education", "education level"},
    "industry": {"industry"},
    "function": {"function", "job function"},
}

SECTION_FIELD_ALIASES = {
    "company_profile": {"company profile", "about us", "about company"},
    "description": {"job description", "description", "role description", "position summary"},
    "requirements": {"requirements", "qualifications", "required skills", "skills required"},
    "benefits": {"benefits", "perks", "what we offer"},
}

def load_model():
    if not MODEL_PATH.exists():
        print(f"Error: model file not found: {MODEL_PATH}")
        sys.exit(1)
    return joblib.load(MODEL_PATH)

def configure_tesseract():
    if pytesseract is None:
        return
    executable = shutil.which("tesseract")
    if executable:
        pytesseract.pytesseract.tesseract_cmd = executable
        return
    for candidate_path in COMMON_TESSERACT_PATHS:
        if os.path.exists(candidate_path):
            pytesseract.pytesseract.tesseract_cmd = candidate_path
            return

def prompt_text(label, default=""):
    suffix = f" (press Enter to use {default})" if default else ""
    return input(f"{label}{suffix}: ").strip() or default

def prompt_binary(label, default=0):
    while True:
        value = input(f"{label} (0 or 1, press Enter to use {default}): ").strip()
        if value == "":
            return default
        if value in {"0", "1"}:
            return int(value)
        print("Enter only 0 or 1, or press Enter.")

def normalize_label(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

def split_label_and_value(line):
    if ":" in line:
        label, value = line.split(":", 1)
        return normalize_label(label), value.strip()
    if " - " in line:
        label, value = line.split(" - ", 1)
        return normalize_label(label), value.strip()
    return normalize_label(line), ""

def resolve_alias(label, alias_map):
    for field_name, aliases in alias_map.items():
        if label in aliases:
            return field_name
    return None

def infer_employment_type(text):
    lowered = text.lower()
    if "full-time" in lowered or "full time" in lowered:
        return "Full-time"
    if "part-time" in lowered or "part time" in lowered:
        return "Part-time"
    if "contract" in lowered:
        return "Contract"
    if "temporary" in lowered:
        return "Temporary"
    if "internship" in lowered or "intern" in lowered:
        return "Internship"
    return "Unknown"

def infer_required_experience(text):
    lowered = text.lower()
    if "entry level" in lowered:
        return "Entry level"
    if "mid-senior" in lowered or "senior level" in lowered:
        return "Mid-Senior level"
    if "associate" in lowered:
        return "Associate"
    if "director" in lowered:
        return "Director"
    if "executive" in lowered:
        return "Executive"
    if "internship" in lowered or "no experience" in lowered:
        return "Not Applicable"
    return "Unknown"

def infer_required_education(text):
    lowered = text.lower()
    if "phd" in lowered or "doctorate" in lowered:
        return "Doctorate"
    if "master" in lowered:
        return "Master's Degree"
    if "bachelor" in lowered or "graduate degree" in lowered:
        return "Bachelor's Degree"
    if "high school" in lowered:
        return "High School or equivalent"
    return "Unknown"

def extract_text_from_image(image_path):
    if Image is None or pytesseract is None:
        print("Error: Image input requires pytesseract and Pillow.")
        print("Install them with: pip install pytesseract pillow")
        sys.exit(1)
    if not os.path.exists(image_path):
        print(f"Error: Image file not found: {image_path}")
        sys.exit(1)
    try:
        with Image.open(image_path) as image:
            text = pytesseract.image_to_string(image)
    except pytesseract.TesseractNotFoundError:
        print("Error: Tesseract OCR engine is not installed or not available in PATH.")
        print("Install Tesseract on Windows and then restart the terminal.")
        sys.exit(1)
    cleaned_text = text.strip()
    if not cleaned_text:
        print("Error: No text was detected in the image.")
        sys.exit(1)
    return cleaned_text

def parse_job_fields_from_text(raw_text):
    job_fields = DEFAULT_JOB_FIELDS.copy()
    cleaned_text = re.sub(r"\r\n?", "\n", raw_text)
    cleaned_text = re.sub(r"[ \t]+", " ", cleaned_text)
    lines = [line.strip() for line in cleaned_text.split("\n") if line.strip()]
    section_buffers = {field_name: [] for field_name in SECTION_FIELD_ALIASES}
    current_section = None

    for line in lines:
        normalized_line = normalize_label(line)
        label, value = split_label_and_value(line)
        section_field = resolve_alias(label, SECTION_FIELD_ALIASES) or resolve_alias(normalized_line, SECTION_FIELD_ALIASES)
        single_line_field = resolve_alias(label, SINGLE_LINE_FIELD_ALIASES)

        if section_field:
            current_section = section_field
            if value:
                section_buffers[current_section].append(value)
            continue
        if single_line_field:
            if value:
                job_fields[single_line_field] = value
            current_section = None
            continue
        if not job_fields["title"] and current_section is None and len(line) <= 120:
            job_fields["title"] = line
            continue
        if current_section:
            section_buffers[current_section].append(line)
    for field_name, values in section_buffers.items():
        if values:
            job_fields[field_name] = " ".join(values).strip()

    if not job_fields["description"]:
        job_fields["description"] = " ".join(lines)

    if job_fields["employment_type"] == "Unknown":
        job_fields["employment_type"] = infer_employment_type(cleaned_text)

    if job_fields["required_experience"] == "Unknown":
        job_fields["required_experience"] = infer_required_experience(cleaned_text)

    if job_fields["required_education"] == "Unknown":
        job_fields["required_education"] = infer_required_education(cleaned_text)
    combined_text = " ".join(
        [
            job_fields["location"],
            job_fields["description"],
            job_fields["requirements"],
            job_fields["benefits"],
        ]
    ).lower()
    job_fields["telecommuting"] = int(any(marker in combined_text for marker in REMOTE_MARKERS))
    return job_fields

def get_manual_job_fields():
    print("\nEnter the job details. Press Enter to use a blank value or the shown default.")
    job_fields = DEFAULT_JOB_FIELDS.copy()
    job_fields["title"] = prompt_text("Title")
    job_fields["location"] = prompt_text("Location")
    job_fields["department"] = prompt_text("Department")
    job_fields["salary_range"] = prompt_text("Salary range")
    job_fields["company_profile"] = prompt_text("Company profile")
    job_fields["description"] = prompt_text("Description")
    job_fields["requirements"] = prompt_text("Requirements")
    job_fields["benefits"] = prompt_text("Benefits")
    job_fields["industry"] = prompt_text("Industry")
    job_fields["function"] = prompt_text("Function")
    job_fields["employment_type"] = prompt_text("Employment type", default="Unknown")
    job_fields["required_experience"] = prompt_text("Required experience", default="Unknown")
    job_fields["required_education"] = prompt_text("Required education", default="Unknown")
    job_fields["telecommuting"] = prompt_binary("Telecommuting", default=0)
    job_fields["has_company_logo"] = prompt_binary("Has company logo", default=0)
    job_fields["has_questions"] = prompt_binary("Has screening questions", default=0)
    return job_fields

def build_job_dataframe(job_fields):
    return prepare_model_input(pd.DataFrame([job_fields]))

def predict_job(model, job_fields):
    job_dataframe = build_job_dataframe(job_fields)
    prediction = model.predict(job_dataframe)[0]
    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(job_dataframe)[0][1]
    else:
        probability = None
    return prediction, probability

def print_extracted_image_fields(job_fields):
    print("\n--- OCR extracted fields ---")
    for field_name in OCR_PREVIEW_FIELDS:
        print(f"{field_name.replace('_', ' ').title()}: {job_fields[field_name] or 'Not found'}")

    description_preview = job_fields["description"][:300]
    if len(job_fields["description"]) > 300:
        description_preview += "..."
    print(f"Description Preview: {description_preview or 'Not found'}")

def parse_args():
    parser = argparse.ArgumentParser(description="Predict whether a job posting is fake.")
    parser.add_argument("--image", help="Path to a job posting image.")
    parser.add_argument("--title", help="Job title.")
    parser.add_argument("--location", help="Job location.")
    parser.add_argument("--department", help="Job department.")
    parser.add_argument("--salary-range", dest="salary_range", help="Salary range.")
    parser.add_argument("--company-profile", dest="company_profile", help="Company profile.")
    parser.add_argument("--description", help="Job description.")
    parser.add_argument("--requirements", help="Job requirements.")
    parser.add_argument("--benefits", help="Job benefits.")
    parser.add_argument("--industry", help="Industry.")
    parser.add_argument("--function", help="Function.")
    parser.add_argument("--employment-type", dest="employment_type", help="Employment type.")
    parser.add_argument("--required-experience", dest="required_experience", help="Required experience.")
    parser.add_argument("--required-education", dest="required_education", help="Required education.")
    parser.add_argument("--telecommuting", type=int, choices=[0, 1], help="Telecommuting flag.")
    parser.add_argument("--has-company-logo", dest="has_company_logo", type=int, choices=[0, 1], help="Company logo flag.")
    parser.add_argument("--has-questions", dest="has_questions", type=int, choices=[0, 1], help="Screening questions flag.")
    return parser.parse_args()

def has_structured_arguments(args):
    return any(getattr(args, field_name) is not None for field_name in STRUCTURED_ARGUMENT_FIELDS)

def job_fields_from_arguments(args):
    job_fields = DEFAULT_JOB_FIELDS.copy()
    for field_name in STRUCTURED_ARGUMENT_FIELDS:
        value = getattr(args, field_name, None)
        if value is not None:
            job_fields[field_name] = value
    return job_fields

def main():
    args = parse_args()
    configure_tesseract()

    if args.image and has_structured_arguments(args):
        print("Error: use either --image or structured job arguments, not both.")
        sys.exit(1)
    model = load_model()
    if args.image:
        ocr_text = extract_text_from_image(args.image)
        job_fields = parse_job_fields_from_text(ocr_text)
        print_extracted_image_fields(job_fields)
    elif has_structured_arguments(args):
        job_fields = job_fields_from_arguments(args)
    else:
        mode = prompt_text("Choose input mode (arguments/image)", default="arguments").lower()
        if mode.startswith("i"):
            image_path = prompt_text("Image file path")
            ocr_text = extract_text_from_image(image_path)
            job_fields = parse_job_fields_from_text(ocr_text)
            print_extracted_image_fields(job_fields)
        else:
            job_fields = get_manual_job_fields()
    prediction, probability = predict_job(model, job_fields)
    if prediction == 1:
        print("\nPrediction: Fake job posting")
    else:
        print("\nPrediction: Real job posting")
    if probability is not None:
        print(f"Fraud probability: {probability:.2%}")
    else:
        print("Fraud probability: unavailable for this model")

if __name__ == "__main__":
    main()