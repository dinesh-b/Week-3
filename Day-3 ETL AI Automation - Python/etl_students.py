import json
import os
import re
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv

import pandas as pd
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()
INPUT_CSV = Path("student_enrollment_raw.csv")
OUTPUT_CSV = Path("student_enrollment_checked.csv")
MODEL_NAME = "gpt-4o-mini"

EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

SYSTEM_PROMPT = """You clean and normalize student enrollment records from CSV rows.
Apply these rules without inventing facts:
1. Student_ID: UPPERCASE, trimmed.
2. Name, Course, City: Title Case, trimmed ("" if missing/blank).
3. Email: lowercase, trimmed ("" if missing/blank/null).
4. Phone: digits only (strip spaces, dashes, country codes/symbols if not needed; keep digits string).
5. Fee_Paid: boolean (true/false). Map yes/true/paid/1 -> true; no/false/unpaid/0 -> false.
6. Enrolled_Date: Current date format : DD-MM-YYYY or MM/DD/YYYY. Convert to YYYY-MM-DD format.
7. Validation_Status: "Valid" only if Student_ID, Name, and City are non-empty, Email matches a proper email format, Phone has exactly 10 digits, and Enrolled_Date is YYYY-MM-DD. Otherwise "Invalid".
8. Validation_Reasons: short issue codes (e.g., "missing_student_id", "missing_name", "missing_city", "invalid_email", "invalid_phone", "invalid_enrolled_date").
"""


class StudentRowCleaned(BaseModel):
    Student_ID: str = ""
    Name: str = ""
    Email: str = ""
    Phone: str = ""
    Course: str = ""
    Fee_Paid: bool = False
    City: str = ""
    Enrolled_Date: str = ""
    Validation_Status: Literal["Valid", "Invalid"] = "Invalid"
    Validation_Reasons: list[str] = Field(default_factory=list)


def clean_str(val: object) -> str:
    if val is None or pd.isna(val):
        return ""
    return " ".join(str(val).strip().split())


def to_title_case(val: str) -> str:
    return val.title() if val else ""


def parse_bool_fee(val: object) -> bool:
    if isinstance(val, bool):
        return val
    s = clean_str(val).lower()
    return s in {"true", "yes", "y", "1", "paid"}


def audit_row(record: StudentRowCleaned) -> tuple[Literal["Valid", "Invalid"], str]:
    student_id = clean_str(record.Student_ID).upper()
    name = to_title_case(clean_str(record.Name))
    email = clean_str(record.Email).lower()
    phone_digits = re.sub(r"\D", "", clean_str(record.Phone))
    course = to_title_case(clean_str(record.Course))
    city = to_title_case(clean_str(record.City))
    enrolled_date = clean_str(record.Enrolled_Date)

    reasons = [clean_str(r) for r in record.Validation_Reasons if clean_str(r)]

    checks = [
        (not student_id, "missing_student_id"),
        (not name, "missing_name"),
        (not city, "missing_city"),
        (not EMAIL_RE.match(email), "invalid_email"),
        (len(phone_digits) != 10, "invalid_phone"),
        (not DATE_RE.match(enrolled_date), "invalid_enrolled_date"),
    ]
    for failed, code in checks:
        if failed and code not in reasons:
            reasons.append(code)

    status: Literal["Valid", "Invalid"] = "Invalid" if reasons else "Valid"
    return status, ", ".join(reasons)


def process_record(client: OpenAI, row: dict) -> dict:
    response = client.responses.parse(
        model=MODEL_NAME,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(row, default=str)},
        ],
        text_format=StudentRowCleaned,
        temperature=0,
    )
    cleaned: StudentRowCleaned = response.output_parsed
    status, reasons = audit_row(cleaned)

    return {
        "Student_ID": clean_str(cleaned.Student_ID).upper(),
        "Name": to_title_case(clean_str(cleaned.Name)),
        "Email": clean_str(cleaned.Email).lower(),
        "Phone": re.sub(r"\D", "", clean_str(cleaned.Phone)),
        "Course": to_title_case(clean_str(cleaned.Course)),
        "Fee_Paid": bool(cleaned.Fee_Paid),
        "City": to_title_case(clean_str(cleaned.City)),
        "Enrolled_Date": clean_str(cleaned.Enrolled_Date),
        "Validation_Status": status,
        "Validation_Reasons": reasons,
    }


def run_etl(input_csv: Path = INPUT_CSV, output_csv: Path = OUTPUT_CSV) -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set.")

    # dtype=str and keep_default_na=False preserve leading zeros and raw blanks
    df = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    client = OpenAI()

    output_rows = []
    for row in df.to_dict(orient="records"):
        normalized_input = {k: clean_str(v) for k, v in row.items()}
        normalized_input["Fee_Paid"] = parse_bool_fee(normalized_input.get("Fee_Paid", ""))
        output_rows.append(process_record(client, normalized_input))

    out_df = pd.DataFrame(output_rows)
    out_df.to_csv(output_csv, index=False)
    print(f"Saved {len(out_df)} rows to {output_csv}")


if __name__ == "__main__":
    run_etl()
