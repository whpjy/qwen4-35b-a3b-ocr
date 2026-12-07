"""Soft checks and separate normalization; never correct or replace source text."""
from datetime import date
from decimal import Decimal, InvalidOperation
import re


def validate_fields(fields):
    warnings = []
    for f in fields:
        if f.value_status != "present" or not f.canonical_key:
            continue
        raw = f.value_original
        text = re.sub(r"\s+", "", raw)
        key = f.canonical_key
        valid = True
        if key == "vin":
            f.value_normalized = text.upper()
            valid = bool(re.fullmatch(r"[A-HJ-NPR-Z0-9]{17}", f.value_normalized))
        elif key == "credit_code":
            f.value_normalized = text.upper()
            valid = bool(re.fullmatch(r"[0-9ABCDEFGHJKLMNPQRTUWXY]{18}", f.value_normalized))
        elif key in {"gross_mass", "curb_mass", "rated_load_mass", "maximum_towing_mass", "maximum_semitrailer_saddle_mass", "wheelbase", "axle_count", "tire_count", "maximum_design_speed"}:
            number = re.sub(r"(?:kg|mm|ml|毫升|毫米|千克)$", "", text, flags=re.IGNORECASE)
            try:
                value = Decimal(number)
                valid = value.is_finite() and value > 0
                if valid:
                    f.value_normalized = format(value, "f")
            except InvalidOperation:
                valid = False
        elif key in {"manufacturing_date", "issue_date", "establishment_date", "initial_registration_date"}:
            match = re.fullmatch(r"(\d{4})[-年/.](\d{1,2})[-月/.](\d{1,2})日?", text)
            if match:
                try:
                    f.value_normalized = date(*(int(x) for x in match.groups())).isoformat()
                except ValueError:
                    valid = False
            else:
                valid = False
        if not valid:
            issue = f"{key}_format_unverified"
            if issue not in f.validation_issues:
                f.validation_issues.append(issue)
            f.extraction_status = "uncertain"
            warnings.append(issue)
    return warnings
