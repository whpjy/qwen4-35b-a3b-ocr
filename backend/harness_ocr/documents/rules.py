from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
import yaml
DEFAULT_STANDARD_PATH=Path(__file__).resolve().parents[3]/"config/business_rules/commercial_insurance.yaml"

@dataclass(frozen=True)
class CoverageRule:
    name: str
    aliases: tuple[str, ...]
    minimum_amount: Decimal


@dataclass(frozen=True)
class CommercialInsuranceStandard:
    name: str
    version: int
    scope_note: str
    required_coverages: tuple[CoverageRule, ...]
    shared_limit_markers: tuple[str, ...]
    service_markers: tuple[str, ...]
    customer_standard_configured: bool = False


def load_commercial_insurance_standard(
    path: Path | None = None,
) -> CommercialInsuranceStandard:
    config_path = path or DEFAULT_STANDARD_PATH
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rules = tuple(
        CoverageRule(
            name=str(item["name"]).strip(),
            aliases=tuple(str(alias).strip() for alias in item["aliases"]),
            minimum_amount=Decimal(str(item.get("minimum_amount", "0.01"))),
        )
        for item in raw.get("required_coverages", [])
    )
    if not rules:
        raise ValueError("商业险标准至少需要一个必需险种")
    return CommercialInsuranceStandard(
        name=str(raw.get("name") or "商业险基础完整性标准").strip(),
        version=int(raw.get("version", 1)),
        scope_note=str(raw.get("scope_note") or "").strip(),
        required_coverages=rules,
        shared_limit_markers=tuple(
            str(item).strip() for item in raw.get("shared_limit_markers", [])
        ),
        service_markers=tuple(
            str(item).strip() for item in raw.get("service_markers", [])
        ),
        customer_standard_configured=raw.get("customer_standard_configured") is True,
    )
