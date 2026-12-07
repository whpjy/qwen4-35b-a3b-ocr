from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class ProviderResult:
    text: str
    page_texts: tuple[str, ...]
    visualizations: tuple[bytes, ...]
    tokens: tuple[dict[str, Any], ...] = ()

    @property
    def page_count(self) -> int:
        return len(self.page_texts)
