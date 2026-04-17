from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable


_INVALID_IDENTIFIER = re.compile(r"\W|^(?=\d)")


def _safe_field_name(name: str) -> str:
    candidate = _INVALID_IDENTIFIER.sub("_", str(name))
    return candidate or "field"


def _normalize_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return value


class DataFrame:
    def __init__(self, rows: Iterable[dict[str, Any]] | None = None) -> None:
        self._rows = [dict(row) for row in (rows or [])]
        ordered_columns: list[str] = []
        seen = set()
        for row in self._rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    ordered_columns.append(str(key))
        self.columns = ordered_columns

    def __len__(self) -> int:
        return len(self._rows)

    def itertuples(self, index: bool = False):  # noqa: ARG002
        for row in self._rows:
            yield SimpleNamespace(
                **{_safe_field_name(column): row.get(column, "") for column in self.columns}
            )

    def to_csv(self, path: str | Path, index: bool = False) -> None:  # noqa: ARG002
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.columns)
            writer.writeheader()
            for row in self._rows:
                writer.writerow({column: _normalize_value(row.get(column, "")) for column in self.columns})


def read_csv(path: str | Path, dtype: Any | None = None) -> DataFrame:  # noqa: ARG001
    input_path = Path(path)
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            normalized = {}
            for key, value in row.items():
                normalized[str(key)] = "" if value is None else str(value)
            rows.append(normalized)
    return DataFrame(rows)


__all__ = ["DataFrame", "read_csv"]
