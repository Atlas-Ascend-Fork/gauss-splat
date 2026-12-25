# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check README version tables against constraints-cann92.txt and each other."""

import argparse
import re
import sys
from pathlib import Path


PACKAGE_FIELDS = ("torch", "torch_npu", "torchvision")


def _rows(text):
    tables = []
    current = []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            current.append(line.strip())
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    parsed = []
    for table in tables:
        rows = []
        for line in table:
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if cells and all(re.fullmatch(r":?-{2,}:?", cell.replace(" ", "")) for cell in cells if cell):
                continue
            rows.append(cells)
        if rows:
            parsed.append(rows)
    return parsed


def _clean(value):
    return re.sub(r"[`*]", "", value).strip()


def _first_version(value, pattern):
    match = re.search(pattern, _clean(value))
    return match.group(1) if match else None


def _find_table(text, header_a, header_b):
    for rows in _rows(text):
        header = " ".join(rows[0])
        if header_a in header and header_b in header:
            return rows
    return None


def _parse_constraints(text):
    values = {}
    header = re.search(r"CANN\s+(\d+(?:\.\d+)+)\s*/\s*TorchNPU[^/]*/\s*Python\s+(\d+\.\d+)", text)
    if header:
        values["cann"] = header.group(1)
        values["python"] = header.group(2)
    for field, package in (("torch", "torch"), ("torch_npu", "torch-npu"), ("torchvision", "torchvision")):
        match = re.search(rf"^\s*{re.escape(package)}==([^\s#]+)", text, re.MULTILINE)
        if match:
            values[field] = match.group(1)
    return values


def _parse_system_table(rows):
    values = {}
    for row in rows[1:]:
        if len(row) < 2:
            continue
        label = _clean(row[0]).lower()
        cell = row[1]
        if label.startswith("cann"):
            values["cann"] = _first_version(cell, r"(\d+\.\d+\.\d+(?:\.RC\d+)?)")
        elif label.startswith("python"):
            values["python"] = _first_version(cell, r"(\d+\.\d+)")
        elif label.startswith("torch_npu"):
            values["torch_npu"] = _first_version(cell, r"(\d+\.\d+\.\d+(?:\.post\d+)?)")
        elif label.startswith("torchvision"):
            values["torchvision"] = _first_version(cell, r"(\d+\.\d+\.\d+(?:\+cpu)?)")
        elif label == "torch" or label.startswith("torch "):
            values["torch"] = _first_version(cell, r"(\d+\.\d+\.\d+(?:\+cpu)?)")
    return values


def _find_mapping_row(rows, token):
    for row in rows[1:]:
        if row and token in row[0]:
            return row
    return None


MAPPING_KEYS = ("master", "release_cann9.2.0", "v9.1.0-beta.3", "8.0.RC1")


def _mapping_key(row):
    first = _clean(row[0]) if row else ""
    for key in MAPPING_KEYS:
        if key in first:
            return key
    return first


def _mapping_signature(row):
    return tuple(_first_version(cell, r"(\d+(?:\.\d+)*(?:\+cpu)?)") for cell in row[1:5])


def _mapping_values(row):
    return {
        "cann": _first_version(row[1], r"(\d+\.\d+\.\d+(?:\.RC\d+)?)") if len(row) > 1 else None,
        "python": _first_version(row[2], r"(\d+\.\d+)") if len(row) > 2 else None,
        "torch": _clean(row[3]).split()[0] if len(row) > 3 else None,
        "torch_npu": _clean(row[4]).split()[0] if len(row) > 4 else None,
    }


def check_repository(root):
    root = Path(root)
    problems = []
    readme = (root / "README.md").read_text(encoding="utf-8")
    readme_en = (root / "README_en.md").read_text(encoding="utf-8")
    constraints_text = (root / "constraints-cann92.txt").read_text(encoding="utf-8")
    expected = _parse_constraints(constraints_text)
    for field in ("cann", "python", *PACKAGE_FIELDS):
        if not expected.get(field):
            problems.append({
                "file": "constraints-cann92.txt",
                "field": field,
                "expected": "declared value",
                "actual": None,
            })

    documents = (
        ("README.md", readme, "项目", "本文安装命令使用的组合", "版本选择规则", "只适用于当前 master"),
        ("README_en.md", readme_en, "Component", "Combination used", "Version selection rule",
         "apply only to the current master"),
    )
    mapping_tokens = ("release_cann9.2.0", "v9.1.0-beta.3", "v9.0.0", "v8.5.0", "8.0.RC1")
    mappings = {}
    for name, text, header_a, header_b, rule_text, scope_text in documents:
        table = _find_table(text, header_a, header_b)
        if not table:
            problems.append({
                "file": name,
                "field": "system configuration table",
                "expected": f"table containing {header_a}/{header_b}",
                "actual": "missing",
            })
            system = {}
        else:
            system = _parse_system_table(table)
        for field in ("cann", "python", *PACKAGE_FIELDS):
            actual = system.get(field)
            if actual != expected.get(field):
                problems.append({
                    "file": name,
                    "field": field,
                    "expected": expected.get(field),
                    "actual": actual,
                })

        mapping = _find_table(text, "入口 / 版本" if name == "README.md" else "Entry / version",
                              "说明" if name == "README.md" else "Notes")
        if not mapping:
            problems.append({
                "file": name,
                "field": "version mapping table",
                "expected": "mapping table with Entry/Notes columns",
                "actual": "missing",
            })
            mapping_text = ""
        else:
            mapping_text = "\n".join(" | ".join(row) for row in mapping)
            mappings[name] = {_mapping_key(row): _mapping_signature(row) for row in mapping[1:]}
            master = _find_mapping_row(mapping, "master")
            if not master:
                problems.append({
                    "file": name,
                    "field": "version mapping master row",
                    "expected": "row containing master",
                    "actual": None,
                })
            else:
                row_values = _mapping_values(master)
                for field in ("cann", "python", "torch", "torch_npu"):
                    if row_values.get(field) != expected.get(field):
                        problems.append({
                            "file": name,
                            "field": f"mapping master.{field}",
                            "expected": expected.get(field),
                            "actual": row_values.get(field),
                        })
            for token in mapping_tokens:
                if token not in mapping_text:
                    problems.append({
                        "file": name,
                        "field": "version mapping entry",
                        "expected": token,
                        "actual": None,
                    })
        if rule_text not in text:
            problems.append({
                "file": name,
                "field": "version selection rule",
                "expected": rule_text,
                "actual": "missing",
            })
        if scope_text not in text:
            problems.append({
                "file": name,
                "field": "scope statement",
                "expected": scope_text,
                "actual": "missing",
            })
    if len(mappings) == 2:
        zh, en = mappings["README.md"], mappings["README_en.md"]
        for key, values in zh.items():
            if key not in en:
                problems.append({
                    "file": "README_en.md",
                    "field": f"mapping row {key}",
                    "expected": "row present in README.md",
                    "actual": None,
                })
            elif en[key] != values:
                problems.append({
                    "file": "README_en.md",
                    "field": f"mapping row {key}",
                    "expected": values,
                    "actual": en[key],
                })
        for key in en:
            if key not in zh:
                problems.append({
                    "file": "README.md",
                    "field": f"mapping row {key}",
                    "expected": "row present in README_en.md",
                    "actual": None,
                })
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    problems = check_repository(args.root)
    if problems:
        for item in problems:
            print(f"FAIL {item['file']}: {item['field']} expected={item['expected']!r} actual={item['actual']!r}")
        return 1
    expected = _parse_constraints((args.root / "constraints-cann92.txt").read_text(encoding="utf-8"))
    print(
        "OK: README.md and README_en.md version tables match constraints-cann92.txt "
        f"(CANN {expected['cann']}, Python {expected['python']}, torch {expected['torch']}, "
        f"torch_npu {expected['torch_npu']}, torchvision {expected['torchvision']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
