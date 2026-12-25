# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def load_checker():
    path = ROOT / "scripts" / "check_readme_versions.py"
    spec = importlib.util.spec_from_file_location("check_readme_versions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReadmeVersionConsistencyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name in ("README.md", "README_en.md", "constraints-cann92.txt"):
            shutil.copyfile(ROOT / name, self.root / name)
        self.checker = load_checker()

    def fields(self, problems):
        return {(item["file"], item["field"]) for item in problems}

    def replace_once(self, path, old, new):
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1), encoding="utf-8")

    def test_repository_documents_are_consistent(self):
        self.assertEqual([], self.checker.check_repository(ROOT))
        self.assertEqual([], self.checker.check_repository(self.root))

    def test_chinese_cann_drift_is_detected(self):
        self.replace_once(self.root / "README.md",
                          "| CANN | **推荐 9.2.0 及以上；以下组合使用 9.2.0** |",
                          "| CANN | **推荐 9.1.0 及以上；以下组合使用 9.1.0** |")
        self.assertIn(("README.md", "cann"), self.fields(self.checker.check_repository(self.root)))

    def test_english_torch_drift_is_detected(self):
        self.replace_once(self.root / "README_en.md",
                          "| torch | **2.12.0+cpu** |",
                          "| torch | **2.11.0+cpu** |")
        self.assertIn(("README_en.md", "torch"), self.fields(self.checker.check_repository(self.root)))

    def test_constraints_change_requires_readme_update(self):
        self.replace_once(self.root / "constraints-cann92.txt",
                          "torch==2.12.0+cpu", "torch==2.11.0+cpu")
        fields = self.fields(self.checker.check_repository(self.root))
        self.assertIn(("README.md", "torch"), fields)
        self.assertIn(("README_en.md", "torch"), fields)

    def test_missing_historical_tag_mapping_is_detected(self):
        path = self.root / "README.md"
        lines = path.read_text(encoding="utf-8").splitlines()
        lines = [line for line in lines if "`v9.1.0-beta.3` / `v9.0.0` / `v8.5.0` 标签" not in line]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        problems = self.checker.check_repository(self.root)
        self.assertTrue(any(item["field"] == "version mapping entry" and item["expected"] == "v9.0.0"
                            for item in problems))

    def test_historical_row_drift_between_languages_is_detected(self):
        self.replace_once(self.root / "README_en.md",
                          "| `v9.1.0-beta.3` / `v9.0.0` / `v8.5.0` tags | 8.5.0 or later |",
                          "| `v9.1.0-beta.3` / `v9.0.0` / `v8.5.0` tags | 9.2.0 or later |")
        self.assertIn(("README_en.md", "mapping row v9.1.0-beta.3"),
                      self.fields(self.checker.check_repository(self.root)))

    def test_missing_selection_rule_is_detected(self):
        self.replace_once(self.root / "README_en.md",
                          "Version selection rule:", "How to select:")
        self.assertIn(("README_en.md", "version selection rule"),
                      self.fields(self.checker.check_repository(self.root)))


if __name__ == "__main__":
    unittest.main()
