"""用小样本检查正常清洗和异常分支。执行 python -m unittest test_cleaning。"""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from dataset import ROOT, load_data


class CleaningTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "toy.csv"
        self.d = pd.read_csv(ROOT / "data/features32.csv", nrows=300)

    def test_remove(self):
        dirty = self.d.iloc[:4].copy()
        dirty.loc[0, "code"] = 3
        dirty.loc[1, "P_L_alpha"] = np.inf
        dirty.loc[2, "trial"] = -4
        pd.concat([self.d, dirty]).to_csv(self.path, index=False)
        clean, log = load_data(self.path)
        self.assertEqual((len(clean), log.removed.sum()), (300, 4))

    def test_conflict(self):
        self.d.loc[1, "trial"] = self.d.loc[0, "trial"]
        self.d.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "冲突"):
            load_data(self.path)

    def test_missing(self):
        with self.assertRaises(FileNotFoundError):
            load_data(self.path)
        self.d.drop(columns="code").to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "缺少必要字段"):
            load_data(self.path)

    def test_too_few(self):
        self.d.head(6).to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "至少 5 次"):
            load_data(self.path)
