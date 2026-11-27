import os, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Scripts(unittest.TestCase):
    def test_bat_files_are_ascii_crlf(self):
        """Windows 的 cmd 按 GBK 读批处理：含中文或 LF 换行都会出错（以前 run.bat 就这样坏过）。"""
        for name in ("run.bat", "diagnose.bat"):
            with open(os.path.join(ROOT, name), "rb") as fh:
                raw = fh.read()
            self.assertTrue(all(b < 128 for b in raw), name + " 含非 ASCII")
            self.assertIn(b"\r\n", raw)
            self.assertNotIn(b"\n", raw.replace(b"\r\n", b""), name)

    def test_entry_point_and_requirements(self):
        with open(os.path.join(ROOT, "app.py"), encoding="utf-8") as fh:
            self.assertIn("chemchat.ui.panel", fh.read())
        with open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8") as fh:
            req = fh.read()
        self.assertIn("rdkit", req)
        self.assertIn("pywin32", req)


if __name__ == "__main__":
    unittest.main()
