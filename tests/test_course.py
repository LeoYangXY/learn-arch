"""离线检查：目录覆盖、讲义连接、样本可重算和实验入口。"""

import importlib
import re
import subprocess
import sys
import unittest
from urllib.parse import unquote, urlsplit

from tools.navigation import MARKER, ROOT, footer, lessons


class Course(unittest.TestCase):
    def test_navigation(self):
        files = lessons()
        self.assertEqual([int(p.stem) for p in files], list(range(1, 69)))
        index = (ROOT / "README.md").read_text(encoding="utf-8")
        for i, path in enumerate(files):
            with self.subTest(file=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertTrue(text.startswith(f"# 第 {path.stem} 讲｜"))
                self.assertEqual(text.count(MARKER), 1)
                self.assertTrue(text.endswith(footer(files, i)))
                self.assertIn(f"({path.relative_to(ROOT).as_posix()})", index)
                first = 1 + 4 * (i // 4)
                reference = f"references/{first:02}-{first + 3:02}.md"
                self.assertIn(reference, text)
                self.assertIn(reference, index)

    def test_local_links_and_blocks(self):
        for path in [ROOT / "README.md", *ROOT.glob("*/*.md")]:
            with self.subTest(file=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertEqual(len(re.findall(r"^```", text, re.M)) % 2, 0)
                self.assertEqual(text.count("<details>"), text.count("</details>"))
                prose = re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)
                self.assertEqual(prose.count("$$") % 2, 0)
                for dest in re.findall(r"\]\(([^)\s]+)\)", prose):
                    parsed = urlsplit(dest)
                    if parsed.scheme or not parsed.path:
                        continue
                    local = (path.parent / unquote(parsed.path)).resolve()
                    self.assertTrue(local.is_relative_to(ROOT) and local.exists(), dest)

    def test_h20_counterexample(self):
        fit = importlib.import_module("labs.07")
        with (ROOT / "labs/data/pair-c2.csv").open(encoding="utf-8") as f:
            points = fit.load_trials(f)
        self.assertEqual(len(points), 6)
        a, b = fit.fit(points[2], points[4])
        self.assertAlmostEqual(1000 / b, 439.937, places=3)
        self.assertLess(max(abs(a + b * x - y) / y for x, y in points), .006)
        self.assertLess(fit.fit(points[3], points[4])[1], 0)
        with (ROOT / "labs/data/pair-c8.csv").open(encoding="utf-8") as f:
            eight = fit.load_trials(f)
        self.assertEqual([x for x, _ in eight], [x for x, _ in points])
        self.assertGreater(points[2][1], 4 * eight[2][1])

    def test_offline_lab_entrypoints(self):
        index = (ROOT / "README.md").read_text(encoding="utf-8")
        scripts = sorted(ROOT.glob("labs/[0-9][0-9].py"))
        self.assertEqual(len(scripts), 24)
        for script in scripts:
            with self.subTest(script=script.name):
                self.assertIn(f"(labs/{script.name})", index)
                # 08.py 不加 --run 只打印计划。-S 确保不需要 site-packages。
                result = subprocess.run(
                    [sys.executable, "-S", str(script)], cwd=ROOT,
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(result.stdout.strip())


if __name__ == "__main__":
    unittest.main()
