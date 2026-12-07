import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class FrontendContractTests(unittest.TestCase):
    def test_every_javascript_element_lookup_exists_once_in_html(self):
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
        html_ids = re.findall(r'id="([^"]+)"', html)
        referenced_ids = set(re.findall(r"\$\('([^']+)'\)", script))
        self.assertEqual(len(html_ids), len(set(html_ids)), "HTML ids must be unique")
        self.assertFalse(referenced_ids - set(html_ids),
                         f"JavaScript references missing IDs: {sorted(referenced_ids-set(html_ids))}")

    def test_page_uses_existing_static_assets(self):
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        for path in ("styles.css", "components.css", "app.js"):
            self.assertTrue((ROOT / "web" / path).is_file())
        self.assertIn('/static/styles.css', html)
        self.assertIn('/static/components.css', html)
        self.assertIn('/static/app.js', html)

    def test_sidebar_toggle_and_auto_detection_hooks_exist(self):
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        script = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
        self.assertIn('id="sidebar-toggle"', html)
        self.assertIn('id="sidebar-restore"', html)
        self.assertIn('/api/detections', script)


if __name__ == "__main__":
    unittest.main()
