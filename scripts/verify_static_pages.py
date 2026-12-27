import functools
import http.server
import os
import threading
import time
from playwright.sync_api import sync_playwright

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")


def main():
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=DOCS)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8765), handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    errors = []
    with sync_playwright() as p:
        b = p.chromium.launch()
        page = b.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto("http://127.0.0.1:8765/")
        page.wait_for_function("document.getElementById('backed-list').children.length > 0", timeout=15000)
        headline = page.locator("#decision-headline").inner_text()
        expected = page.locator("#sum-expected").inner_text()
        spend = page.locator("#sum-spend").inner_text()
        print("INITIAL LOAD:", headline, "| Expected:", expected, "| Spend:", spend)

        # Test interactive pushback
        page.fill("#pushback-input", "Cut the budget to ₹6,00,000")
        page.click("#btn-pushback")
        time.sleep(0.5)
        print("AFTER 6L PUSHBACK:", page.locator("#decision-headline").inner_text(), "| Expected:", page.locator("#sum-expected").inner_text())

        # Test tab switch & sensitivity slider
        page.click("#tab-validation")
        time.sleep(0.2)
        val_txt = page.locator("#validation-cards").inner_text()
        assert "0.3236" in val_txt and "79.52%" in val_txt, "Validation card figures missing!"
        b.close()
    srv.shutdown()
    assert not errors, f"Console/Page errors: {errors}"
    print("PLAYWRIGHT STATIC ENGINE VERIFICATION: 0 ERRORS!")


if __name__ == "__main__":
    main()
