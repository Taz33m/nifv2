"""Check the rendered data and drive a real browser against the built HTML."""

import argparse
import json
from pathlib import Path

import numpy as np
from playwright.sync_api import expect, sync_playwright


def verify_scene(data):
    assert list(data["methods"]) == ["xyz", "pca", "quadric", "adaptive"]
    assert len(data["cases"]) == 8
    for case in data["cases"]:
        assert len(case["points"]) == 4096
        truth = np.asarray(case["truth"])
        for key, predictions in case["predictions"].items():
            estimates = np.asarray(predictions)
            assert estimates.shape == truth.shape == (4096, 3)
            np.testing.assert_allclose(np.linalg.norm(estimates, axis=1), 1, atol=1e-6)
            # Independent check via the shorter chord on the unit sphere.
            chord = np.minimum(
                np.linalg.norm(estimates - truth, axis=1),
                np.linalg.norm(estimates + truth, axis=1),
            )
            measured = 2 * np.degrees(np.arcsin(chord / 2))
            np.testing.assert_allclose(measured, case["errors"][key], atol=0.00003)
    clean, moved = data["cases"][:2]
    assert np.mean(clean["errors"]["xyz"]) < 3
    assert np.mean(moved["errors"]["xyz"]) > 35
    assert np.mean(moved["errors"]["adaptive"]) < 0.4
    np.testing.assert_allclose(
        clean["errors"]["adaptive"], moved["errors"]["adaptive"], atol=0.00001
    )


def check_page(page, url, width):
    page.set_viewport_size({"width": width, "height": 840})
    page.goto(url)
    el = page.locator
    expect(el("#shape")).to_have_value("posed")
    data = json.loads(el("#normal-data").text_content())
    if width > 700:
        verify_scene(data)
    menus = el("#plots select")
    expect(menus.first).to_have_value("xyz")
    expect(menus.last).to_have_value("adaptive")
    point = el("#point")
    point.fill("147")
    point.press("Enter")
    el("#shape").select_option("ellipsoid")
    expect(point).to_have_value("147")
    el("#plots canvas").last.press("]")
    expect(point).to_have_value("148")
    menus.first.select_option("quadric")
    for case in data["cases"]:
        el("#shape").select_option(case["key"])
        errors = case["errors"]["adaptive"]
        el("#worst").click()
        assert int(point.input_value()) == int(np.argmax(errors))
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert (
            abs(
                float(el("#plots output").last.inner_text().strip("°"))
                - np.mean(errors)
            )
            < 0.006
        )
        el("#bins tbody button:enabled").first.click()
        expect(el("#clear")).to_be_visible()
        page.keyboard.press("Escape")
        expect(el("#clear")).to_be_hidden()
    view = el("#plots canvas").first
    before = view.screenshot()
    el("#field").check()
    assert view.screenshot() != before
    el("#field").uncheck()
    el("#size").press("End")
    assert view.screenshot() != before
    el("#reset").click()
    expect(el("#size")).to_have_value("100")
    expect(el("#field")).not_to_be_checked()
    assert view.screenshot() == before
    view.press("ArrowLeft")
    assert view.screenshot() != before
    el("#reset").click()
    assert view.screenshot() == before


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "url", nargs="?", default=Path("runs/report/index.html").resolve().as_uri()
    )
    parser.add_argument("--unlabelled", type=Path)
    args = parser.parse_args()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        for width in (1360, 375):
            check_page(page, args.url, width)
        if args.unlabelled:
            page.goto(args.unlabelled.resolve().as_uri())
            expect(page.locator("#unlabelled")).to_be_visible()
            expect(page.locator("#distribution")).to_be_hidden()
            expect(page.locator("#worst")).to_have_text("Largest gap")
            page.locator("#worst").click()
            expect(page.locator("#angle output")).to_contain_text("°")
        assert not errors, errors
        browser.close()
    print("Verified 131,072 point comparisons, linked controls and mobile layout.")
