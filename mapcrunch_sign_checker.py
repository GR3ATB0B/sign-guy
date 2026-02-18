import time
import io
from pathlib import Path

print("Starting script...", flush=True)

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.keys import Keys

from PIL import Image
from ultralytics import YOLO

MAPCRUNCH_URL = "https://www.mapcrunch.com"

# How many random drops to check
NUM_DROPS = 100

# COCO classes that count as "road sign" detections
# YOLOv8n trained on COCO only has these sign-related classes:
#   9  = traffic light
#   11 = stop sign
SIGN_CLASS_NAMES = {"stop sign", "traffic light"}

# Number of rotation steps to do a full 360 spin.
# We hold the arrow key for HOLD_DURATION seconds per step.
# ~6 steps of 0.5s hold each covers a full circle.
ROTATION_STEPS = 6
HOLD_DURATION = 0.5  # seconds to hold the arrow key each step
ROTATION_DELAY = 1.5  # seconds to wait after releasing for the view to render


def log(msg: str):
    print(msg, flush=True)


def create_driver(headless: bool = False):
    log("Creating Chrome driver...")
    opts = Options()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1280,800")
    opts.add_argument("--disable-gpu")
    opts.add_argument("--no-sandbox")
    driver = webdriver.Chrome(options=opts)
    log("Chrome driver created.")
    return driver


def click_by_partial_text(driver, text, tag_hint=None):
    """Click an element containing the given text (even if Selenium thinks it's not visible)."""
    xpath = f"//*[contains(normalize-space(.), '{text}')]"
    if tag_hint:
        xpath = f"//{tag_hint}[contains(normalize-space(.), '{text}')]"
    elems = driver.find_elements(By.XPATH, xpath)
    visible = [e for e in elems if e.is_displayed()]

    if visible:
        el = visible[0]
    elif elems:
        el = elems[0]
    else:
        raise RuntimeError(f"No element containing text: {text}")

    driver.execute_script("arguments[0].scrollIntoView(true);", el)
    driver.execute_script("arguments[0].click();", el)
    return el


def setup_usa_and_go(driver):
    """Load MapCrunch, select USA-only, and hit Go! for the first drop."""
    log("Opening MapCrunch...")
    driver.get(MAPCRUNCH_URL)
    time.sleep(5)

    # Open options panel
    click_by_partial_text(driver, "Options")
    time.sleep(1)

    # Select USA
    click_by_partial_text(driver, "USA", tag_hint="a")
    time.sleep(0.5)

    # Close options panel
    click_by_partial_text(driver, "Options")
    time.sleep(0.5)

    # Hit Go!
    click_by_partial_text(driver, "Go!")
    log("Waiting for first Street View to load...")
    time.sleep(8)
    log("First drop loaded.")


def go_to_next_drop(driver):
    """Press 'n' shortcut to get a new random USA drop (settings persist)."""
    log("Pressing 'n' for next drop...")
    # Dispatch 'n' keydown on the document body so MapCrunch (not Street View) receives it
    driver.execute_script("""
        var e = new KeyboardEvent('keydown', {key: 'n', code: 'KeyN', keyCode: 78, which: 78, bubbles: true});
        document.dispatchEvent(e);
    """)
    time.sleep(8)
    log("New drop loaded.")


def focus_street_view(driver):
    """Click the center of the viewport to give focus to the Street View canvas."""
    driver.execute_script(
        "document.elementFromPoint(window.innerWidth/2, window.innerHeight/2).click();"
    )
    time.sleep(0.5)


def take_screenshot_pil(driver) -> Image.Image:
    png_bytes = driver.get_screenshot_as_png()
    return Image.open(io.BytesIO(png_bytes)).convert("RGB")


def load_yolo_model():
    log("Loading YOLO model...")
    model = YOLO("yolov8n.pt")
    log("YOLO model loaded.")
    return model


def detect_signs_in_image(img: Image.Image, model: YOLO, conf_threshold: float = 0.25):
    """Run YOLO on an image and return set of sign class names found."""
    results = model.predict(source=img, conf=conf_threshold, verbose=False)
    found = set()
    for r in results:
        names = r.names
        for box in r.boxes:
            cls_id = int(box.cls[0].item())
            cls_name = names[cls_id]
            if cls_name in SIGN_CLASS_NAMES:
                conf = float(box.conf[0].item())
                log(f"  -> Detected: {cls_name} (conf={conf:.2f})")
                found.add(cls_name)
    return found


def hold_arrow_key(driver, key, duration: float):
    """Hold down an arrow key for a duration to rotate Street View."""
    actions = ActionChains(driver)
    actions.key_down(key).perform()
    time.sleep(duration)
    ActionChains(driver).key_up(key).perform()


def spin_and_scan(driver, model: YOLO):
    """
    Do a full 360-degree rotation at the current drop location.
    Holds the left arrow key to rotate the Street View panorama.
    Takes a screenshot at each rotation step and runs sign detection.
    Returns (bool, set): whether any sign was found, and which sign types.
    """
    log("Starting 360-degree spin scan...")
    focus_street_view(driver)

    all_signs_found = set()

    for step in range(ROTATION_STEPS):
        angle_approx = int((step / ROTATION_STEPS) * 360)
        log(f"  Rotation step {step + 1}/{ROTATION_STEPS} (~{angle_approx} deg)")

        img = take_screenshot_pil(driver)
        signs = detect_signs_in_image(img, model)
        all_signs_found.update(signs)

        # Hold left arrow key to rotate the view
        hold_arrow_key(driver, Keys.ARROW_LEFT, HOLD_DURATION)
        time.sleep(ROTATION_DELAY)

    found_any = len(all_signs_found) > 0
    log(f"  Spin complete. Signs found: {all_signs_found if found_any else 'none'}")
    return found_any, all_signs_found


def main():
    log("=" * 50)
    log("MapCrunch Road Sign Checker")
    log(f"Checking {NUM_DROPS} random USA drops")
    log("=" * 50)

    driver = create_driver(headless=False)
    model = load_yolo_model()

    results = []
    successes = 0
    failures = 0

    try:
        # First drop: load page, set USA, hit Go!
        setup_usa_and_go(driver)

        for i in range(NUM_DROPS):
            log(f"\n{'=' * 40}")
            log(f"DROP {i + 1}/{NUM_DROPS}")
            log(f"{'=' * 40}")

            if i > 0:
                go_to_next_drop(driver)

            found_sign, sign_types = spin_and_scan(driver, model)

            if found_sign:
                successes += 1
                status = "SIGN FOUND"
            else:
                failures += 1
                status = "NO SIGN"

            results.append({
                "drop": i + 1,
                "found_sign": found_sign,
                "sign_types": list(sign_types),
            })

            log(f"Drop {i + 1} result: {status} {list(sign_types) if sign_types else ''}")
            log(f"Running tally: {successes} signs / {failures} no signs / {i + 1} total")

    finally:
        # Print final summary
        log(f"\n{'=' * 50}")
        log("FINAL RESULTS")
        log(f"{'=' * 50}")
        log(f"Total drops examined: {len(results)}")
        log(f"Drops WITH a road sign: {successes}")
        log(f"Drops WITHOUT a road sign: {failures}")
        if len(results) > 0:
            pct = (successes / len(results)) * 100
            log(f"Sign detection rate: {pct:.1f}%")

        log(f"\n{'─' * 50}")
        log("Per-drop breakdown:")
        log(f"{'─' * 50}")
        for r in results:
            sign_str = ", ".join(r["sign_types"]) if r["sign_types"] else "none"
            status = "PASS" if r["found_sign"] else "FAIL"
            log(f"  Drop {r['drop']:>3}: [{status}] signs={sign_str}")

        log(f"{'─' * 50}")
        log("Quitting driver...")
        driver.quit()
        log("Done.")


if __name__ == "__main__":
    main()
