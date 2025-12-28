from flask import Flask, render_template, request
import pytesseract
import cv2
import os

app = Flask(__name__)

# Folders
UPLOAD_FOLDER = "uploads"
TEXT_FOLDER = "extracted_text"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TEXT_FOLDER, exist_ok=True)

# Tesseract path (Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/scan", methods=["POST"])
def scan():
    if "image" not in request.files:
        return "No image uploaded"

    img_file = request.files["image"]
    img_path = os.path.join(UPLOAD_FOLDER, img_file.filename)
    img_file.save(img_path)

    # -------- IMAGE PREPROCESSING --------
    image = cv2.imread(img_path)

    if image is None:
        return "Error reading image"

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Reduce noise
    gray = cv2.medianBlur(gray, 3)

    # Convert to black & white
    _, thresh = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # OCR configuration
    custom_config = r"--oem 3 --psm 6"

    text = pytesseract.image_to_string(thresh, config=custom_config)

    # -------- CLEAN OCR TEXT --------
    text = text.strip()
    text = "\n".join(
        line for line in text.splitlines() if line.strip()
    )

    # Save extracted text
    output_path = os.path.join(TEXT_FOLDER, "output.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)

    return render_template("result.html", text=text)


if __name__ == "__main__":
    app.run(debug=True)
