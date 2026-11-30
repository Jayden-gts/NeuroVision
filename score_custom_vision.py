import os
import sys
import time
from collections import Counter
from pathlib import Path

from azure.cognitiveservices.vision.customvision.prediction import CustomVisionPredictionClient
from msrest.authentication import ApiKeyCredentials

TEST_DIR = Path(sys.argv[1])  # e.g. mri_split/test
PROJECT_ID = os.environ["CV_PROJECT_ID"]
ITERATION = os.environ["CV_ITERATION_NAME"]

creds = ApiKeyCredentials(in_headers={"Prediction-key": os.environ["VISION_PREDICTION_KEY"]})
predictor = CustomVisionPredictionClient(os.environ["VISION_PREDICTION_ENDPOINT"], creds)

expected_classes = {"Non", "VeryMild", "Mild", "Moderate"}

actual_classes = {
    p.name for p in TEST_DIR.iterdir() if p.is_dir()
}

if actual_classes != expected_classes:
    raise SystemExit(
        f"Class mismatch! Expected {expected_classes}, found {actual_classes}"
    )

correct = total = 0
confusion = Counter()
for class_dir in sorted(p for p in TEST_DIR.iterdir() if p.is_dir()):
    for img in sorted(class_dir.glob("*.jpg")):
        result = predictor.classify_image(PROJECT_ID, ITERATION, img.read_bytes())
        top = max(result.predictions, key=lambda p: p.probability).tag_name
        confusion[(class_dir.name, top)] += 1
        correct += top == class_dir.name
        total += 1
        time.sleep(0.5)  # free tier allows about 2 predictions per second

print(f"Accuracy: {correct}/{total} = {correct / total:.1%}")
for (actual, predicted), n in sorted(confusion.items()):
    print(f"actual={actual:18} predicted={predicted:18} {n}")