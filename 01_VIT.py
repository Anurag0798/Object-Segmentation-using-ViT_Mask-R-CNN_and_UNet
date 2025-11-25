import cv2
import torch
from PIL import Image
from transformers import ViTImageProcessor, ViTForImageClassification

model_name = "google/vit-base-patch16-224"
model = ViTForImageClassification.from_pretrained(model_name)
processor = ViTImageProcessor.from_pretrained(model_name)
model.eval()

cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("Error: Webcam not accessible")
    exit()

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to capture the frame")
        break

    img = cv2.resize(frame, (224, 224))
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    inputs = processor(images=img_pil, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        pred_class_idx = logits.argmax(-1).item()
        label = model.config.id2label[pred_class_idx]

    cv2.putText(frame, f"Prediction: {label}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("ViT Webcam Classifier", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()