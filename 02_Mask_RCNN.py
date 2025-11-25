import cv2
import torch
import torchvision
import numpy as np
from torchvision.transforms import functional as F

model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
model.eval()

COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag',
    'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana',
    'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza',
    'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table',
    'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock',
    'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

cap = cv2.VideoCapture(1)
print("Press 'q' to quit...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = F.to_tensor(image).unsqueeze(0)

    with torch.no_grad():
        predictions = model(tensor)[0]

    for box, label, score, mask in zip(predictions["boxes"], predictions["labels"], predictions["scores"], predictions["masks"]):
        if score < 0.7:
            continue

        x1, y1, x2, y2 = box.int().numpy()
        label_name = COCO_INSTANCE_CATEGORY_NAMES[label.item()]
        mask = mask.squeeze().cpu().numpy()
        mask_binary = (mask > 0.5).astype(np.uint8) * 255
        mask_colored = cv2.applyColorMap(mask_binary, cv2.COLORMAP_JET)

        roi = frame[y1:y2, x1:x2]
        mask_roi = mask_colored[y1:y2, x1:x2]
        blended = cv2.addWeighted(roi, 0.5, mask_roi, 0.5, 0)
        frame[y1:y2, x1:x2] = blended

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label_name} {score:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("Mask R-CNN Live", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()