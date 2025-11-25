import cv2
import torch
import torchvision.transforms as T
from torchvision.models.segmentation import deeplabv3_resnet101
import numpy as np

model = deeplabv3_resnet101(pretrained=True).eval()

transform = T.Compose([
    T.ToPILImage(),
    T.Resize((520, 520)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def get_colored_mask(mask):
    palette = np.array([
        [0, 0, 0],       [128, 0, 0],     [0, 128, 0],     [128, 128, 0],
        [0, 0, 128],     [128, 0, 128],   [0, 128, 128],   [128, 128, 128],
        [64, 0, 0],      [192, 0, 0],     [64, 128, 0],    [192, 128, 0],
        [64, 0, 128],    [192, 0, 128],   [64, 128, 128],  [192, 128, 128],
        [0, 64, 0],      [128, 64, 0],    [0, 192, 0],     [128, 192, 0],
        [0, 64, 128]
    ], dtype=np.uint8)
    
    return palette[mask % len(palette)]

cap = cv2.VideoCapture(1)
print("Press 'q' to quit...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    input_tensor = transform(frame).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)['out'][0]
        mask = output.argmax(0).byte().cpu().numpy()

    mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    color_mask = get_colored_mask(mask_resized)
    blended = cv2.addWeighted(frame, 0.6, color_mask, 0.4, 0)

    cv2.imshow("Real-Time Segmentation (DeepLabV3)", blended)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()