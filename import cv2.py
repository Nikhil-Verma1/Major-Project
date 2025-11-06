import cv2
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
import numpy as np


# ---------- Step 1: Define Simple CNN Model ----------
class SimpleNet(nn.Module):
    def __init__(self, embedding_size=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fc = nn.Linear(64, embedding_size)

    def forward(self, x):
        f = self.backbone(x)
        f = f.view(f.size(0), -1)
        emb = self.fc(f)
        emb = nn.functional.normalize(emb, dim=1)
        return emb


# ---------- Step 2: Load model (here using random weights for demo) ----------
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = SimpleNet().to(device)
model.eval()

# ---------- Step 3: Define transform ----------
transform = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor()
])

# ---------- Step 4: Dummy database (replace with real saved embeddings) ----------
db_embeddings = {
    "child_1": torch.randn(128).to(device),
    "child_2": torch.randn(128).to(device),
}

# ---------- Step 5: Matching function ----------
def match_embedding(query_emb, db_embeddings, threshold=0.6):
    best_id, best_score = None, -1
    for cid, emb in db_embeddings.items():
        score = torch.dot(query_emb, emb).item()
        if score > best_score:
            best_id, best_score = cid, score
    if best_score > threshold:
        return best_id, best_score
    return None, best_score


# ---------- Step 6: OpenCV Live Feed ----------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Camera not detected!")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to PIL for model input
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    # Get embedding
    with torch.no_grad():
        emb = model(img_tensor)[0]

    # Compare with database
    match_id, score = match_embedding(emb, db_embeddings, threshold=0.6)

    # Draw result on frame
    if match_id:
        cv2.putText(frame, f"Match Found: {match_id}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "No Match Found", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Show frame
    cv2.imshow("Missing Children Identification", frame)

    # Quit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
