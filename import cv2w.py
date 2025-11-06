import cv2
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
import os
import os
print(os.listdir("database"))

# -------------------------
# Step 1: Define CNN Model
# -------------------------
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


# -------------------------
# Step 2: Setup Device and Model
# -------------------------
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = SimpleNet().to(device)
model.eval()

# -------------------------
# Step 3: Define Transform
# -------------------------
transform = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor()
])

# -------------------------
# Step 4: Load Real Database Images
# -------------------------
def load_database_embeddings(db_folder="database"):
    db_embeddings = {}
    for file in os.listdir(db_folder):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            name = os.path.splitext(file)[0]
            img_path = os.path.join(db_folder, file)
            img = Image.open(img_path).convert("RGB")
            img_tensor = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                emb = model(img_tensor)[0]
            db_embeddings[name] = emb
            print(f"✅ Added to database: {name}")
            db_embeddings[name] = emb
            print(f"✅ Added to database: {name}")
    return db_embeddings

db_embeddings = load_database_embeddings("database")

# -------------------------
# Step 5: Face Matching Function
# -------------------------
def match_embedding(query_emb, db_embeddings, threshold=0.6):
    best_id, best_score = None, -1
    for cid, emb in db_embeddings.items():
        score = torch.dot(query_emb, emb).item()
        if score > best_score:
            best_id, best_score = cid, score
    if best_score > threshold:
        return best_id, best_score
    return None, best_score

# -------------------------
# Step 6: Initialize Face Detector
# -------------------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# -------------------------
# Step 7: Start Webcam
# -------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not detected!")
    exit()

print("🎥 Camera started... Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale for detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = frame[y:y+h, x:x+w]
        face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
        img_tensor = transform(face_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            emb = model(img_tensor)[0]

        match_id, score = match_embedding(emb, db_embeddings, threshold=0.6)

        # Draw bounding box
        color = (0, 255, 0) if match_id else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        # Label
        label = f"Match: {match_id}" if match_id else "No Match"
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Missing Children Identification", frame)

    # Quit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
quit