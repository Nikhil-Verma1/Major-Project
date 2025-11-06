from facenet_pytorch import InceptionResnetV1, MTCNN
import torch
from PIL import Image
import numpy as np
import os
import cv2
from datetime import datetime
import csv

# Configuration
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# Time windows during which matched faces are highlighted (HH:MM)
# Example: highlight only between 08:00-18:00 and between 20:00-23:00
TIME_WINDOWS = [("00:00", "23:59")]  # default: always
# Recognition similarity threshold (cosine similarity)
SIMILARITY_THRESHOLD = 0.6
# Folders
SNAPSHOT_DIR = "snapshots"
DB_FOLDER = "database"
LOG_CSV = "recognitions.csv"

os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# Load pretrained model
model = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)

# Face detector (keep_all=True to detect multiple faces)
mtcnn = MTCNN(image_size=160, margin=0, min_face_size=20, device=DEVICE, keep_all=True)


def parse_time(tstr):
    return datetime.strptime(tstr, "%H:%M").time()


def within_time_windows(windows):
    now = datetime.now().time()
    for start, end in windows:
        s = parse_time(start)
        e = parse_time(end)
        if s <= e:
            if s <= now <= e:
                return True
        else:
            # overnight window (e.g., 22:00 - 06:00)
            if now >= s or now <= e:
                return True
    return False


def load_database_embeddings(folder=DB_FOLDER):
    import os
    db = {}
    if not os.path.isdir(folder):
        print(f"⚠️  Database folder '{folder}' not found. Continuing with empty DB.")
        return db

    for file in os.listdir(folder):
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        name = os.path.splitext(file)[0]
        img_path = os.path.join(folder, file)
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"⚠️  Failed to open image {file}: {e}")
            continue

        # mtcnn returns aligned face tensor(s) when called on PIL image
        faces = mtcnn(img)
        if faces is None:
            print(f"⚠️  No face found in database image: {file}")
            continue

        # faces can be a single 3D tensor (C,H,W) or a 4D tensor (N,C,H,W)
        if isinstance(faces, torch.Tensor) and faces.dim() == 3:
            emb = model(faces.unsqueeze(0).to(DEVICE))[0].detach().cpu()
            db[name] = emb
            print(f"✅ Added to database: {name}")
        elif isinstance(faces, torch.Tensor) and faces.dim() == 4:
            # multiple faces detected: create indexed labels name_0, name_1, ...
            for i in range(faces.shape[0]):
                emb = model(faces[i].unsqueeze(0).to(DEVICE))[0].detach().cpu()
                label = f"{name}_{i}"
                db[label] = emb
                print(f"✅ Added to database: {label} (from {file})")
        else:
            print(f"⚠️  Unexpected face tensor format in image: {file}")

    return db


db_embeddings = load_database_embeddings(DB_FOLDER)
if not db_embeddings:
    print("⚠️  Warning: No database embeddings loaded. All faces will be unknown.")


def match_embedding(query_emb, db_embeddings, threshold=SIMILARITY_THRESHOLD):
    best_id, best_score = None, -1.0
    for name, emb in db_embeddings.items():
        score = torch.cosine_similarity(query_emb, emb.to(DEVICE), dim=0).item()
        if score > best_score:
            best_id, best_score = name, score
    if best_score >= threshold:
        return best_id, best_score
    return None, best_score


def log_recognition(name, score, snapshot_path):
    exists = os.path.exists(LOG_CSV)
    with open(LOG_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["timestamp", "name", "score", "snapshot"])
        writer.writerow([datetime.now().isoformat(), name, f"{score:.4f}", snapshot_path])


if __name__ == '__main__':
    # Open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Camera not detected!")
        exit()

    print("🎥 Camera started... Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)

        # Detect bounding boxes and corresponding aligned faces
        boxes, probs = mtcnn.detect(img_pil)
        faces = mtcnn(img_pil)  # tensor (n, C, H, W) or None

        if boxes is None or len(boxes) == 0:
            cv2.putText(frame, "No faces", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        else:
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = [int(b) for b in box]
                label = "Unknown"
                color = (0, 0, 255)  # red for unknown
                score = 0.0

                face_tensor = None
                if isinstance(faces, torch.Tensor):
                    # faces shape: (n, C, H, W)
                    if i < faces.shape[0]:
                        face_tensor = faces[i]

                if face_tensor is not None and db_embeddings:
                    emb = model(face_tensor.unsqueeze(0).to(DEVICE))[0]
                    match_id, score = match_embedding(emb, db_embeddings)
                    if match_id:
                        now_allowed = within_time_windows(TIME_WINDOWS)
                        if now_allowed:
                            color = (0, 255, 0)  # green when matched and within allowed time
                            label = f"{match_id} ({score:.2f})"
                            # save snapshot and log
                            ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                            snapshot_name = f"{match_id}_{ts}.jpg"
                            crop = frame[y1:y2, x1:x2]
                            snapshot_path = os.path.join(SNAPSHOT_DIR, snapshot_name)
                            try:
                                cv2.imwrite(snapshot_path, crop)
                                log_recognition(match_id, score, snapshot_path)
                            except Exception as e:
                                print(f"⚠️  Failed to save snapshot: {e}")
                        else:
                            color = (0, 165, 255)  # orange: matched but outside allowed time
                            label = f"{match_id} ({score:.2f}) [Outside time]"
                    else:
                        label = "No Match"

                # Draw rectangle and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Face Recognition", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()