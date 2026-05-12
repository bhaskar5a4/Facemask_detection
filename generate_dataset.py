"""
generate_dataset.py
====================
Creates a 3-class synthetic dataset for face mask detection training.
Generates more realistic and varied images so MobileNetV2 transfer
learning can distinguish between the three classes.

For best results, replace with real images from Kaggle.
"""

import os
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
CLASSES = ["with_mask", "without_mask", "incorrect_mask"]
IMAGES_PER_CLASS = 300
IMAGE_SIZE = (128, 128)

SKIN_TONES = [
    (255, 224, 189), (255, 205, 148), (234, 192, 134),
    (255, 173, 96),  (204, 142, 80),  (180, 120, 60),
    (141, 85, 36),   (100, 60, 30),
]

MASK_COLORS = [
    (0, 130, 200), (80, 160, 80), (200, 200, 200), (255, 255, 255),
    (0, 80, 160),  (50, 50, 50),  (100, 180, 220),
]

HAIR_COLORS = [
    (30, 20, 10), (60, 40, 20), (100, 70, 40), (150, 100, 50),
    (200, 160, 80), (50, 50, 50), (20, 20, 20),
]

BG_COLORS = [
    (200, 210, 220), (180, 200, 180), (220, 200, 190),
    (170, 180, 200), (210, 210, 210), (190, 195, 200),
    (160, 170, 180), (200, 190, 175), (180, 180, 190),
]


def _draw_realistic_face(draw, cx, cy, radius, skin, hair_color):
    """Draw a more realistic face with hair, ears, nose, eyes, mouth."""
    r = radius

    # Hair (background, on top)
    draw.ellipse([cx - r - 4, cy - r - 12, cx + r + 4, cy - r // 4], fill=hair_color)

    # Face oval (slightly taller than wide)
    face_w = r
    face_h = int(r * 1.25)
    draw.ellipse([cx - face_w, cy - face_h + 5, cx + face_w, cy + face_h - 5], fill=skin, outline=None)

    # Ears
    ear_w = r // 5
    draw.ellipse([cx - face_w - ear_w, cy - r//4, cx - face_w + ear_w, cy + r//4], fill=skin)
    draw.ellipse([cx + face_w - ear_w, cy - r//4, cx + face_w + ear_w, cy + r//4], fill=skin)

    # Eyes
    eye_y = cy - r // 4
    eye_offset = r // 2.5
    eye_r = max(3, r // 7)
    for ex in [cx - int(eye_offset), cx + int(eye_offset)]:
        # Eye white
        draw.ellipse([ex - eye_r - 2, eye_y - eye_r, ex + eye_r + 2, eye_y + eye_r],
                     fill=(240, 240, 240))
        # Pupil
        draw.ellipse([ex - eye_r + 1, eye_y - eye_r + 1, ex + eye_r - 1, eye_y + eye_r - 1],
                     fill=(40, 30, 20))

    # Eyebrows
    brow_y = eye_y - eye_r - 4
    for bx in [cx - int(eye_offset), cx + int(eye_offset)]:
        draw.line([(bx - eye_r - 2, brow_y), (bx + eye_r + 2, brow_y - 2)],
                  fill=hair_color, width=2)

    # Nose
    nose_y = cy + r // 8
    draw.polygon([(cx, nose_y - 6), (cx - 5, nose_y + 4), (cx + 5, nose_y + 4)],
                 fill=tuple(max(0, c - 20) for c in skin))

    return face_w, face_h, nose_y


def _draw_mouth(draw, cx, cy, r):
    """Draw mouth area (visible when no mask)."""
    mouth_y = cy + r // 2.5
    mouth_w = r // 2.5
    draw.arc([cx - int(mouth_w), int(mouth_y) - 4, cx + int(mouth_w), int(mouth_y) + 8],
             start=0, end=180, fill=(180, 80, 80), width=2)


def _draw_full_mask(draw, cx, cy, r, face_w, nose_y, mask_color):
    """Proper mask covering nose and mouth."""
    mask_top = nose_y - 8
    mask_bottom = cy + int(r * 0.9)
    # Mask shape
    points = [
        (cx - face_w + 6, mask_top + 5),
        (cx - face_w + 2, int((mask_top + mask_bottom) / 2)),
        (cx - face_w + 8, mask_bottom),
        (cx + face_w - 8, mask_bottom),
        (cx + face_w - 2, int((mask_top + mask_bottom) / 2)),
        (cx + face_w - 6, mask_top + 5),
    ]
    draw.polygon(points, fill=mask_color, outline=tuple(max(0, c - 40) for c in mask_color))
    # Ear straps
    draw.line([(points[0][0], points[0][1]), (cx - face_w - 3, cy - r // 6)],
              fill=(150, 150, 150), width=1)
    draw.line([(points[-1][0], points[-1][1]), (cx + face_w + 3, cy - r // 6)],
              fill=(150, 150, 150), width=1)


def _draw_chin_mask(draw, cx, cy, r, face_w, nose_y, mask_color):
    """Incorrect mask - only on chin, nose and mouth exposed."""
    # First draw the mouth since it's visible
    _draw_mouth(draw, cx, cy, r)
    # Mask on chin only
    chin_top = cy + int(r * 0.45)
    chin_bottom = cy + int(r * 0.95)
    points = [
        (cx - face_w + 10, chin_top),
        (cx - face_w + 6, int((chin_top + chin_bottom) / 2)),
        (cx - face_w + 12, chin_bottom),
        (cx + face_w - 12, chin_bottom),
        (cx + face_w - 6, int((chin_top + chin_bottom) / 2)),
        (cx + face_w - 10, chin_top),
    ]
    draw.polygon(points, fill=mask_color, outline=tuple(max(0, c - 40) for c in mask_color))


def generate_image(label, idx):
    """Generate a single training image for the given class."""
    bg = random.choice(BG_COLORS)
    # Add variation to background
    bg = tuple(c + random.randint(-20, 20) for c in bg)
    bg = tuple(max(0, min(255, c)) for c in bg)

    img = Image.new("RGB", IMAGE_SIZE, color=bg)
    draw = ImageDraw.Draw(img)

    # Random face position & size
    radius = random.randint(26, 38)
    cx = IMAGE_SIZE[0] // 2 + random.randint(-12, 12)
    cy = IMAGE_SIZE[1] // 2 + random.randint(-8, 8)
    skin = random.choice(SKIN_TONES)
    hair = random.choice(HAIR_COLORS)

    face_w, face_h, nose_y = _draw_realistic_face(draw, cx, cy, radius, skin, hair)

    mask_color = random.choice(MASK_COLORS)

    if label == "with_mask":
        _draw_full_mask(draw, cx, cy, radius, face_w, nose_y, mask_color)
    elif label == "incorrect_mask":
        _draw_chin_mask(draw, cx, cy, radius, face_w, nose_y, mask_color)
    else:  # without_mask
        _draw_mouth(draw, cx, cy, radius)

    # Add random noise and slight blur for realism
    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, random.uniform(4, 12), arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    if random.random() > 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))

    # Random brightness
    if random.random() > 0.5:
        factor = random.uniform(0.8, 1.2)
        arr = np.clip(np.array(img).astype(np.float32) * factor, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)

    return img


def main():
    print("=" * 60)
    print("  Face Mask Dataset Generator (Enhanced)")
    print("=" * 60)

    for cls in CLASSES:
        cls_dir = os.path.join(DATASET_DIR, cls)
        os.makedirs(cls_dir, exist_ok=True)

        existing = len([f for f in os.listdir(cls_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
        if existing >= IMAGES_PER_CLASS:
            print(f"  [OK] {cls:20s} - {existing} images already exist, skipping.")
            continue

        # Clear old images for regeneration
        for f in os.listdir(cls_dir):
            if f.endswith(('.jpg', '.png', '.jpeg')):
                os.remove(os.path.join(cls_dir, f))

        print(f"  -> Generating {IMAGES_PER_CLASS} images for '{cls}' ...")
        for i in range(IMAGES_PER_CLASS):
            img = generate_image(cls, i)
            img.save(os.path.join(cls_dir, f"{cls}_{i:04d}.png"))

        print(f"  [OK] {cls:20s} - {IMAGES_PER_CLASS} images ready.")

    print(f"\n  Dataset directory: {DATASET_DIR}")
    print("=" * 60)
    print("  Done! Replace with real images for production accuracy.")
    print("=" * 60)


if __name__ == "__main__":
    main()
