import os
import json
import random
from pathlib import Path
import numpy as np
import kagglehub
from sklearn.model_selection import train_test_split

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Download da base via kagglehub
path = kagglehub.dataset_download("kamlesh11v/sugarcane-leaf-image-dataset")
print("Caminho da base:", path)

root_path = Path(path)

def find_image_root(base_dir: Path) -> Path:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    subdirs = [d for d in base_dir.rglob("*") if d.is_dir()]
    candidates = []
    for d in [base_dir] + subdirs:
        class_dirs = [c for c in d.iterdir() if c.is_dir()]
        if len(class_dirs) >= 2:
            imgs_per_class = [
                len([f for f in c.rglob("*") if f.is_file() and f.suffix.lower() in exts])
                for c in class_dirs
            ]
            if min(imgs_per_class) > 0:
                candidates.append((sum(imgs_per_class), d))
    return max(candidates, key=lambda x: x[0])[1] if candidates else base_dir

data_dir = find_image_root(root_path)
print("Pasta base das classes:", data_dir)

exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
label_to_idx = {c: i for i, c in enumerate(classes)}

filepaths, labels = [], []
for c in classes:
    c_dir = data_dir / c
    imgs = sorted([str(p) for p in c_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts])
    filepaths.extend(imgs)
    labels.extend([label_to_idx[c]] * len(imgs))

filepaths = np.array(filepaths)
labels = np.array(labels)

print(f"\nTotal de imagens: {len(filepaths)} | Nº de classes: {len(classes)}")
for idx, c in enumerate(classes):
    print(f"  [{idx}] {c:<22}: {np.sum(labels == idx)} imagens")

# Split estratificado fixo: 70% treino, 15% validação, 15% teste
idx_all = np.arange(len(filepaths))
idx_train, idx_temp, y_train, y_temp = train_test_split(
    idx_all, labels, test_size=0.30, stratify=labels, random_state=SEED
)
idx_val, idx_test, y_val, y_test = train_test_split(
    idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
)

split_data = {
    "classes": classes,
    "train_files": filepaths[idx_train].tolist(),
    "train_labels": y_train.tolist(),
    "val_files": filepaths[idx_val].tolist(),
    "val_labels": y_val.tolist(),
    "test_files": filepaths[idx_test].tolist(),
    "test_labels": y_test.tolist(),
}

os.makedirs("artifacts", exist_ok=True)
with open("artifacts/splits.json", "w", encoding="utf-8") as f:
    json.dump(split_data, f, indent=2, ensure_ascii=False)

print(f"\nSplits salvos em artifacts/splits.json -> Treino: {len(idx_train)} | Val: {len(idx_val)} | Teste: {len(idx_test)}")