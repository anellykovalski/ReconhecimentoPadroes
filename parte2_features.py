import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import timm

with open("artifacts/splits.json", "r", encoding="utf-8") as f:
    split_data = json.load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Dispositivo utilizado:", device)

class LeafDataset(Dataset):
    def __init__(self, filepaths, labels, transform=None):
        self.filepaths = filepaths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        img = Image.open(self.filepaths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

aug_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=25),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

def extract_features(model_name, dataset, batch_size=64):
    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device)
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=(device.type == "cuda")
    )

    feats, targs = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            emb = model(x)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            feats.append(emb.cpu().numpy())
            targs.append(y.numpy())
    return np.vstack(feats), np.concatenate(targs)

backbones = {
    "resnet50": "resnet50",
    "convnext_tiny": "convnext_tiny",
    "swin_tiny": "swin_tiny_patch4_window7_224",
}

ds_train_clean = LeafDataset(split_data["train_files"], split_data["train_labels"], eval_transform)
ds_train_aug1  = LeafDataset(split_data["train_files"], split_data["train_labels"], aug_transform)
ds_train_aug2  = LeafDataset(split_data["train_files"], split_data["train_labels"], aug_transform)
ds_val         = LeafDataset(split_data["val_files"], split_data["val_labels"], eval_transform)
ds_test        = LeafDataset(split_data["test_files"], split_data["test_labels"], eval_transform)

for short_name, timm_name in backbones.items():
    print(f"\nExtraindo features com {short_name} ({timm_name})...")
    X_tr_c, y_tr_c = extract_features(timm_name, ds_train_clean)
    X_tr_a1, _     = extract_features(timm_name, ds_train_aug1)
    X_tr_a2, _     = extract_features(timm_name, ds_train_aug2)
    X_va, y_va     = extract_features(timm_name, ds_val)
    X_te, y_te     = extract_features(timm_name, ds_test)

    np.savez_compressed(
        f"artifacts/{short_name}_no_aug.npz",
        X_train=X_tr_c, y_train=y_tr_c,
        X_val=X_va, y_val=y_va,
        X_test=X_te, y_test=y_te,
    )

    X_tr_aug = np.vstack([X_tr_c, X_tr_a1, X_tr_a2])
    y_tr_aug = np.concatenate([y_tr_c, y_tr_c, y_tr_c])
    np.savez_compressed(
        f"artifacts/{short_name}_with_aug.npz",
        X_train=X_tr_aug, y_train=y_tr_aug,
        X_val=X_va, y_val=y_va,
        X_test=X_te, y_test=y_te,
    )
    print(f"  Salvo -> no_aug train: {X_tr_c.shape} | with_aug train: {X_tr_aug.shape}")