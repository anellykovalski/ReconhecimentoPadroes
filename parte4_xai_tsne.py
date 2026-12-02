import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, classification_report
import timm

with open("artifacts/splits.json", "r", encoding="utf-8") as f:
    split_data = json.load(f)

classes = split_data["classes"]
test_files = split_data["test_files"]
y_test = np.array(split_data["test_labels"])

# 1. t-SNE comparando embedding individual vs. fusão
mode = "with_aug" if os.path.exists("artifacts/convnext_tiny_with_aug.npz") else "no_aug"
data_conv = np.load(f"artifacts/convnext_tiny_{mode}.npz")
X_te_single = data_conv["X_test"]
X_te_fused = np.hstack([
    np.load(f"artifacts/{n}_{mode}.npz")["X_test"]
    for n in ["resnet50", "convnext_tiny", "swin_tiny"]
    if os.path.exists(f"artifacts/{n}_{mode}.npz")
])

tsne = TSNE(n_components=2, perplexity=30, random_state=42, init="pca", learning_rate="auto")
emb_single_2d = tsne.fit_transform(X_te_single)
emb_fused_2d  = tsne.fit_transform(X_te_fused)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, emb2d, title in zip(
    axes,
    [emb_single_2d, emb_fused_2d],
    ["t-SNE: ConvNeXt-Tiny (Individual)", "t-SNE: Fusão Multi-Backbone"]
):
    for c_idx, c_name in enumerate(classes):
        mask = (y_test == c_idx)
        ax.scatter(emb2d[mask, 0], emb2d[mask, 1], label=c_name, s=14, alpha=0.75)
    ax.set_title(title)
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")

axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig("artifacts/tsne_comparison.png", dpi=200, bbox_inches="tight")
plt.show()

# 2. Matriz de Confusão e Relatório do Modelo de Fusão
if mode in fusion_artifacts:
    y_pred_fusion = fusion_artifacts[mode]["dyn_pred"]
    print("\n=== CLASSIFICATION REPORT (DynamicConfidenceFusion) ===")
    print(classification_report(y_test, y_pred_fusion, target_names=classes, digits=4, zero_division=0))

    cm = confusion_matrix(y_test, y_pred_fusion)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(f"Matriz de Confusão - Fusão Dinâmica ({mode})")
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("artifacts/confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.show()

# 3. XAI com Grad-CAM em ResNet-50 para 4 amostras do conjunto de teste
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_cam = timm.create_model("resnet50", pretrained=True).to(device)
model_cam.eval()

target_layer = model_cam.layer4[-1]
activations = []
gradients = []

def forward_hook(module, inp, out):
    activations.append(out)

def backward_hook(module, grad_in, grad_out):
    gradients.append(grad_out[0])

h_fwd = target_layer.register_forward_hook(forward_hook)
h_bwd = target_layer.register_full_backward_hook(backward_hook)

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

def generate_gradcam(img_path):
    activations.clear()
    gradients.clear()
    pil_img = Image.open(img_path).convert("RGB").resize((224, 224))
    x = preprocess(pil_img).unsqueeze(0).to(device)
    x.requires_grad_(True)

    logits = model_cam(x)
    pred_idx = int(torch.argmax(logits, dim=1).item())
    model_cam.zero_grad()
    logits[0, pred_idx].backward()

    acts = activations[0].detach()
    grads = gradients[0].detach()
    weights = torch.mean(grads, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * acts, dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    if cam.max() > 0:
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return np.array(pil_img), cam, pred_idx

fig, axes = plt.subplots(4, 2, figsize=(8, 14))
sample_indices = np.linspace(0, len(test_files) - 1, 4, dtype=int)

for row, idx in enumerate(sample_indices):
    orig_np, cam_map, pred_idx = generate_gradcam(test_files[idx])
    true_label = classes[y_test[idx]]
    pred_label = classes[pred_idx]

    axes[row, 0].imshow(orig_np)
    axes[row, 0].set_title(f"Real: {true_label}")
    axes[row, 0].axis("off")

    axes[row, 1].imshow(orig_np)
    axes[row, 1].imshow(cam_map, cmap="jet", alpha=0.45)
    axes[row, 1].set_title(f"Grad-CAM -> Pred: {pred_label}")
    axes[row, 1].axis("off")

h_fwd.remove()
h_bwd.remove()

plt.tight_layout()
plt.savefig("artifacts/gradcam_samples.png", dpi=200, bbox_inches="tight")
plt.show()