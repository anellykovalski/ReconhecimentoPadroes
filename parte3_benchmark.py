from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    cohen_kappa_score,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

SEED = 42

def get_classifiers():
    clfs = {
        "SVM-RBF": SVC(C=10.0, kernel="rbf", probability=True, random_state=SEED),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(256, 128),
            max_iter=300,
            early_stopping=True,
            random_state=SEED
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=SEED,
            n_jobs=-1
        ),
    }
    if HAS_XGB:
        clfs["XGBoost"] = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            eval_metric="mlogloss",
            random_state=SEED,
            n_jobs=-1
        )
    return clfs

def eval_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro_F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro_Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro_Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Kappa": cohen_kappa_score(y_true, y_pred),
    }

artifacts_dir = Path("artifacts")
found_names = sorted({
    p.name.replace("_no_aug.npz", "")
    for p in artifacts_dir.glob("*_no_aug.npz")
})
assert len(found_names) > 0, "Nenhum arquivo artifacts/*_no_aug.npz encontrado. Rode a Parte 2 primeiro."

all_results = []
fusion_artifacts = {}

for mode in ["no_aug", "with_aug"]:
    loaded = {name: np.load(artifacts_dir / f"{name}_{mode}.npz") for name in found_names}
    val_probs = {name: {} for name in found_names}
    test_probs = {name: {} for name in found_names}

    y_va = loaded[found_names[0]]["y_val"]
    y_te = loaded[found_names[0]]["y_test"]

    for name, data in loaded.items():
        X_tr, y_tr = data["X_train"], data["y_train"]
        X_va = data["X_val"]
        X_te = data["X_test"]

        for clf_name, clf in get_classifiers().items():
            clf.fit(X_tr, y_tr)
            vp = clf.predict_proba(X_va)
            tp = clf.predict_proba(X_te)
            val_probs[name][clf_name] = vp
            test_probs[name][clf_name] = tp

            m = eval_metrics(y_te, np.argmax(tp, axis=1))
            all_results.append({
                "Mode": mode,
                "Backbone": name,
                "Classifier": clf_name,
                "Model": f"{name} + {clf_name}",
                **m
            })

    # Early Fusion (concatenação L2-normalizada dos backbones)
    X_tr_ef = np.hstack([loaded[n]["X_train"] for n in found_names])
    X_te_ef = np.hstack([loaded[n]["X_test"] for n in found_names])
    y_tr_ef = loaded[found_names[0]]["y_train"]

    for clf_name in ["SVM-RBF", "MLP"]:
        clf = get_classifiers()[clf_name]
        clf.fit(X_tr_ef, y_tr_ef)
        pred_ef = clf.predict(X_te_ef)
        m = eval_metrics(y_te, pred_ef)
        all_results.append({
            "Mode": mode,
            "Backbone": "EarlyFusion(All)",
            "Classifier": clf_name,
            "Model": f"EarlyFusion(All) + {clf_name}",
            **m
        })

    # Late Fusion (Soft Voting Ponderado) & Fusão Dinâmica por Confiança
    best_clf = "SVM-RBF"
    val_weights = np.array([
        f1_score(y_va, np.argmax(val_probs[n][best_clf], axis=1), average="macro", zero_division=0)
        for n in found_names
    ])
    val_weights = val_weights / np.sum(val_weights)

    test_stack = np.stack([test_probs[n][best_clf] for n in found_names], axis=0)  # (M, N, C)

    # 1. Soft Voting ponderado
    soft_vote_probs = np.tensordot(val_weights, test_stack, axes=(0, 0))
    m_sv = eval_metrics(y_te, np.argmax(soft_vote_probs, axis=1))
    all_results.append({
        "Mode": mode,
        "Backbone": "LateFusion_Weighted",
        "Classifier": best_clf,
        "Model": f"LateFusion_Weighted({best_clf})",
        **m_sv
    })

    # 2. Proposta: Fusão Dinâmica por Confiança (1 - entropia normalizada)
    eps = 1e-12
    p_clip = np.clip(test_stack, eps, 1.0)
    entropy = -np.sum(p_clip * np.log(p_clip), axis=-1)  # (M, N)
    max_entropy = np.log(p_clip.shape[-1])
    confidence = 1.0 - (entropy / max_entropy)

    dyn_weights = confidence * val_weights[:, None]
    dyn_weights = dyn_weights / np.sum(dyn_weights, axis=0, keepdims=True)
    dyn_probs = np.sum(dyn_weights[:, :, None] * test_stack, axis=0)

    m_dyn = eval_metrics(y_te, np.argmax(dyn_probs, axis=1))
    all_results.append({
        "Mode": mode,
        "Backbone": "DynamicConfidenceFusion",
        "Classifier": best_clf,
        "Model": f"DynamicConfidenceFusion({best_clf})",
        **m_dyn
    })

    fusion_artifacts[mode] = {
        "X_test_ef": X_te_ef,
        "y_test": y_te,
        "dyn_pred": np.argmax(dyn_probs, axis=1),
        "soft_vote_pred": np.argmax(soft_vote_probs, axis=1),
    }

df_results = pd.DataFrame(all_results).sort_values(["Mode", "Macro_F1"], ascending=[False, False])
df_results.to_csv("artifacts/benchmark_results.csv", index=False)

print("=== TOP 15 RESULTADOS GERAIS ===")
print(df_results.head(15).to_string(index=False))