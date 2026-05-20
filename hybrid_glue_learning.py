import copy
import io
import json
import logging
import math
import random
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
from scipy.sparse.csgraph import laplacian as csgraph_laplacian
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, TensorDataset
import tempfile



# ----------------------------
# Utility
# ----------------------------

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s"
    )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def json_dumps_stable(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def load_training_rows(v):
    if isinstance(v, list):
        if not v:
            raise ValueError("Входные данные для обучения пусты.")
        return v

    if isinstance(v, str):
        s = v.strip()
        if not s:
            raise ValueError("Входные данные для обучения пусты.")

        # Сначала пробуем обычный JSON
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                if not parsed:
                    raise ValueError("Входные данные для обучения пусты.")
                return parsed
        except Exception:
            pass

        # Потом как JSONL
        rows = []
        for line_idx, line in enumerate(v.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Некорректный JSON на строке {line_idx}: {e}") from e

        if not rows:
            raise ValueError("Входные данные для обучения пусты.")
        return rows

    raise TypeError("v должен быть либо JSONL-строкой, либо list объектов")


def load_params(w):
    if isinstance(w, dict):
        return w

    if isinstance(w, str):
        s = w.strip()
        if not s:
            return {}
        parsed = json.loads(s)
        if not isinstance(parsed, dict):
            raise ValueError("w должен быть словарём или JSON-строкой словаря")
        return parsed

    raise TypeError("w должен быть dict или JSON-строкой")


def infer_vector_fields(rows, key_field):
    first = rows[0]
    candidates = []

    for k, value in first.items():
        if k == key_field:
            continue
        if value is None or isinstance(value, (list, tuple)):
            candidates.append(k)

    if len(candidates) < 2:
        raise ValueError(
            "Не удалось автоматически определить минимум 2 поля с векторами. "
            "Передайте vector_fields в w."
        )

    return candidates


def parse_vector_value(value, field_name, row_idx):
    if value is None:
        return None

    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"Строка {row_idx}: поле '{field_name}' должно быть списком чисел, "
            f"либо отсутствовать/null/[] для заполнения нулями."
        )

    if len(value) == 0:
        return None

    arr = np.asarray(value, dtype=np.float32)

    if arr.ndim != 1:
        raise ValueError(
            f"Строка {row_idx}: поле '{field_name}' должно быть одномерным списком чисел."
        )

    if not np.all(np.isfinite(arr)):
        raise ValueError(
            f"Строка {row_idx}: поле '{field_name}' содержит NaN/Inf."
        )

    return arr


def infer_dimensions_and_validate(rows, key_field, vector_fields):
    dims = [None] * len(vector_fields)
    seen_keys = set()

    for row_idx, row in enumerate(rows, start=1):
        if key_field not in row:
            raise ValueError(f"Строка {row_idx}: отсутствует обязательное поле key '{key_field}'.")

        key_obj = row[key_field]
        key_str = json_dumps_stable(key_obj)
        if key_str in seen_keys:
            raise ValueError(f"Строка {row_idx}: найден дубликат key: {key_str}")
        seen_keys.add(key_str)

        for i, field in enumerate(vector_fields):
            arr = parse_vector_value(row.get(field, None), field, row_idx)
            if arr is None:
                continue

            if dims[i] is None:
                dims[i] = int(arr.shape[0])
            elif dims[i] != int(arr.shape[0]):
                raise ValueError(
                    f"Строка {row_idx}: поле '{field}' имеет длину {arr.shape[0]}, "
                    f"ожидалась длина {dims[i]}."
                )

    for i, d in enumerate(dims):
        if d is None:
            raise ValueError(
                f"Не удалось определить размерность для поля '{vector_fields[i]}': "
                f"во всем наборе не встретилось ни одного непустого валидного вектора."
            )

    return [int(x) for x in dims]


def build_modal_matrices(rows, vector_fields, dims):
    n = len(rows)
    mats = [np.zeros((n, d), dtype=np.float32) for d in dims]

    for row_idx, row in enumerate(rows, start=1):
        for i, field in enumerate(vector_fields):
            arr = parse_vector_value(row.get(field, None), field, row_idx)
            if arr is None:
                continue
            if arr.shape[0] != dims[i]:
                raise ValueError(
                    f"Строка {row_idx}: поле '{field}' имеет длину {arr.shape[0]}, "
                    f"ожидалась длина {dims[i]}."
                )
            mats[i][row_idx - 1] = arr

    return mats


def l2_normalize_rows(x, eps=1e-12):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms < eps, 1.0, norms)
    return x / norms


def keep_topk_per_row_sparse(mat, top_k):
    mat = mat.tocsr()
    n_rows = mat.shape[0]

    new_indptr = [0]
    new_indices = []
    new_data = []

    for i in range(n_rows):
        start, end = mat.indptr[i], mat.indptr[i + 1]
        row_indices = mat.indices[start:end]
        row_data = mat.data[start:end]

        if row_data.size > top_k:
            keep = np.argpartition(row_data, -top_k)[-top_k:]
            row_indices = row_indices[keep]
            row_data = row_data[keep]

        order = np.argsort(row_indices)
        row_indices = row_indices[order]
        row_data = row_data[order]

        new_indices.extend(row_indices.tolist())
        new_data.extend(row_data.tolist())
        new_indptr.append(len(new_indices))

    out = sp.csr_matrix(
        (
            np.asarray(new_data, dtype=np.float32),
            np.asarray(new_indices, dtype=np.int32),
            np.asarray(new_indptr, dtype=np.int32),
        ),
        shape=mat.shape,
        dtype=np.float32,
    )
    out.eliminate_zeros()
    return out


def row_normalize_sparse(mat, eps=1e-12):
    mat = mat.tocsr()
    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    inv = np.zeros_like(row_sums, dtype=np.float32)
    mask = row_sums > eps
    inv[mask] = 1.0 / row_sums[mask]
    d_inv = sp.diags(inv)
    out = d_inv @ mat
    return out.tocsr()


def add_self_loops(mat, value=1.0):
    mat = mat.tocsr(copy=True)
    mat.setdiag(value)
    mat.eliminate_zeros()
    return mat


def build_knn_affinity(x_norm, k):
    n = x_norm.shape[0]
    n_neighbors = min(k + 1, n)

    nn_model = NearestNeighbors(
        n_neighbors=n_neighbors,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )
    nn_model.fit(x_norm)
    distances, indices = nn_model.kneighbors(x_norm, return_distance=True)

    rows = []
    cols = []
    data = []

    for i in range(n):
        for dist, j in zip(distances[i], indices[i]):
            if i == j:
                continue
            sim = max(0.0, 1.0 - float(dist))
            if sim > 0.0:
                rows.append(i)
                cols.append(j)
                data.append(sim)

    rows.extend(range(n))
    cols.extend(range(n))
    data.extend([1.0] * n)

    w = sp.csr_matrix(
        (
            np.asarray(data, dtype=np.float32),
            (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32)),
        ),
        shape=(n, n),
        dtype=np.float32
    )

    w = w.maximum(w.T).tocsr()
    w = keep_topk_per_row_sparse(w, k + 1)
    w = w.maximum(w.T).tocsr()
    w = add_self_loops(w, 1.0)
    return w


def prepare_transition_and_local(w, k):
    w = w.maximum(w.T).tocsr()
    w = add_self_loops(w, 1.0)

    local = keep_topk_per_row_sparse(w, k + 1)
    local = local.maximum(local.T).tocsr()
    local = add_self_loops(local, 1.0)

    p = row_normalize_sparse(w)
    s = row_normalize_sparse(local)
    return p, s


def snf_sparse(graphs, k=15, t=15):
    if len(graphs) < 2:
        raise ValueError("Для SNF нужно как минимум 2 графа.")

    p_list = []
    s_list = []
    for w in graphs:
        p, s = prepare_transition_and_local(w, k=k)
        p_list.append(p)
        s_list.append(s)

    m = len(p_list)

    for _ in range(t):
        p_sum = p_list[0].copy()
        for i in range(1, m):
            p_sum = p_sum + p_list[i]

        new_p_list = []
        for i in range(m):
            others_avg = (p_sum - p_list[i]) * (1.0 / (m - 1))
            updated = s_list[i] @ others_avg @ s_list[i].T
            updated = updated.tocsr()
            updated = updated.maximum(updated.T).tocsr()
            updated = add_self_loops(updated, 1.0)
            updated = keep_topk_per_row_sparse(updated, k + 1)
            updated = updated.maximum(updated.T).tocsr()
            updated = add_self_loops(updated, 1.0)
            updated = row_normalize_sparse(updated)
            new_p_list.append(updated)

        p_list = new_p_list

    fused = p_list[0].copy()
    for i in range(1, m):
        fused = fused + p_list[i]
    fused = fused * (1.0 / m)
    fused = fused.maximum(fused.T).tocsr()
    fused = add_self_loops(fused, 1.0)
    return fused


def spectral_clustering_with_eigengap(affinity, min_clusters, max_clusters, random_state):
    n = affinity.shape[0]
    if min_clusters < 2:
        raise ValueError("min_clusters должен быть >= 2.")
    if max_clusters <= min_clusters:
        raise ValueError("max_clusters должен быть > min_clusters.")
    if max_clusters >= n:
        max_clusters = n - 1

    lap = csgraph_laplacian(affinity, normed=True)

    n_eigs = min(max_clusters + 1, n - 1)
    if n_eigs <= min_clusters:
        raise ValueError(
            f"Недостаточно объектов для поиска кластеров: n={n}, n_eigs={n_eigs}"
        )

    evals, evecs = eigsh(lap, k=n_eigs, which="SM", tol=1e-3)
    order = np.argsort(evals)
    evals = np.asarray(evals[order], dtype=np.float64)
    evecs = np.asarray(evecs[:, order], dtype=np.float32)

    upper = min(max_clusters, len(evals) - 1)
    if min_clusters > upper:
        raise ValueError(
            f"Не удалось применить eigengap в диапазоне [{min_clusters}, {max_clusters}], "
            f"доступно только {len(evals)} eigenvalues."
        )

    best_k = None
    best_gap = -np.inf
    for k in range(min_clusters, upper + 1):
        gap = evals[k] - evals[k - 1]
        if gap > best_gap:
            best_gap = gap
            best_k = k

    if best_k is None:
        raise RuntimeError("Не удалось определить число кластеров через eigengap.")

    embedding = evecs[:, :best_k]
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    embedding = embedding / norms

    kmeans = KMeans(
        n_clusters=best_k,
        n_init=20,
        random_state=random_state,
    )
    labels = kmeans.fit_predict(embedding)

    return labels.astype(np.int64), int(best_k), evals


# ----------------------------
# Model
# ----------------------------

class MLPStudent(nn.Module):
    def __init__(
        self,
        input_dim,
        num_classes,
        hidden_dim_1=256,
        hidden_dim_2=128,
        dropout_1=0.5,
        dropout_2=0.4,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_1),
            nn.LayerNorm(hidden_dim_1),
            nn.GELU(),
            nn.Dropout(dropout_1),

            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.LayerNorm(hidden_dim_2),
            nn.GELU(),
            nn.Dropout(dropout_2),

            nn.Linear(hidden_dim_2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)
            loss = criterion(logits, yb)

            total_loss += float(loss.item()) * xb.size(0)
            total += xb.size(0)
            pred = torch.argmax(logits, dim=1)
            correct += int((pred == yb).sum().item())

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


def train_student(
    x,
    y,
    random_state,
    max_epochs,
    batch_size,
    patience,
    learning_rate,
    weight_decay,
    device,
    hidden_dim_1,
    hidden_dim_2,
    dropout_1,
    dropout_2,
):
    num_classes = int(np.max(y)) + 1
    input_dim = x.shape[1]

    unique, counts = np.unique(y, return_counts=True)
    stratify = y if np.all(counts >= 2) and len(unique) > 1 else None

    x_train, x_val, y_train, y_val = train_test_split(
        x, y,
        test_size=0.2,
        random_state=random_state,
        stratify=stratify,
    )

    x_train_t = torch.tensor(x_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    x_val_t = torch.tensor(x_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(x_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(x_val_t, y_val_t),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    model = MLPStudent(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dim_1=hidden_dim_1,
        hidden_dim_2=hidden_dim_2,
        dropout_1=dropout_1,
        dropout_2=dropout_2,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_state = None
    best_val_loss = math.inf
    best_epoch = -1
    no_improve = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_total = 0
        train_correct = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss_sum += float(loss.item()) * xb.size(0)
            train_total += xb.size(0)
            pred = torch.argmax(logits, dim=1)
            train_correct += int((pred == yb).sum().item())

        train_metrics = {
            "loss": train_loss_sum / max(train_total, 1),
            "accuracy": train_correct / max(train_total, 1),
        }
        val_metrics = evaluate_model(model, val_loader, criterion, device)

        history.append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
        })

        if val_metrics["loss"] < best_val_loss - 1e-6:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    if best_state is None:
        raise RuntimeError("Не удалось сохранить лучшую модель.")

    model.load_state_dict(best_state)
    final_val = evaluate_model(model, val_loader, criterion, device)

    metrics = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_val_loss": final_val["loss"],
        "final_val_accuracy": final_val["accuracy"],
        "history": history,
    }

    return model, metrics


# ----------------------------
# Export to in-memory NPZ
# ----------------------------

def build_numpy_artifact_bytes(model, metadata):
    model = copy.deepcopy(model).cpu().eval()

    arrays = {}
    steps = []
    step_idx = 0

    for module in model.net:
        if isinstance(module, nn.Dropout):
            continue

        if isinstance(module, nn.Linear):
            w_name = f"W_{step_idx}"
            b_name = f"b_{step_idx}"

            arrays[w_name] = module.weight.detach().cpu().numpy().astype(np.float32)
            arrays[b_name] = module.bias.detach().cpu().numpy().astype(np.float32)

            steps.append({
                "type": "linear",
                "weight": w_name,
                "bias": b_name,
            })
            step_idx += 1
            continue

        if isinstance(module, nn.LayerNorm):
            scale_name = f"ln_scale_{step_idx}"
            bias_name = f"ln_bias_{step_idx}"

            arrays[scale_name] = module.weight.detach().cpu().numpy().astype(np.float32)
            arrays[bias_name] = module.bias.detach().cpu().numpy().astype(np.float32)

            steps.append({
                "type": "layernorm",
                "scale": scale_name,
                "bias": bias_name,
                "axis": -1,
                "epsilon": float(module.eps),
            })
            step_idx += 1
            continue

        if isinstance(module, nn.GELU):
            steps.append({
                "type": "activation",
                "activation": "gelu",
            })
            step_idx += 1
            continue

        if isinstance(module, nn.ReLU):
            steps.append({
                "type": "activation",
                "activation": "relu",
            })
            step_idx += 1
            continue

        if isinstance(module, nn.Sigmoid):
            steps.append({
                "type": "activation",
                "activation": "sigmoid",
            })
            step_idx += 1
            continue

        if isinstance(module, nn.Tanh):
            steps.append({
                "type": "activation",
                "activation": "tanh",
            })
            step_idx += 1
            continue

        raise ValueError(f"Неподдерживаемый модуль при экспорте: {module.__class__.__name__}")

    config = {
        "format": "numpy_model_v3",
        "steps": steps,
        "metadata": metadata,
    }

    arrays["__config__"] = np.array(json.dumps(config, ensure_ascii=False))

    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


# ----------------------------
# Main
# ----------------------------

def render(v, w):
    setup_logging()

    rows = load_training_rows(v)
    params = load_params(w)

    key_field = params.get("key_field", "key")
    vector_fields = params.get("vector_fields")
    if vector_fields is None:
        vector_fields = infer_vector_fields(rows, key_field)

    if len(vector_fields) < 2:
        raise ValueError("Нужно минимум 2 поля с векторами.")

    knn_k = int(params.get("knn_k", 15))
    snf_iters = int(params.get("snf_iters", 15))
    min_clusters = int(params.get("min_clusters", 20))
    max_clusters = int(params.get("max_clusters", 500))

    batch_size = int(params.get("batch_size", 128))
    max_epochs = int(params.get("max_epochs", 50))
    patience = int(params.get("patience", 7))
    learning_rate = float(params.get("learning_rate", 1e-3))
    weight_decay = float(params.get("weight_decay", 1e-2))

    hidden_dim_1 = int(params.get("hidden_dim_1", 256))
    hidden_dim_2 = int(params.get("hidden_dim_2", 128))
    dropout_1 = float(params.get("dropout_1", 0.5))
    dropout_2 = float(params.get("dropout_2", 0.4))

    confidence_threshold = float(params.get("confidence_threshold", 0.3))
    random_state = int(params.get("random_state", 42))
    device = params.get("device", "cpu")

    set_seed(random_state)

    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    stage_times = {}
    total_start = time.perf_counter()

    t0 = time.perf_counter()
    dims = infer_dimensions_and_validate(
        rows=rows,
        key_field=key_field,
        vector_fields=vector_fields,
    )
    stage_times["validate_sec"] = time.perf_counter() - t0

    d_total = int(sum(dims))

    t0 = time.perf_counter()
    modal_raw = build_modal_matrices(rows, vector_fields, dims)
    modal_norm = [l2_normalize_rows(x) for x in modal_raw]
    x_concat = np.concatenate(modal_norm, axis=1).astype(np.float32)
    stage_times["build_and_normalize_sec"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    graphs = [build_knn_affinity(x, knn_k) for x in modal_norm]
    stage_times["build_knn_graphs_sec"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    fused = snf_sparse(graphs, k=knn_k, t=snf_iters)
    stage_times["snf_sec"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    labels, k_total, eigenvalues = spectral_clustering_with_eigengap(
        affinity=fused,
        min_clusters=min_clusters,
        max_clusters=max_clusters,
        random_state=random_state,
    )
    stage_times["spectral_clustering_sec"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    student_model, student_metrics = train_student(
        x=x_concat,
        y=labels,
        random_state=random_state,
        max_epochs=max_epochs,
        batch_size=batch_size,
        patience=patience,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        device=device,
        hidden_dim_1=hidden_dim_1,
        hidden_dim_2=hidden_dim_2,
        dropout_1=dropout_1,
        dropout_2=dropout_2,
    )
    stage_times["student_training_sec"] = time.perf_counter() - t0

    cluster_sizes = np.bincount(labels, minlength=k_total).tolist()

    z = {
        "num_rows": len(rows),
        "key_field": key_field,
        "vector_fields": list(vector_fields),
        "dims": {field: dim for field, dim in zip(vector_fields, dims)},
        "d_total": d_total,
        "knn_k": knn_k,
        "snf_iters": snf_iters,
        "min_clusters": min_clusters,
        "max_clusters": max_clusters,
        "selected_clusters": int(k_total),
        "cluster_sizes": cluster_sizes,
        "confidence_threshold": confidence_threshold,
        "random_state": random_state,
        "device": device,
        "student": student_metrics,
        "teacher": {
            "selected_clusters": int(k_total),
            "cluster_sizes": cluster_sizes,
            "eigenvalues": eigenvalues[: min(len(eigenvalues), max_clusters + 1)].tolist(),
        },
    }

    stage_times["total_time_sec"] = time.perf_counter() - total_start
    z["stage_times_sec"] = stage_times


    y = build_numpy_artifact_bytes(student_model, metadata=z)

    y_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".npz")
    y_tmp.write(y)
    y_tmp.close()
    print(z)
    return y_tmp.name

return render(v, w)

