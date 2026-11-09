"""SHAP and interaction analysis for the external-pretraining mainline.

The analysis uses the five outer-fold held-out models already trained for the
external methylation and oral-cell pretrained model.  It treats four inputs as
separate modalities: oral photo, gene-level methylation, other structured data,
and exfoliated-cell images.  No model is retrained and no APP artifact is
changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch

from run_methylation_cell_transfer import Fusion, Inputs


NAMES = ["口腔照片", "逐基因甲基化", "病史与检测表格", "脱落细胞图像"]


def shapley(values: torch.Tensor, count: int) -> torch.Tensor:
    import math

    result = torch.zeros((values.shape[0], count), dtype=values.dtype, device=values.device)
    factorial = [math.factorial(i) for i in range(count + 1)]
    denominator = math.factorial(count)
    full = (1 << count) - 1
    for i in range(count):
        for subset in range(1 << count):
            if subset & (1 << i):
                continue
            size = subset.bit_count()
            weight = factorial[size] * factorial[count - size - 1] / denominator
            result[:, i] += weight * (values[:, subset | (1 << i)] - values[:, subset])
    return result


def interactions(values: torch.Tensor, count: int) -> torch.Tensor:
    import math

    result = torch.zeros((values.shape[0], count, count), dtype=values.dtype, device=values.device)
    factorial = [math.factorial(i) for i in range(count + 1)]
    denominator = 2 * math.factorial(count - 1)
    full = (1 << count) - 1
    for i in range(count):
        for j in range(i + 1, count):
            available = full ^ (1 << i) ^ (1 << j)
            for subset in range(1 << count):
                if subset & ~available:
                    continue
                size = subset.bit_count()
                weight = factorial[size] * factorial[count - size - 2] / denominator
                value = (
                    values[:, subset | (1 << i) | (1 << j)]
                    - values[:, subset | (1 << i)]
                    - values[:, subset | (1 << j)]
                    + values[:, subset]
                )
                result[:, i, j] += weight * value
                result[:, j, i] = result[:, i, j]
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def fold_analysis(bundle, photos, cells, model_path: Path, fold_spec, device: str):
    outer_train = fold_spec["outer_train"]["sample_ids"]
    held = fold_spec["outer_holdout"]["sample_ids"]
    inputs = Inputs(bundle, photos, cells, outer_train, use_cells=True)
    eligible = inputs.eligible(held)
    batch = inputs.pack(eligible, device, train=False)

    artifact = torch.load(model_path, map_location="cpu", weights_only=True)
    model = Fusion(inputs.table.shape[1], artifact["config"]).to(device).eval()
    model.load_state_dict(artifact["state"], strict=True)

    values = []
    base_present = batch["present"].bool()
    for coalition in range(16):
        masked = {key: value.clone() if torch.is_tensor(value) else value for key, value in batch.items()}
        keep = torch.tensor([(coalition >> i) & 1 for i in range(4)], device=device, dtype=torch.bool)
        masked["present"] = base_present & keep[None, :]
        values.append(model(masked).softmax(1)[:, 1])
    values = torch.stack(values, dim=1)
    shap = shapley(values, 4)
    pair = interactions(values, 4)
    return {
        "fold": fold_spec["fold"],
        "model": str(model_path),
        "model_sha256": sha256(model_path),
        "eligible_count": len(eligible),
        "sample_ids": eligible,
        "probability": values[:, 15].cpu().tolist(),
        "present": base_present.cpu().tolist(),
        "shap": shap.cpu().tolist(),
        "pairwise_interaction": pair.cpu().tolist(),
    }


def write_figure(summary: dict, output: Path) -> None:
    font_path = Path(r"C:\Windows\Fonts\msyh.ttc")
    if font_path.is_file():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = "Microsoft YaHei"
        plt.rcParams["axes.unicode_minus"] = False
    mean_abs = np.asarray(summary["mean_abs_shap"], dtype=float)
    interaction = np.asarray(summary["mean_abs_pairwise_interaction"], dtype=float)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    axes[0].barh(NAMES[::-1], mean_abs[::-1], color=["#6f63c6", "#4f9b95", "#e9a24d", "#6b8cc7"][::-1])
    axes[0].set_xlabel("平均绝对 SHAP 影响（概率百分点）")
    axes[0].set_title("四类输入对‘中度及以上’分数的影响")
    for index, value in enumerate(mean_abs[::-1]):
        axes[0].text(value + 0.15, index, f"{value:.2f}", va="center")
    im = axes[1].imshow(interaction, cmap="RdBu_r", vmin=-np.max(np.abs(interaction)), vmax=np.max(np.abs(interaction)))
    axes[1].set_xticks(range(4), NAMES, rotation=35, ha="right")
    axes[1].set_yticks(range(4), NAMES)
    axes[1].set_title("平均绝对两两交互幅度")
    fig.colorbar(im, ax=axes[1], shrink=0.8, label="概率百分点")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bundle = json.loads((args.data / "bundle.json").read_text(encoding="utf-8"))
    photos = np.load(args.data / "photos.npz", allow_pickle=False)
    cells = np.load(args.models / "cell_features.npz", allow_pickle=False)["values"]

    folds = []
    for spec in bundle["folds"]:
        result = fold_analysis(bundle, photos, cells, args.models / f"fold{spec['fold']}" / "refit" / "classifier.pt", spec, args.device)
        folds.append(result)
        print(f"fold {spec['fold']}: {result['eligible_count']} eligible", flush=True)

    all_shap = np.asarray([row for fold in folds for row in fold["shap"]], dtype=float)
    all_pair = np.asarray([row for fold in folds for row in fold["pairwise_interaction"]], dtype=float)
    summary = {
        "model_scope": "external methylation-pretrained gene branch + external oral-cell-pretrained image branch",
        "evaluation": "five outer-fold held-out models; each sample is evaluated by its held-out fold model",
        "modalities": NAMES,
        "sample_count": int(len(all_shap)),
        "mean_abs_shap": np.abs(all_shap).mean(axis=0).tolist(),
        "mean_signed_shap": all_shap.mean(axis=0).tolist(),
        "mean_abs_pairwise_interaction": np.abs(all_pair).mean(axis=0).tolist(),
        "folds": [{k: v for k, v in fold.items() if k not in {"shap", "pairwise_interaction"}} for fold in folds],
        "formula": "Exact Shapley values over 16 modality-presence coalitions; output is class-1 probability.",
        "note": "This describes model dependence on the four branches. It is not a clinical causal effect.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "per_record.json").write_text(json.dumps(folds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_figure(summary, args.output / "modality-shap.png")
    print(json.dumps({k: summary[k] for k in ("sample_count", "mean_abs_shap", "mean_signed_shap")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
