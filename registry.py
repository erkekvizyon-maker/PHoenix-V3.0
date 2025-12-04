from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd


def build_graph(
    option: str,
    records: List[Dict],
    trace: Dict[int, Dict],
    engine,
    feature_names: List[str],
) -> Tuple[Optional[alt.Chart], str]:
    builders = {
        "Adapted Accuracy": build_adapted_accuracy,
        "Core vs Teacher Drift": build_core_teacher_drift,
        "Memory Feature Delta Heatmap": build_feature_delta_heatmap,
        "Pattern Cluster Map": build_pattern_cluster_map,
        "Strength Diff Distribution": build_strength_diff_hist,
        "POC-Distance Scatter": build_poc_distance_scatter,
        "Memory Corrections Timeline": build_memory_corrections_timeline,
    }
    builder = builders.get(option)
    if not builder:
        return None, "Grafik tanımlı değil."
    return builder(records, trace, engine, feature_names)


def build_adapted_accuracy(records, trace, *_):
    rows = []
    for idx, rec in enumerate(records):
        label = rec.get("gercek_label")
        if label not in ("aynı", "ters"):
            continue
        pred = rec.get("model_pred")
        rows.append({"index": idx, "accuracy": 1 if pred == label else 0})
    if not rows:
        return None, "Adapted accuracy grafiği için etiketlenmiş veri gerekli."
    df = pd.DataFrame(rows)
    df["rolling"] = df["accuracy"].expanding().mean()
    chart = alt.Chart(df).mark_line().encode(x="index", y=alt.Y("rolling", title="Kümülatif doğruluk"))
    description = "Adapted tahminin etiketli örneklerdeki kümülatif doğruluğunu gösterir."
    return chart, description


def build_core_teacher_drift(records, trace, *_):
    rows = []
    for idx, rec in enumerate(records):
        meta = trace.get(idx, {})
        drift = rec.get("feature_delta_norm") or meta.get("feature_delta_norm")
        if drift is None:
            continue
        rows.append({"index": idx, "drift": float(drift)})
    if not rows:
        return None, "Core-Teacher drift grafiği için delta verisi yok."
    df = pd.DataFrame(rows)
    chart = alt.Chart(df).mark_line(color="#F97316").encode(x="index", y=alt.Y("drift", title="Δ norm"))
    description = "Çekirdek ve öğretmen ağırlıkları arasındaki farkların zamanla nasıl değiştiğini gösterir."
    return chart, description


def build_feature_delta_heatmap(records, trace, _engine, feature_names):
    heat_rows = []
    for idx in range(max(0, len(records) - 25), len(records)):
        meta = trace.get(idx)
        if not meta or not meta.get("feature_delta"):
            continue
        delta = meta["feature_delta"][: len(feature_names)]
        for feat, value in zip(feature_names, delta):
            heat_rows.append({"index": idx, "feature": feat, "delta": float(value)})
    if not heat_rows:
        return None, "Feature delta heatmap için kayıt bulunamadı."
    df = pd.DataFrame(heat_rows)
    chart = (
        alt.Chart(df)
        .mark_rect()
        .encode(x="index:O", y="feature:O", color="delta:Q", tooltip=["index", "feature", "delta"])
    )
    description = "Öğretmen ile çekirdek arasındaki feature delta yoğunluklarını gösterir."
    return chart, description


def build_pattern_cluster_map(records, _trace, engine, feature_names):
    if len(records) < 5:
        return None, "Pattern cluster grafiği için minimum 5 kayıt gerekli."
    vectors = []
    labels = []
    for rec in records:
        try:
            vec = engine.vectorize(rec, normalize=False)
        except Exception:
            continue
        vectors.append(vec)
        labels.append(rec.get("gercek_label") or "bilinmiyor")
    if len(vectors) < 2:
        return None, "Yeterli veri vektörü oluşturulamadı."
    X = np.vstack(vectors)
    try:
        from sklearn.decomposition import PCA
    except Exception:
        return None, "PCA için sklearn gerekiyor."
    X_2d = PCA(n_components=2, random_state=42).fit_transform(X)
    df = pd.DataFrame({"pc1": X_2d[:, 0], "pc2": X_2d[:, 1], "label": labels})
    chart = (
        alt.Chart(df)
        .mark_circle(size=70)
        .encode(x="pc1", y="pc2", color="label", tooltip=["label"])
    )
    description = "Özellik uzayındaki kayıtların PCA ile 2D yansımasını ve etiket dağılımını gösterir."
    return chart, description


def build_strength_diff_hist(records, *_):
    if not records:
        return None, "Henüz kayıt yok."
    df = pd.DataFrame(
        {"strength_diff": [float(rec.get("strength_diff", 0.0)) for rec in records]}
    )
    chart = alt.Chart(df).mark_bar(color="#0EA5E9").encode(
        alt.X("strength_diff", bin=alt.Bin(maxbins=30), title="Güç farkı"), y="count()"
    )
    description = "Norm güç farklarının dağılımını gösterir; pattern dengesini okumaya yardım eder."
    return chart, description


def build_poc_distance_scatter(records, *_):
    rows = []
    for rec in records:
        rows.append(
            {
                "norm_strength_sol": rec.get("norm_strength_sol", 0.0),
                "norm_strength_sag": rec.get("norm_strength_sag", 0.0),
                "poc_distance": rec.get("poc_distance_label", "bilinmiyor"),
            }
        )
    if not rows:
        return None, "Scatter için veri eksik."
    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_circle(size=70)
        .encode(
            x=alt.X("norm_strength_sol", title="Sol norm strength"),
            y=alt.Y("norm_strength_sag", title="Sağ norm strength"),
            color="poc_distance",
        )
    )
    description = "Sol/sağ norm güçlerinin POC mesafesi ile ilişkisini gösterir."
    return chart, description


def build_memory_corrections_timeline(_records, _trace, engine, *_):
    corrections = getattr(engine.memory, "corrections", [])
    if not corrections:
        return None, "Hafızada correction kaydı yok."
    rows = []
    for idx, entry in enumerate(corrections[-50:]):
        rows.append({"order": idx, "class": entry.get("case", "adaptation_correct")})
    df = pd.DataFrame(rows)
    chart = alt.Chart(df).mark_point(size=80, filled=True, color="#22C55E").encode(
        x="order", y=alt.value(1), tooltip=["class"]
    ).properties(height=80)
    description = "Memory corrections zaman çizelgesi adaptasyonun nerede devreye girdiğini gösterir."
    return chart, description


