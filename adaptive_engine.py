from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier

MODEL_LABELS = np.array(["aynı", "ters"])
VECTOR_SIZE = 9
TEACHER_MIN_SAMPLES = 8
CORE_SEED_TARGET = 6
TEACHER_WEIGHT_STEP = 0.1
TEACHER_WEIGHT_MIN = 0.5
TEACHER_WEIGHT_MAX = 2.0
MEMORY_WEIGHT_DEFAULT = 0.85


def signed_log(value: float, eps: float = 1e-6) -> float:
    return float(np.sign(value) * np.log1p(abs(value) + eps))


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    return vector / (norm + 1e-8) if norm != 0.0 else vector


def cosine_similarity(left: np.ndarray, right: np.ndarray, eps: float = 1e-9) -> float:
    denom = (np.linalg.norm(left) * np.linalg.norm(right)) + eps
    if denom == 0.0:
        return 0.0
    return float(np.dot(left, right) / denom)


def vector_signature(vector: np.ndarray) -> str:
    return hashlib.sha1(np.asarray(vector, dtype=float).tobytes()).hexdigest()[:16]


def delta_signature(delta: Optional[np.ndarray]) -> Optional[str]:
    if delta is None:
        return None
    return hashlib.sha1(np.asarray(delta, dtype=float).tobytes()).hexdigest()[:16]


class MemoryStore:
    """Success / failure / correction kayıtlarını saklayan hafıza."""

    def __init__(self) -> None:
        self.successes: List[Dict] = []
        self.failures: List[Dict] = []
        self.corrections: List[Dict] = []

    def _base_entry(
        self,
        record: Dict,
        vector_repr: np.ndarray,
        true_label: str,
        case: str,
        feature_delta_sig: Optional[str],
    ) -> Dict:
        entry = {
            "pivot_type": record.get("pivot_type") or record.get("pivot"),
            "pivot_tip": record.get("pivot_tip") or record.get("tip"),
            "strength_diff": record.get("strength_diff"),
            "poc_distance": record.get("poc_distance"),
            "poc_distance_label": record.get("poc_distance_label"),
            "strong_arm": record.get("strong_arm"),
            "vector_signature": vector_signature(vector_repr),
            "vector": vector_repr.tolist(),
            "true_label": true_label,
                "case": case,
            "feature_delta_signature": feature_delta_sig,
        }
        return entry

    def log_success(
        self,
        record: Dict,
        vector_repr: np.ndarray,
        true_label: str,
        case: str,
        feature_delta_sig: Optional[str],
        context: Optional[Dict] = None,
    ) -> None:
        entry = self._base_entry(record, vector_repr, true_label, case, feature_delta_sig)
        if context:
            entry["context"] = context
        self.successes.append(entry)

    def log_failure(
        self,
        record: Dict,
        vector_repr: np.ndarray,
        true_label: str,
        feature_delta_sig: Optional[str],
        context: Optional[Dict] = None,
    ) -> None:
        entry = self._base_entry(record, vector_repr, true_label, "adaptation_fail", feature_delta_sig)
        if context:
            entry["context"] = context
        self.failures.append(entry)

    def log_correction(
        self,
        record: Dict,
        vector_repr: np.ndarray,
        true_label: str,
        feature_delta_sig: Optional[str],
        details: Optional[Dict] = None,
    ) -> None:
        entry = self._base_entry(record, vector_repr, true_label, "adaptation_correct", feature_delta_sig)
        if details:
            entry["details"] = details
        self.corrections.append(entry)

    def _iter_entries(self) -> List[Dict]:
        return self.successes + self.failures + self.corrections

    def find_matches(self, vector_repr: np.ndarray, top_k: int = 3) -> List[Dict]:
        scored: List[Dict] = []
        for entry in self._iter_entries():
            stored_vector = entry.get("vector")
            if not stored_vector:
                continue
            similarity = cosine_similarity(vector_repr, np.array(stored_vector, dtype=float))
            scored.append(
                {
                    "label": entry.get("true_label"),
                    "similarity": similarity,
                    "case": entry.get("case"),
                    "vector_signature": entry.get("vector_signature"),
                }
            )
        scored.sort(key=lambda item: item["similarity"], reverse=True)
        return scored[:top_k]


class CoreModel:
    """SGD tabanlı çekirdek model (online / partial_fit)."""

    def __init__(self) -> None:
        self.model = SGDClassifier(
            loss="log_loss",
            learning_rate="optimal",
            penalty="l2",
            eta0=0.01,
            random_state=42,
        )
        self.is_ready = False

    def bootstrap(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.partial_fit(X, y, classes=MODEL_LABELS)
        self.is_ready = True

    def update(self, X: np.ndarray, y: np.ndarray) -> None:
        if not self.is_ready:
            self.bootstrap(X, y)
            return
        self.model.partial_fit(X, y)

    def predict(self, vector: np.ndarray) -> Tuple[str, float]:
        if not self.is_ready:
            return "bilinmiyor", 0.5
        probs = self.model.predict_proba(vector.reshape(1, -1))[0]
        idx = int(np.argmax(probs))
        return str(self.model.classes_[idx]), float(probs[idx])

    def feature_weights(self) -> Optional[np.ndarray]:
        if not self.is_ready or not hasattr(self.model, "coef_"):
            return None
        return np.array(self.model.coef_, dtype=float).flatten()


class TeacherModel:
    """Batch (full retrain) referans modeli."""

    def __init__(self) -> None:
        self.model = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=7)
        self.is_ready = False

    def retrain(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(X) < TEACHER_MIN_SAMPLES:
            self.is_ready = False
            return
        self.model.fit(X, y)
        self.is_ready = True

    def predict(self, vector: np.ndarray) -> Tuple[Optional[str], float]:
        if not self.is_ready:
            return None, 0.5
        probs = self.model.predict_proba(vector.reshape(1, -1))[0]
        idx = int(np.argmax(probs))
        return str(self.model.classes_[idx]), float(probs[idx])

    def feature_weights(self) -> Optional[np.ndarray]:
        if not self.is_ready or not hasattr(self.model, "feature_importances_"):
            return None
        return np.array(self.model.feature_importances_, dtype=float)


class AdaptiveEngine:
    """Core + Teacher + Memory koordinasyonunu yöneten ana motor."""

    def __init__(self, seed_target: int = CORE_SEED_TARGET) -> None:
        self.seed_target = seed_target
        self.memory = MemoryStore()
        self.core = CoreModel()
        self.teacher = TeacherModel()
        self.seed_vectors: List[np.ndarray] = []
        self.seed_labels: List[str] = []
        self.teacher_vectors: List[np.ndarray] = []
        self.teacher_labels: List[str] = []
        self.teacher_weight = 1.0
        self.memory_weight = MEMORY_WEIGHT_DEFAULT
        self.cta_total = 0
        self.cta_agree = 0

    # ------------------------------------------------------------------
    # Vector helpers
    # ------------------------------------------------------------------
    def _build_feature_vector(self, record: Dict) -> np.ndarray:
        vector = np.array(
            [
                float(record.get("norm_slope_sol", 0.0)),
                float(record.get("norm_slope_sag", 0.0)),
                float(record.get("intensity_sol", 0.0)),
                float(record.get("intensity_sag", 0.0)),
                float(record.get("norm_strength_sol", 0.0)),
                float(record.get("norm_strength_sag", 0.0)),
                float(record.get("strength_diff", 0.0)),
                float(record.get("poc_distance", 0.0)),
                float(record.get("strong_arm_binary", 0.0)),
            ],
            dtype=float,
        )
        return vector

    def vectorize(self, record: Dict, normalize: bool = True) -> np.ndarray:
        vector = self._build_feature_vector(record)
        return normalize_vector(vector) if normalize else vector

    # ------------------------------------------------------------------
    # Core prediction pipeline
    # ------------------------------------------------------------------
    def predict_adapted(self, record: Dict) -> Tuple[Dict, Dict]:
        base_record = dict(record)
        raw_vector = self.vectorize(base_record, normalize=False)
        model_vector = normalize_vector(raw_vector.copy())

        core_pred, core_conf = self.core.predict(model_vector)
        teacher_pred, teacher_conf = self.teacher.predict(model_vector)
        self._update_cta(core_pred, teacher_pred)
        memory_matches = self.memory.find_matches(model_vector)

        adapted_pred, adapted_prob, vote_trace = self._aggregate_votes(
            core_pred, core_conf, teacher_pred, teacher_conf, memory_matches
        )
        if adapted_pred == "bilinmiyor":
            fallback = teacher_pred or core_pred
            adapted_pred = fallback or "aynı"
            adapted_prob = 0.5

        feature_delta = self.compute_feature_delta()
        feature_delta_norm = float(np.linalg.norm(feature_delta)) if feature_delta is not None else 0.0
        vote_balance = vote_trace.get("vote_balance", 0.0)
        feature_delta_sig = delta_signature(feature_delta)

        base_record.update(
            {
                "raw_core_pred": core_pred,
                "core_conf": core_conf,
                "teacher_pred": teacher_pred,
                "teacher_conf": teacher_conf,
                "model_pred": adapted_pred,
                "model_prob": adapted_prob,
                "final_prob": adapted_prob,
                "vote_balance_score": vote_balance,
                "feature_delta_norm": feature_delta_norm,
                "feature_delta_signature": feature_delta_sig,
            }
        )

        meta = {
            "raw_core_pred": core_pred,
            "core_conf": core_conf,
            "teacher_pred": teacher_pred,
            "teacher_conf": teacher_conf,
            "adapted_pred": adapted_pred,
            "adapted_prob": adapted_prob,
            "memory_matches": memory_matches,
            "final_votes": vote_trace.get("final_votes", {}),
            "final_vote_total": vote_trace.get("total_vote", 0.0),
            "vote_balance": vote_balance,
            "cta": self.current_cta(),
            "teacher_weight": self.teacher_weight,
            "feature_delta_norm": feature_delta_norm,
            "feature_delta": feature_delta.tolist() if feature_delta is not None else None,
            "feature_delta_signature": feature_delta_sig,
            "vector": model_vector.tolist(),
            "vector_raw": raw_vector.tolist(),
        }
        return base_record, meta

    def _aggregate_votes(
        self,
        core_pred: str,
        core_conf: float,
        teacher_pred: Optional[str],
        teacher_conf: float,
        memory_matches: List[Dict],
    ) -> Tuple[str, float, Dict]:
        votes = defaultdict(float)
        trace: Dict = {"memory_votes": []}
        if core_pred and core_pred != "bilinmiyor":
            core_vote = max(core_conf, 0.55)
            votes[core_pred] += core_vote
            trace["core_vote"] = core_vote
        if teacher_pred:
            teacher_vote = self.teacher_weight * max(teacher_conf, 0.5)
            votes[teacher_pred] += teacher_vote
            trace["teacher_vote"] = teacher_vote
        for match in memory_matches:
            label = match.get("label")
            if not label:
                continue
            weight = self.memory_weight * max(match.get("similarity", 0.0), 0.0)
            votes[label] += weight
            trace["memory_votes"].append({"label": label, "weight": weight, "similarity": match.get("similarity", 0.0)})
        if not votes:
            return "bilinmiyor", 0.0, trace
        total_vote = float(sum(votes.values()))
        final_label, top_vote = max(votes.items(), key=lambda item: item[1])
        confidence = top_vote / total_vote if total_vote else 0.0
        trace["final_votes"] = dict(votes)
        trace["total_vote"] = total_vote
        trace["vote_balance"] = self._compute_vote_balance(dict(votes), total_vote)
        trace["final_label"] = final_label
        trace["confidence"] = confidence
        return final_label, confidence, trace

    @staticmethod
    def _compute_vote_balance(votes: Dict[str, float], total: float) -> float:
        if len(votes) < 2 or total == 0.0:
            return 1.0 if votes else 0.0
        sorted_votes = sorted(votes.values(), reverse=True)
        return (sorted_votes[0] - sorted_votes[1]) / total

    def _update_cta(self, core_pred: str, teacher_pred: Optional[str]) -> None:
        if core_pred == "bilinmiyor" or teacher_pred is None:
            return
        self.cta_total += 1
        if core_pred == teacher_pred:
            self.cta_agree += 1
        self._sync_teacher_weight_with_cta()

    def current_cta(self) -> float:
        if self.cta_total == 0:
            return 0.0
        return round(self.cta_agree / self.cta_total, 4)

    def _sync_teacher_weight_with_cta(self) -> None:
        cta = self.current_cta()
        if cta < 0.55:
            self.teacher_weight = max(TEACHER_WEIGHT_MIN, self.teacher_weight - TEACHER_WEIGHT_STEP)
        elif cta > 0.80:
            self.teacher_weight = min(TEACHER_WEIGHT_MAX, self.teacher_weight + TEACHER_WEIGHT_STEP)

    # ------------------------------------------------------------------
    # Learning / feedback
    # ------------------------------------------------------------------
    def learn_from_feedback(self, record: Dict, true_label: str, meta: Optional[Dict] = None) -> None:
        label = str(true_label)
        meta = meta.copy() if meta else {}
        vector = np.array(meta.get("vector") or self.vectorize(record), dtype=float)

        self._update_teacher_dataset(vector, label)

        if not self.core.is_ready:
            self.seed_vectors.append(vector)
            self.seed_labels.append(label)
            if len(self.seed_vectors) >= self.seed_target:
                X = np.vstack(self.seed_vectors)
                y = np.array(self.seed_labels, dtype=str)
                self.core.bootstrap(X, y)
            return

        raw_core_pred = meta.get("raw_core_pred", record.get("raw_core_pred", "bilinmiyor"))
        adapted_pred = meta.get("adapted_pred", record.get("model_pred", raw_core_pred))
        feature_delta = self.compute_feature_delta()
        feature_delta_sig = delta_signature(feature_delta)
        trace = meta.get("trace")

        if raw_core_pred == label and adapted_pred == label:
            self.memory.log_success(record, vector, label, "success", feature_delta_sig, context=meta)
            self.core.update(vector.reshape(1, -1), np.array([label]))
        elif raw_core_pred != label and adapted_pred == label:
            self.memory.log_correction(record, vector, label, feature_delta_sig, details=trace)
            self.teacher_weight = min(TEACHER_WEIGHT_MAX, self.teacher_weight + TEACHER_WEIGHT_STEP)
            self.core.update(vector.reshape(1, -1), np.array([label]))
        else:
            self.memory.log_failure(record, vector, label, feature_delta_sig, context=meta)
            self.teacher_weight = max(TEACHER_WEIGHT_MIN, self.teacher_weight - TEACHER_WEIGHT_STEP)
            self.core.update(vector.reshape(1, -1), np.array([label]))

    def _update_teacher_dataset(self, vector: np.ndarray, label: str) -> None:
        self.teacher_vectors.append(vector)
        self.teacher_labels.append(label)
        X = np.vstack(self.teacher_vectors)
        y = np.array(self.teacher_labels, dtype=str)
        self.teacher.retrain(X, y)

    # ------------------------------------------------------------------
    # Utilities for app-side operations
    # ------------------------------------------------------------------
    def rebuild_from_records(self, records: Sequence[Dict]) -> Dict[int, Dict]:
        """Reset + tüm kayıtları yeniden tahmin eder ve varsa etiketleriyle öğrenir."""
        self.__init__(seed_target=self.seed_target)
        trace: Dict[int, Dict] = {}
        for idx, record in enumerate(records):
            processed, meta = self.predict_adapted(record)
            trace[idx] = meta
            if processed.get("gercek_label") in MODEL_LABELS:
                self.learn_from_feedback(processed, processed["gercek_label"], meta)
        return trace

    def compute_feature_delta(self) -> Optional[np.ndarray]:
        core_weights = self.core.feature_weights()
        teacher_weights = self.teacher.feature_weights()
        if core_weights is None or teacher_weights is None:
            return None
        size = min(len(core_weights), len(teacher_weights))
        return teacher_weights[:size] - core_weights[:size]

    def export_teacher_state(self) -> Dict:
        return {
            "teacher_weight": self.teacher_weight,
            "cta_total": self.cta_total,
            "cta_agree": self.cta_agree,
            "labeled_examples": [
                {"vector": vec.tolist(), "label": lbl}
                for vec, lbl in zip(self.teacher_vectors, self.teacher_labels)
            ],
        }

    def import_teacher_state(self, state: Optional[Dict]) -> None:
        if not state:
            return
        self.teacher_weight = float(state.get("teacher_weight", self.teacher_weight))
        self.cta_total = int(state.get("cta_total", 0))
        self.cta_agree = int(state.get("cta_agree", 0))
        examples = state.get("labeled_examples") or []
        self.teacher_vectors = [np.array(item["vector"], dtype=float) for item in examples]
        self.teacher_labels = [str(item["label"]) for item in examples]
        if self.teacher_vectors:
            X = np.vstack(self.teacher_vectors)
            y = np.array(self.teacher_labels, dtype=str)
            self.teacher.retrain(X, y)
            if len(self.teacher_vectors) >= self.seed_target:
                seed_X = X[: self.seed_target]
                seed_y = y[: self.seed_target]
                self.core.bootstrap(seed_X, seed_y)

    def import_case_bank(self, case_bank: Sequence[Dict]) -> None:
        """Case bank içindeki etiketli kayıtları öğretmen verisine ekler."""
        for entry in case_bank:
            label = entry.get("gercek_label")
            if label not in MODEL_LABELS:
                continue
            vector = self.vectorize(entry)
            self.teacher_vectors.append(vector)
            self.teacher_labels.append(label)
        if self.teacher_vectors:
            X = np.vstack(self.teacher_vectors)
            y = np.array(self.teacher_labels, dtype=str)
            self.teacher.retrain(X, y)
            if len(self.teacher_vectors) >= self.seed_target and not self.core.is_ready:
                self.core.bootstrap(X[: self.seed_target], y[: self.seed_target])
