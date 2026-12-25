from __future__ import annotations
from neurolens.data_management.TumorClass import TumorClass

import numpy as np


class DecisionRule:
    @staticmethod
    def to_probabilities(outputs: np.ndarray) -> np.ndarray:
        arr = np.asarray(outputs, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[-1] == 0:
            raise ValueError(
                f"Expected 1D or 2D non-empty class scores, got shape {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Model outputs contain NaN or infinite values.")

        row_sums = np.sum(arr, axis=-1, keepdims=True)
        row_is_prob = (
                np.all(arr >= -1e-5, axis=-1, keepdims=True)
                & np.all(arr <= 1.0 + 1e-5, axis=-1, keepdims=True)
                & np.isclose(row_sums, 1.0, atol=1e-3)
        )

        clipped = np.clip(arr, 0.0, 1.0)
        clipped_sums = np.sum(clipped, axis=-1, keepdims=True)
        renormed = clipped / np.maximum(clipped_sums, 1e-12)

        shifted = arr - np.max(arr, axis=-1, keepdims=True)
        exp_vals = np.exp(shifted)
        softmaxed = exp_vals / np.maximum(
            np.sum(exp_vals, axis=-1, keepdims=True), 1e-12
        )
        return np.where(row_is_prob, renormed, softmaxed).astype(
            np.float32, copy=False
        )
    @staticmethod
    def predict(
        outputs: np.ndarray, class_multipliers: np.ndarray | None = None
    ) -> np.ndarray:
        probs = DecisionRule.to_probabilities(outputs)
        if class_multipliers is not None:
            w = np.asarray(class_multipliers, dtype=np.float32)
            if (
                    w.ndim != 1
                    or w.shape[0] != probs.shape[-1]
                    or not np.all(np.isfinite(w))
                    or np.any(w < 0.0)
            ):
                raise ValueError(
                    f"class_multipliers must be a finite, non-negative 1D array of length {probs.shape[-1]}, got shape {w.shape}."
                )
            probs = probs * w[None, :]
        return np.argmax(probs, axis=-1).astype(np.int32)

    def decide(self, probabilities) -> TumorClass:
        arr = np.asarray(probabilities)
        if not (arr.ndim == 1 or (arr.ndim == 2 and arr.shape[0] == 1)):
            raise ValueError(
                f"decide expects a single sample (1D or shape (1, C)), got shape {arr.shape}."
            )
        prediction = self.predict(arr)
        return TumorClass(int(prediction[0]))