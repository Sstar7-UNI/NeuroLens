from neurolens.controller.AugmentationConfig import AugmentationConfig

class TrainingConfig:
    def __init__(
        self,
        epochs: int,
        batchSize: int,
        learningRate: float,
        weightDecay: float,
        dropoutRate: float,
        decoupledDecay: bool,
        patience: int,
        useAugmentation: bool,
        augmentation: AugmentationConfig,
        seed: int,
        emaAlpha: float = 0.4,
        useClassWeights: bool = False
    ) -> None:

        self.epochs = epochs
        self.batchSize = batchSize
        self.learningRate = learningRate
        self.weightDecay = weightDecay
        self.dropoutRate = dropoutRate
        self.decoupledDecay = decoupledDecay
        self.patience = patience
        self.useAugmentation = useAugmentation
        self.augmentation = augmentation
        self.seed = seed
        self.emaAlpha = emaAlpha
        self.useClassWeights = useClassWeights

# import inspect
# import json
# import os
# import sys
#
# errors = []
# cfg_info = {}
#
# expected_ema = float(os.environ.get("AUDIT_EMA_ALPHA", "0.4"))
#
# try:
#     from neurolens.evaluation.Testbench import Testbench
#     from neurolens.evaluation.ActivationTestbench import ActivationTestbench
#
#     expected_params = [
#         "epochs",
#         "batch_size",
#         "learning_rate",
#         "weight_decay",
#         "dropout_rate",
#         "patience",
#         "ema_alpha",
#         "aug_copies",
#         "aug_preset",
#         "val_total",
#         "input_size",
#         "seeds",
#         "num_workers",
#     ]
#
#     cfg_info = {}
#
#     for name, cls in [
#         ("FilterTestbench", Testbench),
#         ("ActivationTestbench", ActivationTestbench),
#     ]:
#         params = inspect.signature(cls.__init__).parameters
#
#         missing = [p for p in expected_params if p not in params]
#
#         ema_default = (
#             params["ema_alpha"].default
#             if "ema_alpha" in params else None
#         )
#
#         if missing:
#             errors.append(f"{name} missing parameters: {missing}")
#
#         if ema_default != expected_ema:
#             errors.append(
#                 f"{name}.ema_alpha default is {ema_default}, "
#                 f"expected {expected_ema}"
#             )
#
#         cfg_info[name] = {
#             "found": True,
#             "parameters": list(params.keys()),
#             "ema_alpha_default": ema_default,
#         }
#
# except Exception as exc:
#     errors.append(f"Testbench configuration audit failed: {exc!r}")
#
# seeds = [
#     int(x) for x in os.environ["AUDIT_SEEDS"].split(",")
#     if x.strip()
# ]
#
# spec = {
#     "batch_size": int(os.environ["AUDIT_BATCH_SIZE"]),
#     "epochs": int(os.environ["AUDIT_EPOCHS"]),
#     "patience": int(os.environ["AUDIT_PATIENCE"]),
#     "optimizer": "AdamW",
#     "learning_rate": float(os.environ["AUDIT_LR"]),
#     "weight_decay": float(os.environ["AUDIT_WEIGHT_DECAY"]),
#     "dropout_rate": float(os.environ["AUDIT_DROPOUT"]),
#     "ema_alpha": expected_ema,
#     "aug_copies": int(os.environ["AUDIT_AUG_COPIES"]),
#     "seeds": seeds,
#     "testbench_audit": cfg_info,
#     "audit_errors": errors,
# }
#
# snapshot_path = os.environ["AUDIT_SNAPSHOT"]
#
# with open(snapshot_path, "w", encoding="utf-8") as f:
#     json.dump(spec, f, indent=2)
#
# print(f"[CONFIG] Snapshot written to {snapshot_path}")
#
# if errors:
#     for error in errors:
#         print(f"[CONFIG AUDIT] {error}", file=sys.stderr)
#
#     if os.environ["AUDIT_STRICT"] == "1":
#         sys.exit(1)
#
# print("[CONFIG] Both testbench interfaces validated successfully.")
