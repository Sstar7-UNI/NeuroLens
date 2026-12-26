import time

from neurolens.data_management.DatasetManager import DatasetManager
from neurolens.data_management.TumorClass import TumorClass
from neurolens.data_management.SplitType import SplitType

DATASET_PATH = "/mnt/e/archive"
SEED = 42


def printDistribution(records):
    for tumorClass in TumorClass:
        count = sum(
            1 for rec in records
            if rec.label == tumorClass
        )
        print(f"{tumorClass.name}: {count}")
    print(f"TOTAL: {len(records)}")

def main():
    manager = DatasetManager(DATASET_PATH)
    start = time.perf_counter()
    manifest = manager.loadDataset()
    end = time.perf_counter()
    print("\n--- DATASET LOADING ---")
    print(f"Loading time: {end - start:.3f} s")
    print(f"Total images: {len(manifest.getSamples())}")
    print("\n--- CACHE AFTER LOADING ---")
    print(DatasetManager._cachedHash.cache_info())
    originalRecords = [
        (rec.imagePath, rec.label, rec.split)
        for rec in manifest.getSamples()
    ]
    start = time.perf_counter()
    split = manager.createSplits(manifest, SEED)
    end = time.perf_counter()
    print("\n--- SPLIT CREATION ---")
    print(f"Split time: {end - start:.3f} s")
    training = split.getTrainingSet()
    validation = split.getValidationSet()
    testing = split.getTestSet()
    print("\n--- TRAINING ---")
    printDistribution(training)
    print("\n--- VALIDATION ---")
    printDistribution(validation)
    print("\n--- TESTING ---")
    printDistribution(testing)
    assert len(training) > 0
    assert len(validation) > 0
    assert len(testing) > 0
    total = len(training) + len(validation)
    print("\n--- SPLIT RATIOS ---")
    print(f"Training: {len(training) / total * 100:.2f}%")
    print(f"Validation: {len(validation) / total * 100:.2f}%")
    for tumorClass in TumorClass:
        trainCount = sum(
            1 for rec in training
            if rec.label == tumorClass
        )
        valCount = sum(
            1 for rec in validation
            if rec.label == tumorClass
        )
        expectedValidation = round((trainCount + valCount) * 0.20)
        expectedValidation = max(1, min(expectedValidation, trainCount + valCount - 1))
        assert valCount == expectedValidation
    print("[PASS] Stratified split")
    assert all(
        rec.split == SplitType.TRAINING
        for rec in training
    )

    assert all(
        rec.split == SplitType.VALIDATION
        for rec in validation
    )

    assert all(
        rec.split == SplitType.TEST
        for rec in testing
    )

    print("[PASS] Correct split assignments")

    manager.verifySplitIndependence(split,checkContentHashes=True,checkPatientIds=False)
    print("[PASS] Split independence")
    trainingHashes = [
        manager._computeHash(rec.imagePath)
        for rec in training + validation
    ]
    assert len(trainingHashes) == len(set(trainingHashes))
    print("[PASS] No duplicates in training and validation")
    split2 = manager.createSplits(manifest, SEED)
    assert (
        [rec.imagePath for rec in training] == [rec.imagePath for rec in split2.getTrainingSet()]
    )
    assert (
        [rec.imagePath for rec in validation] == [rec.imagePath for rec in split2.getValidationSet()]
    )
    print("[PASS] Reproducibility")
    currentRecords = [
        (rec.imagePath, rec.label, rec.split)
        for rec in manifest.getSamples()
    ]
    assert originalRecords == currentRecords
    print("[PASS] Original manifest unchanged")
    print("\n--- FINAL CACHE STATISTICS ---")
    print(DatasetManager._cachedHash.cache_info())
    print("\nALL CHECKS PASSED")

if __name__ == "__main__":
    main()