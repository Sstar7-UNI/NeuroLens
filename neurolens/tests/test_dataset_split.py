from neurolens.data_management.DatasetSplit import DatasetSplit
from neurolens.data_management.ImageRecord import ImageRecord
from neurolens.data_management.SplitType import SplitType
from neurolens.data_management.TumorClass import TumorClass

def main():

    training = [
        ImageRecord("train1.jpg",TumorClass.GLIOMA,SplitType.TRAINING),
        ImageRecord("train2.jpg",TumorClass.MENINGIOMA,SplitType.TRAINING)
    ]

    validation = [
        ImageRecord("val1.jpg",TumorClass.NO_TUMOR,SplitType.VALIDATION)
    ]

    testing = [
        ImageRecord("test1.jpg",TumorClass.PITUITARY,SplitType.TEST)
    ]

    split = DatasetSplit(training, validation, testing)
    assert len(split.getTrainingSet()) == 2
    assert len(split.getValidationSet()) == 1
    assert len(split.getTestSet()) == 1
    print("[PASS] Correct initialization")
    training.clear()
    validation.clear()
    testing.clear()
    assert len(split.getTrainingSet()) == 2
    assert len(split.getValidationSet()) == 1
    assert len(split.getTestSet()) == 1
    print("[PASS] Constructor list protection")
    trainCopy = split.getTrainingSet()
    valCopy = split.getValidationSet()
    testCopy = split.getTestSet()
    trainCopy.clear()
    valCopy.clear()
    testCopy.clear()
    assert len(split.getTrainingSet()) == 2
    assert len(split.getValidationSet()) == 1
    assert len(split.getTestSet()) == 1
    print("[PASS] Getter list protection")
    trainCopy = split.getTrainingSet()
    trainCopy.extend(split.getValidationSet())

    assert len(trainCopy) == 3
    assert len(split.getTrainingSet()) == 2

    print("[PASS] Internal training list unchanged")
    try:
        DatasetSplit(split.getValidationSet(),split.getTrainingSet(),split.getTestSet())
    except ValueError:
        print("[PASS] Invalid partition detected")
    else:
        raise AssertionError("Invalid partition accepted")
    try:
        DatasetSplit(["invalid_record"], [], [])
    except TypeError:
        print("[PASS] Invalid record type detected")
    else:
        raise AssertionError("Invalid record type accepted")

    emptySplit = DatasetSplit()
    assert len(emptySplit.getTrainingSet()) == 0
    assert len(emptySplit.getValidationSet()) == 0
    assert len(emptySplit.getTestSet()) == 0
    print("[PASS] Empty partitions accepted")
    print("\nALL DATASETSPLIT TESTS PASSED")

if __name__ == "__main__":
    main()