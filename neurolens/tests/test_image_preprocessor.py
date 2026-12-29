import os
import tempfile

import tensorflow as tf

from neurolens.preprocessing.ImagePreprocessor import ImagePreprocessor
from neurolens.data_management.ImageRecord import ImageRecord
from neurolens.data_management.SplitType import SplitType
from neurolens.data_management.TumorClass import TumorClass


def createImage(folder, name, value, label, split):

    path = os.path.join(folder, name)
    image = tf.fill([64, 64, 1], tf.cast(value, tf.uint8))
    encoded = tf.io.encode_png(image)
    tf.io.write_file(path, encoded)
    return ImageRecord(imagePath=path,label=label,split=split)

def expectError(errorType, function, message):

    try:
        function()
    except errorType:
        print(f"[PASS] {message}")
    else:
        raise AssertionError(f"[FAIL] {message}")


def main():

    with tempfile.TemporaryDirectory() as folder:

        training = [
            createImage(folder, "train1.png", 0,TumorClass.GLIOMA,SplitType.TRAINING),
            createImage(folder, "train2.png", 255,TumorClass.MENINGIOMA,SplitType.TRAINING)
        ]

        validation = [
            createImage(folder, "val1.png", 100,TumorClass.NO_TUMOR,SplitType.VALIDATION)
        ]

        testing = [
            createImage(folder, "test1.png", 200,TumorClass.PITUITARY,SplitType.TEST)
        ]

        preprocessor = ImagePreprocessor(width=64,height=64)
        print("\n--- IMAGE DECODING ---")
        image = preprocessor.decode(training[0].imagePath)
        assert image.shape == (64, 64, 1)
        assert image.dtype == tf.float32
        assert float(tf.reduce_min(image)) >= 0.0
        assert float(tf.reduce_max(image)) <= 1.0
        resized = ImagePreprocessor(width=128,height=96).decode(training[0].imagePath)
        assert resized.shape == (96, 128, 1)
        print("[PASS] Image decoding and resizing")
        print("\n--- NORMALIZATION ---")
        expectError(RuntimeError,lambda: preprocessor.normalize(image),"Uninitialized normalization rejected")
        preprocessor.fitNormalization(training)
        mean = float(tf.reduce_mean(preprocessor.normalization.mean))
        variance = float(tf.reduce_mean(preprocessor.normalization.variance))
        print(f"Mean: {mean}")
        print(f"Variance: {variance}")
        assert abs(mean - 0.5) < 1e-5
        assert abs(variance - 0.25) < 1e-5
        assert preprocessor._normalization_source == "fitted"
        print("[PASS] Correct normalization statistics")
        black = preprocessor.preprocess(training[0].imagePath)
        white = preprocessor.preprocess(training[1].imagePath)
        assert abs(float(tf.reduce_mean(black)) + 1.0) < 1e-5
        assert abs(float(tf.reduce_mean(white)) - 1.0) < 1e-5
        print("[PASS] Correct normalized pixel values")
        print("\n--- DATA LEAKAGE ---")
        expectError(ValueError,lambda: preprocessor.fitNormalization(validation),"Validation normalization rejected")
        expectError( ValueError,lambda: preprocessor.fitNormalization(testing),"Testing normalization rejected")
        expectError(
            ValueError,
            lambda: preprocessor.fitNormalization( training + validation + testing),
            "Mixed normalization rejected"
        )

        originalMean = tf.identity(preprocessor.normalization.mean)
        originalVariance = tf.identity(preprocessor.normalization.variance)
        list(preprocessor.buildDataset(validation))
        list(preprocessor.buildDataset(testing))
        newValidation = [createImage(folder, "val2.png", 250,TumorClass.NO_TUMOR,SplitType.VALIDATION)]
        newTesting = [createImage(folder, "test2.png", 5,TumorClass.PITUITARY,SplitType.TEST)]

        list(preprocessor.buildDataset(newValidation))
        list(preprocessor.buildDataset(newTesting))

        tf.debugging.assert_near(originalMean,preprocessor.normalization.mean)

        tf.debugging.assert_near(originalVariance,preprocessor.normalization.variance)

        print("[PASS] Validation and testing do not change statistics")

        loaded = ImagePreprocessor(width=64, height=64)

        loaded.setNormalization(
            mean,
            variance ** 0.5
        )

        assert loaded._normalization_source == "loaded"

        result1 = preprocessor.preprocess(
            validation[0].imagePath
        )

        result2 = loaded.preprocess(
            validation[0].imagePath
        )

        tf.debugging.assert_near(result1, result2)

        print("[PASS] Loaded normalization equivalent to fitted")

        print("\n--- PIPELINE AND CACHE ---")

        loaded.preprocessBeforeNormalization(
            training[0].imagePath
        )

        assert len(loaded._cache) > 0

        loaded.setPipeline([], pipeline_key="new_pipeline")

        assert len(loaded._cache) == 0
        assert loaded._normalization_source is None

        expectError(
            RuntimeError,
            lambda: loaded.normalize(image),
            "Pipeline change invalidates normalization"
        )

        print("\n--- AUGMENTATION ---")

        randomImage = tf.random.uniform(
            [64, 64, 1],
            dtype=tf.float32
        )

        augmented = preprocessor.augment(
            randomImage,
            copies=2
        )

        assert len(augmented) == 2

        for augmentedImage in augmented:
            assert augmentedImage.shape == (64, 64, 1)

            tf.debugging.assert_all_finite(
                augmentedImage,
                "Invalid augmented image"
            )

        assert len(preprocessor.augment(randomImage, 0)) == 0

        print("[PASS] Correct augmentation count and shape")

        difference = float(
            tf.reduce_mean(
                tf.abs(augmented[0] - augmented[1])
            )
        )

        print(f"Augmentation difference: {difference:.6f}")

        assert difference > 0.0

        print("[PASS] Augmented copies differ")

        expectError(
            ValueError,
            lambda: preprocessor.augment(
                randomImage, 2, split="val"
            ),
            "Validation augmentation rejected"
        )

        expectError(
            ValueError,
            lambda: preprocessor.augmentBatch(
                tf.expand_dims(randomImage, 0),
                split="test"
            ),
            "Testing augmentation rejected"
        )

        print("\n--- DATASET CONSTRUCTION ---")

        dataset = preprocessor.buildDataset(
            training,
            split="train",
            batch_size=64
        )

        images, labels = next(iter(dataset))

        assert images.shape == (2, 64, 64, 1)
        assert labels.shape == (2, len(TumorClass))

        tf.debugging.assert_equal(
            labels[0],
            tf.one_hot(int(TumorClass.GLIOMA), len(TumorClass))
        )

        tf.debugging.assert_equal(
            labels[1],
            tf.one_hot(int(TumorClass.MENINGIOMA), len(TumorClass))
        )

        print("[PASS] Batch shape and one-hot encoding")
        print("[PASS] Incomplete batch preserved")

        expectError(
            ValueError,
            lambda: preprocessor.buildDataset(
                training + validation
            ),
            "Mixed dataset rejected"
        )

        expectError(
            ValueError,
            lambda: preprocessor.buildDataset(
                testing,
                split="train"
            ),
            "Incorrect declared split rejected"
        )

        expectError(
            ValueError,
            lambda: preprocessor.buildDataset(
                validation,
                shuffle=True
            ),
            "Validation shuffle rejected"
        )

        expectError(
            ValueError,
            lambda: preprocessor.buildDataset(
                testing,
                shuffle=True
            ),
            "Testing shuffle rejected"
        )

        print("\n--- CACHE ---")

        cacheTest = ImagePreprocessor(width=64, height=64)

        first = cacheTest.preprocessBeforeNormalization(
            training[0].imagePath
        )

        second = cacheTest.preprocessBeforeNormalization(
            training[0].imagePath
        )

        assert len(cacheTest._cache) == 1
        assert first is second

        print("[PASS] Cache reuse")

        print("\n--- INVALID INPUTS ---")

        expectError(
            ValueError,
            lambda: preprocessor.normalize(
                tf.zeros((64, 64))
            ),
            "Invalid tensor rank rejected"
        )

        expectError(
            ValueError,
            lambda: preprocessor.normalize(
                tf.zeros((64, 64, 3))
            ),
            "RGB image rejected"
        )

        expectError(
            ValueError,
            lambda: preprocessor.buildDataset([]),
            "Empty dataset rejected"
        )

        expectError(
            ValueError,
            lambda: preprocessor.buildDataset(
                training,
                batch_size=0
            ),
            "Invalid batch size rejected"
        )

        print("\nALL IMAGE PREPROCESSOR TESTS PASSED")


if __name__ == "__main__":
    main()