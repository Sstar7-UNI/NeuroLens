import hashlib
import shutil
import stat
import tempfile
import zipfile
import random

from functools import lru_cache
from pathlib import Path, PurePosixPath
from .DatasetManifest import DatasetManifest
from .ImageRecord import ImageRecord
from .ImageValidator import ImageValidator
from .SplitType import SplitType
from .TumorClass import TumorClass
from .DatasetSplit import DatasetSplit

class DatasetManager:

    def __init__(self, datasetPath: str) -> None:
        self._datasetPath: str = datasetPath

    @staticmethod
    @lru_cache(maxsize=16384)
    def _cachedHash(path: Path,modifiedTime: int,changeTime: int,fileSize: int,inode: int) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def _computeHash(imagePath: str) -> str:
        path = Path(imagePath).resolve()
        info = path.stat()
        return DatasetManager._cachedHash(path,info.st_mtime_ns,info.st_ctime_ns,info.st_size,info.st_ino)

    def loadDataset(self, failOnCrossSplitDuplicates: bool = True) -> DatasetManifest:
        DatasetManager._cachedHash.cache_clear()
        source = Path(self._datasetPath).expanduser().resolve()
        if source.is_file() and source.suffix.lower() == ".zip":
            root = self._extractZip(source)
        elif source.is_dir():
            root = source
        else:
            raise FileNotFoundError(f"Dataset directory or ZIP not found: {source}")
        validator = ImageValidator()
        records: list[ImageRecord] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in validator._supportedFormats:
                continue
            if not validator.hasValidLabel(str(path)):
                raise ValueError(f"Unknown tumor class for image: {path}")
            split = self._detectSplit(path, root)
            if split is None:
                raise ValueError(f"Missing dataset split for: {path}")
            if not validator.validate(str(path)):
                raise ValueError(f"Invalid image: {path}")
            records.append(
                ImageRecord(
                    imagePath=str(path),
                    label=TumorClass.fromName(path.parent.name),
                    split=split
                )
            )
        if not records:
            raise ValueError("No supported images found in dataset.")
        if failOnCrossSplitDuplicates:
            seen: dict[str, tuple[SplitType, str]] = {}
            duplicates: list[str] = []
            for rec in records:
                digest = DatasetManager._computeHash(rec.imagePath)
                if digest in seen:
                    prev_split, prev_path = seen[digest]
                    if prev_split != rec.split:
                        duplicates.append(
                            f"{prev_path} ({prev_split}) == {rec.imagePath} ({rec.split})"
                        )
                else:
                    seen[digest] = (rec.split, rec.imagePath)
            if duplicates:
                sample = "\n  ".join(duplicates[:10])
                raise ValueError(
                    f"Found {len(duplicates)} cross-split duplicate image(s):\n  {sample}"
                )
        return DatasetManifest(records)

    @staticmethod
    def verifySplitIndependence(
        split: DatasetSplit,
        checkContentHashes: bool = True,
        checkPatientIds: bool = False,
    ) -> bool:
        partitions: dict[str, list[ImageRecord]] = {
            "TRAINING": list(split.getTrainingSet()),
            "VALIDATION": list(split.getValidationSet()),
            "TEST": list(split.getTestSet()),
        }

        seen_paths: dict[Path, str] = {}
        for part_name, recs in partitions.items():
            for rec in recs:
                if rec.split.name != part_name:
                    raise ValueError(f"Invalid split assignment: {rec.imagePath} ")
                resolved = Path(rec.imagePath).expanduser().resolve()
                prev_part = seen_paths.get(resolved)
                if prev_part is not None and prev_part != part_name:
                    raise ValueError(
                        f"Cross-split path leakage detected between {prev_part} and {part_name}: {resolved}"
                    )
                seen_paths[resolved] = part_name

        if checkContentHashes:
            seen_hashes: dict[str, tuple[str, str]] = {}
            for part_name, recs in partitions.items():
                for rec in recs:
                    digest = DatasetManager._computeHash(rec.imagePath)
                    prev = seen_hashes.get(digest)
                    if prev is not None and prev[0] != part_name:
                        raise ValueError(
                            f"Cross-split content leakage (SHA-256={digest[:12]}) between "
                            f"{prev[0]} ({prev[1]}) and {part_name} ({rec.imagePath})"
                        )
                    seen_hashes[digest] = (part_name, rec.imagePath)

        if checkPatientIds:
            seen_patients: dict[str, tuple[str, str]] = {}
            for part_name, recs in partitions.items():
                for rec in recs:
                    pid = getattr(rec, "patientId", None)
                    if pid is None or not str(pid).strip():
                        raise ValueError(f"Missing patient ID for: {rec.imagePath}")
                    pid = str(pid).strip()
                    prev = seen_patients.get(str(pid))
                    if prev is not None and prev[0] != part_name:
                        raise ValueError(
                            f"Cross-split patient leakage (patientId={pid}) between "
                            f"{prev[0]} ({prev[1]}) and {part_name} ({rec.imagePath})"
                        )
                    seen_patients[str(pid)] = (part_name, rec.imagePath)

        return True

    def validateDataset(self) -> bool:
        try:
            self.loadDataset()
            return True
        except (OSError, ValueError, RuntimeError, zipfile.BadZipFile):
            return False

    def createSplits(self,manifest: DatasetManifest,seed: int,validationSplit: float = 0.20) -> DatasetSplit:
        if not isinstance(seed, int):
            raise TypeError("Seed must be an integer.")
        records = manifest.getSamples()
        training = [
            rec for rec in records
            if rec.split == SplitType.TRAINING
        ]

        validation = [
            rec for rec in records
            if rec.split == SplitType.VALIDATION
        ]

        testing = [
            rec for rec in records
            if rec.split == SplitType.TEST
        ]

        if len(training) + len(validation) + len(testing) != len(records):
            raise ValueError("Manifest contains an invalid split.")
        if not training:
            raise ValueError("Training set is empty.")
        if not testing:
            raise ValueError("Testing set is empty.")
        if validation:
            raise ValueError("Explicit validation folder detected! Validation must be generated from Training.")
        training = self._deduplicateTraining(training)
        training, validation = self._stratifiedSplit(training,seed,validationSplit)
        split = DatasetSplit(training,validation,testing)
        self.verifySplitIndependence(split,checkContentHashes=True,checkPatientIds=False)
        return split

    def _detectSplit(self, imagePath: Path, root: Path) -> SplitType | None:

        aliases = {
            "training": SplitType.TRAINING,
            "train": SplitType.TRAINING,
            "validation": SplitType.VALIDATION,
            "val": SplitType.VALIDATION,
            "testing": SplitType.TEST,
            "test": SplitType.TEST
        }
        ancestors = imagePath.relative_to(root).parts[:-2]
        matches = {
            aliases[part.lower()]
            for part in ancestors
            if part.lower() in aliases
        }

        if len(matches) > 1:
            raise ValueError(f"Conflicting splits for: {imagePath}")
        return next(iter(matches), None)

    def _extractZip(self, archivePath: Path) -> Path:
        digest = hashlib.sha256()
        with archivePath.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)

        destination = archivePath.with_name(
            f"{archivePath.stem}_extracted_{digest.hexdigest()[:12]}"
        )
        supported = set(ImageValidator()._supportedFormats)
        with zipfile.ZipFile(archivePath) as archive:
            entries: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
            names: set[str] = set()
            total_size = 0
            for info in archive.infolist():
                raw = info.filename.replace("\\", "/")
                if (raw.startswith("/") or ".." in raw.split("/") or ":" in raw.split("/")[0]):
                    raise ValueError(f"Unsafe archive path: {info.filename}")
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ValueError(f"Symbolic link not allowed: {info.filename}")
                if info.is_dir():
                    continue
                relative = PurePosixPath(raw)
                if relative.suffix.lower() not in supported:
                    continue
                key = str(relative).casefold()
                if key in names:
                    raise ValueError(f"Duplicate image entry: {info.filename}")
                names.add(key)
                if info.file_size > 256 * 1024 * 1024:
                    raise ValueError(f"Image too large: {info.filename}")
                total_size += info.file_size
                if total_size > 4 * 1024 * 1024 * 1024:
                    raise ValueError("ZIP exceeds the allowed image size limit")
                if info.file_size > max(info.compress_size, 1) * 2000:
                    raise ValueError(f"Suspicious compression ratio: {info.filename}")
                entries.append((info, relative))
            if not entries:
                raise ValueError("No supported images found in ZIP")
            if destination.exists():
                if not destination.is_dir() or not all(
                    (destination.joinpath(*rel.parts)).is_file()
                    and (destination.joinpath(*rel.parts)).stat().st_size == info.file_size
                    for info, rel in entries):
                    raise ValueError(f"Existing extraction directory is incomplete: {destination}")
                return destination
            temporary = Path(tempfile.mkdtemp(prefix="neurolens_extract_", dir=archivePath.parent))
            try:
                for info, relative in entries:
                    target = temporary.joinpath(*relative.parts)
                    target.parent.mkdir(parents=True, exist_ok=True)

                    with (archive.open(info) as src, target.open("xb") as dst):
                        shutil.copyfileobj(src, dst)
                temporary.rename(destination)
                return destination
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)

    @staticmethod
    def _deduplicateTraining(records: list[ImageRecord]) -> list[ImageRecord]:
        seen: dict[str, ImageRecord] = {}
        for rec in records:
            digest = DatasetManager._computeHash(rec.imagePath)
            if digest in seen:
                previousRecord = seen[digest]
                if previousRecord.label != rec.label:
                    raise ValueError("Conflicting labels for identical images!\n")
            else:
                seen[digest] = rec
        return list(seen.values())

    @staticmethod
    def _stratifiedSplit(records: list[ImageRecord],seed: int,validationSplit: float = 0.20) -> tuple[list[ImageRecord], list[ImageRecord]]:

        if not 0 < validationSplit < 1:
            raise ValueError("Validation split must be between 0 and 1.")
        rng = random.Random(seed)
        grouped: dict[TumorClass, list[ImageRecord]] = {
            tumorClass: [] for tumorClass in TumorClass
        }
        training: list[ImageRecord] = []
        validation: list[ImageRecord] = []
        for rec in records:
            grouped[rec.label].append(rec)
        for tumorClass in TumorClass:
            samples = grouped[tumorClass]
            if len(samples) < 2:
                raise ValueError(f"Not enough samples for class {tumorClass.name}.")
            rng.shuffle(samples)
            validationCount = round(len(samples) * validationSplit)
            validationCount = max(1, min(validationCount, len(samples) - 1))
            for rec in samples[:validationCount]:
                validation.append(ImageRecord(imagePath=rec.imagePath,label=rec.label,split=SplitType.VALIDATION))
            training.extend(samples[validationCount:])
        return training, validation

