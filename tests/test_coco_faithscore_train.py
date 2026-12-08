"""Training inputs must stay disjoint, caption-free, and frozen across resumes."""
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from run import prepare_coco_faithscore_train as subject


def dump(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def source(tmp_path, count=10):
    path = tmp_path / "captions_train2014.json"
    dump(path, {"images": [{"id": index, "file_name": f"COCO_train2014_{index:012d}.jpg"}
                           for index in range(count)],
                "annotations": [{"image_id": 0, "caption": "SECRET CAPTION MUST NOT ENTER TRAINING"}]})
    return path


def test_metadata_does_not_expose_captions(tmp_path):
    records = subject.metadata_images(source(tmp_path))
    assert len(records) == 10
    assert all(set(row) == {"image_id", "filename"} for row in records)
    assert "SECRET" not in json.dumps(records)


@pytest.mark.parametrize("row", [
    {"id": 1, "file_name": "COCO_val2014_000000000001.jpg"},
    {"id": 1, "file_name": "../COCO_train2014_000000000001.jpg"},
    {"id": 2, "file_name": "COCO_train2014_000000000001.jpg"},
    {"id": True, "file_name": "COCO_train2014_000000000001.jpg"},
])
def test_validation_or_invalid_images_cannot_enter_training_pool(tmp_path, row):
    path = tmp_path / "source.json"
    dump(path, {"images": [row]})
    with pytest.raises(ValueError, match="canonical train2014"):
        subject.metadata_images(path)


def test_exclusions_use_global_ids_and_never_annotation_candidate_pool(tmp_path):
    root = tmp_path / "eval"
    (root / "coco/train2017").mkdir(parents=True)
    (root / "coco/annotations").mkdir()
    (root / "coco/train2017/000000000003.jpg").write_bytes(b"existing benchmark image")
    dump(root / "coco/annotations/captions_train2014.json", {"images": [{"image_id": 4}]})
    calibration = tmp_path / "calibration.json"
    dump(calibration, {"selected": [{"image_id": 5}, {"filename": "COCO_val2014_000000000006.jpg"}]})
    ids, audit = subject.exclusions(root, [calibration])
    assert ids == {3, 5, 6}
    assert audit["recognized_unique_ids"] == 3


def test_seeded_selection_is_disjoint_and_repeatable(tmp_path):
    images = subject.metadata_images(source(tmp_path, 30))
    left = subject.select_images(images, {2, 3, 5, 7}, size=20, seed=42)
    right = subject.select_images(images, {2, 3, 5, 7}, size=20, seed=42)
    assert left == right
    assert len({row["image_id"] for row in left}) == 20
    assert not ({row["image_id"] for row in left} & {2, 3, 5, 7})
    with pytest.raises(ValueError, match="only 26 eligible"):
        subject.select_images(images, {2, 3, 5, 7}, size=27, seed=42)


def configure(tmp_path):
    captions = source(tmp_path)
    evaluation = tmp_path / "eval"
    evaluation.mkdir()
    return SimpleNamespace(captions_json=str(captions), output_dir=str(tmp_path / "pool"),
                           eval_root=str(evaluation), exclude_manifest=[], size=3, seed=42,
                           workers=2, attempts=1, timeout=1)


def fake_download(row, image_root, **kwargs):
    path = Path(image_root) / row["filename"]
    if not path.exists():
        Image.new("RGB", (8, 8), "red").save(path, format="JPEG")
    return subject.check_image(path, kwargs.get("expected"))


def test_completed_pool_resumes_without_changing_inputs_or_exposing_answers(tmp_path, monkeypatch):
    args = configure(tmp_path)
    monkeypatch.setattr(subject, "download_one", fake_download)
    result = subject.prepare(args)
    inputs = Path(args.output_dir) / "images.jsonl"
    before = inputs.read_bytes()
    assert result["stage"] == "complete"
    assert all(set(json.loads(line)) == {"id", "image", "question"} for line in before.splitlines())
    assert b"SECRET" not in before and b"caption" not in before
    assert subject.prepare(args)["stage"] == "complete"
    assert before == inputs.read_bytes()
    assert len((Path(args.output_dir) / "downloaded.jsonl").read_text().splitlines()) == 3


def test_resume_rejects_source_selection_and_verified_image_changes(tmp_path, monkeypatch):
    args = configure(tmp_path)
    monkeypatch.setattr(subject, "download_one", fake_download)
    subject.prepare(args)
    args.seed += 1
    with pytest.raises(ValueError, match="Frozen training pool differs"):
        subject.prepare(args)
    args.seed -= 1
    target = next((Path(args.output_dir) / "images").glob("*.jpg"))
    Image.new("RGB", (8, 8), "blue").save(target, format="JPEG")
    with pytest.raises(ValueError, match="Frozen downloaded image has changed"):
        subject.prepare(args)


def test_interrupted_receipt_tail_is_preserved_and_recovered(tmp_path):
    path = tmp_path / "downloaded.jsonl"
    row = {"filename": "COCO_train2014_000000000001.jpg", "sha256": "a"}
    good = subject.canonical(row)
    path.write_bytes(good + b'{"filename":')
    assert subject.read_receipts(path) == {row["filename"]: row}
    assert path.read_bytes() == good
    assert path.with_suffix(".interrupted-tail").read_bytes() == b'{"filename":'


def test_corrupt_completed_receipt_is_not_silently_recovered(tmp_path):
    path = tmp_path / "downloaded.jsonl"
    path.write_bytes(b"not-json\n")
    with pytest.raises(ValueError, match="corrupt completed record"):
        subject.read_receipts(path)
