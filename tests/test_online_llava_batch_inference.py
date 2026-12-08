from types import SimpleNamespace

import torch
from PIL import Image

from mvpg_run.claim_feedback.backends import LlavaBackend
from mvpg_run.claim_feedback.faithscore_verifier import FaithScoreVerifier, STATEMENT_TEMPLATE


def tokenizer():
    def decode(ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(chr(token) for token in ids if token not in (0, 2))

    return SimpleNamespace(eos_token_id=2, pad_token_id=0, decode=decode)


def test_student_generates_four_independent_responses_in_one_call():
    backend = object.__new__(LlavaBackend)
    backend.torch, backend.tokenizer = torch, tokenizer()
    backend._inputs = lambda record, _: (
        torch.tensor([[1, 3]]), torch.full((1, 3, 2, 2), record["id"])
    )
    calls = []

    def generate(**kwargs):
        ids, images = kwargs["inputs"], kwargs["images"]
        calls.append(ids.shape[0])
        assert kwargs["do_sample"] and kwargs["temperature"] == 0.7
        assert images[:, 0, 0, 0].tolist() == [1, 2, 3, 4]
        assert torch.equal(kwargs["attention_mask"], torch.ones_like(ids))
        suffix = torch.tensor([[65, 2, 0, 0], [66, 66, 2, 0], [67, 67, 67, 2], [68, 68, 68, 68]])
        return torch.cat((ids, suffix), dim=1)

    backend.model = SimpleNamespace(generate=generate)
    records = [{"id": i, "image": f"{i}.jpg", "question": "Describe the image."} for i in range(1, 5)]
    results = backend.generate_batch(records)
    assert calls == [4]
    assert [row["id"] for row in results] == [1, 2, 3, 4]
    assert [row["response"] for row in results] == ["A", "BB", "CCC", "DDDD"]
    assert [row["response_ids"] for row in results] == [
        [65, 2], [66, 66, 2], [67, 67, 67, 2], [68, 68, 68, 68],
    ]


def test_verifier_buckets_by_length_and_restores_each_image_claim_pair(tmp_path):
    verifier = object.__new__(FaithScoreVerifier)
    verifier.torch, verifier.device, verifier.dtype = torch, "cpu", torch.float32
    verifier.max_new_tokens, verifier.model_name = 64, "frozen-verifier"
    verifier.tokenizer = tokenizer()
    first_image, second_image = tmp_path / "first.png", tmp_path / "second.png"
    Image.new("RGB", (20, 10), color=(1, 0, 0)).save(first_image)
    Image.new("RGB", (10, 20), color=(2, 0, 0)).save(second_image)
    claims = ["First.", "Second long.", "Third.", "Fourth."]
    prompts = {
        STATEMENT_TEMPLATE.format(claim=claim): torch.tensor(ids)
        for claim, ids in zip(claims, [[1, 11], [1, 22, 9], [1, 33], [1, 44]])
    }
    verifier.query_ids = prompts.__getitem__
    preprocessed, calls = [], []

    def preprocess(image, *, return_tensors):
        assert return_tensors == "pt"
        preprocessed.append(image.size)
        return {"pixel_values": torch.full((1, 3, 2, 2), image.getpixel((0, 0))[0])}

    def generate(**kwargs):
        ids = kwargs["input_ids"]
        codes = ids[:, 1].tolist()
        calls.append(codes)
        assert kwargs["max_new_tokens"] == 64 and not kwargs["do_sample"]
        assert kwargs["images"][:, 0, 0, 0].tolist() == [
            1 if code in (11, 44) else 2 for code in codes
        ]
        suffixes = {
            11: [89, 101, 115, 2, 0],
            22: [89, 101, 115],
            33: [78, 111, 46, 46, 2],
            44: [89, 101, 115, 2],
        }
        return torch.cat((ids, torch.tensor([suffixes[code] for code in codes])), dim=1)

    verifier.image_processor = SimpleNamespace(preprocess=preprocess)
    verifier.model = SimpleNamespace(config=SimpleNamespace(), generate=generate)
    paths = [first_image, second_image, second_image, first_image]
    results = verifier.verify_batch(
        [(path, "Describe.", claim) for path, claim in zip(paths, claims)], batch_size=2
    )
    assert calls == [[11, 33], [44], [22]]
    assert preprocessed == [(20, 10), (10, 20)]
    assert [row["label"] for row in results] == ["supported", None, "unsupported", "supported"]
    assert [row["generated_tokens"] for row in results] == [4, 3, 5, 4]
    assert results[1]["error"] == "truncated"
