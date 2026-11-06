"""Small mocked transfers exercise resume, integrity and inference-only filtering."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import requests

from run import download_released_baseline as downloader


class Response:
    def __init__(self, chunks=(), *, status=200, content_range=None):
        self.chunks = chunks
        self.status_code = status
        self.headers = {"Content-Range": content_range} if content_range else {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def iter_content(self, chunk_size):
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.entry = {"method": "example", "repository": "author/model", "format": "lora",
                      "revision": "1" * 40}
        self.body = b"official-tensors"
        self.item = {"type": "file", "path": "adapter_model.bin", "size": len(self.body),
                     "oid": "2" * 40, "lfs": {"oid": hashlib.sha256(self.body).hexdigest()}}
        self.sleep = patch.object(downloader.time, "sleep")
        self.sleep.start()
        self.addCleanup(self.sleep.stop)

    def fetch(self):
        return downloader.fetch(self.entry, "https://public.example", self.item, self.root)

    def test_fresh_transfer_uses_lfs_oid_and_publishes_verified_file(self):
        with patch.object(downloader.requests, "get", return_value=Response([self.body])) as get:
            name, info = self.fetch()
        self.assertEqual((self.root / name).read_bytes(), self.body)
        self.assertEqual(info["sha256"], self.item["lfs"]["oid"])
        self.assertFalse((self.root / (name + ".partial")).exists())
        self.assertIn(self.entry["revision"], get.call_args.args[0])
        self.assertEqual(get.call_args.kwargs["headers"], {})

    def test_verified_completed_file_is_reused_without_network(self):
        (self.root / self.item["path"]).write_bytes(self.body)
        with patch.object(downloader.requests, "get") as get:
            self.fetch()
        get.assert_not_called()

    def test_bad_completed_file_is_preserved_and_rejected(self):
        path = self.root / self.item["path"]
        path.write_bytes(b"x" * len(self.body))
        with patch.object(downloader.requests, "get") as get:
            with self.assertRaisesRegex(ValueError, "completed file"):
                self.fetch()
        self.assertEqual(path.read_bytes(), b"x" * len(self.body))
        get.assert_not_called()

    def test_interrupted_transfer_resumes_from_bytes_actually_written(self):
        responses = [Response([self.body[:4], requests.ConnectionError("interrupted")]),
                     Response([self.body[4:]], status=206,
                              content_range=f"bytes 4-{len(self.body)-1}/{len(self.body)}")]
        with patch.object(downloader.requests, "get", side_effect=responses) as get:
            self.fetch()
        self.assertEqual(get.call_args_list[1].kwargs["headers"], {"Range": "bytes=4-"})
        self.assertEqual((self.root / self.item["path"]).read_bytes(), self.body)

    def test_ignored_range_restarts_partial_instead_of_appending_full_body(self):
        (self.root / (self.item["path"] + ".partial")).write_bytes(self.body[:4])
        with patch.object(downloader.requests, "get", return_value=Response([self.body])):
            self.fetch()
        self.assertEqual((self.root / self.item["path"]).read_bytes(), self.body)

    def test_full_size_corrupt_partial_is_quarantined_then_downloaded_again(self):
        partial = self.root / (self.item["path"] + ".partial")
        partial.write_bytes(b"x" * len(self.body))
        with patch.object(downloader.requests, "get", return_value=Response([self.body])) as get:
            self.fetch()
        self.assertEqual(get.call_count, 1)
        quarantined = list(self.root.glob("*.quarantine-*"))
        self.assertEqual(len(quarantined), 1)
        self.assertEqual(quarantined[0].read_bytes(), b"x" * len(self.body))
        self.assertEqual((self.root / self.item["path"]).read_bytes(), self.body)

    def test_corrupt_response_is_quarantined_and_next_response_can_recover(self):
        responses = [Response([b"x" * len(self.body)]), Response([self.body])]
        with patch.object(downloader.requests, "get", side_effect=responses) as get:
            self.fetch()
        self.assertEqual(get.call_count, 2)
        self.assertEqual((self.root / self.item["path"]).read_bytes(), self.body)

    def test_oversize_partial_is_quarantined_and_restarted(self):
        (self.root / (self.item["path"] + ".partial")).write_bytes(self.body * 2)
        with patch.object(downloader.requests, "get", return_value=Response([self.body])):
            self.fetch()
        self.assertEqual((self.root / self.item["path"]).read_bytes(), self.body)
        self.assertEqual(len(list(self.root.glob("*.quarantine-*"))), 1)

    def test_initial_206_with_wrong_start_is_rejected_before_writing(self):
        response = Response([self.body], status=206,
                            content_range=f"bytes 1-{len(self.body)}/{len(self.body)+1}")
        with patch.object(downloader.requests, "get", return_value=response):
            with self.assertRaisesRegex(ValueError, "incorrect offset"):
                self.fetch()
        self.assertFalse((self.root / self.item["path"]).exists())
        self.assertFalse((self.root / (self.item["path"] + ".partial")).exists())

    def test_inference_file_filter_omits_optimizer_rng_and_path_traversal(self):
        for kind in ("lora", "full"):
            for name in ("optimizer.pt", "rng_state_0.pth", "scheduler.pt", "training_args.bin",
                         "zero_to_fp32.py", "latest", "../config.json", "nested/model.safetensors"):
                self.assertFalse(downloader.selected_file(name, kind), (name, kind))
        self.assertTrue(downloader.selected_file("non_lora_trainables.bin", "lora"))
        self.assertTrue(downloader.selected_file("model-00001-of-00003.safetensors", "full"))
        self.assertFalse(downloader.selected_file("adapter_model.bin", "full"))

    def test_download_publishes_ready_manifest_with_only_selected_files(self):
        tree = [self.item, {"type": "file", "path": "adapter_config.json", "size": 2},
                {"type": "file", "path": "optimizer.pt", "size": 100000000000},
                {"type": "file", "path": "rng_state_0.pth", "size": 100000000000}]
        selected = []
        def fetch(entry, host, item, root):
            selected.append(item["path"])
            return item["path"], {"size": item["size"], "sha256": "mock"}
        out = self.root / "status"
        with patch.object(downloader, "remote_tree", return_value=("https://public.example", tree)), \
                patch.object(downloader, "fetch", side_effect=fetch), \
                patch.object(downloader.shutil, "disk_usage", return_value=SimpleDisk()):
            manifest = downloader.download(self.entry, self.root / "cache", out, ["unused"])
        self.assertEqual(set(selected), {"adapter_config.json", "adapter_model.bin"})
        self.assertEqual(set(manifest["files"]), set(selected))
        self.assertEqual(json.loads((out / "download_status.json").read_text())["status"], "ready")
        self.assertEqual(manifest["evaluation_mode"], "official_checkpoint_reevaluation_not_retrained")

    def test_failed_transfer_cannot_publish_a_ready_manifest(self):
        tree = [self.item, {"type": "file", "path": "adapter_config.json", "size": 2}]
        out = self.root / "status"
        with patch.object(downloader, "remote_tree", return_value=("https://public.example", tree)), \
                patch.object(downloader, "fetch", side_effect=ValueError("SHA mismatch")), \
                patch.object(downloader.shutil, "disk_usage", return_value=SimpleDisk()):
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                downloader.download(self.entry, self.root / "cache", out, ["unused"])
        self.assertFalse((out / "release_manifest.json").exists())
        self.assertEqual(json.loads((out / "download_status.json").read_text())["status"], "downloading")


class SimpleDisk:
    free = 10 * 1024 ** 3


if __name__ == "__main__":
    unittest.main()
