import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import historical_source
import secure_inference
import secure_models as secure


class SecureModelsTest(unittest.TestCase):
    def test_rejects_affected_and_unvalidated_versions_before_import(self):
        for package, value in (("torch", "2.8.0+cu126"), ("transformers", "4.57.1"),
                               ("transformers", "5.8.1"), ("torch", "2.14.1rc1")):
            versions = dict(secure.VERSIONS, **{package: value})
            with self.subTest(package=package, value=value), patch.object(secure.metadata, "version", versions.__getitem__):
                with self.assertRaises(RuntimeError):
                    secure.check_runtime()

    def test_official_cpu_cuda_suffixes_accepted(self):
        for suffix in ("+cpu", "+cu126"):
            versions = dict(secure.VERSIONS, torch="2.14.1" + suffix, torchvision="0.29.1" + suffix)
            with patch.object(secure.metadata, "version", versions.__getitem__):
                self.assertEqual(secure.check_runtime(), versions)

    def test_legacy_loader_cannot_opt_back_into_affected_versions(self):
        with self.assertRaisesRegex(RuntimeError, "retired"):
            secure.retired_inference()

    def test_snapshot_offline_default_and_explicit_network_preparation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "config.json").write_text('{}')
            (path / "model.safetensors").touch()
            with patch.object(secure, "check_runtime"), patch("huggingface_hub.snapshot_download", return_value=directory) as download:
                for online in (False, True):
                    secure.snapshot("detector", online=online)
                    kwargs = download.call_args.kwargs
                    self.assertEqual(kwargs["revision"], secure.MODELS["detector"][1])
                    self.assertEqual(kwargs["local_files_only"], not online)
                    self.assertIs(kwargs["token"], False)
                    self.assertNotIn("*.py", kwargs["allow_patterns"])
                    self.assertNotIn("*.bin", kwargs["allow_patterns"])

    def test_pickle_only_checkpoint_and_custom_code_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config = path / "config.json"
            config.write_text('{}')
            (path / "pytorch_model.bin").touch()
            with patch.object(secure, "check_runtime"), patch("huggingface_hub.snapshot_download", return_value=directory):
                with self.assertRaises(FileNotFoundError):
                    secure.snapshot("depth")
                (path / "model.safetensors").touch()
                for key in ("auto_map", "custom_pipelines", "_auto_class"):
                    config.write_text(json.dumps({key: {"model": "custom.Model"}}))
                    with self.assertRaises(ValueError):
                        secure.snapshot("depth")
                config.write_text('{}')
                (path / "processor_config.json").write_text('{"auto_map": {"AutoProcessor": "custom.Processor"}}')
                with self.assertRaises(ValueError):
                    secure.snapshot("depth")

    def test_model_load_disables_remote_code_and_pickle_fallback(self):
        processor, model = Mock(), Mock()
        with patch.object(secure, "snapshot", return_value=Path("local-model")):
            secure.load_pair("depth", processor, model, "cpu")
        for factory in (processor, model):
            kwargs = factory.from_pretrained.call_args.kwargs
            self.assertIs(kwargs["local_files_only"], True)
            self.assertIs(kwargs["trust_remote_code"], False)
        kwargs = model.from_pretrained.call_args.kwargs
        self.assertIs(kwargs["use_safetensors"], True)
        self.assertIs(kwargs["weights_only"], True)

    def test_output_cannot_address_archived_results(self):
        for name in ("../results", "a/b", "a\\b", ".", "..", "/tmp/run"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                secure_inference.output_folder(name)
        folder = secure_inference.output_folder("new-review")
        self.assertEqual(folder.parent, secure_inference.ROOT / "runs")

    def test_empty_detection_cli_writes_new_run_and_refuses_overwrite(self):
        import numpy as np
        import torch
        from PIL import Image
        class Inputs(dict):
            input_ids = torch.tensor([[1, 2]])
            def to(self, device):
                return self
        detector_processor = Mock(return_value=Inputs(input_ids=Inputs.input_ids))
        detector_processor.post_process_grounded_object_detection.return_value = [{"boxes": torch.empty(0, 4)}]
        detector, segmenter_processor, segmenter = Mock(), Mock(), Mock()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "input.png"
            Image.new("RGB", (12, 8)).save(image)
            argv = ["mask", "--image", str(image), "--output-name", "review"]
            with patch.object(secure_inference, "ROOT", root), patch.object(secure, "load_masks", return_value=(
                detector_processor, detector, segmenter_processor, segmenter,
            )) as load:
                secure_inference.main(argv)
                self.assertFalse(np.asarray(Image.open(root / "runs/review/mask.png")).any())
                identity = json.loads((root / "runs/review/identity.json").read_text())
                self.assertFalse(identity["historical_reproduction"])
                self.assertEqual(identity["models"]["detector"]["revision"], secure.MODELS["detector"][1])
                with self.assertRaises(FileExistsError):
                    secure_inference.main(argv)
                self.assertEqual(load.call_count, 1)
                segmenter.assert_not_called()

    def test_original_source_bytes_still_match_preservation_manifest(self):
        manifest = json.loads((historical_source.ROOT / "docs/historical_source/manifest.json").read_text())
        for name, expected in manifest["canonical_lf_sha256"].items():
            if name.startswith("code/"):
                data = historical_source.source_bytes(name).replace(b"\r\n", b"\n")
            else:
                data = (historical_source.ROOT / "docs/historical_source" / (Path(name).name + ".txt")).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), expected, name)


if __name__ == "__main__":
    unittest.main()
