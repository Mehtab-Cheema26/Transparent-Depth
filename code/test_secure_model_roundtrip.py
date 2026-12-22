"""Actual supported Transformers/PyTorch load, with random local weights only."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import secure_models as secure


class ModelRoundtripTest(unittest.TestCase):
    def test_sam2_and_depthpro_postprocessing_apis(self):
        secure.check_runtime()
        import torch
        from transformers import Sam2ImageProcessor, Sam2Processor, DepthProImageProcessor
        from transformers.models.depth_pro.modeling_depth_pro import DepthProDepthEstimatorOutput
        processor = Sam2Processor(image_processor=Sam2ImageProcessor())
        masks = processor.post_process_masks(torch.ones(1, 1, 1, 4, 4), torch.tensor([[8, 12]]))[0]
        self.assertEqual(tuple(masks.shape[-2:]), (8, 12))
        output = DepthProDepthEstimatorOutput(predicted_depth=torch.ones(1, 4, 4), field_of_view=None)
        depth = DepthProImageProcessor().post_process_depth_estimation(output, target_sizes=[(8, 12)])[0]
        self.assertEqual(tuple(depth["predicted_depth"].shape), (8, 12))
        self.assertTrue(torch.isfinite(depth["predicted_depth"]).all())

    def test_local_grounding_dino_safetensors_roundtrip(self):
        secure.check_runtime()
        import torch
        from transformers import (AutoModelForZeroShotObjectDetection, BertConfig,
                                  GroundingDinoConfig, GroundingDinoForObjectDetection, SwinConfig)
        config = GroundingDinoConfig(
            backbone_config=SwinConfig(embed_dim=8, depths=[1, 1, 1, 1], num_heads=[1, 2, 4, 8],
                                       out_indices=[2, 3, 4], window_size=2),
            text_config=BertConfig(vocab_size=32, hidden_size=32, num_hidden_layers=1,
                                   num_attention_heads=4, intermediate_size=64),
            d_model=32, encoder_layers=1, decoder_layers=2, num_queries=2,
            encoder_ffn_dim=64, decoder_ffn_dim=64, encoder_attention_heads=4,
            decoder_attention_heads=4, disable_custom_kernels=True,
        )
        original = GroundingDinoForObjectDetection(config).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            original.save_pretrained(path, safe_serialization=True)
            self.assertTrue((path / "model.safetensors").is_file())
            self.assertFalse(list(path.glob("*.bin")))
            # Snapshot is a local synthetic fixture; production still pins the official revision.
            with patch.object(secure, "snapshot", return_value=path):
                _, restored = secure.load_pair("detector", Mock(), AutoModelForZeroShotObjectDetection, "cpu")
            for name, tensor in original.state_dict().items():
                self.assertTrue(torch.equal(tensor, restored.state_dict()[name]), name)
            with torch.inference_mode():
                output = restored(pixel_values=torch.zeros(1, 3, 128, 128),
                                  input_ids=torch.tensor([[1, 2, 3, 2]]),
                                  attention_mask=torch.ones(1, 4, dtype=torch.long))
            self.assertEqual(tuple(output.pred_boxes.shape), (1, 2, 4))
            self.assertTrue(torch.isfinite(output.pred_boxes).all())


if __name__ == "__main__":
    unittest.main()
