# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Record Florence-2-base CPU float32 inference using the pinned Microsoft model and processor."""

import argparse
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import sys
from types import ModuleType

import torch
from transformers import BartTokenizerFast, CLIPImageProcessor
from transformers.modeling_outputs import BaseModelOutput

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoint_oracle import Reference, configure_cpu, procedural_image, tokenizer_cases

GROUNDING = "<CAPTION_TO_PHRASE_GROUNDING>"
CAPTION = (
    "A red circle, an orange rectangle, a yellow circle, a green rectangle, a blue circle, "
    "a purple rectangle, a pink circle, a white rectangle, and a gray background."
)


def import_checkpoint(directory):
    # timm contributes only a training-time stochastic-depth operation and a weight initializer.
    # The initializer is torch's own trunc_normal_. The substitute refuses training use.
    if find_spec("timm") is None:
        class EvalDropPath(torch.nn.Identity):
            def __init__(self, probability):
                super().__init__()
                self.probability = probability

            def forward(self, values):
                if self.training:
                    raise RuntimeError("The Florence oracle only implements eval-time DropPath")
                return values

        timm = ModuleType("timm")
        timm.__path__ = []
        layers = ModuleType("timm.layers")
        layers.DropPath = EvalDropPath
        layers.trunc_normal_ = torch.nn.init.trunc_normal_
        sys.modules.update({"timm": timm, "timm.layers": layers})
    package = ModuleType("pinned_florence2")
    package.__path__ = [str(directory)]
    sys.modules[package.__name__] = package
    return (
        import_module("pinned_florence2.modeling_florence2").Florence2ForConditionalGeneration,
        import_module("pinned_florence2.processing_florence2").Florence2Processor,
    )


@torch.inference_mode()
def run(checkpoint):
    configure_cpu()
    reference = Reference(checkpoint)
    model_type, processor_type = import_checkpoint(reference.checkpoint)
    image_processor = CLIPImageProcessor.from_pretrained(reference.checkpoint, local_files_only=True)
    tokenizer = BartTokenizerFast.from_pretrained(reference.checkpoint, local_files_only=True)
    processor = processor_type(image_processor, tokenizer)
    image = procedural_image()
    inputs = processor(text=GROUNDING + CAPTION, images=image, return_tensors="pt")
    pixels = inputs.pixel_values[0]
    resized = image_processor(image, return_tensors="np", do_normalize=False, do_rescale=False).pixel_values[0]
    assert tuple(pixels.shape) == (3, 768, 768)
    prompt_cases = [
        dict(task=task, caption=caption, ids=tokenizer.encode(processor._construct_prompts(
            [task + (caption or "")])[0]))
        for task, caption in (("<OD>", None), (GROUNDING, CAPTION))
    ]
    reference.metadata.update(
        promptCases=prompt_cases, promptIds=inputs.input_ids[0].tolist(),
        tokenizerCases=tokenizer_cases(tokenizer,
            "<s> <od>cup<loc_0><loc_129><loc_998><loc_999></od> <mask> </s>"),
        pixelShape=reference.binary("pixels.f32", pixels, "<f4"),
        resizedRgbShape=reference.binary("resized-rgb.u8", resized, "u1"),
    )
    assert reference.metadata["promptIds"] == prompt_cases[-1]["ids"]

    config = model_type.config_class.from_pretrained(reference.checkpoint, local_files_only=True)
    config._attn_implementation = config.text_config._attn_implementation = "eager"
    model, loading = model_type.from_pretrained(
        reference.checkpoint, config=config, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.float32, output_loading_info=True,
    )
    assert not any(loading.values()), loading
    model.eval()
    assert all(parameter.device.type == "cpu" and parameter.dtype == torch.float32
               for parameter in model.parameters())

    tower = model.vision_tower
    encoder = model.get_encoder()
    decoder = model.get_decoder()
    hooks = [
        reference.hook(tower.convs[0].proj, "vision-patch", lambda result: result[0]),
        reference.hook(model.image_proj_norm, "projector", lambda result: result[0]),
    ]
    for stage, block in ((0, 0), (2, 4), (3, 0)):
        hooks.append(reference.hook(tower.blocks[stage][block], f"vision-block-{stage}-{block}",
                                    lambda result: result[0][0]))
    for layer in (0, 2):
        hooks.append(reference.hook(encoder.layers[layer], f"encoder-block-{layer}",
                                    lambda result: result[0][0]))
    image_features = model._encode_image(inputs.pixel_values)
    embeddings, mask = model._merge_input_ids_with_image_features(
        image_features, model.get_input_embeddings()(inputs.input_ids)
    )
    memory = encoder(inputs_embeds=embeddings, attention_mask=mask, return_dict=True).last_hidden_state
    reference.sample("encoder-final", memory[0])
    for hook in hooks:
        hook.remove()
    decoder_hook = reference.hook(decoder.layers[0], "decoder-first", lambda result: result[0][0, -1])
    prefix = []

    def step(position, token):
        # The prefix is short. Full-prefix evaluation gives an independent oracle for GPU K/V replay.
        prefix.append(token)
        result = model.language_model(
            encoder_outputs=BaseModelOutput(last_hidden_state=memory), attention_mask=mask,
            decoder_input_ids=torch.tensor([prefix]), use_cache=False, output_hidden_states=True,
        )
        if position == 0:
            decoder_hook.remove()
            reference.sample("decoder-final", result.decoder_hidden_states[-1][0, -1])
        return result.logits[0, -1]

    reference.decode(step, config.text_config.decoder_start_token_id, config.text_config.eos_token_id,
                     first_token=config.text_config.forced_bos_token_id)
    reference.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    run(parser.parse_args().checkpoint)
