# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
# SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

"""Record SmolVLM-256M CPU float32 inference from the pinned upstream checkpoint."""

import argparse
from pathlib import Path
import sys

import torch
from transformers import AutoProcessor, Idefics3ForConditionalGeneration

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from checkpoint_oracle import Reference, configure_cpu, procedural_image, tokenizer_cases

PROMPT = " Describe this image in a long paragraph, including the colors, shapes and layout."


@torch.inference_mode()
def run(checkpoint):
    configure_cpu()
    reference = Reference(checkpoint)
    processor = AutoProcessor.from_pretrained(reference.checkpoint, local_files_only=True)
    processor.image_processor.do_image_splitting = False
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    chat = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    image = procedural_image()
    inputs = processor(text=chat, images=[image], return_tensors="pt")
    resized = processor.image_processor(
        images=[image], return_tensors="np", do_image_splitting=False,
        do_normalize=False, do_rescale=False,
    ).pixel_values[0, 0]
    pixels = inputs.pixel_values[0, 0]
    assert tuple(pixels.shape) == (3, 512, 512) and inputs.pixel_attention_mask.all()
    assert (inputs.input_ids == processor.tokenizer.convert_tokens_to_ids("<image>")).sum() == 64
    reference.metadata.update(
        promptText=PROMPT, promptIds=inputs.input_ids[0].tolist(),
        tokenizerCases=tokenizer_cases(processor.tokenizer,
            "<|im_start|>User:<fake_token_around_image><global-img><image><end_of_utterance>"),
        pixelShape=reference.binary("pixels.f32", pixels, "<f4"),
        resizedRgbShape=reference.binary("resized-rgb.u8", resized, "u1"),
    )

    model, loading = Idefics3ForConditionalGeneration.from_pretrained(
        reference.checkpoint, local_files_only=True, use_safetensors=True,
        torch_dtype=torch.float32, attn_implementation="eager", output_loading_info=True,
    )
    assert not any(loading.values()), loading
    model.eval()
    assert all(parameter.device.type == "cpu" and parameter.dtype == torch.float32
               for parameter in model.parameters())
    vision = model.model.vision_model
    text = model.model.text_model
    hooks = [
        reference.hook(vision.embeddings.patch_embedding, "vision-patch", lambda result: result[0]),
        reference.hook(model.model.connector, "connector", lambda result: result[0]),
        reference.hook(text.layers[0], "decoder-first", lambda result: result[0][0]),
        reference.hook(text.norm, "decoder-final", lambda result: result[0, -1]),
    ]
    for layer in (0, 5, 11):
        hooks.append(reference.hook(vision.encoder.layers[layer], f"vision-block-{layer}",
                                    lambda result: result[0][0]))

    cache = None

    def step(position, token):
        nonlocal cache
        if position == 0:
            result = model(**inputs, use_cache=True, logits_to_keep=1)
            for hook in hooks:
                hook.remove()
        else:
            result = model(input_ids=torch.tensor([[token]]), past_key_values=cache,
                           use_cache=True, logits_to_keep=1)
        cache = result.past_key_values
        return result.logits[0, -1]

    reference.decode(step, None, model.generation_config.eos_token_id)
    reference.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    run(parser.parse_args().checkpoint)
