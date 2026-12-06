# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate local Molmo3-4B grounding fixtures on caller-owned media."""

from bisect import bisect_right

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from molmo_wire import is_index, validate_wire_element

MODEL_ID = "allenai/Molmo3-4B"
MODEL_REVISION = "59552be9728184f8ed4a852100119619032ee864"
SCHEMA_VERSION = 2
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv"}
IMAGE_MAXIMUM_CROPS = 8
VIDEO_MAXIMUM_FRAMES = 16
VIDEO_MAXIMUM_FPS = 2.0
MAXIMUM_NEW_TOKENS = 512
CENTER_POINT = (0.5, 0.5)
EXTENDED_PATCH = re.compile(r'<\|((?:CENTER_)?PATCH_)(\d+)\|>')
END_OF_PATCHES = 32768
CAMERA_TAG = re.compile(r'<camera\s+hfov=(-?[\d.]+)\s+vfov=(-?[\d.]+)\s*/?>')
INTRINSICS_TAG = re.compile(r'<intr .*?vals="([^"]*)"/?>')
CAMERA_MARKUP = re.compile(f'{CAMERA_TAG.pattern}|{INTRINSICS_TAG.pattern}')
GROUNDING_MARKER = re.compile(r'(<(?:points|points3d|pointsn|tracks|seg|box3d|dopoints) id=")(\d+)(">)')


@dataclass(frozen=True)
class Question:
    capability: str
    expected_type: str
    template: str
    media: tuple[str, ...]
    point: tuple[float, float] | None = None


def discover_media(directory):
    """Use relative POSIX paths as stable media IDs, including the filename extension."""
    return {
        path.relative_to(directory).as_posix(): path
        for path in sorted(directory.rglob("*"))
        if not path.is_symlink()
        and path.is_file()
        and path.suffix.lower() in IMAGE_SUFFIXES | VIDEO_SUFFIXES
    }


def read_view_pairs(value, media):
    if not isinstance(value, list):
        raise ValueError("view pairs must be a JSON array of {source, target, point} entries")
    pairs = {}
    seen = set()
    for index, entry in enumerate(value):
        if not isinstance(entry, dict) or set(entry) != {"source", "target", "point"}:
            raise ValueError(f"view pairs entry {index} must contain source, target and point")
        source, target, point = entry["source"], entry["target"], entry["point"]
        for name in (source, target):
            if not isinstance(name, str) or name not in media or media[name].suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"view pairs entry {index} must name two discovered images")
        if source == target:
            raise ValueError(f"view pairs entry {index} must name distinct images")
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(type(coordinate) not in (int, float) or not 0 <= coordinate < 1 for coordinate in point)
        ):
            raise ValueError(f"view pairs entry {index} point must contain x and y in [0, 1)")
        key = (source, target, tuple(point))
        if key in seen:
            raise ValueError(f"view pairs entry {index} duplicates a source, target and point")
        seen.add(key)
        pairs.setdefault(source, []).append((target, tuple(point)))
    return pairs


def plan_questions(name, is_video, subject, pairs):
    if is_video:
        return [Question("video_tracks", "video_tracks", f"Track {subject} through the video.", (name,))]
    return [
        Question("pointing", "points", f"Point to every instance of {subject}.", (name,)),
        Question("points_3d", "points_3d", "What is the depth at {point}?", (name,), CENTER_POINT),
        Question("normals", "points_normal", "What is the surface normal at {point}?", (name,), CENTER_POINT),
        Question("segmentation", "segmentation", f"Segment every instance of {subject}.", (name,)),
        Question("boxes_3d", "bounding_boxes_3d", f"Find the 3D boxes for {subject}.", (name,)),
        Question("camera_intrinsics", "camera_intrinsics",
                 "Estimate the field of view of the camera that took this photo.", (name,)),
        *[
            Question(
                "cross_view", "points",
                "Track this point from Image 1 through both images: {point}. "
                "Report not visible for any view where the point is hidden.",
                (name, target), point,
            )
            for target, point in pairs.get(name, ())
        ],
    ]


def rebase_patch_tags(elements, indices, media_order, media_sizes, processor):
    if indices == list(range(len(indices))) or not any(
        isinstance(element.get("text"), str) and EXTENDED_PATCH.search(element["text"])
        for element in elements
    ):
        return elements

    def patch_offsets(names):
        metadata = processor._mm_metadata([media_sizes[name] for name in names], None)
        offsets = [0]
        for image in metadata:
            offsets.append(offsets[-1] + len(image["token_pooling"]))
        return offsets

    local_offsets = patch_offsets([media_order[index] for index in indices])
    file_offsets = patch_offsets(media_order[:max(indices) + 1])

    def rebase_patch(match):
        patch = int(match[2])
        if patch == END_OF_PATCHES:
            return match[0]
        if patch >= local_offsets[-1]:
            raise ValueError("grounding patch must refer to a question input")
        image_index = bisect_right(local_offsets, patch) - 1
        patch += file_offsets[indices[image_index]] - local_offsets[image_index]
        if patch >= END_OF_PATCHES:
            raise ValueError("file-wide grounding patch exceeds the extended token limit")
        return f"<|{match[1]}{patch}|>"

    return [
        {**element, "text": EXTENDED_PATCH.sub(rebase_patch, element["text"])}
        if isinstance(element.get("text"), str) else element
        for element in elements
    ]


def remap_answer_media(answer, question_media, media_order, timestamps, *, media_sizes=None, processor=None):
    """Check decoder indices in their original scope before promoting them to file indices."""
    indices = [media_order.index(name) for name in question_media]
    sampled_times = frozenset(timestamps)

    def remap_index(index):
        if not is_index(index) or index >= len(indices):
            raise ValueError(f"decoder media index {index!r} must refer to one of {len(indices)} question inputs")
        return indices[int(index)]

    if not isinstance(answer, dict) or answer.get("type") != "text" or not isinstance(answer.get("text"), str):
        raise ValueError("decoder answer must be a text document")
    if not isinstance(answer.get("multi_modal"), list):
        raise ValueError("decoder answer multi_modal must be an array")
    elements = []
    for element_index, element in enumerate(answer["multi_modal"]):
        validate_wire_element(element, element_index)
        kind = element["type"]
        if kind == "segmentation":
            masks, mask_indices = element.get("masks"), element.get("mm_ids")
            if mask_indices is None and len(indices) == 1:
                mask_indices = [0] * len(masks)
            if mask_indices is None:
                raise ValueError("decoder segmentation with multiple inputs must have one media index per mask")
            elements.append({**element, "mm_ids": [remap_index(index) for index in mask_indices]})
            continue
        coordinates = []
        for coordinate in element["coordinates"]:
            time = coordinate.get("time")
            if kind in ("video_points", "video_tracks") or (kind == "bounding_boxes_3d" and time is not None):
                if time not in sampled_times:
                    raise ValueError(f"decoder video time {time!r} must match a sampled timestamp")
            coordinates.append({**coordinate, "mm_ix": remap_index(coordinate.get("mm_ix"))})
        elements.append({**element, "coordinates": coordinates})
    # JSON has no representation for a non-finite model prediction.
    if media_sizes is not None:
        elements = rebase_patch_tags(elements, indices, media_order, media_sizes, processor)
    remapped = {**answer, "multi_modal": elements}
    json.dumps(remapped, allow_nan=False)
    return remapped


def align_replay_camera_tags(text, elements):
    # The renderer ignores structured camera rows. Its decoder assigns text tags by ordinal.
    by_media = {}
    for element in elements:
        if element["type"] == "camera_intrinsics":
            for camera in element.get("coordinates", []):
                # The runner asks for boxes before direct calibration. Keep the first
                # calibration so replay of those box tags uses their original pinhole.
                by_media.setdefault(camera["mm_ix"], (camera["hfov"], camera["vfov"]))
    if not by_media or not CAMERA_MARKUP.search(text):
        return text

    def read_pair(horizontal, vertical):
        try:
            pair = float(horizontal), float(vertical)
        except ValueError:
            return None
        return pair if all(0 < angle < 180 for angle in pair) else None

    actual = [read_pair(*match) for match in CAMERA_TAG.findall(text)]
    if not actual and (intrinsics := INTRINSICS_TAG.search(text)):
        for record in re.split(r"[;\t:,]", intrinsics[1]):
            fields = record.split()
            if len(fields) == 3 and fields[0].isdigit():
                actual.append(read_pair(*fields[1:]))
    expected = [by_media.get(index) for index in range(max(by_media) + 1)]
    if actual == expected:
        return text

    def format_angle(value):
        # The pinned decoder's camera token accepts decimal notation only.
        return format(Decimal(str(value)), "f")

    aligned = " ".join(
        f"<camera hfov={format_angle(hfov)} vfov={format_angle(vfov)} />"
        for hfov, vfov in (camera or (0, 0) for camera in expected)
    )

    def replace_tag(_match):
        nonlocal aligned
        first, aligned = aligned, ""
        return first

    return CAMERA_MARKUP.sub(replace_tag, text)


def combine_answers(answers, media_order):
    """Keep the decoder's envelope and make its answer-local grounding IDs file-local."""
    elements, texts = [], []
    next_identifier = 1
    for answer in answers:
        identifiers = {}
        for element in answer["multi_modal"]:
            if "grounding_id" in element:
                identifier = element["grounding_id"]
                identifiers[identifier] = next_identifier
                element = {**element, "grounding_id": next_identifier}
                next_identifier += 1
            elements.append(element)

        def replace_marker(match):
            identifier = identifiers.get(int(match[2]))
            return match[0] if identifier is None else f"{match[1]}{identifier}{match[3]}"

        texts.append(GROUNDING_MARKER.sub(replace_marker, answer["text"]))
    text = align_replay_camera_tags("\n\n".join(texts), elements)
    return {"type": "text", "text": text, "multi_modal": elements, "mediaOrder": media_order}


def select_camera_evaluation(questions, elements):
    direct_status = None
    for capability in ("camera_intrinsics", "boxes_3d"):
        for source_question, question in enumerate(questions):
            if question["capability"] != capability:
                continue
            if capability == "camera_intrinsics":
                direct_status = question["status"]
            start = question["elementStart"]
            end = start + question["elementCount"]
            camera_indices = [
                index for index in range(start, end)
                if elements[index]["type"] == "camera_intrinsics" and elements[index].get("coordinates")
            ]
            if camera_indices:
                return {"status": "grounded", "sourceQuestion": source_question, "elementIndices": camera_indices}
    status = "unavailable" if direct_status == "grounded" else direct_status
    return {"status": status, "sourceQuestion": None, "elementIndices": []}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def decode_image(image_bytes):
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(image_bytes)) as image:
        oriented = ImageOps.exif_transpose(image)
        if "A" not in oriented.getbands() and "transparency" not in oriented.info:
            return oriented.convert("RGB")
        rgba = oriented.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, (128, 128, 128, 255)), rgba).convert("RGB")


def get_file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_image_snapshot(path, digests):
    image_bytes = path.read_bytes()
    digest = hashlib.sha256(image_bytes).hexdigest()
    if digests.setdefault(path, digest) != digest:
        raise ValueError(f"image changed during the reference run: {path}")
    return decode_image(image_bytes)


def read_video_snapshot(path, processor):
    # The upstream loader takes a path. Use one private copy for hashing and decoding.
    with TemporaryDirectory(prefix="molmo-reference-") as directory:
        snapshot = Path(directory) / path.name
        shutil.copyfile(path, snapshot)
        digest = get_file_digest(snapshot)
        return processor.load_video(str(snapshot)), digest


def get_inference_dtype(torch, device_type):
    # The pinned grounding path writes logits of -1,000,000 and 100,000.
    return {"cuda": torch.bfloat16, "mps": torch.float32, "cpu": torch.float32}[device_type]


def synchronize(torch, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def prepare_question(processor, question, images, video):
    grounding = None
    prompt = question.template
    if question.point is not None:
        x_normalized, y_normalized = question.point
        tag, grounding = processor.encode_document(
            {"type": "points", "coordinates": [
                {"mm_ix": 0, "x_norm": x_normalized, "y_norm": y_normalized}
            ]},
            images=images,
        )
        prompt = prompt.replace("{point}", tag)

    content = [{"type": "video"}] if video is not None else [{"type": "image"} for _ in images]
    message = {"role": "user", "content": [*content, {"type": "text", "text": prompt}]}
    if grounding is not None:
        message["grounding"] = grounding
    return prompt, message


def generate_answer(torch, model, processor, message, images, video):
    synchronize(torch, model.device)
    with torch.inference_mode():
        inputs = processor.apply_chat_template(
            [message], images=images, videos=[video] if video is not None else None,
            tokenize=True, return_tensors="pt",
        ).to(model.device)
        output = model.generate(
            **inputs, max_new_tokens=MAXIMUM_NEW_TOKENS, do_sample=False, return_dict_in_generate=True,
        )
        tokens = output.sequences[0, inputs["input_ids"].shape[-1]:].tolist()
        try:
            answer = processor.decode(tokens, output.grounding[0], images=images, video=video)
        except (KeyError, IndexError, TypeError, AttributeError, ValueError, OverflowError) as error:
            raise ValueError(f"decoder {type(error).__name__}: {error}") from error
    synchronize(torch, model.device)
    eos_tokens = model.generation_config.eos_token_id
    if not isinstance(eos_tokens, (list, tuple)):
        eos_tokens = [eos_tokens]

    return answer, {
        "generatedTokens": len(tokens),
        "tokenLimitReached": len(tokens) >= MAXIMUM_NEW_TOKENS and tokens[-1] not in eos_tokens,
    }


def run_reference(options, media, pairs):
    # Set before importing the Hugging Face libraries, which read these at import time.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = torch.device(options.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requires CUDA; select an available device")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("--device mps requires the PyTorch MPS backend")
    dtype = get_inference_dtype(torch, device.type)

    started = perf_counter()
    try:
        snapshot = snapshot_download(MODEL_ID, revision=options.revision, local_files_only=True)
    except FileNotFoundError as error:
        raise ValueError(f"cache {MODEL_ID} at revision {options.revision} before running offline") from error
    processor = AutoProcessor.from_pretrained(
        snapshot, trust_remote_code=True, local_files_only=True,
        max_crops=IMAGE_MAXIMUM_CROPS, max_frames=VIDEO_MAXIMUM_FRAMES, max_fps=VIDEO_MAXIMUM_FPS,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        snapshot, trust_remote_code=True, local_files_only=True, use_safetensors=True, dtype=dtype,
    ).to(device).eval()
    synchronize(torch, device)
    manifest = {
        "schemaVersion": SCHEMA_VERSION,
        "model": {"id": MODEL_ID, "revision": options.revision},
        "device": str(model.device),
        "dtype": str(dtype),
        "software": {name: version(name) for name in ("torch", "torchvision", "transformers", "av", "numpy", "pillow")},
        "settings": {
            "subject": options.subject,
            "maximumCrops": IMAGE_MAXIMUM_CROPS,
            "maximumVideoFrames": VIDEO_MAXIMUM_FRAMES,
            "maximumVideoFps": VIDEO_MAXIMUM_FPS,
            "maximumNewTokens": MAXIMUM_NEW_TOKENS,
            "doSample": False,
        },
        "mediaProvenance": options.media_provenance,
        "modelLoadSeconds": perf_counter() - started,
        "entries": [],
    }

    return write_reference_run(options, media, pairs, torch, model, processor, manifest)


def write_reference_run(options, media, pairs, torch, model, processor, manifest):
    started = perf_counter()
    # mkdir is exclusive. The manifest appears only after every answer file has been written.
    options.output.mkdir(parents=True, exist_ok=False)
    (options.output / "answers").mkdir()
    errors, image_digests = 0, {}
    reused_peers = set()
    for number, (name, path) in enumerate(media.items(), start=1):
        is_video = path.suffix.lower() in VIDEO_SUFFIXES
        media_started = perf_counter()
        if is_video:
            video, checksum = read_video_snapshot(path, processor)
            width, height = video["frames"].shape[2], video["frames"].shape[1]
            timestamps = [float(timestamp) for timestamp in video["timestamps"]]
            primary_image = None
        else:
            primary_image = read_image_snapshot(path, image_digests)
            width, height = primary_image.size
            checksum, video, timestamps = image_digests[path], None, []
        questions = plan_questions(name, is_video, options.subject, pairs)
        media_order = list(dict.fromkeys(source for question in questions for source in question.media))
        answer_path = f"answers/{number:06}.json"
        entry = {
            "media": name, "kind": "video" if is_video else "image", "width": width, "height": height,
            "sha256": checksum, "answer": answer_path, "mediaLoadSeconds": perf_counter() - media_started,
            "mediaOrder": media_order, "questions": [],
        }
        if video is not None:
            entry["timestamps"] = timestamps

        answers, element_count, media_sizes = [], 0, {}
        for question in questions:
            images = None
            if not is_video:
                peers = [media[peer] for peer in question.media[1:]]
                images = [primary_image, *(read_image_snapshot(peer, image_digests) for peer in peers)]
                reused_peers.update(peers)
                media_sizes.update((name, image.size) for name, image in zip(question.media, images))
            record = {
                "capability": question.capability, "expectedType": question.expected_type,
                "promptTemplate": question.template, "media": question.media, "point": question.point,
                "elementStart": element_count, "elementCount": 0,
            }
            question_started = perf_counter()
            try:
                prompt, message = prepare_question(processor, question, images, video)
                record["prompt"] = prompt
                answer, generation = generate_answer(torch, model, processor, message, images, video)
                answer = remap_answer_media(
                    answer, question.media, media_order, timestamps,
                    media_sizes=media_sizes if images is not None else None, processor=processor,
                )
            except (RuntimeError, ValueError, OverflowError, TypeError, KeyError, IndexError, AttributeError) as error:
                errors += 1
                record.update(status="error", error=str(error), seconds=perf_counter() - question_started)
                print(f"{name} ({question.capability}): {error}", file=sys.stderr)
            else:
                elements = answer["multi_modal"]
                has_grounding = any(element["type"] == question.expected_type for element in elements)
                record.update(generation, status="grounded" if has_grounding else "noExpectedGrounding",
                              elementCount=len(elements), text=answer["text"], seconds=perf_counter() - question_started)
                element_count += len(elements)
                answers.append(answer)
            entry["questions"].append(record)

        document = combine_answers(answers, media_order)
        if not is_video:
            entry["cameraEvaluation"] = select_camera_evaluation(entry["questions"], document["multi_modal"])
        write_json(options.output / answer_path, document)
        entry["answerSha256"] = get_file_digest(options.output / answer_path)
        manifest["entries"].append(entry)
    for path in sorted(reused_peers):
        if get_file_digest(path) != image_digests[path]:
            raise ValueError(f"cross-view image changed before manifest publication: {path}")
    manifest["totalSeconds"] = manifest["modelLoadSeconds"] + (perf_counter() - started)
    manifest["errorCount"] = errors
    temporary_manifest = options.output / ".manifest.json.tmp"
    write_json(temporary_manifest, manifest)
    temporary_manifest.replace(options.output / "manifest.json")
    return int(errors != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="folder of redistributable local pictures and short clips")
    parser.add_argument("output", type=Path, help="new folder for the manifest and per-media JSON")
    parser.add_argument("--media-provenance", required=True, help="source and redistribution terms of the input media")
    parser.add_argument("--subject", default="the red cube", help="referring expression to use for all object prompts")
    parser.add_argument("--view-pairs", type=Path, help="JSON array specifying corresponding views and source points")
    parser.add_argument("--revision", default=MODEL_REVISION, help="full commit SHA of a cached Molmo3-4B snapshot")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    options = parser.parse_args()
    if not options.input.is_dir():
        parser.error("input must be a directory")
    if options.output.exists() or options.output.is_symlink():
        parser.error("output must be a new directory")
    if not options.media_provenance.strip() or not options.subject.strip():
        parser.error("--media-provenance and --subject must contain text")
    if re.fullmatch(r"[0-9a-f]{40}", options.revision) is None:
        parser.error("--revision must be a full 40-character lowercase commit SHA")
    media = discover_media(options.input)
    if not media:
        parser.error("input must contain at least one supported image or video")
    try:
        pairs = read_view_pairs(json.loads(options.view_pairs.read_text(encoding="utf-8")), media) if options.view_pairs else {}
        return run_reference(options, media, pairs)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"molmo-reference: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
