# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import base64
import hashlib
import re
import json
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from run_reference import (
    combine_answers,
    decode_image,
    get_inference_dtype,
    plan_questions,
    prepare_question,
    read_view_pairs,
    remap_answer_media,
    write_reference_run,
)


def document(text="", elements=()):
    return {"type": "text", "text": text, "multi_modal": list(elements)}


def point_answer():
    return document('<points id="1">cube</points>', [
        {"type": "points", "grounding_id": 1, "coordinates": [{"mm_ix": 1, "x": 4, "y": 3}]},
    ])


class BatchInputs(dict):
    def to(self, device):
        return self


class ReferenceTest(unittest.TestCase):
    def test_png_decodes_the_same_as_the_browser_gray_matte(self):
        # Shared with Ask the Scene's photo-band fixture. The bytes include hidden red.
        fixture = Path(__file__).parents[1] / "ask-the-scene" / "test" / "asymmetric-photo.base64"
        image = decode_image(base64.b64decode(fixture.read_text()))
        self.assertEqual(image.size, (3, 2))
        self.assertEqual(list(image.getdata()), [
            (255, 0, 0), (13, 199, 71), (128, 128, 128),
            (8, 32, 241), (204, 11, 107), (114, 189, 74),
        ])

    def test_wire_cases_shared_with_spatial_query_reader(self):
        cases = json.loads(Path(__file__).with_name("wire-element-cases.json").read_text())
        for case in cases:
            with self.subTest(case=case["name"]):
                answer = document(elements=[case["element"]])
                if "field" in case:
                    with self.assertRaisesRegex(ValueError, case["field"]):
                        remap_answer_media(answer, ("a.png",), ["a.png"], [0])
                else:
                    decoded = remap_answer_media(answer, ("a.png",), ["a.png"], [0])
                    expected = case["element"]
                    if expected["type"] == "segmentation":
                        expected = {**expected, "mm_ids": [0]}
                    self.assertEqual(decoded["multi_modal"], [expected])

    def test_answers_keep_camera_and_renumber_only_grounding_markers(self):
        pointing = {
            "text": '<points id="1">box</points>',
            "multi_modal": [{"type": "points", "grounding_id": 1, "confidence": 0.75}],
        }
        boxes = {
            "text": '<camera hfov=70 vfov=60 /> <box3d id="1">box</box3d>',
            "multi_modal": [
                {"type": "bounding_boxes_3d", "grounding_id": 1, "text": '<box3d coords="raw">box</box3d>'},
                {"type": "camera_intrinsics"},
            ],
        }
        hidden = {"text": "Image 2: not visible.", "multi_modal": []}
        actual = combine_answers([pointing, boxes, hidden], ["box.png"])
        self.assertEqual(actual, {
            "type": "text",
            "mediaOrder": ["box.png"],
            "text": '<points id="1">box</points>\n\n<camera hfov=70 vfov=60 /> '
                    '<box3d id="2">box</box3d>\n\nImage 2: not visible.',
            "multi_modal": [
                {"type": "points", "grounding_id": 1, "confidence": 0.75},
                {"type": "bounding_boxes_3d", "grounding_id": 2, "text": '<box3d coords="raw">box</box3d>'},
                {"type": "camera_intrinsics"},
            ],
        })
        self.assertEqual(boxes["multi_modal"][0]["grounding_id"], 1)

    def test_calibrations_from_two_questions_do_not_assign_the_second_to_a_peer(self):
        def camera(fov):
            return document(f'<camera hfov={fov} vfov={fov} />', [
                {"type": "camera_intrinsics", "coordinates": [{"mm_ix": 0, "hfov": fov, "vfov": fov}]},
            ])

        box_camera, direct_camera = camera(60), camera(90)
        combined = combine_answers([box_camera, direct_camera, point_answer()], ["a.png", "b.png"])
        # The pinned renderer elides structured cameras; decode assigns each tag to its
        # zero-based ordinal in the text. The first tag keeps the box prompt's calibration.
        replay = re.findall(r'<camera\s+hfov=([\d.]+)\s+vfov=([\d.]+)\s*/?>', combined["text"])
        self.assertEqual([(combined["mediaOrder"][index], float(horizontal), float(vertical))
                          for index, (horizontal, vertical) in enumerate(replay)], [("a.png", 60, 60)])
        self.assertEqual([element["coordinates"][0]["hfov"] for element in combined["multi_modal"][:2]], [60, 90])
        self.assertEqual(direct_camera["text"], '<camera hfov=90 vfov=90 />')

    def test_cross_view_encodes_the_source_point_and_orders_the_media(self):
        media = {name: Path(name) for name in ("scene/left.png", "scene/right.jpg", "video.mp4")}
        pairs = read_view_pairs([
            {"source": "scene/right.jpg", "target": "scene/left.png", "point": [0.2, 0.8]},
        ], media)
        questions = plan_questions("scene/right.jpg", False, "the red cube", pairs)
        self.assertEqual([question.capability for question in questions], [
            "pointing", "points_3d", "normals", "segmentation", "boxes_3d", "camera_intrinsics", "cross_view",
        ])
        question = questions[-1]
        self.assertEqual(question.media, ("scene/right.jpg", "scene/left.png"))
        encoded_tag = '<points coords="query"/>'
        grounding = object()
        images = [object(), object()]

        class Processor:
            @staticmethod
            def encode_document(document, *, images):
                return encoded_tag, grounding if document == {
                    "type": "points", "coordinates": [{"mm_ix": 0, "x_norm": 0.2, "y_norm": 0.8}],
                } and len(images) == 2 else None

        prompt, message = prepare_question(Processor(), question, images, None)
        self.assertIn(encoded_tag, prompt)
        self.assertEqual(message["content"], [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}])
        self.assertIs(message["grounding"], grounding)
        self.assertEqual([question.capability for question in plan_questions("video.mp4", True, "the cube", pairs)], ["video_tracks"])

    def test_pair_refusals(self):
        media = {name: Path(name) for name in ("one.png", "two.png", "clip.mp4")}
        valid = {"source": "one.png", "target": "two.png", "point": [0.3, 0.2]}
        for candidate, message in (
            ({}, "must be a JSON array"),
            ([{"source": "one.png"}], "must contain source, target and point"),
            ([{**valid, "target": "clip.mp4"}], "must name two discovered images"),
            ([{**valid, "target": "one.png"}], "must name distinct images"),
            ([{**valid, "point": [False, 0.5]}], "point must contain x and y"),
            ([{**valid, "point": [1, 0.5]}], "point must contain x and y"),
            ([valid, valid], "duplicates a source, target and point"),
        ):
            with self.subTest(candidate=candidate), self.assertRaisesRegex(ValueError, message):
                read_view_pairs(candidate, media)


class WriteReferenceRunTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.options = SimpleNamespace(output=self.root / "output", subject="the cube")
        self.media = {}
        self.images_by_bytes = {}
        self.torch = SimpleNamespace(inference_mode=nullcontext)
        self.model = Mock()
        self.model.device = SimpleNamespace(type="cpu")
        self.model.generation_config.eos_token_id = 42
        sequences = MagicMock()
        sequences.__getitem__.return_value.tolist.return_value = [42]
        self.model.generate.return_value = SimpleNamespace(sequences=sequences, grounding=[object()])
        self.processor = Mock()
        self.processor.encode_document.return_value = ('<points coords="query"/>', object())
        self.processor.apply_chat_template.return_value = BatchInputs(input_ids=SimpleNamespace(shape=(1, 3)))
        self.processor.decode.return_value = document()

    def add_image(self, name):
        path = self.root / name
        payload = name.encode()
        path.write_bytes(payload)
        self.media[name] = path
        image = SimpleNamespace(size=(8, 4), name=name)
        self.images_by_bytes[payload] = image
        return image

    def run_fixture(self, pairs=None):
        with patch("run_reference.decode_image", side_effect=self.images_by_bytes.__getitem__):
            return write_reference_run(
                self.options, self.media, pairs or {}, self.torch, self.model, self.processor,
                {"modelLoadSeconds": 0.0, "entries": []},
            )

    def read_output(self, path="manifest.json"):
        return json.loads((self.options.output / path).read_text())

    def test_multiple_peers_reach_processor_in_order_and_get_distinct_file_indices(self):
        source = self.add_image("a.png")
        first_peer = self.add_image("b.png")
        second_peer = self.add_image("c.png")
        for image in (source, first_peer, second_peer):
            image.size = (378, 378)
        # Pinned one-tile layout: 196 global + 196 high-resolution pooled patches per image.
        self.processor._mm_metadata.side_effect = lambda images, video: [
            {"token_pooling": range(392)} for image in images
        ]
        with_mask = point_answer()
        with_mask["multi_modal"][0]["text"] = (
            '<points coords="<|PATCH_588|><|SUBPATCH_0|><|LOC_0|>1<|PATCH_32768|>">cube</points>'
        )
        with_mask["multi_modal"].append({
            "type": "segmentation", "masks": [{"size": [1, 1], "counts": "01"}], "mm_ids": [1],
            "text": '<seg coords="<|PATCH_601|><|MASK|>">cube</seg>',
        })
        self.processor.decode.side_effect = [document()] * 6 + [point_answer(), with_mask] + [document()] * 12
        self.assertEqual(self.run_fixture({"a.png": [("b.png", (0.2, 0.8)), ("c.png", (0.3, 0.7))]}), 0)
        for calls in (self.processor.encode_document.call_args_list, self.processor.apply_chat_template.call_args_list):
            cross_view_inputs = [call.kwargs["images"] for call in calls if len(call.kwargs["images"]) == 2]
            self.assertEqual(len(cross_view_inputs), 2)
            for actual, expected_peer in zip(cross_view_inputs, (first_peer, second_peer)):
                self.assertIs(actual[0], source)
                self.assertIs(actual[1], expected_peer)
        entry = self.read_output()["entries"][0]
        answer = self.read_output(entry["answer"])
        self.assertEqual(answer["mediaOrder"], ["a.png", "b.png", "c.png"])
        self.assertEqual(entry["mediaOrder"], answer["mediaOrder"])
        first, second, mask = answer["multi_modal"]
        self.assertEqual([first["coordinates"][0]["mm_ix"], second["coordinates"][0]["mm_ix"]], [1, 2])
        self.assertEqual(mask["mm_ids"], [2])
        patch, end = [int(value) for value in re.findall(r"<\|PATCH_(\d+)\|>", second["text"])]
        self.assertEqual((patch, end), (980, 32768))
        self.assertEqual(answer["mediaOrder"][patch // 392], "c.png")
        self.assertIn("<|PATCH_993|><|MASK|>", mask["text"])
        self.assertEqual(entry["answerSha256"], hashlib.sha256(
            (self.options.output / entry["answer"]).read_bytes()
        ).hexdigest())

    def test_box_camera_is_selected_when_direct_fov_answer_is_text(self):
        self.add_image("a.png")
        boxes = document('<box3d id="1">cube</box3d><camera hfov=70 vfov=60 />', [
            {"type": "bounding_boxes_3d", "grounding_id": 1, "coordinates": [{
                "mm_ix": 0, "center_2d": [4, 2], "depth": 2, "size": [1, 1, 1],
                "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            }]},
            {"type": "camera_intrinsics", "coordinates": [{"mm_ix": 0, "hfov": 70, "vfov": 60}]},
        ])
        self.processor.decode.side_effect = [document()] * 4 + [boxes, document("70° horizontal, 60° vertical")]
        self.assertEqual(self.run_fixture(), 0)
        entry = self.read_output()["entries"][0]
        selection = entry["cameraEvaluation"]
        self.assertEqual(selection, {"status": "grounded", "sourceQuestion": 4, "elementIndices": [1]})
        self.assertEqual(entry["questions"][selection["sourceQuestion"]]["prompt"], "Find the 3D boxes for the cube.")
        self.assertEqual(entry["questions"][5]["text"], "70° horizontal, 60° vertical")
        self.assertEqual(entry["questions"][5]["status"], "noExpectedGrounding")

    def test_box_camera_is_selected_when_the_direct_camera_has_no_coordinates(self):
        self.add_image("a.png")
        boxes = document(elements=[
            {"type": "camera_intrinsics", "coordinates": [{"mm_ix": 0, "hfov": 90, "vfov": 90}]},
        ])
        direct = document(elements=[{"type": "camera_intrinsics", "coordinates": []}])
        self.processor.decode.side_effect = [document()] * 4 + [boxes, direct]
        self.assertEqual(self.run_fixture(), 0)
        self.assertEqual(self.read_output()["entries"][0]["cameraEvaluation"],
                         {"status": "grounded", "sourceQuestion": 4, "elementIndices": [0]})

    def test_empty_camera_selection_is_unavailable_but_the_sibling_answer_survives(self):
        self.add_image("a.png")
        point = document('<points id="1">cube</points>', [
            {"type": "points", "grounding_id": 1, "coordinates": [{"mm_ix": 0, "x": 3, "y": 1}]},
        ])
        empty_camera = document(elements=[{"type": "camera_intrinsics", "coordinates": []}])
        self.processor.decode.side_effect = [point] + [document()] * 4 + [empty_camera]
        self.assertEqual(self.run_fixture(), 0)
        entry = self.read_output()["entries"][0]
        self.assertEqual(entry["cameraEvaluation"],
                         {"status": "unavailable", "sourceQuestion": None, "elementIndices": []})
        self.assertEqual(entry["questions"][5]["status"], "grounded")
        self.assertEqual(self.read_output(entry["answer"])["multi_modal"][0], point["multi_modal"][0])

    def test_template_key_error_is_local_and_later_questions_are_published(self):
        self.add_image("a.png")
        valid = self.processor.apply_chat_template.return_value
        self.processor.apply_chat_template.side_effect = [KeyError("image_sizes")] + [valid] * 5
        self.assertEqual(self.run_fixture(), 1)
        self.assertEqual(self.processor.apply_chat_template.call_count, 6)
        self.assertEqual(self.processor.decode.call_count, 5)
        manifest = self.read_output()
        self.assertEqual(manifest["errorCount"], 1)
        failed, *later = manifest["entries"][0]["questions"]
        self.assertEqual((failed["status"], failed["elementStart"], failed["elementCount"]), ("error", 0, 0))
        self.assertIn("image_sizes", failed["error"])
        self.assertEqual([question["status"] for question in later], ["noExpectedGrounding"] * 5)

    def test_invalid_camera_index_and_decoder_key_error_publish_empty_ranges_then_continue(self):
        for name in ("a.png", "b.png", "c.png"):
            self.add_image(name)
        two_cameras = json.loads(Path(__file__).with_name("two-camera-answer.json").read_text())
        self.processor.decode.side_effect = (
            [document()] * 5 + [two_cameras, KeyError("time"), point_answer()] + [document()] * 12
        )
        self.assertEqual(self.run_fixture({"a.png": [("b.png", (0.2, 0.8)), ("c.png", (0.3, 0.7))]}), 1)
        manifest = self.read_output()
        self.assertEqual(manifest["errorCount"], 2)
        self.assertEqual(len(manifest["entries"]), 3)
        first = manifest["entries"][0]
        camera, bad_cross_view, good_cross_view = first["questions"][-3:]
        for question in (camera, bad_cross_view):
            self.assertEqual((question["status"], question["elementStart"], question["elementCount"]), ("error", 0, 0))
        self.assertIn("decoder media index 1", camera["error"])
        self.assertIn("decoder KeyError: 'time'", bad_cross_view["error"])
        self.assertEqual((good_cross_view["status"], good_cross_view["elementStart"], good_cross_view["elementCount"]),
                         ("grounded", 0, 1))
        self.assertEqual(self.read_output(first["answer"])["multi_modal"][0]["coordinates"][0]["mm_ix"], 2)

    def test_malformed_camera_and_depth_cannot_be_published_as_grounded(self):
        self.add_image("a.png")
        cases = json.loads(Path(__file__).with_name("wire-element-cases.json").read_text())
        by_name = {case["name"]: case["element"] for case in cases}
        bad_depth = document(elements=[by_name["missing metric depth"]])
        bad_camera = document(elements=[by_name["zero horizontal field of view"]])
        good_normal = document(elements=[by_name["null normal"]])
        self.processor.decode.side_effect = [document(), bad_depth, good_normal, document(), document(), bad_camera]
        self.assertEqual(self.run_fixture(), 1)
        manifest = self.read_output()
        self.assertEqual(manifest["errorCount"], 2)
        entry = manifest["entries"][0]
        self.assertEqual(entry["cameraEvaluation"], {"status": "error", "sourceQuestion": None, "elementIndices": []})
        for index in (1, 5):
            question = entry["questions"][index]
            self.assertEqual((question["status"], question["elementCount"]), ("error", 0))
        self.assertEqual(entry["questions"][2]["status"], "grounded")
        self.assertEqual(self.read_output(entry["answer"])["multi_modal"], [by_name["null normal"]])

    def test_reused_peer_digest_matches_decoded_bytes_and_is_rechecked_before_publish(self):
        for name in ("a.png", "b.png", "c.png"):
            self.add_image(name)
        peer_path = self.media["b.png"]
        decoded_peer = self.images_by_bytes[b"b.png"]

        def decode(tokens, grounding, *, images, video):
            if len(images) == 2:
                self.assertIs(images[1], decoded_peer)
                return point_answer()
            if images[0].name == "c.png":
                peer_path.write_bytes(b"replacement after the peer entry was written")
            return document()

        self.processor.decode.side_effect = decode
        with self.assertRaisesRegex(ValueError, "cross-view image changed before manifest publication"):
            self.run_fixture({"a.png": [("b.png", (0.2, 0.8))]})
        self.assertFalse((self.options.output / "manifest.json").exists())

    def test_manifest_digest_uses_the_image_snapshot_passed_to_decoder(self):
        self.add_image("a.png")
        self.add_image("b.png")
        self.assertEqual(self.run_fixture({"a.png": [("b.png", (0.2, 0.8))]}), 0)
        entry = self.read_output()["entries"][1]
        self.assertEqual(entry["sha256"], hashlib.sha256(b"b.png").hexdigest())

    def test_changed_peer_cannot_get_a_new_digest_when_its_own_entry_is_processed(self):
        self.add_image("a.png")
        self.add_image("b.png")
        peer_path = self.media["b.png"]
        self.images_by_bytes[b"replacement"] = SimpleNamespace(size=(8, 4), name="replacement")

        def decode(tokens, grounding, *, images, video):
            if len(images) == 2:
                peer_path.write_bytes(b"replacement")
                return point_answer()
            return document()

        self.processor.decode.side_effect = decode
        with self.assertRaisesRegex(ValueError, "image changed during the reference run"):
            self.run_fixture({"a.png": [("b.png", (0.2, 0.8))]})
        self.assertFalse((self.options.output / "manifest.json").exists())

    def test_track_time_must_be_a_timestamp_from_the_decoded_clip_snapshot(self):
        for name in ("first.mp4", "second.mp4"):
            path = self.root / name
            path.write_bytes(name.encode())
            self.media[name] = path

        def load_video(snapshot):
            path = Path(snapshot)
            self.assertNotEqual(path, self.media[path.name])
            self.assertEqual(path.read_bytes(), path.name.encode())
            return {"frames": SimpleNamespace(shape=(2, 3, 4, 3)), "timestamps": [0, 0.5]}

        def track(time):
            return document('<tracks id="1">cube</tracks>', [
                {"type": "video_tracks", "grounding_id": 1, "coordinates": [
                    {"mm_ix": 0, "x": 1, "y": 1, "object_id": 4, "time": 0},
                    {"mm_ix": 0, "x": 2, "y": 1, "object_id": 4, "time": time},
                ]},
            ])

        self.processor.load_video.side_effect = load_video
        self.processor.decode.side_effect = [track(12), track(0.5)]
        self.assertEqual(self.run_fixture(), 1)
        manifest = self.read_output()
        first, second = manifest["entries"]
        self.assertEqual(manifest["errorCount"], 1)
        self.assertIn("video time 12 must match a sampled timestamp", first["questions"][0]["error"])
        self.assertEqual(second["sha256"], hashlib.sha256(b"second.mp4").hexdigest())
        answer = self.read_output(second["answer"])
        self.assertEqual(answer["multi_modal"][0]["coordinates"][1]["time"], second["timestamps"][1])

    def test_mps_uses_the_same_wide_range_dtype_as_cpu(self):
        torch = SimpleNamespace(float16=object(), bfloat16=object(), float32=object())
        self.assertIs(get_inference_dtype(torch, "mps"), torch.float32)
        self.assertIs(get_inference_dtype(torch, "cpu"), torch.float32)
        self.assertIs(get_inference_dtype(torch, "cuda"), torch.bfloat16)
