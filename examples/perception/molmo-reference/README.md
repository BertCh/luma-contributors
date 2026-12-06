<!-- SPDX-License-Identifier: MIT -->
<!-- SPDX-FileCopyrightText: Copyright (c) vis.gl contributors -->

# Molmo 3 offline reference

Generate Molmo3-4B grounding fixtures on your own images and short videos, then read them through the same grounding reader used by the spatial query API. Keep synthetic scenes with known geometry as the accuracy oracle. The generated predictions are model references.

## Setup

Use Python 3.11 and a PyTorch build for your hardware. Ai2 recommends at least about 16 GB of GPU memory for the 4B model and about 20 GB of disk for the checkpoint. High-resolution inputs, additional views and longer clips can increase memory use. CUDA is the default and uses bfloat16. Apple Silicon MPS may work with `--device mps` (untested). MPS and `--device cpu` use float32 because the grounding head writes logits of magnitude up to 1,000,000. Allow roughly 20 GB for float32 weights alone, plus memory for model loading, inference, and the operating system. On Apple Silicon this comes from unified memory. [Ai2 model card](https://huggingface.co/allenai/Molmo3-4B#technical-specifications) · [Pinned model code](https://huggingface.co/allenai/Molmo3-4B/blob/59552be9728184f8ed4a852100119619032ee864/modeling_molmo3.py)

From this example directory, create a separate environment and cache the pinned snapshot while online. Use [PyTorch's installation instructions](https://pytorch.org/get-started/previous-versions/#v2110) if your platform needs a specific wheel index.

```sh
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
hf download allenai/Molmo3-4B --revision 59552be9728184f8ed4a852100119619032ee864
```

The requirements file also works with `python -m pip install -r requirements.txt` in an active virtual environment. Transformers 5.5.3 is the version tested by Ai2 and meets its 5.2 minimum. The Python script uses the cached snapshot's model and processor code via `trust_remote_code=True`. Review that code at the chosen revision before running. To use another reviewed snapshot, cache it with `hf download` and pass its full commit SHA to the runner with `--revision`. The runner resolves snapshots from the local Hugging Face cache with offline mode enabled. Neither the checkpoint nor its remote code is bundled here. [Pinned checkpoint and processor code](https://huggingface.co/allenai/Molmo3-4B/tree/59552be9728184f8ed4a852100119619032ee864)

The weights are Apache-2.0. Molmo's benchmark data carries research-only terms and is never used by this example. Use your own or redistributable media and record its source and terms in `--media-provenance`. Share generated fixtures and media according to the applicable media terms. [Ai2 license and use](https://huggingface.co/allenai/Molmo3-4B#license-and-use)

## Generate fixtures

Arrange `.jpg`, `.jpeg`, `.png`, or `.webp` images and short `.mp4`, `.mov`, `.webm`, or `.mkv` clips in an input folder. The runner scans subfolders and uses media paths relative to that folder. Still images use the EXIF-oriented pixel grid. Transparent pixels are composited over middle gray before inference. Use the same orientation when comparing coordinates. Clips go through the upstream processor, which samples up to 16 frames at up to 2 fps. Video duration and whole-clip decoding with PyAV also affect host memory. One clip at a time gets a temporary copy so hashing and decoding use the same bytes.

```sh
python run_reference.py /path/to/own-media /path/to/new-reference-run \
  --subject 'the red cube' \
  --media-provenance 'Captured in house. CC BY 4.0, Example Studio.' \
  --view-pairs /path/to/view-pairs.json
```

Each still receives six independent prompts for pointing, depth, normals, segmentation, 3D boxes and camera field of view. The depth and normal prompts query the image center. Each video receives a track prompt. `--subject` applies to the referring-expression prompts and defaults to `the red cube`.

For cross-view pointing, provide `--view-pairs` with source and target images of the same scene and a source point in normalized `[x, y]` coordinates, each in `[0, 1)`. Use the EXIF-oriented image when choosing the point. The source image is input 0 and the target image is input 1. Supply both directions if you want both evaluated. With no pairs, the image runs cover the six single-image questions.

```json
[
  {"source": "room/left.jpg", "target": "room/right.jpg", "point": [0.42, 0.63]}
]
```

## Read a run

`manifest.json` schema version 2 records the model commit, software versions, settings, source and answer-file SHA-256 digests, sampled video timestamps, exact prompts when prepared, and wall-clock timing. Each asset has one `answers/*.json` file containing Molmo's `type`, `text` and `multi_modal`, plus the file's ordered `mediaOrder` array. Coordinates' `mm_ix` and masks' `mm_ids` index `mediaOrder`, even when two questions use different target views. Within each manifest question, `media` records the original order supplied to Molmo. Numbered grounding IDs and XML markers are renumbered in combined document order. Extended patch tokens use the same file-wide media order. Combined text replays the first calibration for each image in that order, including the pinhole used by the box question. The individual question texts and structured camera rows retain their separate calibrations. The manifest retains the original answer text and each question's half-open range `[elementStart, elementStart + elementCount)` into `multi_modal`.

`noExpectedGrounding` means that prompt returned no element of the requested type. This can occur with text-only camera answers, a refusal or an absent object. For image calibration, use `entry.cameraEvaluation`. It prefers a structured calibration with coordinates from the direct prompt and falls back to one from the 3D-box prompt. `sourceQuestion` identifies the originating prompt and `elementIndices` point to its camera elements in the answer file. A cross-view prediction can contain only a source point and a text response of “not visible” for the target. The manifest also records token-limit exits. A negative decoded depth, a null normal, and a null metric box center are distinct from a missing element. The runner keeps the decoder's depth convention and uses its structured predictions. Video track and point times must match sampled timestamps exactly. [Molmo grounding output](https://huggingface.co/allenai/Molmo3-4B#grounding-output)

A prompt that raises an inference or decode error, including invalid grounding fields, mask runs, media indices, or track times, gets an `error` record with an empty range. The Python validator checks each wire element before accepting the question. Shared fixtures exercise the same fields in the SP-QUERY-01 reader. Other prompts continue and the runner exits with status 1 when the finished manifest contains errors. Source image digests come from the exact bytes passed to the image decoder. Peer digests are checked on reuse and again before publication. A fatal setup, media, changed-peer or I/O failure exits before publishing the manifest. Start another run with a fresh output directory.

The TypeScript loader takes a URL string or a `File`/`Blob`, loads JSON through loaders.gl and calls the SP-QUERY-01 Molmo reader on each answer. Passing the matching manifest entry verifies the answer-file digest when present and checks question ranges, grounding status, and view indices. Ask the Scene requires the verified pair for point scoring. Older manifests without answer-file digests can still be loaded for inspection.

```ts
import {loadMolmoReferenceAnswer, loadMolmoReferenceManifest} from './src/index';

const manifestUrl = new URL('./reference-run/manifest.json', window.location.href);
const manifest = await loadMolmoReferenceManifest(manifestUrl.href);
for (const entry of manifest.entries) {
  const answer = await loadMolmoReferenceAnswer(new URL(entry.answer, manifestUrl).href, entry);
  console.log(entry.media, answer.multi_modal);
}
```

## Prepare boxes for AP3D

`createAP3DGravityFrame(cameraUp, origin?, cameraHorizontalX?)` defines the metric scoring frame in camera coordinates. For a single image, use the same frame for the fitted boxes and their Molmo references. For multiple cameras in one scene, express the same physical frame origin, +Z axis, and horizontal +X axis in each camera. The default origin is the camera center. The default horizontal axis is the projection of camera right onto the gravity plane, with camera forward used when right is nearly vertical.

After adding `GPUObjectBoxes3D`, call `addAP3DBoxComparison(graph, props)` with the fitter's `boxes` view, reference rows, thresholds and caller-owned outputs. Keep references in separate physical buffers from the writable scoring views. Score one scene and class per comparison.

Use `cameraToGravity` with `packAP3DCameraToGravity(frame)` for the example's 12-word pose and `GPU_AP3D_BOX_STATUS` row codes. This route accepts either sign of an aligned fitted vertical axis and retains partial, unavailable, invalid-input and unsupported-tilt status. The shared pointcloud route takes `parameters` from `getGPUPerceptionBoxRecordParameterValues(frame)` and reports row `validity`. Use that route for fits with the same up direction as the scoring frame.

Use `selectMolmoReferenceQuestion` to select the complete box question and the requested media, then use `adaptMolmoBoxForAP3D` on that media's validated coordinates to prepare the reference `centerYaw` and `size` views. Both comparison routes use the same physical CPU frame, rounded when the scoring row is written. Resident transforms use binary32 inputs and can differ at an IoU threshold of exactly one when the pose translation rounds. The reference adapter accepts either direction of the box's vertical axis within 0.0001 radians of gravity. It reports a missing metric centre and other conversion failures explicitly. Use `selectMolmoReferenceCamera` for the camera prediction selected in the manifest. `getMolmoReferencePinhole` converts its FoV and original media dimensions to a zero-skew pinhole with a centred principal point in integer-centre coordinates. Keep metric coordinates and pixel grids in the same declared frame throughout.

## Evaluate tracks and masks

1. Call `prepareTrackMaskSlots` with persistent object IDs and the per-frame mask ports. Upload the returned sorted `objectIds` table. Slot zero is a valid object. Give each frame its own resident mask and certificate views when its producer results differ across frames. An empty frame list declares that no mask was requested for that frame.
2. Add the model producers before `addTrackMaskEvaluation`. It converts the legacy point tracker's edge-origin XY to integer centres once. For each frame, the strongest finite mask logit at or above the smallest positive normal float32 value (2⁻¹²⁶) wins each cell. Ties go to the lower stable slot. Unclaimed cells use the shared background sentinel. Failed mask certificates exclude their planes and clear mask completeness. Track geometry uses caller-aligned depth or XYZ and optional camera-to-world poses. Track completeness combines the mask certificate, the legacy tracker certificate when present, and the caller’s optional `tracks.inputComplete` certificate.
3. For mask IoU, upload annotated binary planes in the same slot order. `prepareMolmoReferenceMasks` expands a complete image answer's COCO runs directly into row-major binary planes. Supply the caller-associated IDs in wire order and use the sorted IDs for GPU slot order. Overlapping reference instances retain independent planes. For a subset of the clip IDs, specify `'exhaustive'` to treat omitted slots as known absent or `'partial'` to treat them as unknown. Upload the returned annotation `mask` alongside the reference planes. Mask IoU excludes its zero cells and reports NaN for a slot with no scored cells. Incomplete mask submissions yield provisional IoU.
4. For HOTA, read the compact trajectory columns and the clip certificate once after completion. Load the answer with its manifest entry and answer-file SHA-256 before scoring. `scoreMolmoReferenceVideoTracks` aligns the manifest's sampled times to the prediction stamps in integer microseconds. Supply the clock offset when the timestamp origin is known, including zero for an explicitly shared clock. With an omitted offset the helper requires at least one exact timestamp match. Missing prediction frames count as empty on the annotation schedule. A caller supplies the localization score for each observed pair. The synthetic replay reports point-distance HOTA from projected compact 3D points and a fixed pixel tolerance. Molmo's reported tracking evaluation uses point-in-mask localization. HOTA scores only sampled frames, including sampled frames without reference detections.

## Replay and checks

From the repository root, use `yarn exec vite examples/perception/molmo-reference` and open the URL printed by Vite. The synthetic box shows exact projected geometry. **Score synthetic tracks and masks** runs the WebGPU composition using hand-authored producer views. Both replays work without a camera or weights. To inspect an offline run, open an answer JSON and optionally its matching manifest. The viewer displays each prompt's status and media indices, along with the manifest-selected camera and derived pinhole.

The [root Yarn workspace](../../../package.json) includes this example. The [root Vitest configuration](../../../vitest.config.ts) discovers its Node and browser specs.

```sh
yarn exec tsc --project examples/perception/molmo-reference/tsconfig.json
yarn vitest run --project node examples/perception/molmo-reference
yarn vitest run --project headless examples/perception/molmo-reference
```

From this example directory, `python -m unittest test_reference` checks prompt planning, wire fields, grounding ID composition, and PNG decoding with Pillow. It uses fixture data and mock inference. The headless specs exercise fixture loading, COCO mask orientation, the GPU fitter-to-AP3D graph, and the GPU track and mask composition. Perpendicular boxes have IoU `1/7`. The track and mask scene has mask IoUs `2/3` and `1/3`, with point-distance HOTA `1` on the complete replay. Real-media qualification remains open.
