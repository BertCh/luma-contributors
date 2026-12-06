# Ask the scene

The default scene is a procedural room with a floor, walls, a table, two chairs, and a lamp. It runs in a WebGPU browser on localhost and loads no checkpoints, photos, or camera streams. Its RGB, visible-surface depth, normals, and instance IDs come from the room geometry.

Start the development replay from the repository root. Photo analysis loads its code on demand and requires the declared loaders.gl 5.0.3 dependency.

```sh
yarn exec vite examples/perception/ask-the-scene --config examples/perception/ask-the-scene/vite.config.ts
```

The folder also defines the standard example scripts `start`, `build`, `serve`, and `typecheck` and is registered in the [root Yarn workspace](../../../package.json).

## Explore the room

- Drag to orbit, scroll to zoom, and use **Points** or **Boxes** to isolate a layer. **Reset view** returns to the starting angle.
- **Count a class** initially asks for chairs. **Find a class** highlights matching fitted boxes. **Measure box clearance** reports the shortest distance between the fitted solids in metres. **Relate two objects** is ordered. Switch subject and reference to inspect the opposing relation.
- The computation record shows GPU thumbnails for source RGB, point-map depth, camera normals, and instance masks. The box and relation previews use the captured fitted records and GPU nearest-object table. Select a stage to inspect its compiled commands and resource names. **Latest query** shows the execution ID, tool arguments, answer and status, and GPU commands for that query.
- Open **Compare with Molmo 3** and choose a stored answer JSON from the offline runner for the same image. The panel shows the reference text and grounded output counts beside the current scene answer. Use **View structured answer** to inspect original coordinates, segmentation runs, or boxes. Replacing the scene clears the selected reference.

The room shader intersects a finite list of cuboid faces per pixel. The nearest positive hit gives one position per pixel in camera right/down/forward axes. Its Z coordinate is depth in metres. Background structure contributes depth and normals but uses the missing-instance ID. Rays through openings use zero validity. Depth thumbnails map 0–10 m to a fixed color scale.

`GPUObjectBoxes3D` fits boxes to the visible labelled points, with a fixed camera-frame up vector and no percentile trimming in this example. Occluded or poorly sampled objects can have a degenerate or partial fit, and bounding boxes can differ from the full solid used to render the photo. `GPUObjectRelations` evaluates those fitted boxes. The relation panel uses a 0.035 m contact tolerance and the contributor's default support fraction. The drawn relation line connects box centers for readability. The query reports minimum box separation when both endpoints are usable. An unrelated failed fit can leave clearance complete while visibility and nearest-of-class require a complete relation table. Count and find use observed identities even when an object’s box is degenerate. Find includes the geometry status. The same query adapter publishes native integer-centre coordinates for text points and projected boxes and converts them to pixel edges at Molmo export.

## Use a local photo and caller-supplied weights

In **Scene source**, open **Analyze a photo**, choose a local image and a JSON weight manifest, then select **Analyze photo**. The local image is decoded by loaders.gl and copied into a luma.gl texture. The original image supports up to 4096 pixels per side. Its longest analysis edge is capped at 320 pixels. RF-DETR Nano receives a bilinearly stretched 384 × 384 RGB grid. Its positive diagonal grid affine maps output boxes back to the photo pixel edges. After one detector-count readback, MobileSAM encodes the photo once when there are live detections and decodes one mask per live detection, up to eight. The example paints the single-image labels on the GPU and combines decode, detection, and geometry status. A finite score can claim an unassigned foreground pixel, and the earlier detector row wins equal scores. The mask logits threshold is zero. MoGe-2 supplies the metric point map, depth, normals and validity on the photo grid. The fixed up vector assumes an upright photo; learned scale, occlusion, and fitting error carry through to the answers. Query box centers are projected on the GPU into original-photo integer-centre coordinates. The Molmo formatter converts to edge-origin coordinates at export. The record identifies the source by its photo and verified checkpoint SHA-256 digests.

The manifest requires `version`, `models`, and `mobileSamPackedBytes`. It accepts optional `classNames` and `tinyclip`. The shared weight cache handles integrity checks, storage, and progress. Each model entry needs `id`, `url`, `sha256` (64 hex digits), `bytes` (exact file size), `licence`, and `dtype`. The input URLs must resolve from the example page and allow browser CORS. The combined transport and preflight weight limits are each 640 MiB. The example preflights all physical weight buffers and storage bindings before the first cache load. MoGe-2 binds individual tensor ranges within its packed shards. For MobileSAM, use the group names and float32 byte lengths reported by `getMobileSAMPackedWeightByteLengths()` or use the `byteLength` of each array returned by `prepareMobileSAMWeights`. The example checks the manifest against the model plan before any checkpoint request and checks the packed arrays again before upload. GPU activation allocations depend on the graph and device.

| Manifest ID | Required tensor contract |
| --- | --- |
| `moge-2` | ViT-S normal checkpoint tensors in the names and packed dimension order of `getImageGeometryWeightLayout()`. |
| `rf-detr` | Nano tensors in the names and dimension order of `getImageObjectDetectionWeightLayout({classCount})`. `classCount` is the length of `classNames`, or 91 by default. Supply distinct class names in logit-column order to show semantic labels. |
| `mobile-sam` | Original MobileSAM PyTorch state-dictionary names and shapes as accepted by `prepareMobileSAMWeights`. The example packs and folds BatchNorm on load. |
| `tinyclip` | Optional. Export both towers to the named tensors described below. Provide `tinyclip` configuration in the same manifest. |

MoGe-2 and RF-DETR archives may need conversion to the repository's layouts before use. Follow the layout shapes and names, including their matrix orientation. The MoGe-2 test conversion reference is [extract-moge-weights.py](../../../modules/analysis/test/gpu-raster/image-geometry/extract-moge-weights.py). The example contains no checkpoint files, default download URLs, or third-party inference runtime.

### TinyCLIP manifest and tensor layout

`tinyclip` supplies `embeddingWidth`, `minimumSimilarity` in [−1, 1], `vision`, `text`, and `tokenizer`. Optional `confidenceMidpoint` defaults to the cutoff, `confidenceScale` defaults to 10, and `intersectionOverUnionThreshold` defaults to 0.5.

- Each tower has `modelWidth`, `headCount`, `hiddenWidth` and `layerCount`. The vision tower also has `imageSize` and `patchSize`.
- The tokenizer takes `contextLength`, `vocabularySize`, `vocabulary`, ordered two-item `merges`, `startTokenId`, `endTokenId`, and a distinct `paddingTokenId`, as required by `TinyCLIPTokenizer`. The selected checkpoint determines the values.
- Prefix tensors with `vision.` or `text.`. Each tower uses `position_embedding` with shape [rows, width], `projection` with shape [width, embedding width], and `output_norm.scale` and `output_norm.shift` with shape [width]. Rows are context length for text and the number of patches plus one for vision.
- Each `blocks.<zero-based-layer>.` prefix has `attention_norm` and `feed_forward_norm` with `.scale` and `.shift`. The six linear stems are `query`, `key`, `value`, `attention_output`, `expansion` and `output`, each with `.weight` [output channels, input channels] and `.bias` [output channels].
- Vision also uses `patch_embedding` [width, 3, patch size, patch size], `class_embedding` [width], `input_norm.scale` [width] and `input_norm.shift` [width]. Text uses `token_embedding` [vocabulary size, width].

Once the optional weights are available, **Find by text · TinyCLIP** compares a tokenized prompt against GPU embeddings from bilinearly resized detector crops with CLIP channel normalization. The text tower and matching graph run on demand. Detector crops and their fitted-box identities are reused across prompts. GPUTextPointing applies box suppression and publishes a pointing coordinate and logistic confidence for each retained region. This example uses detector box centres in original-photo integer-centre coordinates. Text search inherits the detector’s recall and the configured score cutoff.

### Caller-supplied Florence-2 proposals

To compose Florence grounding in code, decode generated token IDs with `decodeFlorence2Boxes`, using the submitted frame's crop transform when applicable. In `SceneInput.textSelection`, call `addFlorencePhotoPointing` with those proposals, the original image size, and the original photo's `sha256` from `decodePhoto`. Supply a scene box row for each original proposal row, using `0xffffffff` for unmatched proposals. The helper counts unmatched proposals for the exact phrase as unresolved and excludes them before box suppression at an IoU threshold of 0.5. The scene query supplies its observed-row snapshot. When composing the exported helpers directly, supply that snapshot to `SceneBuffers` so out-of-range rows and vacant slots are checked against the query's membership. Optional masks are source-grid GPU views indexed by original proposal row. Supply `proposalMaskRevision` and update it whenever their association, pixels, or status changes. The query uses the first ranked point per scene object. Native answers carry centre coordinates and original-media dimensions. Molmo export converts the points to edge coordinates.

In the same graph, `addPointReferenceComparison` checks the stored Molmo reference manifest against the prediction's original photo digest and dimensions. Provide the reference mask IDs in wire order and the increasing IDs for the scoring stack. The metric publishes precision, recall, F1, match counts, and a completeness certificate to caller-owned views. It scores the compact associated proposal points, including distinct points that resolve to the same scene object. It can score a partial prefix while clearing the metric certificate. The query record incorporates revisions for the proposal coordinates, decode status, associations, supplied masks, and selected reference masks.

## Data and verification

Full-resolution point maps, normals and labels remain on the GPU from the producer to the consumers. deck.gl borrows the GPU point buffers on the same device. The inspector reads four 96 × 60 color previews, small detector and relation tables, status, and 3D box records. Queries publish scalar or sparse answers. The scene releases one-shot inference buffers after that submission and keeps the point buffers, query fields, and optional TinyCLIP text inputs alive while displayed.

The specs in `test/` include an independent float64 slab oracle, exact synthetic corner boxes, a non-square detector resampling fixture, and a full room chair-count check. The sprint driver runs them after integration. The example-local Vitest configuration registers both the Node and Chromium projects. The startup spec checks that replay requests no photo module. The photo decode spec checks the installed loaders.gl image version. The [root Vitest configuration](../../../vitest.config.ts) discovers these specs in the Node and browser projects.
