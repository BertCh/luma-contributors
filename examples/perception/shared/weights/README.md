<!-- SPDX-License-Identifier: MIT -->
<!-- SPDX-FileCopyrightText: Copyright (c) vis.gl contributors -->
<!-- SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors -->

# Perception weight cache

Ask the Scene and Walkaround can import `PerceptionWeightCache` and `preflightPerceptionWeights`
from `../shared/weights/index`, or `../../shared/weights/index` from inside their `src` folders.
The package uses each example’s caller-supplied manifest. The public analysis package provides
the safetensors parser and the model-specific packing plans.

```ts
import {parseNeuralSafetensors} from '@luma-contributors/analysis/analysis-core';
import {PerceptionWeightCache, preflightPerceptionWeights} from '../../shared/weights/index';
import type {PerceptionModelWeightPlan, PerceptionWeightManifest} from '../../shared/weights/index';

async function loadDepth(
  manifest: PerceptionWeightManifest,
  residentModels: readonly PerceptionModelWeightPlan[],
  limits: {maxBufferSize: number; maxStorageBufferBindingSize: number},
  maximumResidentBytes: number,
  signal: AbortSignal
) {
  preflightPerceptionWeights(residentModels, limits, maximumResidentBytes);
  const cache = new PerceptionWeightCache(manifest);
  const bytes = await cache.load('depth', {signal});
  return parseNeuralSafetensors(bytes);
}
```

Each model entry declares `id`, `url`, `sha256`, `bytes`, `licence` and `dtype`. Supply the SHA-256
and exact decoded file length from trusted manifest metadata. If the server compresses the
response, the HTTP content length can differ. The dtype describes the checkpoint, which may
contain mixed or quantized tensors. Relative URLs resolve against the document base or worker
location. Serve the example from localhost or HTTPS for SubtleCrypto and browser storage. A
cross-origin checkpoint server must allow the example’s origin with CORS.

`load` streams the response through loaders.gl, reports progress in decoded bytes and returns a
verified `ArrayBuffer`. A network progress event at the total occurs before digest verification.
A persistent hit reports one completed event after verification. SubtleCrypto hashes a complete
buffer, so the transfer needs memory for the file and the digest operation. No checkpoint is
fetched until `load` is called. [Web Cryptography digest](https://www.w3.org/TR/webcrypto/#SubtleCrypto-method-digest)

Cache Storage is tried first, with the origin private file system (OPFS) as a fallback. An entry
is isolated by manifest version and identified within that version by its SHA-256 and length.
Use a shared version when demos share a manifest and coordinate its eviction. Give independently
managed manifests distinct version names.
Both stores can fail under browser quota or access restrictions, in which case verified bytes
are available for the current load. `cache.evictVersions(['old-version'])` removes explicitly
retired versions from both stores. Call it after consumers of those versions stop. Abort cancels
network and stream work and stops the caller from waiting. An already-started atomic cache
commit may finish with verified bytes. [Service Worker Cache API](https://w3c.github.io/ServiceWorker/#cache-interface) [File System standard](https://fs.spec.whatwg.org/#api-filesystemfilehandle)

For GPU preflight, feed the physical `buffers` from the model’s upload plan for each concurrently
resident model. List a shared physical allocation once. Give every shard its packed `byteLength`,
including any padding or generated weights, and `maximumBindingBytes` when the model binds subranges.
Both sizes must be multiples of four bytes. Omit `maximumBindingBytes` for a whole-buffer binding.
For instance, a model’s float32 `bufferLengths` become byte lengths
after multiplication by four. A single file can require several allocations, and a packed shard
can exceed `maxStorageBufferBindingSize` when every bound range fits. The optional resident
budget applies to the sum of planned weight allocations. Activations, driver overhead and
available VRAM are outside this estimate. [WebGPU limits](https://gpuweb.github.io/gpuweb/#limits)

Run the preview from the repository root with `node_modules/.bin/vite examples/perception/shared/weights`.
Its initial preflight uses stub allocations and fixed limits. A caller can optionally verify and
inspect a checkpoint using the form. Run the mocked Node specs with
`node_modules/.bin/vitest run --config examples/perception/shared/weights/vitest.config.ts --project node`.
Use `--project headless` for the native Cache Storage and OPFS smoke tests in Chromium.
