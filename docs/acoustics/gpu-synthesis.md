---
title: GPU synthesis
description: Render scheduled physical instrument excitations on the GPU, block by block, with CPU twins and a CPU fallback.
---

<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
-->

# GPU synthesis

Import from `@luma-contributors/acoustics/gpu-synthesis`. The family renders the linear and
contact-driven ringing of many instrument elements on the GPU in fixed blocks (512 frames at
48 kHz by default). Each element's output is dry radiated pressure in Pa at 1 m, ready for an
application's spatializer and convolvers. Every GPU bank has a CPU twin with the same float32
algorithm, and the twins are checked against the physical-synthesis voices and analytic results.

The engine renders ahead of the audio clock. A GPU block takes tens of milliseconds to become
audible, so use it for scheduled playback with lookahead. Live, latency-sensitive excitation and
continuous exciters (bow, breath) stay on the CPU voices in `physical-synthesis`.

The family ships no audio transport and no AudioWorklet. The application owns the output ring
and spatialization. The engine is Worker-safe (no DOM) and uses a caller-supplied luma.gl
`Device`.

## Choose an API

| Task | API |
| --- | --- |
| Render a whole scene of elements block by block | `GPUSynthesisEngine`, or `CPUSynthesisEngine` with the same props and output |
| Ring modal bodies (bars, bells, plates, instrument bodies) with Hertz mallet contact | `GPUModalBank`, twin `ModalBankTwin`, sizes from `getModalBankLayout` |
| Vibrate stiff, lossy strings and output bridge force | `GPUStiffStringBank`, twin `StiffStringBankTwin` |
| Vibrate square or circular membranes and output radiated pressure | `GPUMembraneBank`, twin `MembraneBankTwin` |
| Convolve many inputs to many outputs (room or ambisonic responses) | `GPUMimoConvolver`, `createGPUMimoConvolver`, `createCPUMimoConvolver` |
| Pack excitations for a bank directly | `createExcitationRecords`, `writeExcitationRecord`, `EXCITATION_RECORD` |

## Engine

```ts
import {GPUSynthesisEngine, CPUSynthesisEngine} from '@luma-contributors/acoustics/gpu-synthesis';

const props = {
  device, // luma.gl Device owned by the caller, for example in a dedicated Worker
  elements: [
    {id: 'bar-c4', kind: 'modal', model: marimbaModel, mallet: MALLETS['rubber-hard']},
    {id: 'harp-body', kind: 'modal', model: soundboardModel, driveVertex: bridgeVertex},
    {id: 'harp-a3', kind: 'string', bodyId: 'harp-body', ...harpStringProperties},
    {id: 'drum', kind: 'membrane', length: 0.6, tensionPerLength: 3500, arealDensity: 0.26, boundary: 'circle'}
  ],
  maximumBlocksInFlight: 3
} as const;

const engine = new GPUSynthesisEngine(props);
engine.schedule('bar-c4', contactFrame, {time: 0, kind: 'strike', position: [0, 0, 0], velocity: 2, vertexIndex: 17});
const block = await engine.renderBlock();
// block.samples: Float32Array, emitter-major [emitter × blockFrames + frame], Pa at 1 m.
engine.releaseBlock(block);
```

- **Emitters.** `engine.emitterIds` lists modal elements in input order, then membranes. A string
  is not an emitter: its bridge force drives the point-force input of its `bodyId` modal body,
  and the body radiates. The coupling is one-way: the body does not load the string.
- **Scheduling.** Frames are absolute engine frames, treated as wrapping signed 32-bit counters.
  `getFrameForTime(seconds, anchor)` converts audio-clock seconds. An onset in a block that is
  already submitted is played at the next block or dropped (`lateExcitationPolicy`), and counted.
  Onsets beyond the per-block record capacity are deferred to the next block and counted. Bow and
  breath events are rejected with a reason.
- **Excitation mapping.** A modal strike or hammer uses `event.vertexIndex`, or the vertex
  nearest to `event.position`, and the impact velocity `event.velocity` (or the velocity implied
  by `event.force` under rigid Hertz theory; 1 m/s by default) for a dynamic contact. String and
  membrane strikes and plucks are prescribed pulses with peak `event.force` in N (default 1 N) over
  `event.duration` (default 1 ms for a strike, 5 ms for a pluck) at the normalized `position`. A
  string hammer with no duration uses the string's `hammer` properties and `event.velocity`.
- **Timing.** A modal strike or hammer at frame `f` sounds on frame `f` itself, as in
  `ModalResonatorBank` clips rendered by `ElementStemRenderer`. To line up with a clip
  timeline, schedule at `clipOriginFrame + round(localTime × sampleRate)`. Rendering in 512-frame
  or 4096-frame blocks gives identical output.
- **Radiation law.** `radiationLaw: 'acceleration'` on a modal element (and on
  `ModalResonatorBank`) radiates each mode as `weight × q̈ / ω_mode` instead of `weight × q̇`. The
  level at resonance is the same; forced motion below a mode's frequency, such as the bar being pushed
  during a long mallet contact, radiates `f / f_mode` as strongly, as a compact source does. The tube
  resonator's mouth pressure follows the same law. The default, `'velocity'`, is unchanged.
- **Two-way tube coupling.** `tubeResonator.twoWayCoupling: true` (default off) solves bar mode 1 and
  the quarter-wave tube as coupled oscillators with an exact held-force step, on the CPU and the GPU. The
  tube then takes energy from the bar through its mouth radiation and wall losses, which set its
  bandwidth from physics unless `qualityFactor` is given. `compensatePitch` (default on) retunes the bar so
  the bar-like coupled mode stays at the target. `ModalResonatorBank.getTubeEnergy()` reports the energy
  and loss powers. With a loss factor of 0.004, f0 T60 drops from 3.34 s to 2.87 s at E3 and from
  0.41 s to 0.408 s at E6 (Rossing measured about 1.5 s and 0.4 s).
- **Channels.** `outputChannels` maps element ids to output channels, and `channelCount` sets the
  channel count. Elements that share a channel are summed on the GPU in ascending emitter order,
  in the same submission. Blocks and `getOutputBuffer()` are then channel-major
  `[channel × blockFrames]`. Without a map, channel `i` is emitter `i`. A string sounds through
  its body's channel and cannot be mapped itself.
- **Backends.** `backend: 'external'` on an element keeps it in the scene description but out of
  the simulation, for example while an application plays a pre-rendered clip for it.
  `externalElementIds` lists such elements, and scheduling one returns
  `{status: 'rejected', reason: 'external-element'}`.
- **Blocks in flight.** Up to `maximumBlocksInFlight` `renderBlock` promises may be pending; they
  resolve in order. With `readback: false`, `getOutputBuffer()` returns the GPU output buffer for
  a same-queue consumer such as `GPUMimoConvolver`, with no CPU copy.
- **Readback without detaching.** `renderBlockInto(target)` copies a block into a caller-owned
  `Float32Array`, which may be backed by a `SharedArrayBuffer`, with one `set()` from the mapped
  staging range. WebGPU detaches the mapped `ArrayBuffer` at unmap, only in the isolate that
  maps it. The target is never detached. `MappedReadbackRing` is the shared helper, also used by
  `createGPUMimoConvolver`. In headless Chromium 151, per-element loops over a shared
  `Float32Array` ran about 2.1× slower in a worker after a WebGPU map and unmap. Loops over
  ordinary typed arrays were unchanged, as were loops after a plain transfer
  (`array-buffer-detach-benchmark.spec.ts`). Keep hot per-element loops over shared memory out
  of the isolate that maps, or move data there with bulk `set()`.
- **Visual state.** `getVisualStateBuffers()` returns the live GPU buffers and their layouts. Bind
  them in render passes; nothing is read back.
  - Modal: for each `layout.elements[i]`, `modeCount` interleaved `(q, q̇)` pairs start at
    `stateOffset`, in the model's mode order and normalization. Mesh displacement at a vertex is
    `Σ q × modeShapes[vertex × modeCount + mode]` over `modeIndices`. Mallet slots
    (`MODAL_CONTACT_STATE`) start at `contactOffset`.
  - String: the current displacement plane, then the previous plane, each `stateStride` floats in
    metres from the bridge (node 0) to the nut. Hammer slots follow.
  - Membrane: the current displacement, then the previous, each a row-major
    `gridSize × gridSize` interior grid in metres.

  The buffers hold the state at the end of the last submitted block, `getVisualStateFrame()`. That
  can be up to `maximumBlocksInFlight` blocks ahead of the block being heard, plus the
  application's output latency. Compare it with the playback engine frame using
  `(visualFrame - playbackFrame) | 0`. To show the exact heard state, copy the state buffers into
  a small ring of snapshot buffers on the GPU after each `renderBlock`, tagged with
  `getVisualStateFrame()`. Then draw the newest snapshot whose frame is at or before playback, or
  interpolate between two snapshots.
- **Contact timeline.** With `interactionTimeline: true`, `getInteractionTimeline()` describes the
  last completed block. Each element has contact observations (`start`, `peak`, `release`,
  `snapshot`, with frame, exciter kind, position, normal force, penetration and exciter velocity)
  and one block-end `InteractionStateStream` frame in the `physical-synthesis` interaction-state
  layout. Onset frames are exact, from the schedule. Contact state is sampled at block ends, so a
  contact shorter than a block may show only its onset and retained peak force.
- **Budget.** `getStats()` reports GPU time per block (timestamp queries when the device has
  `timestamp-query`, otherwise submit-to-completion time), p50/p95/p99, and `budgetState`. The
  state becomes `'over'` after `budgetHysteresisBlocks` consecutive blocks above
  `gpuBudgetMilliseconds` (default half the block duration).
- **Warm-up.** `await engine.ready` waits for pipeline creation. `await engine.warmUp()` runs one
  silent GPU block with scratch state, excitation and output buffers, leaving the live score, frame,
  timeline, visual state and budget intact. Await it before rendering. Calls share one warm-up, and a
  first call with blocks in flight rejects. The CPU is ready immediately and warm-up does no work.
  `getStats()` reports `pipelineCreateMs` (zero on CPU) and `firstBlockMs` (GPU submit to completion
  for warm-up or the first real block, and CPU render time for the first real block). A timing is
  `undefined` until measured.
- **Fallback.** `exportState()` captures motion, contacts and pending excitations at the next block
  boundary. `importState()` on a `CPUSynthesisEngine` with the same props continues the same
  signal. The CPU engine is much slower: it suits small scenes, Node rendering and tests.

## Banks

All banks advance a whole block in one compute dispatch, read packed excitation records
(`EXCITATION_RECORD`), and update caller-owned state buffers in place.

### Modal bank

Each element is a `ModalModel` with physical radiation weights (see the
[package overview](./README.md#shared-modal-data)). Each mode advances on (q, q̇) with the exact
held-force propagator of `ModalResonatorBank`, one GPU thread per mode and one workgroup per
element. Pressure is `outputGain × Σ wᵢ q̇ᵢ`, reduced in workgroup tiles, so no per-mode scratch
buffer exists. Modes at or above 0.45 × sample rate are dropped, as in the CPU voice.

A strike or hammer record with zero duration starts a dynamic Hertz contact. The mallet's mass,
radius and elastic constants, the element's material and the impact velocity determine the force.
The kernel solves the contact inside the block with the CPU voice's midpoint scheme and substeps.
Up to four contacts per element persist across block boundaries. A positive duration gives a
prescribed half-sine pulse instead. An optional element-major `drivingForces` input applies a
held point force in N at the element's drive vertex.

### Stiff string bank

The explicit finite-difference scheme for u_tt = c² u_xx − κ² u_xxxx − 2σ₀ u_t + 2σ₁ u_txx with
simply supported ends. Inputs are physical: length, tension, linear density, Young's modulus,
and either core diameter or second moment of area. Loss follows the `string-physics` decay model
b₁ + b₃ f². The default grid is the finest spacing allowed by the stability bound. The output is
the bridge force in N at x = 0. Route it into a modal body to radiate. Strikes use half-sine pulses
and plucks a linear ramp and release, both with a raised-cosine spatial profile. A hammer record
with zero duration starts a power-law hammer contact (mass, stiffness, exponent) that persists
across blocks.

### Membrane bank

A five-point leapfrog for u_tt = c² ∇²u − 2σ₀ u_t (+ 2σ₁ ∇²u_t), with c² = tension per length ÷
areal density and fixed edges, on a square or an inscribed circular (staircase) grid. Pressure at
1 m is the baffled compact-source estimate ρ₀/(2π) × dU/dt, where U is the volume velocity, valid
while the head is small compared with the wavelength. The membrane omits air loading and the
kettle, so its overtone ratios are those of a membrane in vacuum (roadmap ACO-18). Grids of 64²
and 96² run as a single workgroup per membrane.

## GPU MIMO convolver

`GPUMimoConvolver` is uniformly partitioned overlap-save convolution on `GPUFFT1D` with partition
size equal to the block. It keeps a frequency-domain delay line per input and sums inputs in the
frequency domain before one inverse FFT per output. Missing routes are skipped.
`createGPUMimoConvolver(device, spec)` and `createCPUMimoConvolver(spec)` implement the
`MimoConvolver` shape `{spec, process(inputs, outputs), reset(), destroy()}`.

## Accuracy and limits

Checked in `modules/acoustics/test/gpu-synthesis` (Node specs; headless specs on Apple Metal):

| Check | Result |
| --- | --- |
| Modal twin vs `ModalResonatorBank` dynamic contact, 0.5 s | 4.9e-7 relative; contact peak, duration and momentum within 0.001 % |
| Modal GPU vs twin, 22 blocks with contacts, pulses and driving force | ≤ 2.9e-6 relative |
| Modal peaks and decay vs model | 0.003 cents, 0.25 % |
| String partials 1–5 vs discrete dispersion; fundamental vs f₀√(1+B) | < 0.005 cents; < 0.1 cents |
| String partial decay vs b₁ + b₃ f² | < 5 % |
| String bridge force, slow point load | static reaction within 1 % |
| Square membrane modes vs discrete dispersion | < 0.003 cents |
| Circular 64² membrane (0,1), (1,1) vs Bessel zeros | about 15 cents flat (staircase boundary) |
| String and membrane GPU vs twin | within 4× the twin's own float32-vs-float64 error |
| Engine GPU vs CPU, mixed scene, 3 blocks in flight; GPU-to-CPU handoff | ≤ 4e-5 of each emitter's peak |
| Convolver GPU vs direct time-domain convolution | 7e-7 of output peak |

GPU throughput (512-frame blocks, Apple laptop, headless Chromium, timestamp queries; budget
10.67 ms), from the `-benchmark` specs:

| Workload | GPU ms per block (median) |
| --- | --- |
| Modal: 1024 × 32, 256 × 128, 64 × 512 modes | 3.9, 1.2, 1.2 |
| Strings, 100 points: 256 / 1024 | 0.8 / 2.8 |
| Membranes 64²: 1 / 16 / 64; 96²: 16 | 1.5 / 1.9 / 7.9; 3.9 |
| Engine: 256 strings + 64 bodies + 64² membrane + 128 × 128 modes | 4.8 |
| Convolver, 2 s responses to 2 outputs: 16 / 32 / 64 inputs | 0.7 / 1.1 / 2.2 |

Limits: one-way string-to-body coupling; no air loading or kettle on the membrane; bow and reed
excitation on the CPU only; one workgroup per modal element wastes lanes for elements with few
modes. The GPU queue is shared with rendering: cap render GPU time per frame so audio blocks are
not delayed.

### Harp against waveguide clips

Measured at MIDI 43 against `WaveguideString` + `ModalBodyCoupling` on the same flat-plate body, with
`pluckModel: 'released'` and `radiationLaw: 'acceleration'` on both sides (3 s window):

- Onset within 2 frames. Octave bands from 125 Hz to 8 kHz agree within 3 dB, except 1 kHz, where the
  GPU is about +5.5 dB (one-way string-to-body coupling against the clip's two-way coupling, and
  finite-difference against waveguide dispersion). Two-way coupling on the GPU is the fix.
- The 31.5 Hz band is about +20 dB above the clip and 40 dB below the f₀ band. This is a known
  limitation of the waveguide clip, not of the GPU string: the finite-difference bridge force
  includes the string's static preload T·∂u/∂x, so a deflected string pulls on the bridge and
  unloads it after release. The waveguide couples to the body only through travelling-wave
  velocity (F = Z(2v_in − v_b)) and omits that preload.
- The default ramp pluck (`pluckModel: 'ramp'`, `pluckTiming: 'onset'`) pushes for 5 ms after the
  event, so the release transient lands about 240 frames late. Use `pluckModel: 'released'` (static
  deflection at the event frame, as the clip does) or `pluckTiming: 'release'` (the push ends on the
  event frame).
