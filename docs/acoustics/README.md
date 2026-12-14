---
title: Acoustics
description: Analyze audio, compute resonant modes, simulate waves and rooms, and render physically modeled instruments.
---

<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
-->

# Acoustics

`@luma-contributors/acoustics` is a private alpha workspace package for acoustic analysis,
physical instrument synthesis, and animation. Geometry and material properties determine how
an instrument vibrates. Where the voice exposes modal coordinates, the same motion can drive
an audio signal and deform a mesh.

The package root re-exports the seven families. Use their subpaths to import the APIs for a task.

| Family | Use it to |
| --- | --- |
| [Signal processing](./signal-processing.md) | Analyze spectra, estimate pitch, filter and convolve audio, or read and write WAV. |
| [Modal analysis](./modal-analysis.md) | Compute natural frequencies, damping, and mode shapes for strings, bars, membranes, plates, and finite-element models. |
| [Wave simulation](./wave-simulation.md) | Advance a one- or two-dimensional wave field on the CPU or GPU. |
| [Room acoustics](./room-acoustics.md) | Render a shoebox room impulse response and estimate or measure reverberation and clarity. |
| [Physical synthesis](./physical-synthesis.md) | Excite instrument voices, render audio and modal frames, or load an AudioWorklet. |
| [Performance](./performance.md) | Parse MIDI or author a score, schedule physical actions, and plan render-ahead chunks. |
| [GPU synthesis](./gpu-synthesis.md) | Render scheduled strings, membranes and modal bodies on the GPU in blocks, with CPU twins and a GPU multichannel convolver. |

## Shared modal data

`ModalModel`, exported by `@luma-contributors/acoustics/modal-analysis`, describes the structural
resonances of one object. Each mode uses the same index across the following arrays.

| Field | Layout and units |
| --- | --- |
| `frequencies` | One frequency in Hz per mode, in ascending order. |
| `dampingRatios` | One dimensionless damping ratio per mode. Together with frequency, it sets the decay envelope. |
| `vertexPositions` | Packed `xyz` coordinates in metres. |
| `modeShapes` | A vertex × mode table indexed by `vertex * modeCount + mode`. Each value is displacement along the vertex's direction or normal. |
| `radiationWeights` | Far-field pressure amplitude per unit modal velocity, typically at 1 m. For mass-normalized modes, the units are Pa/(kg¹ᐟ²·m/s). |
| `radiationWeightUnits` | Defaults to `'pascal-per-modal-velocity'`. Factory models can supply `'relative-pascal-per-modal-velocity'`, whose first radiating weight is 1. Pinned strings supply `'newton-per-modal-displacement'` for bridge force. |
| `relativeRadiationOutputGain` | Optional playback scale for a relative pressure model. Shipped factories use it to retain the fundamental output level. |

Mode shapes are mass-normalized unless the model supplies `modalMasses` in kilograms. For
mass-normalized shapes, the components have units of kg⁻¹ᐟ². A model may supply packed
`displacementDirections` or, for a solid, full `modeShapeVectors` with three components for
each vertex and mode.

At time `t`, the voice's modal coordinate for each mode is `q(t)`. A modal synthesizer sums
`radiationWeights[mode] * dq/dt` across modes. To animate the mesh,
sum `q(t) * modeShapes[vertex * modeCount + mode]` across modes at each vertex, then move along
its displacement direction. With vector shapes, sum each displacement component directly.

```ts
import {createStringModalModel} from '@luma-contributors/acoustics/modal-analysis';

const model = createStringModalModel({
  length: 0.65,
  tension: 60,
  linearDensity: 0.006,
  modeCount: 3
});
const vertex = Math.floor(model.vertexCount / 2);
const firstModeShape = model.modeShapes[vertex * model.modeCount];
const firstFrequency = model.frequencies[0];
```

## Combining families

- For a playable radiating surface, pass a pressure-weighted modal model to a
  `ModalResonatorBank` or use a factory that builds both the model and voice. Pinned string
  weights require a mechanical bridge and a radiating body to produce pressure.
- For a scored performance, schedule note actions, render stems and modal frames, then use the
  playback clock to select the animation frame. The renderer and scheduler use seconds for their
  respective timelines. Use an explicit clock origin when connecting them.
- For room playback, convolve a dry recording with the rendered impulse response. Use signal
  processing to examine the resulting spectra and measure room metrics from the impulse response.
- For wave-field visualization, step the field separately from audio-rate synthesis. Use the
  modal or waveguide audio renderer for the instrument signal.

## Dependency direction

The family order runs from signal processing through modal analysis to wave simulation, room
acoustics, and physical synthesis, and from physical synthesis to performance and GPU synthesis. Lower-level
utilities are available to the later families. The acoustics package depends on
`@luma-contributors/analysis` and uses published luma.gl entry points for GPU execution.

The [Computational Orchestra design brief](https://github.com/visgl/luma-contributors/blob/master/dev-docs/computational-orchestra.md)
describes the shared model, audio-clock architecture, and intended use of each family.
