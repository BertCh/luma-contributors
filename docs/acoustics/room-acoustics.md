---
title: Room acoustics
description: Model a rectangular room impulse response and measure reverberation, clarity, and definition.
---

<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
-->

# Room acoustics

Import from `@luma-contributors/acoustics/room-acoustics`. Use this family to render the
response from a source to a listener inside a rectangular room. You can convolve the
response with a dry recording or inspect its decay directly.

## Choose an API

| Task | API |
| --- | --- |
| Describe surfaces and geometry | `RoomGeometry`, `SurfaceMaterial`, `ROOM_SURFACE_MATERIALS`, and `ROOM_PRESETS`. |
| Render an impulse response | `computeImpulseResponse` renders specular paths and a diffuse tail. `computeHybridImpulseResponse` adds a 3D wave solution in the low band. `computeImageSources` exposes individual image positions, delays, orders, and band gains. |
| Compute atmospheric attenuation | `computeAirAbsorption(frequency, {temperature, relativeHumidity, pressure})` returns ISO 9613-1 attenuation in dB/km. Supply hertz, °C, percent (0–100), and kPa. Defaults are 20 °C, 50% RH, and 101.325 kPa. |
| Estimate reverberation from the room | `estimateReverberationTime` supports Sabine and Eyring. Use `getMeanAbsorption`, `getRoomVolume`, `getRoomSurfaceArea`, and `getMixingTime` to inspect the geometry and materials. |
| Measure reverberation from samples | `computeSchroederDecay`, `measureReverberationTime`, and `computeRoomAcousticMetrics`. |
| Isolate octave bands | `filterOctaveBand`, `splitOctaveBands`, and `OCTAVE_BAND_CENTER_FREQUENCIES` are defined in [signal processing](./signal-processing.md) and re-exported here. |

```ts
import {
  computeImpulseResponse,
  computeRoomAcousticMetrics,
  ROOM_PRESETS
} from '@luma-contributors/acoustics/room-acoustics';

const sampleRate = 48000;
const preset = ROOM_PRESETS.studio;
const response = computeImpulseResponse({
  room: preset.room,
  sourcePosition: preset.sourcePosition,
  listenerPosition: preset.listenerPosition,
  sampleRate,
  channelCount: 1
});
const metrics = computeRoomAcousticMetrics(response.channels[0], sampleRate);
```

## Propagation and decay

Specify the room dimensions and source and receiver positions in metres. The axes
are width, depth, and height. For each specular reflection, the solver mirrors the
source across the relevant walls. The straight-line distance from an image source
to a receiver gives its arrival time after division by sound speed in m/s. Pressure
falls with distance and with each reflection. An energy absorption fraction
`absorption` gives a reflection amplitude factor of `sqrt(1 - absorption)`.
Wall losses and optional air losses are evaluated in octave bands.

Surface absorption and scattering are dimensionless energy fractions. The renderer
uses scattering to transfer energy from specular paths to a diffuse tail. It fades
from the early response to a seeded diffuse field with power-complementary bands.
The absolute tail power comes from the image arrival density and geometric spreading.
The combined response matches power across a short reflected-energy window after the
direct sound, then settles to the model's diffuse level. `renderSharedLateTail`
retains room-only timing and level so its output can be reused across source stems.

The hybrid response deconvolves a zero-mean monopole and rolls off the finite recording's
residual DC below the 63 Hz octave. Its real, frequency-independent wall admittance comes
from the 125 Hz random-incidence absorption by default. Use `admittanceBandIndex` for a
different design band or `wallAbsorption: 'normal-incidence'` for normal-incidence data.
Frequency-dependent wall losses in the wave solver require an impedance boundary with memory.

Sabine estimates the time for a 60 dB decay from room volume divided by equivalent
absorption area. Eyring uses a logarithmic correction for the fraction of energy
lost at each reflection. Schroeder decay integrates squared pressure backwards.
`computeRoomAcousticMetrics` fits the broadband and Butterworth octave decay curves to give
RT60 and early decay time in seconds, clarity C80 in dB, and definition D50 as a
fraction. C80 compares energy before and after 80 ms, and D50 gives the fraction
arriving in the first 50 ms. Those windows are measured from the detected arrival.

## Reference checks

- Delay for the direct path is within `1e-12` seconds of distance divided by sound
  speed, and the first-order wall gains in the reference room are within `1e-12`
  of the analytic amplitude factors.
  [image-source-method.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/room-acoustics/image-source-method.node.spec.ts)
- Direct Sabine and Eyring estimates match their equations within `1e-12` seconds
  on the reference geometry. The diffuse tail uses Eyring to set its decay. The
  specular decay check uses angular quadrature of the wall-hit distribution.
  [reverberation-time.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/room-acoustics/reverberation-time.node.spec.ts),
  [impulse-response-decay.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/room-acoustics/impulse-response-decay.node.spec.ts)
- A synthetic exponential response gives RT60 and early decay time within 5% of
  the reference, C80 within 0.3 dB, and D50 within 0.03.
  [room-acoustic-metrics.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/room-acoustics/room-acoustic-metrics.node.spec.ts)

## Modeling limits

The solver assumes flat walls in a shoebox. It approximates scattering and
late reverberation statistically. The specular image-source path omits diffraction
and detailed source and receiver directivity. The hybrid adds room modes through FDTD
below the crossover. At low frequency, individual modes can make decay in a small
specular box differ from diffuse Sabine and Eyring estimates. Stereo uses two receiver points separated by
`earSpacing` in metres, rotated with `listenerAzimuth` in radians.

`maximumReflectionOrder: 0` keeps just the direct image. Set
`lateReverberation: false` if you also want to omit the diffuse tail. The
automatic order is derived from the mixing and crossfade times and capped by
`MAXIMUM_DEFAULT_REFLECTION_ORDER` (40). An explicit order may exceed that cap,
but must be a nonnegative safe integer. Enumeration grows quickly with order,
and it drops paths beyond the response duration. Measure a response long
enough for the decay ranges of interest. A missing fit yields `NaN` in the
corresponding room metric.
