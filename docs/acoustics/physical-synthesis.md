---
title: Physical synthesis
description: Excite physically modeled instruments and render their audio samples and modal animation frames.
---

<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
-->

# Physical synthesis

Import from `@luma-contributors/acoustics/physical-synthesis`. This family turns timed
plucks, strikes, bowing, hammer hits, and breath into audio. Instrument factories select
physical dimensions or tension for a target MIDI pitch. Use the model builders directly
when you already know the dimensions and material.

## Choose an API

| Task | API |
| --- | --- |
| Create percussion voices | `createMarimbaBar`, `createTimpani`, and `createTubularBell` return both a voice and a structural model. `ModalResonatorBank` accepts a custom model. |
| Create plucked or bowed voices | `createHarpString`, `createViolinString`, and `createCelloString`. Lower-level voices include `WaveguideString`, `ExtendedKarplusStrong`, and `BowedString`. |
| Create piano and wind voices | `createPianoNote`, `createClarinet`, and `createFlute`, with lower-level `PianoString`, `ClarinetVoice`, and `FluteVoice`. |
| Render one voice | `renderOffline` for mono samples, `renderOfflineWithModalFrames` for samples and modal coordinates, or `ChunkedRenderer` to carry state across sequential chunks. |
| Recreate a voice off the main thread | `createInstrumentVoice` takes a serializable `InstrumentDescriptor`. The AudioWorklet uses the same descriptors. |

```ts
import {
  createMarimbaBar,
  renderOfflineWithModalFrames
} from '@luma-contributors/acoustics/physical-synthesis';

const sampleRate = 48000;
const instrument = createMarimbaBar(60, 'wood-rosewood', {sampleRate, tuning: 'undercut'});
const rendered = renderOfflineWithModalFrames(
  instrument.voice,
  [{time: 0.01, kind: 'strike', position: 0.2, velocity: 2}],
  1.2,
  sampleRate,
  {framePeriodFrames: 128}
);
```

Excitation times and durations are seconds. A position is a fraction along the instrument
or a mesh point in metres. Forces are in newtons, velocities in m/s, and breath pressure in Pa.
Audio samples carry the voice's output gain. Use the modal frames with the corresponding
[mode shapes](./README.md#shared-modal-data) and match the times to the playback clock.

## Coupled surface and opening velocities

`createCoupledSurfaceVelocitySampler` and `captureCoupledSurfaceVelocities` append one
sample per radiating `open-end` boundary triangle after the selected structural samples.
The sample carries the triangle centroid, outward unit normal, area, and mean normal
velocity from the cavity's inertive boundary condition. Area times velocity is signed
volume flow in m³/s, positive into the exterior fluid.

Use `includeOpenings: false` for a structural-only capture. With `radiatingOnly: true`,
`radiatingSurfaces` selects the structural faces and all radiating openings are included
by default. `partIndices` selects structural parts. Opening samples have zero entries in
the sampler's structural displacement output. An older acoustic model with centroid-only
opening geometry yields one sample per opening when assembled into a new coupled system.
Transferable coupled systems built before this readout was added require reassembly to
capture opening flow.

Pass a capture through `adaptCoupledSurfaceVelocitySource` to drive a 3D pressure grid.
[Driving a 3D grid from a coupled voice](./wave-simulation.md#driving-a-3d-grid-from-a-coupled-voice)

## Percussion models

A modal resonator bank advances damped oscillators at the model's frequencies. It projects
a strike onto the mode shapes at the contact point and mixes modal velocities using
pressure per modal velocity. The bank and percussion factories default to
`contactModel: 'dynamic'`. The dynamic Hertz solver follows the mallet and target during
contact, so successive strikes can transfer different momentum to a vibrating target.
An explicit velocity takes precedence over force. A force-only event specifies the
equivalent rigid-target Hertz peak. Use `contactModel: 'half-sine'` for prescribed force
and duration or a faster contact calculation.

For a velocity-driven half-sine pulse, `computeHertzianContact` sets the impulse to
twice the reduced mass times the approach speed. The bank approximates local target
inertance by summing φ² divided by modal mass at the strike point over the rendered
modes. Mass-normalized shapes have unit modal mass. This approximation treats the
retained modes as a freely moving mass during contact. Standalone contact calculations
default to a rigid target and accept `effectiveTargetMass` in kilograms.
`halfSinePeakForce` is the peak used by `computeContactForce`. `peakForce` gives the
nonlinear Hertz peak.

Percussion factories use relative pressure weights with the first radiating mode as
the reference. Bar models use spherical RMS pressure from Lamb's two-sided strip dipole.
The timpani model uses a listener 45° off the head's normal in the cosine antinode plane.

- **Marimba.** `createMarimbaBar` defaults to `tuning: 'undercut'`, a quartic undercut
  designed for the first three bending partials at 1:4:10. The default
  `beamTheory: 'timoshenko'` accounts for shear and rotary inertia. The MIDI factory
  solves length, cut depth, and cut chord for each key on 20 mm thick stock whose width is
  graduated by note (since 2026-12-08): `computeMarimbaBarWidth(note)` =
  0.0283 + 0.0426·exp(−(note − 36)/48.5) m, a fit (1.4 mm RMS) to the per-note widths of a
  commercial five-octave rosewood marimba tabulated by La Favre (lafavre.us/marimba-bars.htm),
  71 mm at C2 to 41 mm at C7. An explicit `{lengthMeters}` bar keeps 55 mm stock.
  It returns the resulting dimensions in `barGeometry`.
  Select `beamTheory: 'euler-bernoulli'` for the scaled undercut.
  Set `tuning: 'uniform'` for a constant section.
  `createUndercutBarModel` and `createFreeFreeBarModel` also accept a beam theory
  with explicit dimensions. The default `stripCrossSection: 'lamb-strip'` retains acoustic
  phase across the width. Set `'axial-line'` for the compact cross-section model.
  The optional resonator tube is a quarter-wave resonance whose inner diameter equals the bar
  width, as on La Favre's built resonators (inner diameter / width 0.95–1.16). This replaces the
  earlier min(25 mm, ka = 0.15) radius; ka reaches about 0.42 at C6, inside the low-ka end
  correction and radiation resistance, and about 0.78 at C7, beyond it.
- **Timpani.** `createTimpaniModel` computes fixed-rim Bessel modes and uses the mode-specific
  `computeBaffledMembraneAddedMass` for both faces. The underlying membrane helper exposes
  the one-face model as `airLoading: {model: 'baffled-mode'}`. The timpani omits angular sine
  partners and approximates the air as incompressible with independent modal loading. The
  kettle cavity and coupled membrane–air dynamics are outside this model. The tuning solver
  sets the head tension in N/m using the `(1,1)` strike-note mode.
- **Tubular bell.** `createTubularBellModel` models lateral bending of a free-free hollow
  tube. The default `'transverse-dipole'` uses spherical RMS pressure with the rigid-cylinder
  response at finite acoustic radius. Select `'line-volume'` for the legacy two off-normal
  projections. `solveTubularBellLength` solves the length for the chosen pitch.

## String and wind models

A digital waveguide models travelling waves as delays and filters. Plucked strings add loss
and dispersion, and bowed strings use nonlinear stick–slip friction. The piano voice applies
nonlinear hammer contact to a stiff string and couples the string to a soundboard model.
Piano soundboards and the violin equivalent plate default to relative compact monopole pressure.
The harp soundboard defaults to spherical RMS pressure from a boxed simple-source plate
and uses compact monopole and dipole terms for radiation damping. Select `'compact-monopole'`
for the legacy harp pressure.
An explicit `ModalBodyCoupling.volumeVelocityWeights` array supplies signed shape integrals.
The coupling converts them to pressure at 1 m. Read the result from `radiatedPressure`.
`radiatedVolumeVelocity` is a compatibility alias for the pressure result.
The clarinet combines a nonlinear reed with a cylindrical bore and the flute uses a jet
interacting with the bore. The bore rails carry a round-trip delay of twice the physical
length divided by the sound speed, with compensation for the phase of the digital
loss and fractional-delay filters. The reflection allpass adds the inertance of each
unflanged opening. The flute defaults to an unflanged embouchure and accepts
`embouchureEndCorrection` in metres for a chimney or lip-plate geometry. Use
`FLUTE_EMBOUCHURE_END_CORRECTION` (15 mm) for the former embouchure length.
Real reeds add a compliance that can lower playing pitch. The quasi-static reed
models the pressure-dependent opening and flow. The clarinet defaults to 1.4 times
its estimated onset pressure to limit active pitch pull. Set the breath event's
`pressure` in pascals for a different playing dynamic.
[Clarinet playing parameters](https://www.phys.unsw.edu.au/jw/reprints/PlayingParameters.pdf#page=4)

The plucked-string waveguide fits dispersion to every partial below 5 kHz,
45% of the sample rate, and the frequency where bending accounts for one fifth
of the string's restoring force. This last limit keeps the compact allpass fit useful
on bass strings with many bending-dominated partials. The fit weights partials
by A-weighted hearing sensitivity and the string's round-trip loss. The first
partial anchors the tuning.

## Reference checks

- The uniform marimba's second and third bending ratios are within 0.1% of 2.756 and
  5.404 relative to the fundamental. For the tested undercut notes, the rendered
  fundamental is within 5 cents of target and the next two ratios are within 1% of 4
  and 10. The timpani case prints `(2,1)/(1,1)` and `(3,1)/(1,1)` ratios of about
  1.467 and 1.917. Both are closer to the cited measurements of about 1.50 and 1.98
  than the plane-wave baseline.
  [percussion-instruments.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/physical-synthesis/percussion-instruments.node.spec.ts)
- The waveguide string cases check the ideal tension law within 0.5% and compare
  the first 15 stiff-string partials with Fletcher's continuum dispersion law for
  220 Hz and 300 Hz strings. The piano cases compare 10 rendered partials at A0, C4 and C7
  within 2 cents of a grid-refined finite-difference string with the same dimensions,
  tension, linear density and bending stiffness. The C7 test raises the render cap
  and sample rate to include its highest test partials.
  [waveguide-string.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/physical-synthesis/waveguide-string.node.spec.ts),
  [piano-string.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/physical-synthesis/piano-string.node.spec.ts)
- The wind cases compare sounding pitch within 5 cents of the first acoustic FEM
  resonance of closed–open and open–open cylinders with unflanged radiation.
  [wind-bore-reference.node.spec.ts](https://github.com/visgl/luma-contributors/blob/master/modules/acoustics/test/physical-synthesis/wind-bore-reference.node.spec.ts)

## Render ahead or use an AudioWorklet

Tier A renders stems and modal frames ahead of playback, typically in workers. The
application owns buffering, playback, and synchronization. Render stateful chunks in order
for a continuous voice. This route can use decoded stems for positional playback in luma.gl.

For live control, bundle the exported
`@luma-contributors/acoustics/physical-synthesis/worklet` entry as an AudioWorklet module.
The module registers the processor in the worklet scope. In a Vite app with the package
built and the Vite client types enabled, load it on the application's audio context.

```ts
/// <reference types="vite/client" />
import {PHYSICAL_SYNTHESIS_PROCESSOR_NAME} from '@luma-contributors/acoustics/physical-synthesis';
import workletUrl from '@luma-contributors/acoustics/physical-synthesis/worklet?worker&url';

async function createSynthesisNode(audioContext: AudioContext): Promise<AudioWorkletNode> {
  await audioContext.audioWorklet.addModule(workletUrl);
  return new AudioWorkletNode(audioContext, PHYSICAL_SYNTHESIS_PROCESSOR_NAME, {
    outputChannelCount: [2],
    processorOptions: {modalFrameTransport: 'transfer'}
  });
}
```

Send `PhysicalSynthesisProcessorRequest` messages through the node's port to create voices
and schedule excitations on the context clock. Read `PhysicalSynthesisProcessorResponse`
messages for modal frames and errors. The application connects the worklet node to its
audio destination.

By default, the worklet soft-limits the summed samples to ±1 with no lookahead and
passes samples through at magnitudes up to 0.8. Use `processorOptions.outputLimiter: false`
to bypass the ceiling. Voice output carries model-dependent levels. Set each
`create-voice` gain with headroom for simultaneous notes. For example, allocate
0.2 of the linear mix to each of four voices and divide that budget by the measured
peak at the intended excitation. A voice peaking at 2.7 would then use gain 0.074.
Offline renders retain the voice's output levels.

Opt into recyclable modal frames with `processorOptions.modalFrameTransport: 'transfer'`.
The processor transfers one of three buffers per voice. Consume the amplitudes
before returning the buffer, or copy them if the application needs to retain them.
The processor skips modal frames while all three buffers are in flight and resumes
on the next scheduled frame once a buffer is returned. The default `'clone'` preserves
the modal message protocol for existing clients.

```ts
node.port.addEventListener('message', ({data}) => {
  if (data.type === 'modal-amplitudes' && data.bufferId !== undefined) {
    consumeModalFrame(data.voiceId, data.time, data.amplitudes);
    const buffer = data.amplitudes.buffer;
    node.port.postMessage(
      {
        type: 'return-modal-buffer',
        voiceId: data.voiceId,
        bufferId: data.bufferId,
        amplitudes: data.amplitudes
      },
      [buffer]
    );
  }
});
node.port.start();
```
