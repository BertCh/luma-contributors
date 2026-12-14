# Runtime sources and room responses on `AudioController`

Status: draft, not filed. Target: `@luma.gl/engine` 10.0.x (`AudioController`,
`AudioReverbBus`). Additive and backwards compatible; no schema change.

## Problem

`AudioController` binds audio assets, sources and emitters when it is constructed. In 10.0.x:

- `initialize()` fetches and decodes the referenced `audio[]` entries once and memoizes the
  promise. The decoded-buffer map and emitter bindings are private.
- Emitter panners, air-absorption filters and gains are private. Sources must be decoded
  clips or authored oscillators.
- Reverb buses are built inside `loadBuffers()` from the authored environments. Nothing can
  replace a bus response afterwards.

This leaves three gaps for applications that synthesize sound at runtime, such as physically
modelled instruments, procedural impacts or simulated room acoustics:

1. **Newly rendered buffers cannot be scheduled.** Audio rendered after `initialize()` cannot
   reach a spatial emitter. The borrowed definition arrays accept a new entry, but it plays
   silently (see the reproduction). The only route is to destroy and rebuild the controller,
   which also decodes every clip again and resets every reverb tail.
2. **Live synthesis cannot be spatialized.** An `AudioWorkletNode` synthesizer, or any other
   caller-owned `AudioNode`, has no route into an emitter's panner, distance gain, air filter
   and reverb sends. A caller can only connect it to the global `audio.gain` mix and lose
   spatialization, or reimplement the emitter chain outside the controller.
3. **Room changes need a rebuild.** A recomputed impulse response requires a new controller.
   Examples include an image-source response after a wall-material edit, or a new parametric
   preset.

The render-ahead route keeps working, but it is costly. Each part is rendered offline, encoded
to WAV and passed through `audio[].data`, and the browser decodes it into float32
`AudioBuffer`s. Eight mono instruments over a 90 s piece at 48 kHz hold
8 × 90 × 48,000 × 4 B ≈ **138 MB** of decoded samples. Every change to an instrument or the
room re-renders, re-encodes and re-decodes the parts. An external-source input lets the same
instruments run as worklets with constant memory.

### Version and layout notes

| Package | Controller source | Graph / environment source |
| --- | --- | --- |
| `@luma.gl/engine` 10.0.0 | `src/audio/audio-controller.ts` | `src/audio/audio-{graph,environment}.ts` |
| `@luma.gl/engine` 10.0.1 | `src/scenegraph/controllers/audio-controller.ts` | `src/api/audio/audio-{graph,environment}.ts` |
| luma.gl fork worktree (base `6ca1f10bc`, `10.0.0-alpha.10-89`) | `modules/engine/src/audio/audio-controller.ts` | `modules/engine/src/audio/` |

The public `AudioController` surface is identical in 10.0.0 and 10.0.1. It consists of
`gain`, `definition`, `initialize`, `play`, `setGraphGain`, `stop`, `update` and `destroy`;
10.0.1 adds doc comments and moves the files. These line references are checked against
both versions:

| Behavior | 10.0.0 lines | 10.0.1 lines |
| --- | --- | --- |
| Private emitter bindings | 120 | 222 |
| `initialize()` memoized load | 189 | 309 |
| `play()` | 199 | 319 |
| `when` scheduling (`scheduledTime`) | 286 | 414 |
| `update()` / panning-model override | 316 / 342 | 445 / 478 |
| `addEmitter()` sets HRTF | 430 / 462 | 567 / 599 |
| `loadBuffers()` / reverb bus creation | 487 / 550 | 625 / 688 |

The patch below was prepared on the fork worktree. That base predates 10.0.0 in one place:
10.0.0 also resets `AudioGraph` processors in `stop()`. The patch does not touch that code.
Before filing, rebase the patch onto the upstream 10.0.1 layout by moving the hunks to
`src/scenegraph/controllers/` and `src/api/audio/`. The `whats-new` bullet then moves from the
10.0 section to the next release.

### What already works

- `AudioSourceProperties.when` schedules authored sources with sample accuracy, relative to the
  restart time of `play()`. `play({sourceIndices, restart: false})` adds voices without stopping
  others. Pre-rendered variants registered at construction, such as a velocity bank, therefore
  play on time. Only material that exists after construction is blocked.
- `update()` blends sends between authored environments by listener zone.

### Related behavior: the panning model depends on `environment`

`addEmitter()` creates every positional panner with `panningModel = 'HRTF'`. When an
`environment` option is supplied, `update()` overrides that on every call. It sets
`'equalpower'` unless the selected authored listener has `spatializationModel: 'HRTF'`. As a
result, adding a reverb-only environment changes panning from HRTF to equal-power.
The same scene without `environment` keeps HRTF. The new positional spec relies on this: it
passes `environment: {}` to get deterministic equal-power levels. This is surprising enough for
a **separate small proposal**. Add an explicit `panningModel?: PanningModelType` controller
option, or make the default the same with and without `environment`. That proposal is not
part of this patch.

## Reproduction (published 10.0.0 / 10.0.1 API)

The spec below runs headless in Chromium against the unmodified controller. Both cases pass,
confirming the defect: the authored clip peaks at 0.5, but a clip appended after `initialize()`
plays **silently and raises no error**. Its decoded buffer never exists, so
`AudioBufferSourceNode.buffer` is assigned `undefined`.

```typescript
import {expect, test} from 'vitest';
import {Matrix4} from '@math.gl/core';
import {AudioController, GroupNode} from '@luma.gl/engine';

for (const [selected, expected] of [[0, 0.5], [1, 0]] as const)
  test(`source ${selected} after a post-initialize append peaks at ${expected}`, async () => {
    const context = new OfflineAudioContext(1, 2048, 48000);
    const definition = {
      audio: [{data: makeWav(new Float32Array(1024).fill(0.5), 48000), mimeType: 'audio/wav'}],
      sources: [{audio: 0}],
      emitters: [{type: 'global' as const, sources: [0]}]
    };
    const controller = new AudioController({
      scene: new GroupNode(),
      audioContext: context,
      baseUrl: 'https://example.com/',
      emitterIndices: [0],
      definition
    });
    await controller.initialize();
    // A strike rendered after initialization, appended through the borrowed arrays.
    definition.audio.push({data: makeWav(new Float32Array(1024).fill(0.25), 48000), mimeType: 'audio/wav'});
    definition.sources.push({audio: 1});
    definition.emitters[0].sources.push(1);
    await controller.play({sourceIndices: [selected], restart: false});
    controller.update(new Matrix4());
    const samples = (await context.startRendering()).getChannelData(0);
    controller.destroy();
    expect(samples.reduce((peak, value) => Math.max(peak, Math.abs(value)), 0)).toBeCloseTo(expected, 3);
  });

// makeWav: 16-bit PCM mono RIFF writer (44-byte header), omitted for brevity.
```

The public API offers no way to reach a positional emitter's panner, so gap 2 has no
reproduction. The same holds for gap 3, because no public method touches a reverb bus after
`initialize()`.

## Proposed API

```typescript
class AudioController {
  /**
   * Route a caller-owned node (same context) through every active binding of an emitter:
   * panner, air filter, distance gain, direct path and reverb sends.
   * The controller owns the connection gains and the caller keeps the node.
   * Returns an idempotent disconnect function. stop() leaves the input connected and
   * destroy() disconnects it.
   */
  connectEmitterInput(
    emitterIndex: number,
    input: AudioNode,
    options?: {output?: number; gain?: number}
  ): () => void;

  /**
   * Play a decoded or rendered AudioBuffer on an emitter. `when` is an absolute
   * AudioContext time (default and minimum: currentTime). The controller owns the voice.
   * stop() and destroy() stop it, and the returned function stops only this voice.
   * Works before initialize().
   */
  scheduleBuffer(
    emitterIndex: number,
    buffer: AudioBuffer,
    options?: {when?: number; offset?: number; duration?: number; gain?: number; playbackRate?: number; loop?: boolean}
  ): () => void;

  /**
   * Replace an authored reverb environment's response in place, keeping its sends and zone
   * weights. The convolution tail restarts. Before initialize(), the response replaces
   * the authored one when the bus is built, and the replaced impulse response is not decoded.
   */
  setEnvironmentResponse(
    environmentIndex: number,
    response: AudioBuffer | AudioParametricReverb,
    options?: {normalize?: boolean; mix?: number}
  ): void;
}

class AudioReverbBus {
  /** Swap in a new ConvolverNode with this response, keeping input, output and sends. */
  setResponse(response: AudioBuffer, normalize: boolean): void;
}
```

Design choices:

- **Methods, not schema.** A `sources[].node` field was also considered. It would put live
  `AudioNode`s into a definition that is otherwise serializable and glTF-shaped, and it would
  still need a lifecycle for nodes added after construction. Methods keep `AudioDefinition`
  unchanged.
- **`scheduleBuffer` rather than `addAudio(definition, {decoded})`.** Appending to `audio[]` and
  `sources[]` would grow authored indices without bound in a long performance. Callers that
  already hold an `AudioBuffer` need no index at all.
- **Absolute `when`.** Runtime voices follow the Web Audio convention. Authored
  `graph.when` remains relative to `play()`.
- **Ownership.** The caller's node is never stopped or disconnected from other destinations.
  `normalize` defaults to the authored `reverb.normalize ?? true` for impulse-response
  environments, otherwise `false`. A parametric override uses `createParametricAudioResponse`.
- **Scope.** Only environments with authored `reverb` have buses and sends, so the method
  creates no new environments.

`startSource` now shares a private `startVoice` / `stopVoice` helper with `scheduleBuffer`.
Its authored behavior is unchanged, and the existing specs pass unmodified.

## Tests

The new spec is `modules/engine/test/audio/audio-controller-external.spec.ts`, with 15 cases in
the browser/headless project. Each renders with `OfflineAudioContext`.

| Area | Cases |
| --- | --- |
| `connectEmitterInput` | A 0.8 constant through a 0.5 emitter gives 0.4 and survives `stop()`. Disconnecting twice gives silence. The caller's own direct connection still reaches the destination. A positional emitter at 1 m gives equal-power RMS `√½` (4 digits) and 0.25× that at 4 m (inverse model). |
| Multi-binding | One external input and one scheduled voice reach every active binding of an emitter bound to two nodes. |
| `scheduleBuffer` | Silence before an absolute `when`, then the gain-scaled level. The per-voice stop removes only that voice. Offset, playback rate and duration windows are checked. Past times clamp to `currentTime`, and looping does not shift later voices. `controller.stop()` silences all voices. |
| `setEnvironmentResponse` | A replacement after `initialize()` and one before it both keep the sends: a forced environment with direct level 0 puts an impulse at the IR's 1000-sample tap. The latest of several overrides wins, and the replaced authored IR is not decoded (decode spy). A parametric replacement sets the return mix. |
| Contracts and lifecycle | Inactive emitter, foreign-context input, environment without reverb and destroyed controller all throw. `destroy()` disconnects external inputs and stops scheduled voices. |

Results on the worktree (Chromium headless, vitest 5.0.2):

```text
vitest run --project headless modules/engine/test/audio
  Test Files  5 passed (5)   Tests  26 passed (26)
  (9 existing + 15 new + 2 reproduction cases; the reproduction file is not part of the patch)
vitest run --project node modules/engine/test/audio
  Test Files  1 passed (1)   Tests  3 passed (3)
```

The engine sources and the new spec were typechecked through the TypeScript compiler API with
0 diagnostics. A plain `tsc -p modules/engine/tsconfig.json` cannot run in the worktree:
it reports TS6305 because referenced packages have no built declarations. `biome check` passes
on the edited TypeScript files.

## Acceptance criteria

1. Existing `AudioController` behavior and the existing audio specs are unchanged.
   `AudioDefinition` has no new fields.
2. `connectEmitterInput` routes a same-context node through each active binding's
   panner/air filter/gain and its reverb sends. The returned function is idempotent and
   disconnects only controller-owned gains. `stop()` leaves inputs connected, and `destroy()`
   removes them. Inactive emitters, foreign contexts and destroyed controllers throw.
3. `scheduleBuffer` plays at the absolute context time with sample accuracy, before or after
   `initialize()`, through every active binding. It honors offset, duration, playback rate,
   loop and gain. A voice can be stopped alone or by `stop()`/`destroy()`.
4. `setEnvironmentResponse` replaces a bus response without dropping sends or zone weights,
   both before and after initialization. The latest override wins, and an overridden impulse
   response is not fetched or decoded. An incompatible buffer throws before the existing
   convolver is detached.
5. The API reference (`gltf-audio.md`) and the guide (`scenegraph-audio.mdx`) document
   ownership, timing, and the interaction with `stop()` and `destroy()`.

## Downstream deletion

The showcase (`digi-orc/src/audio/orchestra-audio.ts`) currently re-renders, WAV-encodes and
rebuilds the controller for each strike variant and room change. That code is in
`encodeWavPcm16` and the rebuild in `OrchestraAudio`. With this API it would:

- schedule strikes with `scheduleBuffer`;
- run sustained instruments as worklets through `connectEmitterInput`;
- apply `room-acoustics` impulse responses with `setEnvironmentResponse`.

The WAV encoder stays for export only.

## Patch

Generated with `git diff -- modules docs` on the worktree branch `audio-external-sources`
(base `6ca1f10bc`).

````diff
diff --git a/docs/api-guide/engine/scenegraph-audio.mdx b/docs/api-guide/engine/scenegraph-audio.mdx
index df7084827..213c3cfc7 100644
--- a/docs/api-guide/engine/scenegraph-audio.mdx
+++ b/docs/api-guide/engine/scenegraph-audio.mdx
@@ -50,6 +50,34 @@ After animated transforms change, call `audio.update(listenerMatrix)` with the l
 matrix. Listener pose and authored environment selection must follow the application's active
 camera policy.
 
+## Runtime-rendered and external sources
+
+Use the same context for Web Audio nodes you connect to the controller. The example assumes
+emitter 0 is active and environment 0 has authored reverb.
+
+```ts
+await audioContext.audioWorklet.addModule('/audio/synthesizer.js');
+const synthesizer = new AudioWorkletNode(audioContext, 'synthesizer');
+const disconnectSynthesizer = audio.connectEmitterInput(0, synthesizer, {gain: 0.5});
+
+const offline = new OfflineAudioContext(1, 4800, audioContext.sampleRate);
+const tone = offline.createOscillator();
+tone.frequency.value = 220;
+tone.connect(offline.destination);
+tone.start();
+const buffer = await offline.startRendering();
+const stopTone = audio.scheduleBuffer(0, buffer, {
+  when: audioContext.currentTime + 0.1,
+  gain: 0.25
+});
+
+audio.setEnvironmentResponse(0, {preset: 'largeRoom'}, {mix: 0.4});
+```
+
+Call `disconnectSynthesizer()` to remove the synth's emitter connections or `stopTone()` to
+cancel the scheduled voice. Both source methods work before initialization. Reverb sends become
+available after `initialize()` builds the bus, using any response you set in advance.
+
 ## Graphs, environments, and lifetime
 
 `AudioGraph` constructs supported processing nodes and connects scheduled sources to emitter
@@ -57,7 +85,8 @@ inputs. `AudioReverbBus`, `createParametricAudioResponse()`, and `selectAudioEnv
 provide reusable reverb and zone behavior. Pass graph and environment definitions to the
 controller when needed; these helpers do not load glTF documents.
 
-`stop()` stops sources; `destroy()` releases controller-owned sources and processing resources.
+`stop()` stops scheduled sources and leaves external inputs connected. `destroy()` releases
+controller-owned sources and processing resources, including external input connections.
 The controller borrows its context, so the application resumes and closes that context.
 Initialization fetches and decodes selected audio resources; it does not remove the browser's
 user-gesture requirement for realtime playback.
diff --git a/docs/api-reference/gltf/gltf-audio.md b/docs/api-reference/gltf/gltf-audio.md
index 966e572bf..4b2b2d768 100644
--- a/docs/api-reference/gltf/gltf-audio.md
+++ b/docs/api-reference/gltf/gltf-audio.md
@@ -47,6 +47,8 @@ Supported processors are gain, delay, compressor, waveshaper, biquad filters, ch
 
 `audio.setGraphGain(graphIndex, nodeIndex, gain)` applies an authored gain transition: immediate for zero duration, linear interpolation otherwise, or a normalized custom curve scaled to the target gain. Indices refer to the original graph and node arrays.
 
+`audio.connectEmitterInput(emitterIndex, input, options?)` routes a caller-owned node from the same audio context through every active binding of an emitter. The controller owns the connection gains, and the returned function disconnects those gains. `audio.scheduleBuffer(emitterIndex, buffer, options?)` creates a controller-owned voice for a decoded or rendered buffer and returns a function that stops that voice. Its `when` is an absolute audio context time and defaults to the current time. Both methods work before `initialize()`. `stop()` stops scheduled voices and leaves external inputs connected. `destroy()` also removes the controller's external input connections. `audio.setEnvironmentResponse(environmentIndex, response, options?)` accepts an `AudioBuffer` or parametric reverb settings for an authored reverb bus. It preserves the existing sends and zone weights and restarts the convolution tail. Set a response before initialization to use it in place of the authored response when the bus is created.
+
 Clip sources support playback rate, offset, duration, loop regions, and start times relative to the current playback restart. Procedural sources support sine, square at the default duty cycle, triangle, sawtooth, and custom periodic waves. Nondefault square pulse width is rejected. Browser decoding determines codec support; encoding metadata and source priority are not used to select or schedule voices.
 
 Audio animation/interactivity pointers, dynamic bypass changes, general pulse-width synthesis, are not implemented. Audio environment behavior is described in the [environment profile](./gltf-audio-environment). The shared audio example's `graph` preset loads the unmodified CC0 Drum Kit from its pinned source. Its enable/restart button plays all authored clips; the prototype's playing-pointer drum-hit controls are explicitly unsupported.
diff --git a/docs/whats-new.md b/docs/whats-new.md
index a0b7c8c3f..f526c3f1e 100644
--- a/docs/whats-new.md
+++ b/docs/whats-new.md
@@ -325,6 +325,7 @@ Target Release Date: Q3, 2026
 - **Draft glTF lightmaps** - Linear irradiance bindings, node atlas overrides and portable instance atlas draws, demonstrated by the source-hosted Cornell Box through the shared glTF viewer.
 - **Draft glTF billboards** - `BillboardController` provides opt-in full-axis camera-facing transforms, depth-relative scale and ordered overlay draw metadata without changing authored transforms.
 - **glTF spatial audio** - Opt-in `AudioController` plays draft `KHR_audio_emitter` assets through Web Audio, with camera-relative positional sound and a [Boom Box example](/examples/showcase/gltf-audio).
+- **Runtime spatial audio** - `AudioController` routes caller-owned Web Audio nodes and schedules rendered buffers through active emitters, and replaces authored reverb responses while preserving sends. See [Spatial Audio](/docs/api-guide/engine/scenegraph-audio#runtime-rendered-and-external-sources).
 
 - **WGSL fp64 projection math** - The `fp64` shader module now provides double-single transcendental functions and returned-array vector/matrix helpers for geographic projection on WebGPU. See the [supported functions and precision limits](/docs/api-reference/shaders/shader-modules/fp64#wgsl-projection-functions).
 
diff --git a/modules/engine/src/audio/audio-controller.ts b/modules/engine/src/audio/audio-controller.ts
index ab9a0f5d4..ff5722834 100644
--- a/modules/engine/src/audio/audio-controller.ts
+++ b/modules/engine/src/audio/audio-controller.ts
@@ -120,6 +120,10 @@ export class AudioController {
   private readonly emitters: EmitterBinding[] = [];
   private readonly graphs = new Map<number, AudioGraph>();
   private readonly reverbBuses = new Map<number, AudioReverbBus>();
+  private readonly environmentResponses = new Map<
+    number,
+    {response: AudioBuffer; normalize: boolean; mix?: number}
+  >();
   private readonly directGains: GainNode[] = [];
   private readonly environmentSends: {
     gain: GainNode;
@@ -130,6 +134,7 @@ export class AudioController {
   private readonly graphSources = new Set<number>();
   private readonly graphEmitters = new Set<number>();
   private readonly playing = new Map<AudioScheduledSourceNode, GainNode>();
+  private readonly externalInputs = new Set<{input: AudioNode; gain: GainNode}>();
   private buffers = new Map<number, AudioBuffer>();
   private initialization?: Promise<void>;
   private readonly abortController = new AbortController();
@@ -172,11 +177,7 @@ export class AudioController {
       for (const [graphIndex, definition] of activeGraphs) {
         this.graphs.set(
           graphIndex,
-          new AudioGraph(definition, audioContext, this.gain, index =>
-            this.emitters
-              .filter(emitter => emitter.index === index)
-              .map(emitter => emitter.panner || emitter.gain)
-          )
+          new AudioGraph(definition, audioContext, this.gain, index => this.getEmitterInputs(index))
         );
       }
     } catch (error) {
@@ -231,6 +232,116 @@ export class AudioController {
     graph.setGain(nodeIndex, gain);
   }
 
+  /** Connect a caller-owned node to every active binding of an emitter. */
+  connectEmitterInput(
+    emitterIndex: number,
+    input: AudioNode,
+    options: {output?: number; gain?: number} = {}
+  ): () => void {
+    const context = this.options.audioContext;
+    // The controller must be live and Web Audio connections must use the same context.
+    assert(!this.destroyed && input.context === context);
+    const destinations = this.getEmitterInputs(emitterIndex);
+    // The emitter must be bound in the selected scene.
+    assert(destinations.length > 0);
+    const connections = destinations.map(destination => {
+      const gain = context.createGain();
+      gain.gain.value = options.gain ?? 1;
+      input.connect(gain, options.output ?? 0);
+      gain.connect(destination);
+      const connection = {input, gain};
+      this.externalInputs.add(connection);
+      return connection;
+    });
+    return () => {
+      for (const connection of connections) this.disconnectExternalInput(connection);
+    };
+  }
+
+  /** Schedule a decoded buffer on an emitter at an absolute audio context time. */
+  scheduleBuffer(
+    emitterIndex: number,
+    buffer: AudioBuffer,
+    options: {
+      when?: number;
+      offset?: number;
+      duration?: number;
+      gain?: number;
+      playbackRate?: number;
+      loop?: boolean;
+    } = {}
+  ): () => void {
+    // Scheduling requires a live controller and a buffer with a valid sample rate.
+    assert(!this.destroyed && buffer.sampleRate > 0);
+    const destinations = this.getEmitterInputs(emitterIndex);
+    // The emitter must be bound in the selected scene.
+    assert(destinations.length > 0);
+    const context = this.options.audioContext;
+    const source = context.createBufferSource();
+    source.buffer = buffer;
+    source.playbackRate.value = options.playbackRate ?? 1;
+    source.loop = options.loop ?? false;
+    const currentTime = context.currentTime;
+    this.startVoice(
+      source,
+      gain => {
+        for (const destination of destinations) gain.connect(destination);
+      },
+      {
+        gain: options.gain ?? 1,
+        when: Math.max(currentTime, options.when ?? currentTime),
+        offset: options.offset,
+        duration: options.duration
+      }
+    );
+    return () => this.stopVoice(source);
+  }
+
+  /** Replace an authored reverb bus response and restart its convolution tail. */
+  setEnvironmentResponse(
+    environmentIndex: number,
+    response: AudioBuffer | AudioParametricReverb,
+    options: {normalize?: boolean; mix?: number} = {}
+  ): void {
+    const reverb = this.options.environment?.environments?.[environmentIndex]?.reverb;
+    // Only authored reverb environments on a live controller have a bus and sends.
+    assert(!this.destroyed && reverb);
+    const isBuffer = 'getChannelData' in response;
+    const buffer = isBuffer
+      ? response
+      : createParametricAudioResponse(this.options.audioContext, response);
+    const normalize =
+      options.normalize ??
+      (isBuffer && reverb.type === 'impulseResponse' ? (reverb.normalize ?? true) : false);
+    const bus = this.reverbBuses.get(environmentIndex);
+    if (bus) {
+      bus.setResponse(buffer, normalize);
+      if (options.mix !== undefined) bus.output.gain.value = options.mix;
+    } else {
+      const mix = options.mix ?? this.environmentResponses.get(environmentIndex)?.mix;
+      this.environmentResponses.set(environmentIndex, {response: buffer, normalize, mix});
+    }
+  }
+
+  private getEmitterInputs(emitterIndex: number): AudioNode[] {
+    return this.emitters
+      .filter(emitter => emitter.index === emitterIndex)
+      .map(emitter => emitter.panner || emitter.gain);
+  }
+
+  private disconnectExternalInput(connection: {input: AudioNode; gain: GainNode}): void {
+    if (!this.externalInputs.delete(connection)) return;
+    const {input, gain} = connection;
+    try {
+      input.disconnect(gain);
+    } catch (error) {
+      // The caller may have already removed its outgoing connection.
+      if (!(error instanceof DOMException) || error.name !== 'InvalidAccessError') throw error;
+    } finally {
+      gain.disconnect();
+    }
+  }
+
   private startSource(
     sourceIndex: number,
     startTime: number,
@@ -273,38 +384,61 @@ export class AudioController {
     }
     if (extended?.channelInterpretation)
       source.channelInterpretation = extended.channelInterpretation;
-    const gain = this.options.audioContext.createGain();
-    gain.gain.value = definition.gain ?? 1;
-    source.connect(gain);
-    connect(gain);
-    source.onended = () => {
-      source.disconnect();
-      gain.disconnect();
-      this.playing.delete(source);
-    };
-    this.playing.set(source, gain);
     const scheduledTime =
       extended?.when === undefined
         ? startTime
         : Math.max(startTime, this.audioClockStart! + extended.when);
-    if (source instanceof AudioBufferSourceNode) {
-      if (extended?.duration === undefined) source.start(scheduledTime, extended?.offset ?? 0);
-      else source.start(scheduledTime, extended.offset ?? 0, extended.duration);
-    } else {
-      source.start(scheduledTime);
-      if (extended?.duration !== undefined) source.stop(scheduledTime + extended.duration);
+    this.startVoice(source, connect, {
+      gain: definition.gain ?? 1,
+      when: scheduledTime,
+      offset: extended?.offset,
+      duration: extended?.duration
+    });
+  }
+
+  private startVoice(
+    source: AudioBufferSourceNode | OscillatorNode,
+    connect: (gain: GainNode) => void,
+    options: {gain: number; when: number; offset?: number; duration?: number}
+  ): void {
+    const {when, offset = 0, duration} = options;
+    const gain = this.options.audioContext.createGain();
+    gain.gain.value = options.gain;
+    source.connect(gain);
+    connect(gain);
+    this.playing.set(source, gain);
+    source.onended = () => this.disconnectVoice(source, gain);
+    try {
+      if ('buffer' in source) {
+        if (duration === undefined) source.start(when, offset);
+        else source.start(when, offset, duration);
+      } else {
+        source.start(when);
+        if (duration !== undefined) source.stop(when + duration);
+      }
+    } catch (error) {
+      this.disconnectVoice(source, gain);
+      throw error;
     }
   }
 
+  private disconnectVoice(source: AudioScheduledSourceNode, gain: GainNode): void {
+    source.onended = null;
+    source.disconnect();
+    gain.disconnect();
+    this.playing.delete(source);
+  }
+
+  private stopVoice(source: AudioScheduledSourceNode): void {
+    const gain = this.playing.get(source);
+    if (!gain) return;
+    source.stop();
+    this.disconnectVoice(source, gain);
+  }
+
   stop(): void {
     this.playbackGeneration++;
-    for (const [source, gain] of this.playing) {
-      source.onended = null;
-      source.stop();
-      source.disconnect();
-      gain.disconnect();
-    }
-    this.playing.clear();
+    for (const source of this.playing.keys()) this.stopVoice(source);
     for (const bus of this.reverbBuses.values()) bus.reset();
   }
 
@@ -410,6 +544,7 @@ export class AudioController {
     this.destroyed = true;
     this.abortController.abort();
     this.stop();
+    for (const connection of this.externalInputs) this.disconnectExternalInput(connection);
     for (const emitter of this.emitters) {
       emitter.panner?.disconnect();
       emitter.airFilter?.disconnect();
@@ -418,6 +553,7 @@ export class AudioController {
     for (const graph of this.graphs.values()) graph.destroy();
     for (const bus of this.reverbBuses.values()) bus.destroy();
     this.reverbBuses.clear();
+    this.environmentResponses.clear();
     for (const direct of this.directGains) direct.disconnect();
     this.gain.disconnect();
     this.listenerGain.disconnect();
@@ -502,10 +638,14 @@ export class AudioController {
       })
     );
     const environments = this.options.environment?.environments;
-    for (const environment of environments || []) {
-      if (environment.reverb?.type === 'impulseResponse' && environment.reverb.audio !== undefined)
+    environments?.forEach((environment, index) => {
+      if (
+        !this.environmentResponses.has(index) &&
+        environment.reverb?.type === 'impulseResponse' &&
+        environment.reverb.audio !== undefined
+      )
         audioIndices.add(environment.reverb.audio);
-    }
+    });
     const buffers = await Promise.all(
       [...audioIndices]
         .filter((index): index is number => index !== undefined)
@@ -532,20 +672,33 @@ export class AudioController {
     );
     if (!this.destroyed) {
       this.buffers = new Map(buffers);
-      environments?.forEach((environment, index) => {
-        const reverb = environment.reverb;
-        if (!reverb) return;
-        const response =
-          reverb.type === 'impulseResponse'
-            ? this.buffers.get(reverb.audio!)
-            : createParametricAudioResponse(audioContext, reverb);
-        assert(response);
-        const bus = new AudioReverbBus(audioContext, response, this.gain, {
-          ...reverb,
-          normalize: reverb.type === 'impulseResponse' ? reverb.normalize : false
+      try {
+        environments?.forEach((environment, index) => {
+          const reverb = environment.reverb;
+          if (!reverb) return;
+          const override = this.environmentResponses.get(index);
+          const response =
+            override?.response ??
+            (reverb.type === 'impulseResponse'
+              ? this.buffers.get(reverb.audio!)
+              : createParametricAudioResponse(audioContext, reverb));
+          assert(response);
+          const bus = new AudioReverbBus(audioContext, response, this.gain, {
+            mix: override?.mix ?? reverb.mix,
+            normalize:
+              override?.normalize ?? (reverb.type === 'impulseResponse' ? reverb.normalize : false)
+          });
+          this.reverbBuses.set(index, bus);
         });
-        this.reverbBuses.set(index, bus);
-        const defaultEnvironment = this.options.defaultEnvironment;
+      } catch (error) {
+        // Keep overrides available for retries if Web Audio rejects a response.
+        for (const bus of this.reverbBuses.values()) bus.destroy();
+        this.reverbBuses.clear();
+        throw error;
+      }
+      this.environmentResponses.clear();
+      const defaultEnvironment = this.options.defaultEnvironment;
+      for (const [index, bus] of this.reverbBuses) {
         for (const emitter of this.emitters) {
           const send = emitter.definition.environment;
           const level = send?.reverbLevel ?? (emitter.definition.type === 'positional' ? 1 : 0);
@@ -555,7 +708,7 @@ export class AudioController {
           );
           this.environmentSends.push({gain, environment: index, forced: send?.environment, level});
         }
-      });
+      }
     }
   }
 }
diff --git a/modules/engine/src/audio/audio-environment.ts b/modules/engine/src/audio/audio-environment.ts
index d80be000d..c35489ecd 100644
--- a/modules/engine/src/audio/audio-environment.ts
+++ b/modules/engine/src/audio/audio-environment.ts
@@ -114,14 +114,20 @@ export class AudioReverbBus {
 
   /** Replace convolution state so stopped playback cannot leak its tail into a restart. */
   reset(): void {
+    this.setResponse(this.convolver.buffer!, this.convolver.normalize);
+  }
+
+  /** Replace the convolver while keeping the bus input, output, and sends. */
+  setResponse(response: AudioBuffer, normalize: boolean): void {
     const previous = this.convolver;
+    const convolver = this.input.context.createConvolver();
+    convolver.normalize = normalize;
+    convolver.buffer = response;
     this.input.disconnect(previous);
     previous.disconnect();
-    this.convolver = previous.context.createConvolver();
-    this.convolver.normalize = previous.normalize;
-    this.convolver.buffer = previous.buffer;
-    this.input.connect(this.convolver);
-    this.convolver.connect(this.output);
+    this.input.connect(convolver);
+    convolver.connect(this.output);
+    this.convolver = convolver;
   }
 
   destroy(): void {
diff --git a/modules/engine/test/audio/audio-controller-external.spec.ts b/modules/engine/test/audio/audio-controller-external.spec.ts
new file mode 100644
index 000000000..834d4b452
--- /dev/null
+++ b/modules/engine/test/audio/audio-controller-external.spec.ts
@@ -0,0 +1,361 @@
+// luma.gl
+// SPDX-License-Identifier: MIT
+// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
+
+import {Matrix4} from '@math.gl/core';
+import {expect, test, vi} from 'vitest';
+import {
+  AudioController,
+  GroupNode,
+  type AudioControllerOptions,
+  type AudioEnvironmentDefinition
+} from '../../src';
+
+const SAMPLE_RATE = 48000;
+
+function makeGlobalController(
+  context: OfflineAudioContext,
+  options: Partial<AudioControllerOptions> = {}
+): AudioController {
+  return new AudioController({
+    scene: new GroupNode(),
+    audioContext: context,
+    baseUrl: 'https://example.com/',
+    emitterIndices: [0],
+    definition: {audio: [], sources: [], emitters: [{type: 'global'}]},
+    ...options
+  });
+}
+
+function expectSamples(samples: Float32Array, expected: number): void {
+  const error = samples.reduce(
+    (maximum, sample) => Math.max(maximum, Math.abs(sample - expected)),
+    0
+  );
+  expect(error).toBeCloseTo(0, 4);
+}
+
+test.each([
+  {
+    name: 'applies emitter gain and stays connected through stop()',
+    disconnect: false,
+    direct: false,
+    expected: 0.4
+  },
+  {name: 'disconnects idempotently', disconnect: true, direct: false, expected: 0},
+  {
+    name: 'leaves the caller’s direct connection intact',
+    disconnect: true,
+    direct: true,
+    expected: 0.8
+  }
+])('connectEmitterInput $name', async ({disconnect, direct, expected}) => {
+  const context = new OfflineAudioContext(1, 512, SAMPLE_RATE);
+  const controller = makeGlobalController(context, {
+    definition: {audio: [], sources: [], emitters: [{type: 'global', gain: 0.5}]}
+  });
+  try {
+    const input = context.createConstantSource();
+    input.offset.value = 0.8;
+    if (direct) input.connect(context.destination);
+    const disconnectInput = controller.connectEmitterInput(0, input);
+    input.start(0);
+    if (disconnect) {
+      disconnectInput();
+      disconnectInput();
+    }
+    controller.stop();
+    const samples = (await context.startRendering()).getChannelData(0);
+    expectSamples(samples, expected);
+  } finally {
+    controller.destroy();
+  }
+});
+
+async function renderPositionalLevel(distance: number): Promise<number> {
+  const context = new OfflineAudioContext(2, 1024, SAMPLE_RATE);
+  const node = new GroupNode({position: [0, 0, -distance]});
+  const controller = new AudioController({
+    scene: new GroupNode({children: [node]}),
+    audioContext: context,
+    baseUrl: 'https://example.com/',
+    nodes: [{node, emitterIndices: [0]}],
+    environment: {},
+    definition: {
+      audio: [],
+      sources: [],
+      emitters: [
+        {
+          type: 'positional',
+          positional: {distanceModel: 'inverse', refDistance: 1, rolloffFactor: 1}
+        }
+      ]
+    }
+  });
+  try {
+    const input = context.createConstantSource();
+    controller.connectEmitterInput(0, input);
+    input.start(0);
+    controller.update(new Matrix4());
+    const samples = (await context.startRendering()).getChannelData(0);
+    return Math.sqrt(samples.reduce((energy, sample) => energy + sample ** 2, 0) / samples.length);
+  } finally {
+    controller.destroy();
+  }
+}
+
+test('connectEmitterInput applies panning and inverse distance attenuation', async () => {
+  const near = await renderPositionalLevel(1);
+  const far = await renderPositionalLevel(4);
+  expect(near).toBeCloseTo(Math.SQRT1_2, 4);
+  expect(far / near).toBeCloseTo(0.25, 2);
+});
+
+test('external input and one scheduled voice feed every active binding', async () => {
+  const context = new OfflineAudioContext(1, 512, SAMPLE_RATE);
+  const nodes = [new GroupNode(), new GroupNode()];
+  const controller = makeGlobalController(context, {
+    scene: new GroupNode({children: nodes}),
+    emitterIndices: [],
+    nodes: nodes.map(node => ({node, emitterIndices: [0]}))
+  });
+  const createSource = vi.spyOn(context, 'createBufferSource');
+  try {
+    const input = context.createConstantSource();
+    const merger = context.createChannelMerger(2);
+    const splitter = context.createChannelSplitter(2);
+    input.connect(merger, 0, 1);
+    merger.connect(splitter);
+    controller.connectEmitterInput(0, splitter, {output: 1, gain: 0.25});
+    input.start(0);
+    const buffer = context.createBuffer(1, 128, SAMPLE_RATE);
+    buffer.getChannelData(0).fill(1);
+    controller.scheduleBuffer(0, buffer, {gain: 0.125});
+    const samples = (await context.startRendering()).getChannelData(0);
+    expect(createSource).toHaveBeenCalledTimes(1);
+    expectSamples(samples.subarray(0, 128), 0.75);
+    expectSamples(samples.subarray(128), 0.5);
+  } finally {
+    controller.destroy();
+    createSource.mockRestore();
+  }
+});
+
+test('scheduleBuffer uses absolute time and can stop a single voice', async () => {
+  const context = new OfflineAudioContext(1, 1024, SAMPLE_RATE);
+  const controller = makeGlobalController(context);
+  try {
+    const buffer = context.createBuffer(1, 256, SAMPLE_RATE);
+    buffer.getChannelData(0).fill(1);
+    const when = 512 / SAMPLE_RATE;
+    const stopFirst = controller.scheduleBuffer(0, buffer, {when, gain: 0.5});
+    const stopSecond = controller.scheduleBuffer(0, buffer, {when});
+    stopSecond();
+    stopSecond();
+    const samples = (await context.startRendering()).getChannelData(0);
+    expectSamples(samples.subarray(0, 510), 0);
+    expectSamples(samples.subarray(514, 760), 0.5);
+    expectSamples(samples.subarray(770), 0);
+    stopFirst();
+  } finally {
+    controller.destroy();
+  }
+});
+
+test('scheduleBuffer applies offset, playback rate, and duration', async () => {
+  const context = new OfflineAudioContext(1, 1024, SAMPLE_RATE);
+  const controller = makeGlobalController(context);
+  try {
+    const buffer = context.createBuffer(1, 512, SAMPLE_RATE);
+    buffer.getChannelData(0).fill(0.25, 32, 96);
+    buffer.getChannelData(0).fill(0.75, 96);
+    controller.scheduleBuffer(0, buffer, {
+      when: 512 / SAMPLE_RATE,
+      offset: 32 / SAMPLE_RATE,
+      duration: 128 / SAMPLE_RATE,
+      playbackRate: 2
+    });
+    const samples = (await context.startRendering()).getChannelData(0);
+    expectSamples(samples.subarray(0, 510), 0);
+    expectSamples(samples.subarray(514, 540), 0.25);
+    expectSamples(samples.subarray(548, 572), 0.75);
+    expectSamples(samples.subarray(578), 0);
+  } finally {
+    controller.destroy();
+  }
+});
+
+test('scheduleBuffer clamps past times and loops without shifting future times', async () => {
+  const context = new OfflineAudioContext(1, 1024, SAMPLE_RATE);
+  const controller = makeGlobalController(context);
+  try {
+    const buffer = context.createBuffer(1, 128, SAMPLE_RATE);
+    buffer.getChannelData(0).fill(1);
+    const suspended = context.suspend(256 / SAMPLE_RATE);
+    const rendering = context.startRendering();
+    await suspended;
+    try {
+      controller.scheduleBuffer(0, buffer, {when: -1, loop: true, gain: 0.25});
+      controller.scheduleBuffer(0, buffer, {when: 512 / SAMPLE_RATE, gain: 0.5});
+    } finally {
+      await context.resume();
+    }
+    const samples = (await rendering).getChannelData(0);
+    expectSamples(samples.subarray(0, 254), 0);
+    expectSamples(samples.subarray(258, 510), 0.25);
+    expectSamples(samples.subarray(514, 638), 0.75);
+    expectSamples(samples.subarray(642), 0.25);
+  } finally {
+    controller.destroy();
+  }
+});
+
+test('controller.stop() silences all scheduled buffers', async () => {
+  const context = new OfflineAudioContext(1, 1024, SAMPLE_RATE);
+  const controller = makeGlobalController(context);
+  try {
+    const buffer = context.createBuffer(1, 256, SAMPLE_RATE);
+    buffer.getChannelData(0).fill(1);
+    const stopFirst = controller.scheduleBuffer(0, buffer, {loop: true});
+    const stopSecond = controller.scheduleBuffer(0, buffer, {when: 512 / SAMPLE_RATE});
+    controller.stop();
+    stopFirst();
+    stopSecond();
+    const samples = (await context.startRendering()).getChannelData(0);
+    expectSamples(samples, 0);
+  } finally {
+    controller.destroy();
+  }
+});
+
+function makeReverbController(
+  context: OfflineAudioContext,
+  reverb: NonNullable<AudioEnvironmentDefinition['environments']>[number]['reverb'],
+  audio: AudioControllerOptions['definition']['audio'] = []
+): AudioController {
+  return makeGlobalController(context, {
+    defaultEnvironment: 0,
+    environment: {environments: [{reverb}]},
+    definition: {
+      audio,
+      sources: [],
+      emitters: [{type: 'global', environment: {directLevel: 0, reverbLevel: 1, environment: 0}}]
+    }
+  });
+}
+
+function makeImpulse(context: OfflineAudioContext, length: number, delay = 0): AudioBuffer {
+  const buffer = context.createBuffer(1, length, SAMPLE_RATE);
+  buffer.getChannelData(0)[delay] = 1;
+  return buffer;
+}
+
+test.each([
+  'before',
+  'after'
+])('setEnvironmentResponse %s initialize() preserves sends from scheduleBuffer', async timing => {
+  const context = new OfflineAudioContext(1, 4096, SAMPLE_RATE);
+  const controller = makeReverbController(context, {preset: 'smallRoom', mix: 1});
+  try {
+    const response = makeImpulse(context, 2048, 1000);
+    if (timing === 'before')
+      controller.setEnvironmentResponse(0, response, {normalize: false, mix: 1});
+    await controller.initialize();
+    if (timing === 'after')
+      controller.setEnvironmentResponse(0, response, {normalize: false, mix: 1});
+    controller.scheduleBuffer(0, makeImpulse(context, 1), {when: 0});
+    controller.update(new Matrix4());
+    const samples = (await context.startRendering()).getChannelData(0);
+    expect(samples[1000]).toBeCloseTo(1, 4);
+    expectSamples(samples.subarray(0, 990), 0);
+  } finally {
+    controller.destroy();
+  }
+});
+
+test('setEnvironmentResponse uses the latest override and skips decoding the replaced impulse response', async () => {
+  const context = new OfflineAudioContext(1, 4096, SAMPLE_RATE);
+  const controller = makeReverbController(
+    context,
+    {type: 'impulseResponse', audio: 0, normalize: false, mix: 1},
+    [
+      {
+        get data(): ArrayBuffer {
+          throw new Error('Replaced impulse response must not be read');
+        }
+      }
+    ]
+  );
+  try {
+    controller.setEnvironmentResponse(0, makeImpulse(context, 2048, 500));
+    controller.setEnvironmentResponse(0, makeImpulse(context, 2048, 1000), {mix: 0.5});
+    await controller.initialize();
+    controller.scheduleBuffer(0, makeImpulse(context, 1));
+    const samples = (await context.startRendering()).getChannelData(0);
+    expect(samples[1000]).toBeCloseTo(0.5, 4);
+    expectSamples(samples.subarray(0, 990), 0);
+  } finally {
+    controller.destroy();
+  }
+});
+
+test('setEnvironmentResponse generates a parametric response and sets its return mix', async () => {
+  const context = new OfflineAudioContext(1, 1024, SAMPLE_RATE);
+  const controller = makeReverbController(context, {preset: 'largeRoom', mix: 1});
+  try {
+    await controller.initialize();
+    controller.setEnvironmentResponse(0, {preset: 'smallRoom'}, {mix: 0.25});
+    controller.scheduleBuffer(0, makeImpulse(context, 1));
+    const samples = (await context.startRendering()).getChannelData(0);
+    expect(samples[96]).toBeCloseTo(0.25, 4);
+    expectSamples(samples.subarray(0, 96), 0);
+  } finally {
+    controller.destroy();
+  }
+});
+
+test('runtime audio methods reject inactive emitters, foreign inputs, missing reverb, and destroyed controllers', () => {
+  const context = new OfflineAudioContext(1, 128, SAMPLE_RATE);
+  const otherContext = new OfflineAudioContext(1, 128, SAMPLE_RATE);
+  const controller = makeGlobalController(context, {
+    environment: {environments: [{}, {reverb: {preset: 'smallRoom'}}]}
+  });
+  try {
+    const input = context.createConstantSource();
+    const buffer = makeImpulse(context, 1);
+    expect(() => controller.connectEmitterInput(1, input)).toThrow();
+    expect(() => controller.scheduleBuffer(1, buffer)).toThrow();
+    expect(() => controller.connectEmitterInput(0, otherContext.createConstantSource())).toThrow();
+    expect(() => controller.setEnvironmentResponse(0, buffer)).toThrow();
+    controller.destroy();
+    expect(() => controller.connectEmitterInput(0, input)).toThrow();
+    expect(() => controller.scheduleBuffer(0, buffer)).toThrow();
+    expect(() => controller.setEnvironmentResponse(1, buffer)).toThrow();
+  } finally {
+    controller.destroy();
+  }
+});
+
+test('destroy() disconnects external inputs and stops scheduled buffers', async () => {
+  const context = new OfflineAudioContext(1, 512, SAMPLE_RATE);
+  const controller = makeGlobalController(context);
+  const input = context.createConstantSource();
+  const disconnect = vi.spyOn(input, 'disconnect');
+  const createSource = vi.spyOn(context, 'createBufferSource');
+  try {
+    const disconnectInput = controller.connectEmitterInput(0, input);
+    input.start(0);
+    const stopVoice = controller.scheduleBuffer(0, makeImpulse(context, 1), {loop: true});
+    const stopSource = vi.spyOn(createSource.mock.results[0].value, 'stop');
+    controller.destroy();
+    disconnectInput();
+    stopVoice();
+    expect(disconnect).toHaveBeenCalledExactlyOnceWith(expect.any(GainNode));
+    expect(stopSource).toHaveBeenCalledTimes(1);
+    expectSamples((await context.startRendering()).getChannelData(0), 0);
+  } finally {
+    controller.destroy();
+    disconnect.mockRestore();
+    createSource.mockRestore();
+  }
+});
````
