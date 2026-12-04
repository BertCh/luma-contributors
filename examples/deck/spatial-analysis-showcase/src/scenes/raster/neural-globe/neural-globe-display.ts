// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COORDINATE_SYSTEM} from '@deck.gl/core';
import {SpatialAnalysisRasterLayer} from '../../../engine/layers';
import {createPlaybackClock} from '../../../engine/playback';
import {SpatialAnalysisResources} from '../../../engine/resources';
import type {SceneContext, SceneInstance} from '../../scene';
import {
  formatNeuralGlobePosition,
  getNeuralGlobeSample,
  NEURAL_GLOBE_BOUNDS,
  NEURAL_GLOBE_ERROR_RANGE,
  NEURAL_GLOBE_FIELD_RANGE,
  NEURAL_GLOBE_FRAME_COUNT,
  NEURAL_GLOBE_GRID,
  NEURAL_GLOBE_PLAYBACK_STEP,
  normalizeNeuralGlobePosition,
  type NeuralGlobeOptions
} from './neural-globe-field';
import {
  createNeuralGlobeFrames,
  createNeuralGlobePlaybackDecoder,
  type NeuralGlobeRasterSnapshot
} from './neural-globe-stream';

export async function createNeuralGlobeScene(
  context: SceneContext<NeuralGlobeOptions>
): Promise<SceneInstance<NeuralGlobeOptions>> {
  const {device, signal} = context;
  const stream = createNeuralGlobeFrames(device, {signal});
  context.setStatus('Fitting the first frame on WebGPU…');
  const firstFrame = await stream.next();
  if (firstFrame.done) throw new Error('neural-globe source sequence is empty');

  const resources = new SpatialAnalysisResources(device, 'neural-globe-display');
  const playback = createNeuralGlobePlaybackDecoder(device);
  try {
    signal.throwIfAborted();
    signal.addEventListener('abort', playback.destroy, {once: true});
    const frames = [firstFrame.value];
    let displayed: NeuralGlobeRasterSnapshot = firstFrame.value;
    let destroyed = false;
    let decoding = false;
    let streamFailure: string | undefined;
    const isActive = () => !destroyed && !signal.aborted;
    const getPosition = () => normalizeNeuralGlobePosition(context.options.frameIndex);
    const buffers = {
      source: resources.createBuffer('source', displayed.source),
      decoded: resources.createBuffer('decoded', displayed.decoded),
      absoluteError: resources.createBuffer('absolute-error', displayed.absoluteError)
    };
    const clock = createPlaybackClock(
      context,
      {time: 'frameIndex', play: 'play'},
      {
        range: [0, NEURAL_GLOBE_FRAME_COUNT - 1],
        rate: 0.8,
        step: NEURAL_GLOBE_PLAYBACK_STEP,
        notify: true
      }
    );

    const publishFrame = (next: NeuralGlobeRasterSnapshot) => {
      if (displayed !== next) {
        displayed = next;
        buffers.source.write(next.source);
        buffers.decoded.write(next.decoded);
        buffers.absoluteError.write(next.absoluteError);
      }
      const formatError = (value: number) =>
        Number.isFinite(value) ? value.toFixed(4) : 'No data';
      const fittedFrame = Number.isInteger(next.frameIndex) ? frames[next.frameIndex] : undefined;
      context.setReadout(
        'frame',
        `${formatNeuralGlobePosition(next.frameIndex)} / ${NEURAL_GLOBE_FRAME_COUNT}`
      );
      context.setReadout('rmse', formatError(displayed.rootMeanSquareError));
      context.setReadout('maximumError', formatError(displayed.maximumAbsoluteError));
      context.setReadout('decodeTime', `${displayed.decodeMilliseconds.toFixed(1)} ms`);
      context.setReadout(
        'size',
        `${displayed.encodedByteLength} B / ${displayed.sourceByteLength.toLocaleString()} B` +
          ` (${(displayed.sourceByteLength / displayed.encodedByteLength).toFixed(1)}×)` +
          (fittedFrame ? '' : ' · 2 slices')
      );
      context.setReadout(
        'fit',
        fittedFrame
          ? `${fittedFrame.frameIndex === 0 ? 'Cold start' : 'Previous frame'} · ` +
              `${fittedFrame.iterationCount} updates${fittedFrame.iterationLimitReached ? ' · budget reached' : ''}`
          : `Interpolated frames ${Math.floor(next.frameIndex) + 1} and ${Math.ceil(next.frameIndex) + 1}`
      );
      context.requestLayers();
      context.refreshTooltip();
    };

    const showReady = () => {
      context.setStatus(
        streamFailure ?? `${frames.length} of ${NEURAL_GLOBE_FRAME_COUNT} frames ready`
      );
    };

    const showFrame = () => {
      if (!isActive()) return;
      const requested = getPosition();
      // Reflect clamping and integer endpoints in the control. Keep fractional clock writes
      // intact so the clock recognizes its own last write and preserves the elapsed time.
      if (Number.isInteger(requested) && requested !== context.options.frameIndex) {
        context.setOptions({frameIndex: requested});
      }
      if (requested === displayed.frameIndex) {
        showReady();
        return;
      }

      const lowerIndex = Math.floor(requested);
      const upperIndex = Math.ceil(requested);
      const lower = frames[lowerIndex];
      const upper = frames[upperIndex];
      if (!lower || !upper) {
        context.setStatus(
          streamFailure ??
            `Preparing frame ${upperIndex + 1}. Showing ${formatNeuralGlobePosition(displayed.frameIndex)}.`
        );
        return;
      }
      if (lowerIndex === upperIndex) {
        publishFrame(lower);
        showReady();
        return;
      }

      context.setStatus(
        streamFailure ?? `Decoding frame position ${formatNeuralGlobePosition(requested)}…`
      );
      if (decoding) return;
      decoding = true;
      void playback
        .decode(lower, upper, requested)
        .then(next => {
          // The option may have changed before setOption's microtask had a chance to run.
          if (next && isActive() && getPosition() === requested) {
            publishFrame(next);
            showReady();
          }
        })
        .catch(error => {
          if (isActive() && getPosition() === requested) {
            context.setStatus(error instanceof Error ? error.message : String(error));
          }
        })
        .finally(() => {
          decoding = false;
          if (isActive() && getPosition() !== requested) showFrame();
        });
    };

    const receiveRemainingFrames = async () => {
      try {
        if (!isActive()) return;
        for await (const next of stream) {
          if (!isActive()) break;
          frames.push(next);
          showFrame();
          // The host also uses layer notifications to observe the live fitting graphs.
          context.requestLayers();
        }
      } catch (error) {
        if (!isActive()) return;
        streamFailure = error instanceof Error ? error.message : String(error);
        context.setStatus(streamFailure);
      }
    };

    const {width, height} = NEURAL_GLOBE_GRID;
    publishFrame(displayed);
    showFrame();
    // Let the host register the cold graph before the remaining frames replace it.
    const receiveTimer = setTimeout(() => void receiveRemainingFrames(), 0);

    return {
      getCompiledGraphs: () => [...stream.getCompiledGraphs(), ...playback.getCompiledGraphs()],
      getTimingGraphs: () => [],
      encode(_commandEncoder, frame) {
        // Keep the playhead from continually superseding its own pending decode on a slow GPU.
        // Only autoplay uses the clock's step grid. Paused seeks use the supplied position.
        if (
          isActive() &&
          context.options.play &&
          !decoding &&
          frames.length === NEURAL_GLOBE_FRAME_COUNT
        ) {
          clock.advance(frame);
        }
      },
      getLayers() {
        const {display} = context.options;
        const showError = display === 'absoluteError';
        return [
          new SpatialAnalysisRasterLayer({
            id: 'neural-globe-field',
            coordinateSystem: COORDINATE_SYSTEM.LNGLAT,
            bounds: NEURAL_GLOBE_BOUNDS,
            gridSize: [width, height],
            rowOrigin: 'north',
            // Sub-quads meet at every row boundary in Mercator, including at high latitudes.
            tessellation: height,
            values: buffers[display],
            colormap: showError ? 'inferno' : 'diverging',
            valueRange: showError ? NEURAL_GLOBE_ERROR_RANGE : NEURAL_GLOBE_FIELD_RANGE
          })
        ];
      },
      setOption(option) {
        if (!isActive()) return;
        if (option === 'frameIndex') {
          // Playback writes the option from the Deck effect. Update the layer outside that draw.
          queueMicrotask(showFrame);
        }
        if (option === 'display') {
          context.requestLayers();
          context.refreshTooltip();
        }
      },
      getTooltip({coordinate}) {
        const sample = coordinate && getNeuralGlobeSample(displayed, coordinate);
        if (!sample) return null;
        return {
          title: `Frame ${formatNeuralGlobePosition(displayed.frameIndex)}`,
          subtitle: `${sample.center[0].toFixed(1)}° lon, ${sample.center[1].toFixed(1)}° lat`,
          rows: [
            {
              label: 'Source',
              value: sample.source.toFixed(4),
              emphasis: context.options.display === 'source'
            },
            {
              label: 'Decoded',
              value: sample.decoded?.toFixed(4) ?? 'No data',
              emphasis: context.options.display === 'decoded'
            },
            {
              label: 'Absolute error',
              value: sample.absoluteError?.toFixed(4) ?? 'No data',
              emphasis: context.options.display === 'absoluteError'
            }
          ]
        };
      },
      destroy() {
        destroyed = true;
        clearTimeout(receiveTimer);
        signal.removeEventListener('abort', playback.destroy);
        playback.destroy();
        // Queues closure behind any in-flight readback, including when the timer never started.
        void stream.return(undefined).catch(() => {});
        resources.destroy();
      }
    };
  } catch (error) {
    signal.removeEventListener('abort', playback.destroy);
    playback.destroy();
    resources.destroy();
    await stream.return(undefined);
    throw error;
  }
}
