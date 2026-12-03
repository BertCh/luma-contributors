// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COORDINATE_SYSTEM} from '@deck.gl/core';
import {SpatialAnalysisRasterLayer} from '../../../engine/layers';
import {createPlaybackClock} from '../../../engine/playback';
import {SpatialAnalysisResources} from '../../../engine/resources';
import type {SceneContext, SceneInstance} from '../../scene';
import {
  getNeuralGlobeSample,
  NEURAL_GLOBE_BOUNDS,
  NEURAL_GLOBE_ERROR_RANGE,
  NEURAL_GLOBE_FIELD_RANGE,
  NEURAL_GLOBE_FRAME_COUNT,
  NEURAL_GLOBE_GRID,
  normalizeNeuralGlobeFrameIndex,
  type NeuralGlobeOptions
} from './neural-globe-field';
import {createNeuralGlobeFrames} from './neural-globe-stream';

export async function createNeuralGlobeScene(
  context: SceneContext<NeuralGlobeOptions>
): Promise<SceneInstance<NeuralGlobeOptions>> {
  const {device, signal} = context;
  const stream = createNeuralGlobeFrames(device, {signal});
  context.setStatus('Fitting the first frame on WebGPU…');
  const firstFrame = await stream.next();
  if (firstFrame.done) throw new Error('neural-globe source sequence is empty');

  const resources = new SpatialAnalysisResources(device, 'neural-globe-display');
  try {
    signal.throwIfAborted();
    const frames = [firstFrame.value];
    let displayed = firstFrame.value;
    let destroyed = false;
    let failure: string | undefined;
    const buffers = {
      source: resources.createBuffer('source', displayed.source),
      decoded: resources.createBuffer('decoded', displayed.decoded),
      absoluteError: resources.createBuffer('absolute-error', displayed.absoluteError)
    };
    const clock = createPlaybackClock(
      context,
      {time: 'frameIndex', play: 'play'},
      {range: [0, NEURAL_GLOBE_FRAME_COUNT - 1], rate: 0.8, step: 1, notify: true}
    );

    const showFrame = () => {
      const requested = normalizeNeuralGlobeFrameIndex(context.options.frameIndex);
      if (requested !== context.options.frameIndex) context.setOptions({frameIndex: requested});
      const next = frames[requested];
      if (next && displayed !== next) {
        displayed = next;
        buffers.source.write(next.source);
        buffers.decoded.write(next.decoded);
        buffers.absoluteError.write(next.absoluteError);
      }
      context.setStatus(
        failure ??
          (next
            ? `${frames.length} of ${NEURAL_GLOBE_FRAME_COUNT} frames ready`
            : `Preparing frame ${requested + 1}. Showing frame ${displayed.frameIndex + 1}.`)
      );
      context.setReadout('frame', `${displayed.frameIndex + 1} / ${NEURAL_GLOBE_FRAME_COUNT}`);
      context.setReadout('rmse', displayed.rootMeanSquareError.toFixed(4));
      context.setReadout('maximumError', displayed.maximumAbsoluteError.toFixed(4));
      context.setReadout('decodeTime', `${displayed.decodeMilliseconds.toFixed(1)} ms`);
      context.setReadout(
        'size',
        `${displayed.encodedByteLength} B / ${displayed.sourceByteLength.toLocaleString()} B` +
          ` (${(displayed.sourceByteLength / displayed.encodedByteLength).toFixed(1)}×)`
      );
      context.setReadout(
        'fit',
        `${displayed.frameIndex === 0 ? 'Cold start' : 'Previous frame'} · ` +
          `${displayed.iterationCount} updates${displayed.iterationLimitReached ? ' · budget reached' : ''}`
      );
      context.requestLayers();
      context.refreshTooltip();
    };

    const receiveRemainingFrames = async () => {
      try {
        for await (const next of stream) {
          if (destroyed || signal.aborted) break;
          frames.push(next);
          showFrame();
        }
      } catch (error) {
        if (destroyed || signal.aborted) return;
        failure = error instanceof Error ? error.message : String(error);
        context.setStatus(failure);
      }
    };

    const {width, height} = NEURAL_GLOBE_GRID;
    showFrame();
    // Let the host register the cold graph before the remaining frames replace it.
    const receiveTimer = setTimeout(() => void receiveRemainingFrames(), 0);

    return {
      getCompiledGraphs: stream.getCompiledGraphs,
      getTimingGraphs: () => [],
      encode(_commandEncoder, frame) {
        // The finite stream submits independently of Deck's render loop. Playback only presents
        // completed frame snapshots, leaving the render encoder to Deck.
        if (frames.length === NEURAL_GLOBE_FRAME_COUNT) clock.advance(frame);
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
        if (option === 'frameIndex') {
          // Playback writes the option from the Deck effect. Update the layer outside that draw.
          queueMicrotask(() => {
            if (!destroyed && !signal.aborted) showFrame();
          });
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
          title: `Frame ${displayed.frameIndex + 1}`,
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
        // Queues closure behind any in-flight readback, including when the timer never started.
        void stream.return(undefined).catch(() => {});
        resources.destroy();
      }
    };
  } catch (error) {
    resources.destroy();
    await stream.return(undefined);
    throw error;
  }
}
