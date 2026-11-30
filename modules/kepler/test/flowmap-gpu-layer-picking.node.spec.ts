// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {LayerContext, PickingInfo} from '@deck.gl/core';
import {setImmediate} from 'node:timers/promises';
import {expect, test, vi} from 'vitest';
import {GPUFlowLinesLayer} from '../../../examples/deck/kepler-compute/gpu-layers/layers/gpu-flow-lines-layer';
import {
  FLOWMAP_DATA_ACCESSORS,
  FlowmapGPULayer,
  type FlowmapGPULayerProps
} from '../../../examples/deck/kepler-compute/src/flowmap-gpu-layer';

const flow = {sourceId: 1, targetId: 2, count: 12};
const lineAttributes = {
  length: 1,
  attributes: {
    getSourcePosition: {value: new Float64Array([0, 0]), size: 2},
    getTargetPosition: {value: new Float64Array([1, 1]), size: 2},
    getThickness: {value: new Float32Array([0.5]), size: 1},
    getColor: {value: new Uint8Array([255, 0, 0, 255]), size: 4},
    getEndpointOffsets: {value: new Float32Array([0, 0]), size: 2}
  }
};

function createFlowmap() {
  const onHover = vi.fn();
  const onClick = vi.fn();
  const getFlowByIndex = vi.fn(async (index: number) => (index === 0 ? flow : undefined));
  const dataProvider: Pick<
    FlowmapGPULayerProps['dataProvider'],
    'getFlowByIndex' | 'getLocationById'
  > = {getFlowByIndex, getLocationById: async id => ({id})};
  const layer = new FlowmapGPULayer({
    id: 'flowmap',
    data: 1,
    dataProvider: dataProvider as FlowmapGPULayerProps['dataProvider'],
    ...FLOWMAP_DATA_ACCESSORS,
    onHover,
    onClick
  });
  layer.initializeState({} as LayerContext);
  layer.state.layersData = {
    lineAttributes,
    circleAttributes: {
      length: 0,
      attributes: {
        getPosition: {value: new Float64Array(), size: 2},
        getColor: {value: new Uint8Array(), size: 4},
        getInRadius: {value: new Float32Array(), size: 1},
        getOutRadius: {value: new Float32Array(), size: 1}
      }
    }
  };
  const sourceLayer = new GPUFlowLinesLayer({
    id: 'flowmap-straight-flow-lines',
    data: lineAttributes
  });
  const hit: PickingInfo = {
    layer,
    sourceLayer,
    index: 0,
    picked: true,
    color: null,
    x: 20,
    y: 30,
    pixelRatio: 1
  };
  const leave: PickingInfo = {...hit, index: -1, picked: false, x: -1, y: -1};
  return {layer, sourceLayer, hit, leave, onHover, onClick, getFlowByIndex};
}

test('flowmap only supplies a cached object for a hit on the same source and index', async () => {
  const {layer, sourceLayer, hit, leave, onHover} = createFlowmap();
  const event = {type: 'pointermove'};
  layer.onHover(hit, event);
  await setImmediate();
  expect(onHover).toHaveBeenCalledWith(
    expect.objectContaining({
      object: {type: 'flow', flow, origin: {id: 1}, dest: {id: 2}, count: 12}
    }),
    event
  );
  const renderedAgain = {...hit, sourceLayer: sourceLayer.clone({})};
  expect(layer.getPickingInfo({info: renderedAgain})).toEqual({
    ...renderedAgain,
    object: onHover.mock.calls[0][0].object
  });

  for (const info of [
    leave,
    {...hit, picked: false},
    {...hit, index: -1},
    {...hit, index: 1},
    {...hit, sourceLayer: sourceLayer.clone({id: 'different-source'})},
    {...hit, sourceLayer: sourceLayer.clone({data: {...lineAttributes}})},
    {...hit, sourceLayer: null},
    {...hit, object: {alreadyPicked: true}}
  ]) {
    expect(layer.getPickingInfo({info})).toBe(info);
  }

  const leaveEvent = {type: 'pointerleave'};
  expect(layer.state.highlightedObject).toMatchObject({type: 'flow'});
  expect(layer.onHover(leave, leaveEvent)).toBe(false);
  expect(layer.state.highlightedObject).toBeUndefined();
  expect(layer.getPickingInfo({info: hit})).toBe(hit);
  expect(onHover).toHaveBeenLastCalledWith(undefined, leaveEvent);
});

test('a miss clears hover immediately and pending results cannot restore the cache', async () => {
  const {layer, hit, leave, onHover, onClick, getFlowByIndex} = createFlowmap();
  let finishFlow!: (value: typeof flow) => void;
  const pendingFlow = new Promise<typeof flow>(resolve => {
    finishFlow = resolve;
  });
  getFlowByIndex.mockReturnValue(pendingFlow);
  const hoverEvent = {type: 'pointermove'};
  const clickEvent = {type: 'click'};
  const leaveEvent = {type: 'pointerleave'};
  const clock = vi.spyOn(Date, 'now').mockReturnValue(100);
  try {
    layer.onHover(hit, hoverEvent);
    layer.onClick(hit, clickEvent);
    expect(layer.state.highlightedObject).toMatchObject({type: 'flow'});
    layer.onHover(leave, leaveEvent);
    expect(layer.state.highlightedObject).toBeUndefined();
    expect(onHover).toHaveBeenCalledExactlyOnceWith(undefined, leaveEvent);
    expect(getFlowByIndex).toHaveBeenCalledTimes(2);

    finishFlow(flow);
    await setImmediate();
    expect(onHover).toHaveBeenCalledExactlyOnceWith(undefined, leaveEvent);
    expect(onClick).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({picked: true}),
      clickEvent
    );
    expect(layer.getPickingInfo({info: hit})).toBe(hit);
    expect(layer.state.highlightedObject).toBeUndefined();
  } finally {
    clock.mockRestore();
  }
});
