// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUTemporalLabelPlacement,
  GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH,
  getGPUTemporalLabelPlacementParameterValues,
  type GPUTemporalLabelPlacementStatus
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {addKernel} from './shared/shape-segments';
import {parameters} from './temporal-label-placement.parameters';

const SCREEN_HEIGHT = 512;
const REST = [0.5, 0.5] as const;
const CLUSTER_CENTERS = [
  [0.27, 0.29],
  [0.73, 0.29],
  [0.27, 0.69],
  [0.73, 0.69]
];
const LABEL_COUNT = CLUSTER_CENTERS.length * 3;
const GRID = {cellSize: 128, gap: 4} as const;

export default defineOperationRun({
  parameters,
  caption: 'Pan a synthetic scene to see which label boxes persist or fade in.',
  createInputs({world}) {
    const width = Math.round(world.width * SCREEN_HEIGHT);
    const anchors = new Float32Array(LABEL_COUNT * 2);
    const sizes = new Float32Array(LABEL_COUNT * 2);
    const tiers = new Uint32Array(LABEL_COUNT);
    const visibility = new Float32Array(LABEL_COUNT);
    for (const [cluster, [centerX, centerY]] of CLUSTER_CENTERS.entries()) {
      const firstRow = cluster * 3;
      for (let offset = 0; offset < 3; offset++) {
        const row = firstRow + offset;
        // As in the GPU replay, two incumbents share an anchor and a higher tier enters later.
        anchors.set(
          [
            Math.round(centerX * width),
            Math.round(centerY * SCREEN_HEIGHT) + (offset === 0 ? 45 : 0)
          ],
          row * 2
        );
        sizes.set(
          [
            Math.min(96, Math.max(1, Math.round(width * (offset === 0 ? 0.14 : 0.105)))),
            offset === 0 ? 27 : 22
          ],
          row * 2
        );
        tiers[row] = offset === 0 ? 2 : 1;
        visibility[row] = offset === 0 ? 0.125 : 1;
      }
    }
    return {width, anchors, sizes, tiers, visibility, camera: {x: 0, y: 0}};
  },
  build(builder, inputs) {
    const sizes = builder.upload('sizes', 'float32x2', inputs.sizes);
    const tiers = builder.upload('tiers', 'uint32', inputs.tiers);
    const emptyHistory = new Uint32Array(LABEL_COUNT * 4);
    const history = builder.upload('history', 'uint32x4', emptyHistory);
    const currentAnchors = new Float32Array(inputs.anchors.length);
    const currentVisibility = new Float32Array(LABEL_COUNT);
    const controls = builder.allocate(
      'controls',
      'float32',
      GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH
    );
    const anchors = builder.allocate('current-anchors', 'float32x2', LABEL_COUNT);
    const visibility = builder.allocate('current-visibility', 'float32', LABEL_COUNT);
    const count = builder.allocate('current-count', 'uint32', 1);
    const appearances = builder.allocate('current-appearances', 'uint32', 1);

    function addFrame(frame: 'previous' | 'current') {
      const boxes = builder.allocate(`${frame}-boxes`, 'float32x4', LABEL_COUNT);
      const opacity = builder.allocate(`${frame}-opacity`, 'float32', LABEL_COUNT);
      const validity = builder.allocate(`${frame}-validity`, 'uint32', LABEL_COUNT);
      const statusView = (name: keyof GPUTemporalLabelPlacementStatus & string) =>
        builder.allocate(`${frame}-status-${name}`, 'uint32', 1).view;
      const isCurrent = frame === 'current';
      builder.graph.add(
        new GPUTemporalLabelPlacement({
          id: frame,
          anchors: isCurrent
            ? anchors.view
            : builder.upload('previous-anchors', 'float32x2', inputs.anchors).view,
          labelSizes: sizes.view,
          priorityTiers: tiers.view,
          visibilityFractions: isCurrent
            ? visibility.view
            : builder.upload('previous-visibility', 'float32', inputs.visibility).view,
          parameters: isCurrent
            ? controls.view
            : builder.upload(
                'previous-controls',
                'float32',
                getGPUTemporalLabelPlacementParameterValues({...GRID, opacityIncrease: 1})
              ).view,
          state: history.view,
          candidatePositions: ['right', 'left'],
          gridSize: 32,
          maximumIterations: 6,
          output: {
            chosenPositions: builder.allocate(`${frame}-choices`, 'uint32', LABEL_COUNT).view,
            boxes: boxes.view,
            opacity: opacity.view,
            validity: validity.view,
            status: {
              count: isCurrent ? count.view : statusView('count'),
              unresolvedCount: statusView('unresolvedCount'),
              invalidCount: statusView('invalidCount'),
              candidateOverflow: statusView('candidateOverflow'),
              iterationCount: statusView('iterationCount'),
              converged: statusView('converged'),
              iterationLimitReached: statusView('iterationLimitReached'),
              approximation: statusView('approximation'),
              complete: statusView('complete'),
              validity: statusView('validity'),
              appearanceCount: isCurrent ? appearances.view : statusView('appearanceCount'),
              disappearanceCount: statusView('disappearanceCount')
            }
          }
        })
      );
      return {boxes, opacity, validity};
    }
    // Replay a fixed starting frame before the interactive frame on the same history buffer.
    addFrame('previous');
    const {boxes, opacity, validity} = addFrame('current');
    const corners = builder.allocate('box-corners', 'float32x2', LABEL_COUNT * 4);
    const cornerOpacity = builder.allocate('corner-opacity', 'float32', LABEL_COUNT * 4);
    const points = builder.allocate('screen-points', 'float32x2', LABEL_COUNT);
    const edgeIndices = new Uint32Array(LABEL_COUNT * 8);
    for (let index = 0; index < LABEL_COUNT * 4; index++) {
      edgeIndices.set([index, 4 * Math.floor(index / 4) + ((index + 1) % 4)], 2 * index);
    }
    const edges = builder.upload('box-edges', 'uint32x2', edgeIndices);
    addKernel(builder, {
      id: 'draw-temporal-boxes',
      invocationCount: LABEL_COUNT,
      bindings: [
        {name: 'anchors', buffer: anchors, access: 'read'},
        {name: 'boxes', buffer: boxes, access: 'read'},
        {name: 'opacity', buffer: opacity, access: 'read'},
        {name: 'validity', buffer: validity, access: 'read'},
        {name: 'corners', buffer: corners, access: 'read_write'},
        {name: 'cornerOpacity', buffer: cornerOpacity, access: 'read_write'},
        {name: 'points', buffer: points, access: 'read_write'}
      ],
      body: `let anchorBase = anchorsOffset + 2u * index;
  points[pointsOffset + 2u * index] = anchors[anchorBase] / ${SCREEN_HEIGHT}.0;
  points[pointsOffset + 2u * index + 1u] = 1.0 - anchors[anchorBase + 1u] / ${SCREEN_HEIGHT}.0;
  let drawable = validity[validityOffset + index] != 0u;
  let boxBase = boxesOffset + 4u * index;
  for (var corner = 0u; corner < 4u; corner++) {
    let xIndex = select(0u, 2u, corner == 1u || corner == 2u);
    let yIndex = select(1u, 3u, corner >= 2u);
    let vertex = 4u * index + corner;
    corners[cornersOffset + 2u * vertex] = select(-2.0, boxes[boxBase + xIndex] / ${SCREEN_HEIGHT}.0, drawable);
    corners[cornersOffset + 2u * vertex + 1u] = select(-2.0, 1.0 - boxes[boxBase + yIndex] / ${SCREEN_HEIGHT}.0, drawable);
    cornerOpacity[cornerOpacityOffset + vertex] = select(0.0, opacity[opacityOffset + index], drawable);
  }`
    });
    return {
      outputs: {points, corners, edges, cornerOpacity, count, appearances},
      update(values) {
        history.write(emptyHistory);
        for (let row = 0; row < LABEL_COUNT; row++) {
          const offset = row % 3;
          const parallax = offset === 1 ? 2 : 1;
          const horizontal = inputs.anchors[2 * row] + inputs.camera.x * parallax;
          currentAnchors[2 * row] = horizontal;
          currentAnchors[2 * row + 1] = inputs.anchors[2 * row + 1] + inputs.camera.y;
          // A synthetic depth strip in screen space supplies visibility fractions.
          currentVisibility[row] = Math.min(1, Math.abs(horizontal / inputs.width - 0.5) * 8);
        }
        anchors.write(currentAnchors);
        visibility.write(currentVisibility);
        controls.write(
          getGPUTemporalLabelPlacementParameterValues({
            ...GRID,
            maximumAppearances: values.maximumAppearances,
            maximumDisappearances: 2,
            opacityIncrease: values.opacityIncrease
          })
        );
      }
    };
  },
  interaction: {
    kind: 'drag',
    hint: 'pan the camera',
    rest: REST,
    resolve(pointer, {inputs, outputs, peek}) {
      const x = Math.round((pointer.unitX - REST[0]) * inputs.width * 0.26);
      const y = Math.round((pointer.unitY - REST[1]) * SCREEN_HEIGHT * 0.19);
      const rerun = x !== inputs.camera.x || y !== inputs.camera.y;
      inputs.camera.x = x;
      inputs.camera.y = y;
      const visible = peek(outputs.count)?.[0];
      const entered = peek(outputs.appearances)?.[0];
      return {
        rerun,
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `${visible ?? '…'} drawn · ${entered ?? '…'} admitted`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.points, radius: 2.6},
    {
      layer: 'segments',
      nodes: outputs.corners,
      edges: outputs.edges,
      values: outputs.cornerOpacity,
      range: [0, 1],
      fade: true,
      radius: 1.8
    }
  ]
});
