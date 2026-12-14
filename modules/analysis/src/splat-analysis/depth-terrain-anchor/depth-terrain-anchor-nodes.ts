// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUConvolution, GPUHistogram, GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  ANCHOR_NUMERICS,
  CLASSIFY_DECLARATIONS,
  CLASSIFY_PIXELS,
  EXPAND_FULL_SUPPORT,
  FRAME_DECLARATIONS,
  FULL_SUPPORT_DECLARATIONS,
  GAUSSIAN_DECLARATIONS,
  GAUSSIAN_TAPS,
  MASK_TERRAIN_RANGE,
  NORMALIZE_GAUSSIAN_TAPS,
  PREPARE_DECLARATIONS,
  PREPARE_PIXELS,
  PUBLISH_PIXELS,
  VALIDATE_FRAME
} from './depth-terrain-anchor-kernels';
import {
  BUILD_PREDICTED_KEYS,
  BUILD_TERRAIN_KEYS,
  COUNT_FIT_DECLARATIONS,
  COUNT_FIT_SAMPLES,
  CURVE_DECLARATIONS,
  GET_BIN_MEDIANS,
  GET_QUANTILE_EDGES,
  INITIAL_KNOT_DECLARATIONS,
  INITIAL_KNOT_SCAN,
  KNOT_SCAN_DECLARATIONS,
  KNOT_STATUS_DECLARATIONS,
  MEDIAN_DECLARATIONS,
  PREDICTED_KEY_DECLARATIONS,
  PUBLISH_CURVE,
  PUBLISH_FIT_STATUS,
  QUANTILE_DECLARATIONS,
  SCAN_KNOTS,
  SEED_CORRECTION,
  SEED_DECLARATIONS,
  TERRAIN_KEY_DECLARATIONS
} from './depth-terrain-anchor-fit-kernels';
import {
  COLOR_TILE_DECLARATIONS,
  COLOR_MERGE_DECLARATIONS,
  READ_COLOR_TILES,
  MERGE_COLOR_TILES,
  LIFT_ATTRIBUTE_DECLARATIONS,
  LIFT_ATTRIBUTES,
  LIFT_DECLARATIONS,
  LIFT_GEOMETRY
} from './depth-terrain-anchor-lift-kernels';
import {
  COLOR_TILE_AXIS,
  DEPTH_ANCHOR_WORKGROUP_SIZE,
  HISTOGRAM_SUBBINS
} from './depth-terrain-anchor-parameters';
import type {DepthTerrainAnchorPlan} from './gpu-depth-terrain-anchor';

export function createDepthTerrainAnchorNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: DepthTerrainAnchorPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    width,
    pixelCount,
    stride,
    liftWidth,
    liftHeight,
    binCount,
    correctionRadius,
    fullFootprintFits,
    convolutions,
    inputs,
    output
  } = plan;
  const {
    parameters,
    predictedDepth,
    modelValidity,
    terrainRange,
    terrainValidity,
    skyMask,
    objectMask,
    modelComplete,
    terrainComplete,
    normals,
    colors
  } = inputs;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const kernel = (name: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: id,
        workgroupSize: DEPTH_ANCHOR_WORKGROUP_SIZE,
        ...props
      })
    );
  };
  const floats = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const parameterBinding = read('parameters', parameters);

  const frame = createTransientView(graph, `${id}-frame`, 'uint32', 1);
  kernel('validate-frame', {
    invocationCount: 1,
    declarations: FRAME_DECLARATIONS,
    constants: {
      HAS_MODEL_COMPLETE: Number(modelComplete !== undefined),
      HAS_TERRAIN_COMPLETE: Number(terrainComplete !== undefined)
    },
    bindings: [
      parameterBinding,
      read('modelComplete', modelComplete ?? modelValidity),
      read('terrainComplete', terrainComplete ?? modelValidity),
      write('frame', frame)
    ],
    body: VALIDATE_FRAME
  });

  let usableTerrain = terrainRange;
  if (terrainValidity) {
    usableTerrain = floats('masked-terrain', pixelCount);
    kernel('mask-terrain', {
      invocationCount: pixelCount,
      declarations: ANCHOR_NUMERICS,
      bindings: [
        read('terrainRange', terrainRange),
        read('terrainValidity', terrainValidity),
        write('maskedTerrain', usableTerrain)
      ],
      body: MASK_TERRAIN_RANGE
    });
  }
  const prepared = createTransientView(graph, `${id}-prepared`, 'float32x4', pixelCount);
  kernel('prepare-pixels', {
    invocationCount: pixelCount,
    declarations: PREPARE_DECLARATIONS,
    constants: {
      IMAGE_WIDTH: width,
      HAS_SKY: Number(skyMask !== undefined),
      HAS_OBJECTS: Number(objectMask !== undefined)
    },
    bindings: [
      parameterBinding,
      read('frame', frame),
      read('predictedDepth', predictedDepth),
      read('modelValidity', modelValidity),
      read('terrainRange', usableTerrain),
      read('sky', skyMask ?? modelValidity),
      read('objects', objectMask ?? modelValidity),
      write('prepared', prepared)
    ],
    body: PREPARE_PIXELS
  });

  const eligibleKeys = createTransientView(graph, `${id}-eligible-keys`, 'uint32', pixelCount);
  kernel('predicted-keys', {
    invocationCount: pixelCount,
    declarations: PREDICTED_KEY_DECLARATIONS,
    bindings: [parameterBinding, read('prepared', prepared), write('eligibleKeys', eligibleKeys)],
    body: BUILD_PREDICTED_KEYS
  });
  const sortedKeys = createTransientView(graph, `${id}-sorted-keys`, 'uint32', pixelCount);
  const sortedPayload = createTransientView(graph, `${id}-sorted-payload`, 'uint32', pixelCount);
  nodes.push(
    ...new GPUSort({
      id: `${id}-fit-sort`,
      keys: eligibleKeys,
      values: eligibleKeys,
      outputKeys: sortedKeys,
      outputValues: sortedPayload
    }).getCommandNodes(graph)
  );

  const eligibleCount = createTransientView(graph, `${id}-eligible-count`, 'uint32', 1);
  kernel('fit-population', {
    invocationCount: 1,
    declarations: COUNT_FIT_DECLARATIONS,
    constants: {PIXEL_COUNT: pixelCount},
    bindings: [read('sortedKeys', sortedKeys), write('eligibleCount', eligibleCount)],
    body: COUNT_FIT_SAMPLES
  });
  const binConstants = {BIN_COUNT: binCount};
  const edges = floats('quantile-edges', binCount + 1);
  kernel('quantile-edges', {
    invocationCount: edges.length,
    declarations: QUANTILE_DECLARATIONS,
    constants: binConstants,
    bindings: [
      read('sortedKeys', sortedKeys),
      read('eligibleCount', eligibleCount),
      write('edges', edges)
    ],
    body: GET_QUANTILE_EDGES
  });
  const terrainKeys = createTransientView(graph, `${id}-terrain-keys`, 'uint32', pixelCount);
  kernel('terrain-histogram-keys', {
    invocationCount: pixelCount,
    declarations: TERRAIN_KEY_DECLARATIONS,
    constants: binConstants,
    bindings: [
      parameterBinding,
      read('prepared', prepared),
      read('edges', edges),
      write('terrainKeys', terrainKeys)
    ],
    body: BUILD_TERRAIN_KEYS
  });
  const histogramLength = binCount * HISTOGRAM_SUBBINS;
  const terrainHistogram = createTransientView(
    graph,
    `${id}-terrain-counts`,
    'uint32',
    histogramLength
  );
  nodes.push(
    ...new GPUHistogram({
      id: `${id}-terrain-histogram`,
      input: terrainKeys,
      output: terrainHistogram,
      domain: [0, histogramLength]
    }).getCommandNodes(graph)
  );

  const rawKnots = createTransientView(graph, `${id}-raw-knots`, 'float32x2', binCount);
  kernel('bin-medians', {
    invocationCount: binCount,
    declarations: MEDIAN_DECLARATIONS,
    constants: binConstants,
    bindings: [
      parameterBinding,
      read('sortedKeys', sortedKeys),
      read('eligibleCount', eligibleCount),
      read('edges', edges),
      read('terrainHistogram', terrainHistogram),
      write('rawKnots', rawKnots)
    ],
    body: GET_BIN_MEDIANS
  });
  let knotScan = createTransientView(graph, `${id}-knot-state-first`, 'uint32x3', binCount);
  kernel('initialize-knot-state', {
    invocationCount: binCount,
    declarations: INITIAL_KNOT_DECLARATIONS,
    bindings: [read('rawKnots', rawKnots), write('scanOutput', knotScan)],
    body: INITIAL_KNOT_SCAN
  });
  if (binCount > 1) {
    let alternate = createTransientView(graph, `${id}-knot-state-second`, 'uint32x3', binCount);
    for (let distance = 1; distance < binCount; distance *= 2) {
      kernel(`scan-knots-${distance}`, {
        invocationCount: binCount,
        declarations: KNOT_SCAN_DECLARATIONS,
        constants: {...binConstants, DISTANCE: distance},
        bindings: [read('scanInput', knotScan), write('scanOutput', alternate)],
        body: SCAN_KNOTS
      });
      [knotScan, alternate] = [alternate, knotScan];
    }
  }
  kernel('monotone-curve', {
    invocationCount: binCount,
    declarations: CURVE_DECLARATIONS,
    bindings: [
      read('rawKnots', rawKnots),
      read('scanInput', knotScan),
      write('curve', output.curve)
    ],
    body: PUBLISH_CURVE
  });
  kernel('fit-status', {
    invocationCount: 1,
    declarations: KNOT_STATUS_DECLARATIONS,
    constants: binConstants,
    bindings: [
      read('scanInput', knotScan),
      write('complete', output.status.complete),
      write('approximation', output.status.approximation)
    ],
    body: PUBLISH_FIT_STATUS
  });

  const curveByPixel = floats('curve-by-pixel', pixelCount);
  const residuals = floats('residuals', pixelCount);
  const support = floats('support', pixelCount);
  kernel('seed-correction', {
    invocationCount: pixelCount,
    declarations: SEED_DECLARATIONS,
    constants: binConstants,
    bindings: [
      parameterBinding,
      read('prepared', prepared),
      read('curve', output.curve),
      read('edges', edges),
      read('scanInput', knotScan),
      write('curveByPixel', curveByPixel),
      write('numerator', residuals),
      write('denominator', support)
    ],
    body: SEED_CORRECTION
  });

  let numerator = residuals;
  let denominator = support;
  let fullSupport = support;
  if (convolutions) {
    const tapCount = 2 * correctionRadius + 1;
    const taps = floats('gaussian-taps', tapCount);
    const weightSum = floats('gaussian-weight-sum', 1);
    const normalizedTaps = floats('gaussian-normalized', tapCount);
    kernel('gaussian-taps', {
      invocationCount: tapCount,
      declarations: GAUSSIAN_DECLARATIONS,
      constants: {RADIUS: correctionRadius},
      bindings: [parameterBinding, read('frame', frame), write('taps', taps)],
      body: GAUSSIAN_TAPS
    });
    nodes.push(
      ...new GPUReduction({
        id: `${id}-gaussian-weight-sum`,
        input: taps,
        output: weightSum,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    kernel('normalize-gaussian', {
      invocationCount: tapCount,
      bindings: [
        read('taps', taps),
        read('weightSum', weightSum),
        write('normalizedTaps', normalizedTaps)
      ],
      body: NORMALIZE_GAUSSIAN_TAPS
    });

    numerator = floats('smoothed-residuals', pixelCount);
    denominator = floats('smoothed-support', pixelCount);
    const horizontal = floats('horizontal', pixelCount);
    const tapView = (radius: number) =>
      graph.createDataView(normalizedTaps.buffer, {
        format: 'float32',
        length: 2 * radius + 1,
        byteOffset: 4 * (correctionRadius - radius)
      });
    const horizontalTaps = tapView(convolutions.horizontal.radius);
    const verticalTaps = tapView(convolutions.vertical.radius);
    for (const [name, seed, result] of [
      ['residuals', residuals, numerator],
      ['support', support, denominator]
    ] as const) {
      const convolution = {width, height: pixelCount / width, boundary: 'zero'} as const;
      nodes.push(
        ...new GPUConvolution({
          ...convolution,
          id: `${id}-${name}-horizontal`,
          input: seed,
          output: horizontal,
          kernel: horizontalTaps,
          kernelWidth: horizontalTaps.length,
          kernelHeight: 1,
          strategy: convolutions.horizontal.strategy
        }).getCommandNodes(graph),
        ...new GPUConvolution({
          ...convolution,
          id: `${id}-${name}-vertical`,
          input: horizontal,
          output: result,
          kernel: verticalTaps,
          kernelWidth: 1,
          kernelHeight: verticalTaps.length,
          strategy: convolutions.vertical.strategy
        }).getCommandNodes(graph)
      );
    }

    if (fullFootprintFits) {
      // Test the endpoint threshold against exact seed coverage, independent of convolution rounding.
      const scratch = floats('correction-full-support', pixelCount);
      let destination = horizontal;
      for (const [axis, length, axisStride] of [
        ['horizontal', width, 1],
        ['vertical', pixelCount / width, width]
      ] as const) {
        for (let span = 1; span < tapCount; ) {
          const nextSpan = Math.min(2 * span, tapCount);
          kernel(`full-support-${axis}-${nextSpan}`, {
            invocationCount: pixelCount,
            declarations: FULL_SUPPORT_DECLARATIONS,
            constants: {AXIS_LENGTH: length, AXIS_STRIDE: axisStride, SHIFT: nextSpan - span},
            bindings: [
              parameterBinding,
              read('spans', fullSupport),
              write('coverage', destination)
            ],
            body: EXPAND_FULL_SUPPORT
          });
          fullSupport = destination;
          destination = destination === horizontal ? scratch : horizontal;
          span = nextSpan;
        }
      }
    }
  }

  const pixels = createTransientView(graph, `${id}-pixel-results`, 'float32x4', pixelCount);
  kernel('classify', {
    invocationCount: pixelCount,
    declarations: CLASSIFY_DECLARATIONS,
    constants: {
      HAS_SKY: Number(skyMask !== undefined),
      CORRECTION_RADIUS: correctionRadius,
      IMAGE_WIDTH: width,
      FULL_FOOTPRINT_FITS: Number(fullFootprintFits)
    },
    bindings: [
      parameterBinding,
      read('fullSupport', fullSupport),
      read('prepared', prepared),
      read('curveByPixel', curveByPixel),
      read('complete', output.status.complete),
      read('numerator', numerator),
      read('denominator', denominator),
      write('pixels', pixels)
    ],
    body: CLASSIFY_PIXELS
  });
  kernel('publish-pixels', {
    invocationCount: pixelCount,
    declarations: ANCHOR_NUMERICS,
    bindings: [
      read('pixels', pixels),
      write('range', output.range),
      write('correction', output.correction),
      write('pixelClasses', output.pixelClasses),
      write('validity', output.validity)
    ],
    body: PUBLISH_PIXELS
  });

  const splatCount = liftWidth * liftHeight;
  const splats = output.splats;
  const lifted = createTransientView(graph, `${id}-lifted`, 'uint32', splatCount);
  const liftConstants = {IMAGE_WIDTH: width, LIFT_WIDTH: liftWidth, STRIDE: stride};
  kernel('lift-geometry', {
    invocationCount: splatCount,
    declarations: LIFT_DECLARATIONS,
    constants: {
      ...liftConstants,
      LIFT_HEIGHT: liftHeight,
      HAS_NORMALS: Number(normals !== undefined)
    },
    bindings: [
      parameterBinding,
      read('pixels', pixels),
      read('normals', normals ?? parameters),
      write('positions', splats.positions),
      write('scales', splats.scales),
      write('rotations', splats.rotations),
      write('opacities', splats.opacities),
      write('lifted', lifted)
    ],
    body: LIFT_GEOMETRY
  });
  let colorSums: GraphDataView = modelValidity;
  if (colors) {
    let tileCountAxis = Math.ceil(stride / COLOR_TILE_AXIS);
    let tiles = createTransientView(
      graph,
      `${id}-color-tiles`,
      'uint32x4',
      splatCount * tileCountAxis ** 2
    );
    kernel('read-color-tiles', {
      invocationCount: tiles.length,
      declarations: COLOR_TILE_DECLARATIONS,
      constants: {...liftConstants, TILE_COUNT_AXIS: tileCountAxis},
      bindings: [read('imageColors', colors), write('colorSums', tiles)],
      body: READ_COLOR_TILES
    });
    while (tileCountAxis > 1) {
      const nextAxis = Math.ceil(tileCountAxis / 2);
      const merged = createTransientView(
        graph,
        `${id}-color-axis-${nextAxis}`,
        'uint32x4',
        splatCount * nextAxis ** 2
      );
      kernel(`merge-color-axis-${nextAxis}`, {
        invocationCount: merged.length,
        declarations: COLOR_MERGE_DECLARATIONS,
        constants: {SOURCE_AXIS: tileCountAxis, DESTINATION_AXIS: nextAxis},
        bindings: [read('children', tiles), write('colorSums', merged)],
        body: MERGE_COLOR_TILES
      });
      tiles = merged;
      tileCountAxis = nextAxis;
    }
    colorSums = tiles;
  }
  kernel('lift-attributes', {
    invocationCount: splatCount,
    declarations: LIFT_ATTRIBUTE_DECLARATIONS,
    constants: {STRIDE: stride, HAS_COLORS: Number(colors !== undefined)},
    bindings: [
      read('lifted', lifted),
      read('colorSums', colorSums),
      write('mask', splats.mask),
      write('semanticIds', splats.semanticIds),
      write('colors', splats.colors)
    ],
    body: LIFT_ATTRIBUTES
  });

  return nodes;
}
