// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUFFT2D, makeGPUFFT2DStats, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {Buffer} from '@luma.gl/core/api';
import {createFlowAreaNodes} from './flow-cartogram-area-nodes';
import {
  createFlowAreaTotalNodes,
  FLOW_AREA_ERROR_WGSL,
  FLOW_AREA_TOTAL_WORD_COUNT
} from './flow-cartogram-area-error';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createPolygonDensityNodes, createRasterDensityNodes} from './flow-cartogram-density-nodes';
import {
  FLOW_GEOMETRY_INITIALIZE_BODY_WGSL,
  FLOW_GEOMETRY_INITIALIZE_WGSL,
  FLOW_GRID_STEP_WGSL,
  FLOW_GRID_WGSL,
  FLOW_PARAMETER_VALIDATION_WGSL,
  FLOW_PREPARE_DENSITY_WGSL,
  FLOW_SAMPLING_WGSL,
  FLOW_SPECTRUM_BODY_WGSL,
  FLOW_SPECTRUM_WGSL,
  FLOW_STEP_PROPOSAL_BODY_WGSL,
  FLOW_STEP_PROPOSAL_WGSL,
  FLOW_VALUE_RANGE_WGSL,
  FLOW_VELOCITY_WGSL
} from './flow-cartogram-kernels';
import {
  createFlowFractionalDensityNodes,
  MAXIMUM_FRACTIONAL_FLOW_CELLS,
  MAXIMUM_FRACTIONAL_FLOW_FEATURES,
  MAXIMUM_FRACTIONAL_FLOW_VERTICES
} from './flow-cartogram-fractional-nodes';
import {gateFlowCorrection, getFlowReductionShape} from './flow-cartogram-dispatch';
import {createFlowTopologyNodes} from './flow-cartogram-topology';
import {getOffsetRangeSearchSource} from '../../raster-analysis/polygon-rasterization/polygon-rasterization-parameters';
import type {GPUFlowCartogram} from './gpu-flow-cartogram';

// Prevent degenerate feature areas from dominating the relative error in float32 cell units.
const MINIMUM_LOCAL_AREA = 1e-6;

export function createFlowCartogramNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUFlowCartogram
): readonly GPUCommandNode<Parameters>[] {
  const {id, props, maximumIterations, maximumCorrections, crossingCapacity, edgeSubdivisionCount} =
    contributor;
  const {grid, parameters, values, positions, output} = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const fftWidth = width * 2;
  const fftHeight = height * 2;
  const fftCount = fftWidth * fftHeight;
  const vertexCount = positions.length;
  const featureCount = props.featureOffsets.length - 1;
  const polygonCount = props.polygonOffsets.length - 1;
  const ringCount = props.ringOffsets.length - 1;
  const movedVertexCount = output.positions.length;
  const sampleCount = movedVertexCount + cellCount;
  const scratch = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    count: number
  ) => createTransientView(graph, `${id}-${name}`, format, count);
  const kernel = (
    name: string,
    kernelProps: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ) =>
    createWGSLKernelNode(graph, {
      ...kernelProps,
      id: `${id}-${name}`,
      operation: 'GPUFlowCartogram'
    });
  const binding = getWGSLKernelBinding;
  const reduce = <Format extends 'float32' | 'uint32'>(
    name: string,
    input: GraphDataView<Format>,
    destination: GraphDataView<Format>,
    operation: 'sum' | 'min' | 'max' = 'sum'
  ) =>
    new GPUReduction({id: `${id}-${name}`, input, output: destination, operation}).getCommandNodes(
      graph
    );
  const scalar = (view: GraphDataView<'float32'>, row: number) =>
    graph.createDataView(view.buffer, {
      format: 'float32',
      length: 1,
      byteOffset: view.byteOffset + 4 * row
    });

  const points = scratch('trajectory-positions', 'float32x2', sampleCount);
  const movedLocalPositions = graph.createDataView(points.buffer, {
    format: 'float32x2',
    length: movedVertexCount
  });
  const initialSamples = scratch('initial-edge-samples', 'float32x2', movedVertexCount);
  const geometryFlags = scratch('geometry-flags', 'uint32', vertexCount);
  const geometryInvalid = scratch('geometry-invalid', 'uint32', 1);
  const geometry = {
    positions: scratch('source-local-positions', 'float32x2', vertexCount),
    featureOffsets: scratch('safe-feature-offsets', 'uint32', featureCount + 1),
    polygonOffsets: scratch('safe-polygon-offsets', 'uint32', polygonCount + 1),
    ringOffsets: scratch('safe-ring-offsets', 'uint32', ringCount + 1)
  };
  const movedGeometry = {
    ...geometry,
    positions: movedLocalPositions,
    ringOffsets: output.ringOffsets
  };
  const areas = scratch('areas', 'float32', featureCount);
  const weights = scratch('usable-weights', 'float32', featureCount);
  const featureFlags = scratch('feature-flags', 'uint32', featureCount);
  const featureInvalid = scratch('feature-invalid', 'uint32', 1);
  const totals = scratch('area-and-weight-totals', 'float32', 3);
  const originalAreaTotal = scratch(
    'exact-original-area-total',
    'uint32',
    FLOW_AREA_TOTAL_WORD_COUNT
  );
  const targetWeightTotal = scratch(
    'exact-target-weight-total',
    'uint32',
    FLOW_AREA_TOTAL_WORD_COUNT
  );

  const rawDensity = scratch('raw-density', 'float32', cellCount);
  const densityInvalid = props.densityRaster ? scratch('density-invalid', 'uint32', 1) : undefined;
  const diagnostics = scratch('density-diagnostics', 'uint32', 2);
  const rasterOverflow = graph.createDataView(diagnostics.buffer, {format: 'uint32', length: 1});
  const unresolvedCount = graph.createDataView(diagnostics.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  const correction = scratch('correction-state', 'uint32', 2);
  const rho = scratch('prepared-density', 'float32', cellCount);
  const fftDensity = scratch('reflected-density', 'float32x2', fftCount);
  const spectrum = scratch('density-spectrum', 'float32x2', fftCount);
  const flux = scratch('spatial-flux', 'float32x2', fftCount);
  const metrics = scratch('density-extrema', 'float32', 2);
  const proposal = scratch('step-proposal', 'float32x2', sampleCount);
  const stepErrors = scratch('step-errors', 'float32', sampleCount);
  const stepError = scratch('step-error', 'float32', 1);
  const stepReduction = reduce('adaptive-maximum-error', stepErrors, stepError, 'max');
  // Time, next proposed time, total attempts, validity, mean density, current flow attempts.
  const state = scratch('integration-state', 'float32', 6);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: 'GPUFlowCartogram',
    shapes: [
      [sampleCount],
      ...stepReduction.map(node => {
        const shape = getFlowReductionShape(node);
        validateRequirement(id, shape !== undefined, `missing dispatch geometry for ${node.id}`);
        return shape;
      })
    ]
  });
  // Each controller reads an indirect triple from one bank and arms at most one later
  // controller in the other. Distinct slots start disarmed on every flow and replay.
  const controllerSlotCount = Math.ceil(maximumIterations / 2);
  const controllerDispatches = ['even', 'odd'].map(parity =>
    createTransientView(
      graph,
      `${id}-${parity}-controllers`,
      'uint32',
      3 * Math.max(controllerSlotCount, 1),
      Buffer.STORAGE | Buffer.INDIRECT
    )
  );
  const areaErrors = scratch('area-errors', 'float32', featureCount);
  const maximumError = scratch('maximum-error', 'float32', 1);
  const cellDeclarations = `const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const FFT_WIDTH: u32 = ${fftWidth}u;
const FFT_HEIGHT: u32 = ${fftHeight}u;`;
  const geometryDeclarations = `${cellDeclarations}
const VERTEX_COUNT: u32 = ${vertexCount}u;
const FEATURE_COUNT: u32 = ${featureCount}u;
const POLYGON_COUNT: u32 = ${polygonCount}u;
const RING_COUNT: u32 = ${ringCount}u;
const MOVED_VERTEX_COUNT: u32 = ${movedVertexCount}u;
const EDGE_SUBDIVISION_COUNT: u32 = ${edgeSubdivisionCount}u;`;
  const nodes: GPUCommandNode<Parameters>[] = [
    kernel('initialize-geometry', {
      invocationCount: vertexCount,
      bindings: [
        binding('positions', positions),
        binding('parameters', parameters),
        binding('featureOffsets', props.featureOffsets),
        binding('polygonOffsets', props.polygonOffsets),
        binding('ringOffsets', props.ringOffsets),
        binding('geometryFlags', geometryFlags, 'read_write'),
        binding('points', geometry.positions, 'read_write')
      ],
      declarations: `${geometryDeclarations}\n${FLOW_PARAMETER_VALIDATION_WGSL}\n${FLOW_GEOMETRY_INITIALIZE_WGSL}`,
      body: FLOW_GEOMETRY_INITIALIZE_BODY_WGSL
    }),
    ...reduce('check-geometry', geometryFlags, geometryInvalid),
    kernel('safe-offsets', {
      invocationCount: ringCount + 1,
      bindings: [
        binding('geometryInvalid', geometryInvalid),
        binding('featureOffsets', props.featureOffsets),
        binding('polygonOffsets', props.polygonOffsets),
        binding('ringOffsets', props.ringOffsets),
        binding('safeFeatures', geometry.featureOffsets, 'read_write'),
        binding('safePolygons', geometry.polygonOffsets, 'read_write'),
        binding('safeRings', geometry.ringOffsets, 'read_write'),
        binding('movedRings', output.ringOffsets, 'read_write')
      ],
      declarations: geometryDeclarations,
      body: `let valid = geometryInvalid[geometryInvalidOffset] == 0u;
if (index <= FEATURE_COUNT) {
  safeFeatures[safeFeaturesOffset + index] = select(0u, featureOffsets[featureOffsetsOffset + index], valid);
}
if (index <= POLYGON_COUNT) {
  safePolygons[safePolygonsOffset + index] = select(0u, polygonOffsets[polygonOffsetsOffset + index], valid);
}
let firstVertex = select(0u, ringOffsets[ringOffsetsOffset + index], valid);
safeRings[safeRingsOffset + index] = firstVertex;
movedRings[movedRingsOffset + index] = firstVertex * EDGE_SUBDIVISION_COUNT;`
    }),
    kernel('subdivide-edges', {
      invocationCount: sampleCount,
      bindings: [
        binding('source', positions),
        binding('rings', geometry.ringOffsets),
        binding('parameters', parameters),
        binding('initialSamples', initialSamples, 'read_write'),
        binding('points', points, 'read_write')
      ],
      declarations: `${geometryDeclarations}
${FLOW_GRID_WGSL}
${getOffsetRangeSearchSource('findRing', 'rings', ringCount)}
fn sourcePosition(row: u32) -> vec2f {
  let word = sourceOffset + row * 2u;
  return vec2f(source[word], source[word + 1u]);
}`,
      body: `var local = vec2f(0.0);
if (index < MOVED_VERTEX_COUNT) {
  var world = vec2f(0.0);
  let edge = index / EDGE_SUBDIVISION_COUNT;
  let step = index % EDGE_SUBDIVISION_COUNT;
  let ring = findRing(edge);
  if (ring < RING_COUNT) {
    world = sourcePosition(edge);
    if (step != 0u) {
      let next = select(edge + 1u, rings[ringsOffset + ring], edge + 1u == rings[ringsOffset + ring + 1u]);
      let finish = sourcePosition(next);
      // Evaluate both orientations of a shared segment in the same arithmetic order.
      let forward = world.x < finish.x || (world.x == finish.x && world.y <= finish.y);
      let first = select(finish, world, forward);
      let last = select(world, finish, forward);
      let fraction = f32(select(EDGE_SUBDIVISION_COUNT - step, step, forward)) / f32(EDGE_SUBDIVISION_COUNT);
      world = first + fraction * (last - first);
    }
    local = toLocalPosition(world);
  }
  initialSamples[initialSamplesOffset + 2u * index] = world.x;
  initialSamples[initialSamplesOffset + 2u * index + 1u] = world.y;
} else {
  let cell = index - MOVED_VERTEX_COUNT;
  local = vec2f(f32(cell % WIDTH) + 0.5, f32(cell / WIDTH) + 0.5);
}
points[pointsOffset + 2u * index] = local.x;
points[pointsOffset + 2u * index + 1u] = local.y;`
    }),
    ...createFlowAreaNodes(graph, `${id}-original-geometry`, {...geometry, positions}, areas),
    ...createFlowAreaTotalNodes(graph, `${id}-sum-original-world-areas`, areas, originalAreaTotal),
    kernel('validate-features', {
      invocationCount: featureCount,
      bindings: [
        binding('values', values),
        binding('parameters', parameters),
        binding('weights', weights, 'read_write'),
        binding('areas', areas, 'read_write'),
        binding('featureFlags', featureFlags, 'read_write')
      ],
      declarations: `${FLOW_GRID_STEP_WGSL}\n${IS_FINITE_VALUE_WGSL}\n${FLOW_VALUE_RANGE_WGSL}`,
      body: `let value = values[valuesOffset + index];
let cellArea = abs(gridStep().x * gridStep().y);
let area = areas[areasOffset + index] / max(cellArea, 1e-24);
let usable = isFiniteValue(value) && value >= MINIMUM_POSITIVE_VALUE && value <= MAXIMUM_VALUE &&
  isFiniteValue(area) && area >= ${MINIMUM_LOCAL_AREA} && area <= 2.0 * ${cellCount}.0;
weights[weightsOffset + index] = select(0.0, value, usable);
areas[areasOffset + index] = select(0.0, area, usable);
featureFlags[featureFlagsOffset + index] = u32(!usable);`
    }),
    ...reduce('check-features', featureFlags, featureInvalid),
    ...reduce('sum-weights', weights, scalar(totals, 1)),
    ...createFlowAreaTotalNodes(graph, `${id}-sum-target-weights`, weights, targetWeightTotal)
  ];
  nodes.push(
    createFillNode(graph, {
      id: `${id}-reset-density-diagnostics`,
      operation: 'GPUFlowCartogram',
      view: diagnostics,
      type: 'u32',
      value: '0u'
    }),
    kernel('reset-integration', {
      invocationCount: 1,
      bindings: [
        binding('state', state, 'read_write'),
        binding('correction', correction, 'read_write')
      ],
      body: `state[stateOffset + 2u] = 0.0;
correction[correctionOffset] = 1u;
correction[correctionOffset + 1u] = 0u;`
    })
  );

  const fftDispatch = makeGPUFFT2DStats(fftWidth, fftHeight).workgroupCount;
  const supportsFractionalDensity =
    props.crossingCapacity === undefined &&
    cellCount <= MAXIMUM_FRACTIONAL_FLOW_CELLS &&
    featureCount <= MAXIMUM_FRACTIONAL_FLOW_FEATURES;
  const correctionCount = maximumIterations > 0 ? maximumCorrections : 0;

  for (let correctionIndex = 0; correctionIndex <= correctionCount; correctionIndex++) {
    const phasePrefix = correctionIndex === 0 ? '' : `correction-${correctionIndex}-`;
    const phaseId = correctionIndex === 0 ? id : `${id}-correction-${correctionIndex}`;
    const phaseGeometry = correctionIndex === 0 ? geometry : movedGeometry;
    const useFractionalDensity =
      supportsFractionalDensity &&
      phaseGeometry.positions.length <= MAXIMUM_FRACTIONAL_FLOW_VERTICES;
    const phaseKernel = (
      name: string,
      kernelProps: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
    ) => kernel(`${phasePrefix}${name}`, kernelProps);
    const phaseStart: GPUCommandNode<Parameters>[] = [
      ...(correctionIndex === 0
        ? []
        : [
            phaseKernel('prepare-correction-geometry', {
              invocationCount: movedVertexCount,
              bindings: [
                binding('parameters', parameters),
                binding('moved', output.positions),
                binding('points', points, 'read_write')
              ],
              declarations: `${cellDeclarations}\n${FLOW_GRID_WGSL}`,
              body: `let position = vec2f(moved[movedOffset + 2u * index], moved[movedOffset + 2u * index + 1u]);
let local = toLocalPosition(position);
points[pointsOffset + 2u * index] = local.x;
points[pointsOffset + 2u * index + 1u] = local.y;`
            })
          ]),
      ...reduce(`${phasePrefix}sum-current-areas`, areas, scalar(totals, 2)),
      ...(props.densityRaster && densityInvalid
        ? createRasterDensityNodes(graph, {
            id: phaseId,
            grid,
            band: props.densityRaster,
            density: rawDensity,
            rasterOverflow,
            densityInvalid
          })
        : useFractionalDensity
          ? createFlowFractionalDensityNodes(graph, {
              id: phaseId,
              width,
              height,
              geometry: phaseGeometry,
              areas,
              weights,
              totals,
              density: rawDensity,
              rasterOverflow,
              unresolvedCount
            })
          : createPolygonDensityNodes(graph, {
              id: phaseId,
              grid,
              geometry: phaseGeometry,
              areas,
              weights,
              totals,
              crossingCapacity,
              density: rawDensity,
              rasterOverflow,
              unresolvedCount
            })),
      phaseKernel('prepare-density', {
        invocationCount: cellCount,
        bindings: [
          binding('parameters', parameters),
          binding('density', rawDensity),
          binding('rho', rho, 'read_write')
        ],
        declarations: `${cellDeclarations}\n${FLOW_PARAMETER_VALIDATION_WGSL}\n${FLOW_PREPARE_DENSITY_WGSL}`,
        body: `var result = 1.0;
if (flowParametersValid()) {
  let column = i32(index % WIDTH);
  let row = i32(index / WIDTH);
  // Reserve progressively more raster detail for residual corrections.
  let smoothing = parameters[parametersOffset + 6u] * ${getWGSLFloatLiteral(2 ** -correctionIndex)};
  result = loadDensity(column, row);
  if (smoothing > 0.0) {
    let blurred = 0.25 * horizontalBlur(column, row - 1) + 0.5 * horizontalBlur(column, row) +
      0.25 * horizontalBlur(column, row + 1);
    result = mix(result, blurred, smoothing);
  }
}
rho[rhoOffset + index] = result;`
      }),
      phaseKernel('even-extension', {
        invocationCount: fftCount,
        bindings: [binding('rho', rho), binding('extended', fftDensity, 'read_write')],
        declarations: cellDeclarations,
        body: `let column = index % FFT_WIDTH;
let row = index / FFT_WIDTH;
let sourceColumn = min(column, FFT_WIDTH - 1u - column);
let sourceRow = min(row, FFT_HEIGHT - 1u - row);
extended[extendedOffset + 2u * index] = rho[rhoOffset + sourceRow * WIDTH + sourceColumn];
extended[extendedOffset + 2u * index + 1u] = 0.0;`
      }),
      ...new GPUFFT2D({
        id: `${phaseId}-forward`,
        width: fftWidth,
        height: fftHeight,
        input: fftDensity,
        output: spectrum
      }).getCommandNodes(graph),
      phaseKernel('flux-spectrum', {
        invocationCount: fftCount,
        bindings: [
          binding('parameters', parameters),
          binding('spectrum', spectrum),
          binding('fluxSpectrum', fftDensity, 'read_write')
        ],
        declarations: `${cellDeclarations}\n${FLOW_PARAMETER_VALIDATION_WGSL}\n${FLOW_SPECTRUM_WGSL}`,
        body: FLOW_SPECTRUM_BODY_WGSL
      }),
      ...new GPUFFT2D({
        id: `${phaseId}-inverse`,
        width: fftWidth,
        height: fftHeight,
        direction: 'inverse',
        input: fftDensity,
        output: flux
      }).getCommandNodes(graph),

      ...reduce(`${phasePrefix}minimum-density`, rho, scalar(metrics, 0), 'min'),
      ...reduce(`${phasePrefix}maximum-density`, rho, scalar(metrics, 1), 'max'),
      phaseKernel('begin-flow', {
        invocationCount: 1,
        bindings: [
          binding('parameters', parameters),
          binding('geometryInvalid', geometryInvalid),
          binding('featureInvalid', featureInvalid),
          binding('sourceDiagnostics', densityInvalid ?? diagnostics),
          binding('spectrum', spectrum),
          binding('metrics', metrics),
          binding('state', state, 'read_write'),
          gate.binding
        ],
        declarations: `${cellDeclarations}\n${FLOW_PARAMETER_VALIDATION_WGSL}`,
        body: `let mean = spectrum[spectrumOffset] / ${fftCount}.0;
let valid = flowParametersValid() && geometryInvalid[geometryInvalidOffset] == 0u &&
  featureInvalid[featureInvalidOffset] == 0u && sourceDiagnostics[sourceDiagnosticsOffset] == 0u &&
  isFiniteValue(mean) && mean > 0.0 && metrics[metricsOffset] > 0.0;
let resolved = ${densityInvalid ? 'true' : 'sourceDiagnostics[sourceDiagnosticsOffset + 1u] == 0u'};
let stationary = metrics[metricsOffset] == metrics[metricsOffset + 1u];
let time = select(0.0, 1.0, stationary && valid && resolved);
state[stateOffset] = time;
state[stateOffset + 1u] = time;
state[stateOffset + 3u] = select(0.0, 1.0, valid);
state[stateOffset + 4u] = mean;
state[stateOffset + 5u] = 0.0;
if (valid && resolved && !stationary) {
  state[stateOffset + 1u] = parameters[parametersOffset + 7u];
  ${gate.armWGSL}
} else {
  ${gate.disarmWGSL}
}`
      })
    ];
    nodes.push(
      ...(correctionIndex === 0
        ? phaseStart
        : gateFlowCorrection(graph, phaseId, phaseStart, correction, crossingCapacity, fftDispatch))
    );

    if (maximumIterations !== 0) {
      nodes.push(
        phaseKernel('initialize-controllers', {
          invocationCount: controllerSlotCount,
          bindings: [
            binding('state', state),
            binding('correction', correction),
            binding('even', controllerDispatches[0], 'read_write'),
            binding('odd', controllerDispatches[1], 'read_write')
          ],
          body: `let row = 3u * index;
let shouldRun = correction[correctionOffset] != 0u && state[stateOffset + 1u] > state[stateOffset];
even[evenOffset + row] = u32(index == 0u && shouldRun);
even[evenOffset + row + 1u] = 1u;
even[evenOffset + row + 2u] = 1u;
odd[oddOffset + row] = 0u;
odd[oddOffset + row + 1u] = 1u;
odd[oddOffset + row + 2u] = 1u;`
        })
      );
    }
    for (let attempt = 0; attempt < maximumIterations; attempt++) {
      const controller = controllerDispatches[attempt % 2];
      const nextController = controllerDispatches[(attempt + 1) % 2];
      nodes.push(
        phaseKernel(`advect-${attempt}`, {
          invocationCount: sampleCount,
          bindings: [
            binding('rho', rho),
            binding('flux', flux),
            binding('state', state),
            binding('points', points),
            binding('proposal', proposal, 'read_write'),
            binding('stepErrors', stepErrors, 'read_write')
          ],
          declarations: `${cellDeclarations}\n${FLOW_SAMPLING_WGSL}\n${FLOW_VELOCITY_WGSL}\n${FLOW_STEP_PROPOSAL_WGSL}`,
          body: FLOW_STEP_PROPOSAL_BODY_WGSL,
          ...gate.getGate(0)
        }),
        ...stepReduction.map((node, index) => {
          validateRequirement(
            id,
            node.type === 'compute',
            'adaptive reduction needs compute stages'
          );
          const {condition, extraResources} = gate.getGate(index + 1);
          return {
            ...node,
            id: `${phaseId}-attempt-${attempt}-reduce-${index}`,
            condition,
            resources: [...(node.resources ?? []), ...extraResources]
          };
        }),
        phaseKernel(`commit-${attempt}`, {
          invocationCount: sampleCount,
          bindings: [
            binding('stepError', stepError),
            binding('proposal', proposal),
            binding('points', points, 'read_write')
          ],
          body: `if (stepError[stepErrorOffset] <= 1.0) {
  points[pointsOffset + 2u * index] = proposal[proposalOffset + 2u * index];
  points[pointsOffset + 2u * index + 1u] = proposal[proposalOffset + 2u * index + 1u];
}`,
          ...gate.getGate(0)
        }),
        phaseKernel(`advance-time-${attempt}`, {
          invocationCount: 1,
          bindings: [
            binding('parameters', parameters),
            binding('stepError', stepError),
            binding('state', state, 'read_write'),
            binding('nextController', nextController, 'read_write'),
            gate.binding
          ],
          condition: {
            id: `${phaseId}-controller-${attempt}`,
            source: 'gpu',
            mode: 'indirect',
            buffer: controller.buffer,
            byteOffset: controller.byteOffset + 12 * Math.floor(attempt / 2)
          },
          extraResources: [{buffer: controller, usage: 'indirect'}],
          body: `let previousTime = state[stateOffset];
let proposedTime = state[stateOffset + 1u];
let error = stepError[stepErrorOffset];
let accepted = error <= 1.0;
let time = select(previousTime, proposedTime, accepted);
state[stateOffset] = time;
state[stateOffset + 2u] += 1.0;
let nextAttempt = u32(state[stateOffset + 5u]) + 1u;
state[stateOffset + 5u] = f32(nextAttempt);
// The displacement constraint can scale linearly with step size. Rejected steps
// shrink at least by half. Accepted midpoint defects use a cubic step-size model.
let growth = clamp(0.85 * pow(max(error, 1e-6), -1.0 / 3.0), 0.5, 2.0);
let contraction = clamp(0.8 / max(error, 1.0), 0.1, 0.5);
let step = (proposedTime - previousTime) * select(contraction, growth, accepted);
let next = min(1.0, time + min(step, parameters[parametersOffset + 7u]));
state[stateOffset + 1u] = next;
if (next > time && nextAttempt < ${maximumIterations}u) {
  nextController[nextControllerOffset + 3u * (nextAttempt >> 1u)] = 1u;
} else {
  ${gate.disarmWGSL}
}`
        })
      );
    }
    const phaseResult: GPUCommandNode<Parameters>[] = [
      phaseKernel('publish-geometry', {
        invocationCount: sampleCount,
        bindings: [
          binding('positions', initialSamples),
          binding('parameters', parameters),
          binding('points', points),
          binding('state', state),
          binding('moved', output.positions, 'read_write'),
          binding('displacement', output.displacement, 'read_write')
        ],
        declarations: `${geometryDeclarations}\n${FLOW_GRID_WGSL}\n${GET_NAN_WGSL}`,
        body: `let valid = state[stateOffset + 3u] != 0.0;
let point = vec2f(points[pointsOffset + 2u * index], points[pointsOffset + 2u * index + 1u]);
var result = vec2f(getNaN());
if (index < MOVED_VERTEX_COUNT) {
  if (valid) {
    let original = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
    let initial = toLocalPosition(original);
    result = original + (point - initial) * gridStep();
  }
  moved[movedOffset + 2u * index] = result.x;
  moved[movedOffset + 2u * index + 1u] = result.y;
} else {
  let cell = index - MOVED_VERTEX_COUNT;
  if (valid) {
    let center = vec2f(f32(cell % WIDTH) + 0.5, f32(cell / WIDTH) + 0.5);
    result = (point - center) * gridStep();
  }
  displacement[displacementOffset + 2u * cell] = result.x;
  displacement[displacementOffset + 2u * cell + 1u] = result.y;
}`
      }),
      // Diagnose the rounded caller-visible positions using the same area measure as the input.
      ...createFlowAreaNodes(
        graph,
        `${phaseId}-moved-geometry`,
        {...movedGeometry, positions: output.positions},
        areas
      ),
      phaseKernel('area-errors', {
        invocationCount: featureCount,
        bindings: [
          binding('areas', areas, 'read_write'),
          binding('parameters', parameters),
          binding('weights', weights),
          binding('originalAreaTotal', originalAreaTotal),
          binding('targetWeightTotal', targetWeightTotal),
          binding('state', state),
          binding('areaErrors', areaErrors, 'read_write'),
          binding('sourceRows', output.sourceFeatureRows, 'read_write')
        ],
        declarations: `${FLOW_GRID_STEP_WGSL}\n${IS_FINITE_VALUE_WGSL}\n${FLOW_AREA_ERROR_WGSL}`,
        body: `sourceRows[sourceRowsOffset + index] = index;
var error = 0.0;
if (state[stateOffset + 3u] != 0.0) {
  let cellArea = abs(gridStep().x * gridStep().y);
  let area = areas[areasOffset + index];
  areas[areasOffset + index] = area / max(cellArea, 1e-24);
  if (isFiniteValue(area)) {
    error = flowRelativeAreaError(max(area, 0.0), weights[weightsOffset + index]);
  } else {
    error = 1.0;
  }
}
areaErrors[areaErrorsOffset + index] = error;`
      }),
      ...reduce(`${phasePrefix}maximum-area-error`, areaErrors, maximumError, 'max')
    ];
    nodes.push(
      ...(correctionIndex === 0
        ? phaseResult
        : gateFlowCorrection(
            graph,
            `${phaseId}-result`,
            phaseResult,
            correction,
            crossingCapacity,
            fftDispatch
          ))
    );
    nodes.push(
      phaseKernel('finish-flow', {
        invocationCount: 1,
        bindings: [
          binding('state', state, 'read_write'),
          binding('correction', correction, 'read_write'),
          binding('unresolvedCount', unresolvedCount),
          binding('maximumError', maximumError),
          binding('parameters', parameters),
          gate.binding
        ],
        body: `if (correction[correctionOffset] == 0u) { return; }
let valid = state[stateOffset + 3u] != 0.0;
let completeFlow = state[stateOffset] == 1.0;
let aboveTolerance = maximumError[maximumErrorOffset] > parameters[parametersOffset + 4u];
let resolved = unresolvedCount[unresolvedCountOffset] == 0u;
let needsCorrection = valid && resolved && completeFlow && aboveTolerance && ${!props.densityRaster};
let continueFlow = needsCorrection && ${correctionIndex < correctionCount};
correction[correctionOffset] = u32(continueFlow);
correction[correctionOffset + 1u] = u32(valid && resolved && (!completeFlow || (needsCorrection && !continueFlow)));
state[stateOffset + 1u] = state[stateOffset];
${gate.disarmWGSL}`
      })
    );
  }

  const topologyFailure = scratch('topology-failure', 'uint32', 1);
  nodes.push(
    ...createFlowTopologyNodes(
      graph,
      `${id}-topology`,
      output.positions,
      output.ringOffsets,
      output.status.crossingDetected,
      topologyFailure
    ),
    kernel('publish-result-status', {
      invocationCount: 1,
      bindings: [
        binding('parameters', parameters),
        binding('state', state),
        binding('maximumError', maximumError),
        binding('topologyFailure', topologyFailure),
        binding('errorOut', output.maxAreaError, 'read_write'),
        binding('validityOut', output.status.validity, 'read_write'),
        binding('convergedOut', output.status.converged, 'read_write')
      ],
      declarations: GET_NAN_WGSL,
      body: `let valid = state[stateOffset + 3u] != 0.0;
let finished = state[stateOffset] == 1.0;
let error = maximumError[maximumErrorOffset];
let withinTolerance = error <= parameters[parametersOffset + 4u];
errorOut[errorOutOffset] = select(getNaN(), error, valid);
validityOut[validityOutOffset] = u32(valid);
convergedOut[convergedOutOffset] = u32(valid && finished && withinTolerance &&
  topologyFailure[topologyFailureOffset] == 0u);`
    }),
    kernel('publish-flow-evidence', {
      invocationCount: 1,
      bindings: [
        binding('state', state),
        binding('densityDiagnostics', diagnostics),
        binding('correction', correction),
        binding('iterationOut', output.status.iterationCount, 'read_write'),
        binding('unresolvedOut', output.status.unresolvedCount, 'read_write'),
        binding('approximationOut', output.status.approximation, 'read_write'),
        binding('overflowOut', output.status.candidateOverflow, 'read_write'),
        binding('limitOut', output.status.iterationLimitReached, 'read_write')
      ],
      body: `approximationOut[approximationOutOffset] = u32(state[stateOffset + 3u] != 0.0);
overflowOut[overflowOutOffset] = densityDiagnostics[densityDiagnosticsOffset];
unresolvedOut[unresolvedOutOffset] = densityDiagnostics[densityDiagnosticsOffset + 1u];
iterationOut[iterationOutOffset] = u32(state[stateOffset + 2u]);
limitOut[limitOutOffset] = correction[correctionOffset + 1u];`
    })
  );
  return nodes;
}
