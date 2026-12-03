// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {GPURasterGaussianBlur} from '@luma.gl/graph/gpu-raster';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding as binding,
  getWGSLFloatLiteral,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createRasterIterationGateNode,
  createRasterIterationResetNode,
  createRasterIterationState,
  getRasterIterationCondition,
  type RasterIterationState
} from '../cost-distance/raster-relaxation';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import {
  DENSE_BILINEAR_WGSL,
  DENSE_CONFIDENCE_WGSL,
  DENSE_FINITE_WGSL,
  DENSE_GRID_WGSL,
  DENSE_HORIZONTAL_MOMENTS_WGSL,
  DENSE_INTEGRATION_WGSL,
  DENSE_MEDIAN_BODY,
  DENSE_PRODUCTS_WGSL,
  DENSE_PUBLISH_FLOW_BODY,
  DENSE_READ_LINEARIZATION_WGSL,
  DENSE_SOLVE_BODY,
  DENSE_SOLVE_WGSL,
  DENSE_UPSAMPLE_BODY,
  DENSE_UPSAMPLE_WGSL,
  DENSE_VERTICAL_MOMENTS_WGSL,
  DENSE_WARP_BODY,
  DENSE_WARP_WGSL,
  DENSE_WRITE_MOMENT_WGSL
} from './dense-displacement-kernels';
import {
  DENSE_DISPLACEMENT_DEFAULT_TOLERANCE,
  DENSE_DISPLACEMENT_LINEARIZATION_WORD_COUNT,
  DENSE_DISPLACEMENT_MAXIMUM_PYRAMID_INTENSITY,
  DENSE_DISPLACEMENT_MAXIMUM_TOLERANCE,
  DENSE_DISPLACEMENT_MOMENT_WORD_COUNT,
  DENSE_DISPLACEMENT_OPERATION,
  DENSE_DISPLACEMENT_PYRAMID_RADIUS,
  DENSE_DISPLACEMENT_PYRAMID_SIGMA,
  DENSE_DISPLACEMENT_WORKGROUP_SIZE,
  getDenseDisplacementWindow,
  getGPURasterDenseDisplacementParameterValues,
  usesDenseDisplacementIntegerOrigin,
  type DenseDisplacementLevel
} from './dense-displacement-parameters';
import type {DenseDisplacementConfiguration} from './gpu-raster-dense-displacement';

type RasterLevel = DenseDisplacementLevel & {
  reference: GPURasterBufferBand<'float32'>;
  moving: GPURasterBufferBand<'float32'>;
};

export function createDenseDisplacementNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  configuration: DenseDisplacementConfiguration
): GPUCommandNode<Parameters>[] {
  const {id, grid, levels, maximumIterations, output} = configuration;
  const operation = DENSE_DISPLACEMENT_OPERATION;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const finest = levels[0];

  const summary = createTransientView(graph, `${id}-summary`, 'uint32', 3);
  nodes.push(
    createFillNode(graph, {
      id: `${id}-reset-summary`,
      operation,
      view: summary,
      type: 'u32',
      value: '0u'
    })
  );
  const calibrated = createCalibratedPairNodes(graph, configuration);
  const {reference, moving} = calibrated;
  nodes.push(...calibrated.nodes);
  if (levels.length > 1) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-check-pyramid-range`,
        operation,
        invocationCount: finest.cellCount,
        bindings: [
          binding('reference', reference.storage.values),
          binding('moving', moving.storage.values),
          binding('summary', summary, 'atomic')
        ],
        declarations: DENSE_FINITE_WGSL + '\noverride MAXIMUM_INTENSITY: f32;',
        constants: {MAXIMUM_INTENSITY: DENSE_DISPLACEMENT_MAXIMUM_PYRAMID_INTENSITY},
        body: `let referenceValue = reference[referenceOffset + index];
        let movingValue = moving[movingOffset + index];
        if (((isFiniteValue(referenceValue) && abs(referenceValue) > MAXIMUM_INTENSITY) ||
          (isFiniteValue(movingValue) && abs(movingValue) > MAXIMUM_INTENSITY)) &&
          atomicLoad(&summary[summaryOffset + 2u]) == 0u) {
          atomicOr(&summary[summaryOffset + 2u], 1u);
        }`
      })
    );
  }
  const pyramid: RasterLevel[] = [{...finest, reference, moving}];
  for (const [index, level] of levels.slice(1).entries()) {
    const result = createCoarseRasterLevel(
      graph,
      `${id}-level-${index + 1}`,
      pyramid[index],
      level
    );
    pyramid.push(result.level);
    nodes.push(...result.nodes);
  }

  const {parameters, nodes: parameterNodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-parameters`,
    configuration.parameters ?? getGPURasterDenseDisplacementParameterValues({affine: grid.affine})
  );
  nodes.push(...parameterNodes);

  const warped = createTransientView(graph, `${id}-warped`, 'float32', finest.cellCount);
  const momentWordCount = finest.cellCount * DENSE_DISPLACEMENT_MOMENT_WORD_COUNT;
  const linearization = createTransientView(
    graph,
    `${id}-linearization`,
    'float32',
    finest.cellCount * DENSE_DISPLACEMENT_LINEARIZATION_WORD_COUNT
  );
  const horizontal = createTransientView(graph, `${id}-horizontal`, 'float32', momentWordCount);
  const filtered =
    configuration.prefilter && maximumIterations > 0
      ? createTransientView(graph, `${id}-median`, 'float32x2', finest.cellCount)
      : undefined;
  const window = getDenseDisplacementWindow(configuration.radius, configuration.gaussian);

  let previousLevel: {flow: GraphDataView<'float32x2'>; level: RasterLevel} | undefined;
  for (const [levelIndex, level] of [...pyramid].reverse().entries()) {
    const levelId = `${id}-solve-${levelIndex}`;
    const flow = createTransientView(graph, `${levelId}-flow`, 'float32x2', level.cellCount);
    if (previousLevel) {
      nodes.push(
        makeKernel(level, {
          id: `${levelId}-upsample`,
          bindings: [binding('coarse', previousLevel.flow), binding('flow', flow, 'read_write')],
          declarations: DENSE_UPSAMPLE_WGSL,
          constants: {
            COARSE_WIDTH: previousLevel.level.width,
            COARSE_HEIGHT: previousLevel.level.height
          },
          body: DENSE_UPSAMPLE_BODY
        })
      );
    } else {
      nodes.push(
        createFillNode(graph, {
          id: `${levelId}-zero`,
          operation,
          view: flow,
          type: 'f32',
          value: '0.0'
        })
      );
    }

    const state = createRasterIterationState(graph, levelId, operation, level.cellCount, id);
    nodes.push(createRasterIterationResetNode(graph, {id: `${levelId}-reset`, operation, state}));
    for (let iteration = 0; iteration < maximumIterations; iteration++) {
      const iterationId = `${levelId}-warp-${iteration}`;
      if (filtered) {
        nodes.push(
          makeKernel(
            level,
            {
              id: `${iterationId}-median`,
              bindings: [binding('flow', flow), binding('filtered', filtered, 'read_write')],
              body: DENSE_MEDIAN_BODY
            },
            state
          )
        );
      }
      nodes.push(...createMomentNodes(level, iterationId, filtered ?? flow, state));
      nodes.push(
        makeKernel(
          level,
          {
            id: `${iterationId}-solve`,
            bindings: [
              binding('source', horizontal),
              binding('linearization', linearization),
              binding('flow', flow, 'read_write'),
              binding('parameters', parameters),
              binding('status', state.status, 'atomic')
            ],
            declarations:
              DENSE_FINITE_WGSL +
              window +
              DENSE_INTEGRATION_WGSL +
              DENSE_VERTICAL_MOMENTS_WGSL +
              DENSE_READ_LINEARIZATION_WGSL +
              DENSE_SOLVE_WGSL +
              '\noverride DEFAULT_TOLERANCE: f32;\noverride MAXIMUM_TOLERANCE: f32;',
            constants: {
              HORIZONTAL: 0,
              DEFAULT_TOLERANCE: DENSE_DISPLACEMENT_DEFAULT_TOLERANCE,
              MAXIMUM_TOLERANCE: DENSE_DISPLACEMENT_MAXIMUM_TOLERANCE
            },
            body: DENSE_SOLVE_BODY
          },
          state
        )
      );
      nodes.push(
        createRasterIterationGateNode(graph, {
          id: `${iterationId}-advance`,
          operation,
          state,
          maximumIterations
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${levelId}-accumulate-status`,
        operation,
        invocationCount: 1,
        bindings: [binding('status', state.status), binding('summary', summary, 'read_write')],
        body: `summary[summaryOffset] += status[statusOffset + 2u];
        summary[summaryOffset + 1u] |= 1u - status[statusOffset + 3u];`
      })
    );
    previousLevel = {flow, level};
  }

  // A validated pyramid always contains the input level, including at a zero warp budget.
  const {level, flow} = previousLevel!;
  nodes.push(...createMomentNodes(level, `${id}-diagnostics`, flow));
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-flow`,
      operation,
      invocationCount: level.cellCount,
      bindings: [
        binding('reference', level.reference.storage.values),
        binding('warped', warped),
        binding('flow', flow),
        binding('parameters', parameters),
        binding('summary', summary),
        binding('pixelDisplacement', output.pixelDisplacement, 'read_write'),
        binding('worldDisplacement', output.worldDisplacement, 'read_write'),
        binding('validity', output.validity, 'read_write')
      ],
      declarations: DENSE_FINITE_WGSL,
      body: DENSE_PUBLISH_FLOW_BODY
    })
  );
  nodes.push(
    makeKernel(level, {
      id: `${id}-publish-confidence`,
      bindings: [
        binding('source', horizontal),
        binding('validity', output.validity),
        binding('confidence', output.confidence, 'read_write')
      ],
      declarations:
        DENSE_FINITE_WGSL +
        window +
        DENSE_INTEGRATION_WGSL +
        DENSE_VERTICAL_MOMENTS_WGSL +
        DENSE_CONFIDENCE_WGSL,
      constants: {HORIZONTAL: 0},
      body: `var value = 0.0;
      if (validity[validityOffset + index] != 0u) { value = displacementConfidence(integrate(index)); }
      confidence[confidenceOffset + index] = value;`
    })
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation,
      invocationCount: 1,
      bindings: [
        binding('summary', summary),
        binding('iterationCount', output.status.iterationCount, 'read_write'),
        binding('iterationLimitReached', output.status.iterationLimitReached, 'read_write'),
        binding('converged', output.status.converged, 'read_write')
      ],
      body: `let exhausted = summary[summaryOffset + 1u];
      iterationCount[iterationCountOffset] = summary[summaryOffset];
      iterationLimitReached[iterationLimitReachedOffset] = exhausted;
      converged[convergedOffset] = 1u - (exhausted | summary[summaryOffset + 2u]);`
    })
  );
  return nodes;

  function makeKernel(
    resolution: DenseDisplacementLevel,
    props: Omit<WGSLKernelProps<Parameters>, 'operation' | 'invocationCount' | 'workgroupSize'>,
    state?: RasterIterationState<Parameters>
  ): GPUCommandNode<Parameters> {
    return createWGSLKernelNode(graph, {
      ...props,
      operation,
      invocationCount: resolution.cellCount,
      workgroupSize: DENSE_DISPLACEMENT_WORKGROUP_SIZE,
      declarations: DENSE_GRID_WGSL + (props.declarations ?? ''),
      constants: {
        WIDTH: resolution.width,
        HEIGHT: resolution.height,
        ...props.constants
      },
      ...(state && getRasterIterationCondition(state, props.id))
    });
  }

  function createMomentNodes(
    resolution: RasterLevel,
    prefix: string,
    flow: GraphDataView<'float32x2'>,
    state?: RasterIterationState<Parameters>
  ): GPUCommandNode<Parameters>[] {
    return [
      makeKernel(
        resolution,
        {
          id: `${prefix}-sample-moving`,
          bindings: [
            binding('moving', resolution.moving.storage.values),
            binding('flow', flow),
            binding('warped', warped, 'read_write')
          ],
          declarations: DENSE_FINITE_WGSL + DENSE_WARP_WGSL,
          body: DENSE_WARP_BODY
        },
        state
      ),
      makeKernel(
        resolution,
        {
          id: `${prefix}-products`,
          bindings: [
            binding('reference', resolution.reference.storage.values),
            binding('warped', warped),
            binding('flow', flow),
            binding('linearization', linearization, 'read_write')
          ],
          declarations: DENSE_FINITE_WGSL + DENSE_PRODUCTS_WGSL,
          constants: {INCLUDE_RESIDUAL: state ? 1 : 0},
          body: 'writeLinearization(index, linearize(index));'
        },
        state
      ),
      makeKernel(
        resolution,
        {
          id: `${prefix}-horizontal`,
          bindings: [
            binding('linearization', linearization),
            binding('destination', horizontal, 'read_write')
          ],
          declarations:
            window +
            DENSE_INTEGRATION_WGSL +
            DENSE_HORIZONTAL_MOMENTS_WGSL +
            DENSE_WRITE_MOMENT_WGSL,
          constants: {HORIZONTAL: 1},
          body: 'writeMoments(index, integrate(index));'
        },
        state
      )
    ];
  }
}

function createCoarseRasterLevel<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  finer: RasterLevel,
  coarse: DenseDisplacementLevel
): {level: RasterLevel; nodes: GPUCommandNode<Parameters>[]} {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const reference = blurAndAllocateBand('reference');
  const moving = blurAndAllocateBand('moving');
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-decimate`,
      operation: DENSE_DISPLACEMENT_OPERATION,
      invocationCount: coarse.cellCount,
      bindings: [
        binding('reference', reference.blurred),
        binding('moving', moving.blurred),
        binding('coarseReference', reference.band.storage.values, 'read_write'),
        binding('coarseMoving', moving.band.storage.values, 'read_write')
      ],
      declarations:
        DENSE_FINITE_WGSL +
        DENSE_BILINEAR_WGSL +
        `
override WIDTH: u32;
override HEIGHT: u32;
override FINER_WIDTH: u32;
override FINER_HEIGHT: u32;

fn denseImageValue(index: u32, movingBand: bool) -> f32 {
  if (movingBand) { return moving[movingOffset + index]; }
  return reference[referenceOffset + index];
}
`,
      constants: {
        WIDTH: coarse.width,
        HEIGHT: coarse.height,
        FINER_WIDTH: finer.width,
        FINER_HEIGHT: finer.height
      },
      body: `let fineSize = vec2<u32>(FINER_WIDTH, FINER_HEIGHT);
      let coarsePosition = vec2<f32>(f32(index % WIDTH), f32(index / WIDTH));
      let ratio = vec2<f32>(fineSize) / vec2<f32>(f32(WIDTH), f32(HEIGHT));
      let finePosition = (coarsePosition + vec2<f32>(0.5)) * ratio - vec2<f32>(0.5);
      coarseReference[coarseReferenceOffset + index] = sampleDenseImage(finePosition, fineSize, false);
      coarseMoving[coarseMovingOffset + index] = sampleDenseImage(finePosition, fineSize, true);`
    })
  );
  return {level: {...coarse, reference: reference.band, moving: moving.band}, nodes};

  function blurAndAllocateBand(name: 'reference' | 'moving'): {
    band: GPURasterBufferBand<'float32'>;
    blurred: GraphDataView<'float32'>;
  } {
    const bandId = `${id}-${name}`;
    const blurred = createTransientView(graph, `${bandId}-blurred`, 'float32', finer.cellCount);
    const validity = createTransientView(
      graph,
      `${bandId}-blurred-validity`,
      'uint32',
      finer.cellCount
    );
    const smoothing = new GPURasterGaussianBlur({
      id: `${bandId}-gaussian`,
      width: finer.width,
      height: finer.height,
      input: finer[name],
      output: blurred,
      outputValidity: validity,
      radius: DENSE_DISPLACEMENT_PYRAMID_RADIUS,
      sigma: DENSE_DISPLACEMENT_PYRAMID_SIGMA,
      borderMode: 'reflect',
      noDataPolicy: 'ignore-renormalize'
    });
    nodes.push(...captureGraphCommandNodes(graph, () => smoothing.addToGraph(graph)));
    const values = createTransientView(graph, `${bandId}-values`, 'float32', coarse.cellCount);
    return {band: {id: bandId, format: 'float32', storage: {kind: 'buffer', values}}, blurred};
  }
}

function createCalibratedPairNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, grid, reference, moving}: DenseDisplacementConfiguration
) {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const useIntegerOrigin = usesDenseDisplacementIntegerOrigin(reference, moving);
  const referenceOffset = reference.offset ?? 0;
  const movingOffset = moving.offset ?? 0;
  // Subtract the common portion before packing the remaining offset to float32.
  const sharedOffset =
    !useIntegerOrigin && Math.sign(referenceOffset) === Math.sign(movingOffset)
      ? Math.abs(referenceOffset) <= Math.abs(movingOffset)
        ? referenceOffset
        : movingOffset
      : 0;
  const referenceCalibration = getIntegerCalibration(reference, referenceOffset - sharedOffset);
  const movingCalibration = getIntegerCalibration(moving, movingOffset - sharedOffset);
  let anchorIndex: GraphDataView<'uint32'> | undefined;
  if (useIntegerOrigin) {
    anchorIndex = createTransientView(graph, `${id}-integer-origin`, 'uint32', 1);
    nodes.push(
      createFillNode(graph, {
        id: `${id}-reset-integer-origin`,
        operation: DENSE_DISPLACEMENT_OPERATION,
        view: anchorIndex,
        type: 'u32',
        value: '0xffffffffu'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-find-integer-origin`,
        operation: DENSE_DISPLACEMENT_OPERATION,
        invocationCount: grid.width * grid.height,
        bindings: [
          binding('encoded', reference.storage.values),
          ...(reference.validity ? [binding('encodedValidity', reference.validity)] : []),
          binding('anchorIndex', anchorIndex, 'atomic')
        ],
        body: `let raw = ${getOrderedInteger(reference, 'encoded[encodedOffset + index]')};
      if (${getIntegerValidity(reference, referenceCalibration.shift)} &&
          index < atomicLoad(&anchorIndex[anchorIndexOffset])) {
        atomicMin(&anchorIndex[anchorIndexOffset], index);
      }`
      })
    );
  }

  const centeredResidual = movingCalibration.residual - referenceCalibration.residual;
  // Keep finite per-band residuals if their true separation is outside float32 range.
  const sharedResidual =
    useIntegerOrigin && Number.isFinite(Math.fround(centeredResidual))
      ? referenceCalibration.residual
      : 0;
  return {
    reference: calibrate('reference', reference, referenceCalibration),
    moving: calibrate('moving', moving, movingCalibration),
    nodes
  };

  function calibrate(
    name: 'reference' | 'moving',
    band: GPURasterBufferBand,
    calibration: ReturnType<typeof getIntegerCalibration>
  ): GPURasterBufferBand<'float32'> {
    const bandId = `${id}-${name}`;
    if (band.format === 'float32') {
      const canonical = getRasterBufferBandNodes(
        graph,
        bandId,
        {...band, offset: (band.offset ?? 0) - sharedOffset},
        grid,
        true
      );
      nodes.push(...canonical.nodes);
      return canonical.band as GPURasterBufferBand<'float32'>;
    }

    const {shift, scale, origin, residual} = calibration;
    const values = createTransientView(
      graph,
      `${bandId}-calibrated-values`,
      'float32',
      grid.width * grid.height
    );
    const readAnchor =
      name === 'reference'
        ? 'encoded[encodedOffset + sampleIndex]'
        : 'anchor[anchorOffset + sampleIndex]';
    const centeredDelta = anchorIndex
      ? `var parts = splitIntegerDelta(raw, origin);
      let sampleIndex = anchorIndex[anchorIndexOffset];
      if (sampleIndex != 0xffffffffu) {
        let sample = ${getOrderedInteger(reference, readAnchor)};
        let anchorParts = splitIntegerDelta(sample, ${referenceCalibration.origin}u);
        // Retain the calibration-origin path while integer deltas fit exactly in float32.
        if (abs(anchorParts.x) >= 128.0) { parts -= anchorParts; }
      }
      let delta = parts.x * 65536.0 + parts.y;`
      : `let magnitude = f32(max(origin, raw) - min(origin, raw));
      let delta = select(magnitude, -magnitude, raw < origin);`;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${bandId}-calibrate-integers`,
        operation: DENSE_DISPLACEMENT_OPERATION,
        invocationCount: values.length,
        bindings: [
          binding('encoded', band.storage.values),
          ...(band.validity ? [binding('encodedValidity', band.validity)] : []),
          ...(anchorIndex ? [binding('anchorIndex', anchorIndex)] : []),
          ...(anchorIndex && name === 'moving'
            ? [binding('anchor', reference.storage.values)]
            : []),
          binding('values', values, 'read_write')
        ],
        declarations: DENSE_FINITE_WGSL + (anchorIndex ? INTEGER_DELTA_WGSL : ''),
        body: `let raw = ${getOrderedInteger(band, 'encoded[encodedOffset + index]')};
      let origin = ${origin}u;
      ${centeredDelta}
      let calibrated = delta * ${getWGSLFloatLiteral(scale)} + ${getWGSLFloatLiteral(residual - sharedResidual)};
      let valid = isFiniteValue(calibrated) && ${getIntegerValidity(band, shift)};
      values[valuesOffset + index] = select(missingValue(), calibrated, valid);`
      })
    );
    return {id: bandId, format: 'float32', storage: {kind: 'buffer', values}};
  }
}

function getIntegerCalibration(band: GPURasterBufferBand, offset: number) {
  const shift = band.format === 'sint32' ? 0x80000000 : 0;
  const scale = Math.fround(band.scale ?? 1);
  const zero = scale === 0 ? 0 : Math.round(-offset / scale);
  const origin = Math.max(-shift, Math.min(0xffffffff - shift, zero));
  return {shift, scale, origin: origin + shift, residual: scale * origin + offset};
}

function getOrderedInteger(band: GPURasterBufferBand, raw: string): string {
  return band.format === 'sint32' ? `bitcast<u32>(${raw}) ^ 0x80000000u` : raw;
}

function getIntegerValidity(band: GPURasterBufferBand, shift: number): string {
  const mask = band.validity ? 'encodedValidity[encodedValidityOffset + index] != 0u' : 'true';
  return band.noDataValue === undefined ? mask : `${mask} && raw != ${band.noDataValue + shift}u`;
}

const INTEGER_DELTA_WGSL = /* wgsl */ `
// Keep the low bits of each integer difference until after subtracting the shared origin.
fn splitIntegerDelta(raw: u32, origin: u32) -> vec2<f32> {
  let magnitude = max(origin, raw) - min(origin, raw);
  let words = vec2<f32>(f32(magnitude >> 16u), f32(magnitude & 0xffffu));
  return select(words, -words, raw < origin);
}
`;
