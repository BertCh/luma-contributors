// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength
} from '../kernels/gpu-contributor-utils';
import {
  createWGSLActiveCountDispatch,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../kernels/wgsl-kernel-nodes';
import type {GPUMultilevelMonteCarloProps} from './gpu-multilevel-monte-carlo';
import {
  ALLOCATION_WGSL,
  CONTROL_FIT_MOMENT_READ_WGSL,
  CONTROL_FIT_READ_WGSL,
  FINAL_MOMENT_READ_WGSL,
  FIT_CONTROL_WGSL,
  FOLD_BODY_WGSL,
  FOLD_DECLARATIONS_WGSL,
  getSampleBodyWGSL,
  getSampleDeclarationsWGSL,
  getSummarizeWGSL,
  MOMENT_WORD_COUNT,
  MONTE_CARLO_FLOAT_WGSL,
  MONTE_CARLO_SETTINGS_WGSL,
  PILOT_MOMENT_READ_WGSL,
  PREPARE_PILOT_WGSL,
  PUBLISH_SUMMARY_WGSL,
  PUBLISH_TERMS_WGSL,
  SUMMARY_MOMENT_READS_WGSL,
  SUMMARY_WORD_COUNT
} from './multilevel-monte-carlo-kernels';
import {
  getMultilevelMonteCarloControlFitCount,
  MULTILEVEL_MONTE_CARLO_OPERATION,
  MULTILEVEL_MONTE_CARLO_WORKGROUP_SIZE
} from './multilevel-monte-carlo-parameters';

export function getMultilevelMonteCarloNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUMultilevelMonteCarloProps,
  termCount: number
): readonly GPUCommandNode<Parameters>[] {
  const {levelCount, pilotSampleCount, maximumSampleCount, modelParameters, modelWGSL, output} =
    props;
  const workgroupSize = MULTILEVEL_MONTE_CARLO_WORKGROUP_SIZE;
  const maximumPathCount = Math.max(pilotSampleCount, maximumSampleCount);
  const limits = graph.device.limits;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'pilotSampleCount / maximumSampleCount moment scratch',
    Math.max(termCount, Math.ceil(maximumPathCount / workgroupSize)) * MOMENT_WORD_COUNT * 4,
    'reduce pilotSampleCount or maximumSampleCount'
  );
  validateCapacity(
    id,
    'required workgroup size',
    workgroupSize,
    1,
    Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeInvocationsPerWorkgroup)
  );
  validateCapacity(
    id,
    'required workgroup moment bytes',
    workgroupSize * MOMENT_WORD_COUNT * 4,
    1,
    limits.maxComputeWorkgroupStorageSize
  );
  validateCapacity(id, 'required storage bindings', 8, 1, limits.maxStorageBuffersPerShaderStage);

  const nodes: GPUCommandNode<Parameters>[] = [];
  const operation = MULTILEVEL_MONTE_CARLO_OPERATION;
  const emit = (
    variant: string,
    kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {...kernel, id: `${id}-${variant}`, operation, variant})
    );
  };
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const floats = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const settings = read('settings', props.parameters);
  const pilotCounts = words('pilot-counts', termCount);
  const productionCounts = words('production-counts', termCount);
  const pilotMoments = floats('pilot-moments', termCount * MOMENT_WORD_COUNT);
  const finalMoments = floats('production-moments', termCount * MOMENT_WORD_COUNT);
  const coefficientValue = floats('coefficient-value', 1);
  // Word zero is the coefficient. Subsequent words are the allocation variances.
  const allocation = floats('allocation', 1 + termCount);
  const summary = words('summary', SUMMARY_WORD_COUNT);
  const controlVariate = Number(props.method === 'control-variate');
  const fitSampleCount = controlVariate
    ? getMultilevelMonteCarloControlFitCount(pilotSampleCount)
    : 0;
  const validationSampleCount = pilotSampleCount - fitSampleCount;
  const fitMoments =
    fitSampleCount > 0 ? floats('control-fit-moments', MOMENT_WORD_COUNT) : undefined;

  emit('prepare-pilot', {
    invocationCount: termCount,
    bindings: [
      settings,
      write('activeCounts', pilotCounts),
      write('coefficientValue', coefficientValue)
    ],
    declarations:
      MONTE_CARLO_FLOAT_WGSL +
      MONTE_CARLO_SETTINGS_WGSL +
      `
override LEVEL_COUNT: u32;
override PILOT_SAMPLE_COUNT: u32;
`,
    constants: {
      LEVEL_COUNT: levelCount,
      CONTROL_VARIATE: controlVariate,
      PILOT_SAMPLE_COUNT: pilotSampleCount
    },
    body: PREPARE_PILOT_WGSL
  });

  function emitMomentPhase(
    phase: 'control-fit' | 'pilot' | 'production',
    capacity: number,
    firstPath: number,
    destination: GraphDataView<'float32'>
  ): void {
    const pilot = phase !== 'production';
    const activeCounts = pilot ? pilotCounts : productionCounts;
    const adjustControl = controlVariate === 1 && phase !== 'control-fit';
    const declarations = getSampleDeclarationsWGSL(
      modelWGSL,
      modelParameters?.length ?? 0,
      adjustControl
    );
    const body = getSampleBodyWGSL(pilot);
    for (let termIndex = 0; termIndex < termCount; termIndex++) {
      const prefix = `${phase}-term-${termIndex}`;
      const dispatch = pilot
        ? undefined
        : createWGSLActiveCountDispatch(graph, {
            id: `${id}-${prefix}-dispatch`,
            operation,
            count: activeCounts,
            countRow: termIndex,
            maximumItemCount: capacity,
            workgroupSize
          });
      if (dispatch) nodes.push(dispatch.updateNode);

      let partialCount = Math.ceil(capacity / workgroupSize);
      let partials =
        partialCount === 1
          ? destination
          : floats(`${prefix}-sample-partials`, partialCount * MOMENT_WORD_COUNT);
      emit(`${prefix}-sample`, {
        invocationCount: capacity,
        guardIndex: false,
        workgroupSize,
        condition: dispatch?.condition,
        extraResources: dispatch ? [{buffer: dispatch.condition.buffer, usage: 'indirect'}] : [],
        bindings: [
          settings,
          read('activeCounts', activeCounts),
          write('partials', partials),
          ...(adjustControl ? [read('coefficientValue', coefficientValue)] : []),
          ...(modelParameters ? [read('modelParameters', modelParameters)] : [])
        ],
        declarations,
        constants: {
          TERM: termIndex,
          PHASE: Number(!pilot),
          FIRST_PATH: firstPath,
          CONTROL_VARIATE: controlVariate,
          DESTINATION_ROW: partialCount === 1 ? termIndex : 0
        },
        body
      });

      // Fixed topology. The first indirect pass can leave unwritten rows; every fold
      // checks the actual path count before reading and writes its own output prefix.
      let pathsPerPartial: number = workgroupSize;
      while (partialCount > 1) {
        const nextCount = Math.ceil(partialCount / workgroupSize);
        const previousPartials = partials;
        partials =
          nextCount === 1
            ? destination
            : floats(`${prefix}-partials-${pathsPerPartial}`, nextCount * MOMENT_WORD_COUNT);
        emit(`${prefix}-fold-${pathsPerPartial}`, {
          invocationCount: partialCount,
          guardIndex: false,
          workgroupSize,
          bindings: [
            read('activeCounts', activeCounts),
            read('previousPartials', previousPartials),
            write('partials', partials)
          ],
          declarations: FOLD_DECLARATIONS_WGSL,
          constants: {
            TERM: termIndex,
            PATH_CAPACITY: capacity,
            PATHS_PER_PARTIAL: pathsPerPartial,
            DESTINATION_ROW: nextCount === 1 ? termIndex : 0
          },
          body: FOLD_BODY_WGSL
        });
        partialCount = nextCount;
        pathsPerPartial *= workgroupSize;
      }
    }
  }

  if (fitMoments) {
    emitMomentPhase('control-fit', fitSampleCount, 0, fitMoments);
    emit('fit-control', {
      invocationCount: 1,
      bindings: [read('fitMoments', fitMoments), write('coefficientValue', coefficientValue)],
      declarations:
        MONTE_CARLO_FLOAT_WGSL + CONTROL_FIT_MOMENT_READ_WGSL + 'override FIT_SAMPLE_COUNT: u32;',
      constants: {FIT_SAMPLE_COUNT: fitSampleCount},
      body: FIT_CONTROL_WGSL
    });
  }
  emitMomentPhase('pilot', validationSampleCount, fitSampleCount, pilotMoments);
  const termDeclaration = 'override TERM_COUNT: u32;';
  const commonSettings = MONTE_CARLO_FLOAT_WGSL + MONTE_CARLO_SETTINGS_WGSL;
  emit('allocate-production', {
    invocationCount: 1,
    bindings: [
      settings,
      read('pilotCounts', pilotCounts),
      read('pilotMoments', pilotMoments),
      read('coefficientValue', coefficientValue),
      write('allocation', allocation),
      write('productionCounts', productionCounts)
    ],
    declarations:
      commonSettings +
      PILOT_MOMENT_READ_WGSL +
      termDeclaration +
      'override MAXIMUM_SAMPLE_COUNT: u32; override VALIDATION_SAMPLE_COUNT: u32;',
    constants: {
      TERM_COUNT: termCount,
      CONTROL_VARIATE: controlVariate,
      MAXIMUM_SAMPLE_COUNT: maximumSampleCount,
      VALIDATION_SAMPLE_COUNT: validationSampleCount
    },
    body: ALLOCATION_WGSL
  });
  emitMomentPhase('production', maximumSampleCount, 0, finalMoments);
  emit('publish-terms', {
    invocationCount: termCount,
    bindings: [
      read('productionCounts', productionCounts),
      read('finalMoments', finalMoments),
      read('allocation', allocation),
      write('meanOutput', output.mean),
      write('varianceOutput', output.variance),
      write('pilotVarianceOutput', output.pilotVariance),
      write('countOutput', output.sampleCount)
    ],
    declarations: MONTE_CARLO_FLOAT_WGSL + FINAL_MOMENT_READ_WGSL,
    body: PUBLISH_TERMS_WGSL
  });
  emit('summarize', {
    invocationCount: 1,
    bindings: [
      settings,
      read('pilotCounts', pilotCounts),
      read('productionCounts', productionCounts),
      read('pilotMoments', pilotMoments),
      read('finalMoments', finalMoments),
      read('allocation', allocation),
      ...(fitMoments ? [read('fitMoments', fitMoments)] : []),
      write('summary', summary)
    ],
    declarations:
      commonSettings +
      SUMMARY_MOMENT_READS_WGSL +
      termDeclaration +
      (fitMoments ? CONTROL_FIT_READ_WGSL : ''),
    constants: {TERM_COUNT: termCount, CONTROL_VARIATE: controlVariate},
    body: getSummarizeWGSL(Boolean(fitMoments))
  });
  emit('publish-summary', {
    invocationCount: 1,
    bindings: [
      read('summary', summary),
      write('estimateOutput', output.estimate),
      write('mseOutput', output.estimatedMSE),
      write('costOutput', output.estimatedCost),
      write('coefficientOutput', output.controlCoefficient),
      write('validityOutput', output.validity),
      write('invalidCountOutput', output.status.invalidCount),
      write('approximationOutput', output.status.approximation)
    ],
    body: PUBLISH_SUMMARY_WGSL
  });
  return nodes;
}
