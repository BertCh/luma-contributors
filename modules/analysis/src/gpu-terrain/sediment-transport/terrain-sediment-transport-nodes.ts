// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  preflightWGSLKernelNode,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  EROSION_ACCUMULATE_MATERIAL_WGSL,
  EROSION_FINALIZE_MATERIAL_WGSL,
  EROSION_MATERIAL_BIN_WORDS,
  EROSION_PUBLISH_MATERIAL_BODY
} from '../hydraulic-erosion/terrain-hydraulic-erosion-material';
import {getErosionReductionShapes} from '../hydraulic-erosion/terrain-hydraulic-erosion-nodes';
import {
  getRunoffGeometryWGSL,
  getRunoffGridWGSL,
  RUNOFF_DEPTH_ARITHMETIC_WGSL
} from '../surface-runoff/terrain-surface-runoff-kernels';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import type {GPUTerrainSedimentTransportProps} from './gpu-terrain-sediment-transport';
import {
  getSedimentDurationWGSL,
  getSedimentFaceBody,
  getSedimentInitializeBody,
  getSedimentPostSourceProposalBody,
  getSedimentPrepareFlowBody,
  getSedimentPublishCellsBody,
  getSedimentTrialBody,
  getSedimentTrialWGSL,
  SEDIMENT_APPLY_EXCHANGE_BODY,
  SEDIMENT_APPLY_EXCHANGE_WGSL,
  SEDIMENT_COMMIT_BODY,
  SEDIMENT_CONTROL_WORDS,
  SEDIMENT_FACE_WORDS,
  SEDIMENT_FLOW_WGSL,
  SEDIMENT_FLOW_WORDS,
  SEDIMENT_NODATA_WGSL,
  SEDIMENT_SETTINGS_WGSL,
  SEDIMENT_SPACING_WGSL,
  SEDIMENT_STATE_WGSL,
  SEDIMENT_STATE_WORDS,
  SEDIMENT_TRIAL_WORDS
} from './terrain-sediment-transport-kernels';
import {
  SEDIMENT_EXTERNAL_MASS_FIELDS,
  SEDIMENT_MASS_FIELDS,
  SEDIMENT_OPERATION,
  SEDIMENT_SOURCE_VIEW_FIELDS
} from './terrain-sediment-transport-parameters';
import {
  getSedimentAccumulateSourcesBody,
  getSedimentWaterSourcesBody,
  SEDIMENT_BED_EXCHANGE,
  SEDIMENT_EXTENDED_LEDGER_INDEX,
  SEDIMENT_EXTENDED_MATERIAL_BIN_WORDS,
  SEDIMENT_PUBLISH_SOURCED_MATERIAL_BODY,
  SEDIMENT_SOURCED_ADVECTION_WGSL,
  SEDIMENT_SOURCED_FACE_BODY,
  SEDIMENT_SOURCED_FLOW_WGSL,
  SEDIMENT_SOURCED_FLOW_WORDS,
  SEDIMENT_SOURCED_WATER_LIMIT_WGSL
} from './terrain-sediment-water-sources-wgsl';

export function getSedimentTransportNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUTerrainSedimentTransportProps,
  cellCount: number,
  faceCount: number,
  views: Record<string, GraphDataView>
): GPUCommandNode<Parameters>[] {
  const {elevation, grid, output, flowSteps} = props;
  const {status} = output;
  const hasWaterSources = flowSteps.some(flow => flow.waterSources);
  const extraMassFields = SEDIMENT_EXTERNAL_MASS_FIELDS.filter(name => status.massBalance[name]);
  const bedExchangeLedger = status.massBalance.bedExchange ? SEDIMENT_BED_EXCHANGE : undefined;
  const materialBinWords = extraMassFields.length
    ? SEDIMENT_EXTENDED_MATERIAL_BIN_WORDS
    : EROSION_MATERIAL_BIN_WORDS;
  const reductionShapes = getErosionReductionShapes(cellCount);
  const shapes = [[cellCount], [faceCount], ...reductionShapes] as const;
  validateMaximumCount(
    id,
    'sediment storage bindings per shader stage',
    hasWaterSources ? 8 : 7,
    graph.device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  for (const [invocationCount, workgroupSize] of shapes) {
    preflightWGSLKernelNode(graph, {
      id,
      operation: SEDIMENT_OPERATION,
      bindings: [],
      invocationCount,
      workgroupSize
    });
  }
  const wordBytes = Float32Array.BYTES_PER_ELEMENT;
  validateTerrainBindings(graph, id, views, {
    'sediment state': wordBytes * SEDIMENT_STATE_WORDS * cellCount,
    'sediment validation flags': wordBytes * cellCount,
    'sediment material bins': wordBytes * materialBinWords,
    'sediment flow cells': flowSteps.length ? wordBytes * SEDIMENT_FLOW_WORDS * cellCount : 0,
    ...(hasWaterSources
      ? {'sediment sourced flow cells': wordBytes * SEDIMENT_SOURCED_FLOW_WORDS * cellCount}
      : {}),
    'sediment face transfers': flowSteps.length ? wordBytes * SEDIMENT_FACE_WORDS * faceCount : 0,
    'sediment trial state': flowSteps.length ? wordBytes * SEDIMENT_TRIAL_WORDS * cellCount : 0,
    'sediment dispatch table': wordBytes * 3 * shapes.length
  });

  const nodes: GPUCommandNode<Parameters>[] = [];
  const internalId = `${id}-internal`;
  const scratch = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${internalId}-${name}`, format, length);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) => read(name, view, 'read_write');
  const append = (name: string, kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(
      createWGSLKernelNode(graph, {id: `${id}-${name}`, operation: SEDIMENT_OPERATION, ...kernel})
    );
  };

  const state = scratch('state', 'float32', SEDIMENT_STATE_WORDS * cellCount);
  const flags = scratch('cell-failure', 'uint32', cellCount);
  const failure = scratch('any-cell-failure', 'uint32', 1);
  const control = scratch('control', 'uint32', SEDIMENT_CONTROL_WORDS);
  const materialBins = scratch('material-bins', 'uint32', materialBinWords);
  const accumulateMaterial = read('materialBins', materialBins, 'atomic');
  const dispatch = createWGSLDispatchGate(graph, {
    id: `${internalId}-dispatch`,
    operation: SEDIMENT_OPERATION,
    shapes
  });
  const settings = read('settings', props.parameters);
  const mode = props.cellSizeMode ?? 'uniform';
  const geometry = getRunoffGridWGSL(grid.width, grid.height) + getRunoffGeometryWGSL(mode);
  const simulation = SEDIMENT_SETTINGS_WGSL + geometry + SEDIMENT_STATE_WGSL;
  const reduceFailure = (name: string) =>
    new GPUReduction({
      id: `${internalId}-${name}`,
      input: flags,
      output: failure,
      operation: 'max'
    }).getCommandNodes(graph);

  nodes.push(
    createFillNode(graph, {
      id: `${id}-clear-material`,
      operation: SEDIMENT_OPERATION,
      view: materialBins,
      type: 'u32',
      value: '0u'
    })
  );
  append('initialize-cells', {
    invocationCount: cellCount,
    bindings: [
      read('inputBed', elevation.storage.values),
      read('inputSediment', props.sediment),
      ...(elevation.validity ? [read('mask', elevation.validity)] : []),
      settings,
      write('state', state),
      write('flags', flags),
      accumulateMaterial
    ],
    declarations:
      SEDIMENT_SETTINGS_WGSL +
      SEDIMENT_NODATA_WGSL +
      geometry +
      SEDIMENT_SPACING_WGSL +
      EROSION_ACCUMULATE_MATERIAL_WGSL,
    body: getSedimentInitializeBody(elevation, bedExchangeLedger)
  });
  nodes.push(...reduceFailure('check-initial-state'));
  append('initialize-run', {
    invocationCount: 1,
    bindings: [settings, read('failure', failure), write('control', control), dispatch.binding],
    declarations: SEDIMENT_SETTINGS_WGSL,
    body: /* wgsl */ `
  let usable = failure[failureOffset] == 0u && hasUsableSettings()${
    mode === 'geographic'
      ? ' && inRange(settings[settingsOffset + 2u], -90.0, 90.0) && inRange(settings[settingsOffset + 3u], -90.0, 90.0)'
      : ''
  };
  control[controlOffset] = u32(!usable);
  control[controlOffset + 1u] = 0u;
  control[controlOffset + 2u] = 0u;
  control[controlOffset + 3u] = 0u;
  ${dispatch.armWGSL}
  if (!usable) { ${dispatch.disarmWGSL} }
`
  });

  if (flowSteps.length) {
    const flowCells = scratch('flow-cells', 'float32', SEDIMENT_FLOW_WORDS * cellCount);
    const sourcedCells = hasWaterSources
      ? scratch('sourced-flow-cells', 'float32', SEDIMENT_SOURCED_FLOW_WORDS * cellCount)
      : undefined;
    const faces = scratch('faces', 'float32', SEDIMENT_FACE_WORDS * faceCount);
    const trial = scratch('trial', 'float32', SEDIMENT_TRIAL_WORDS * cellCount);
    const cellGate = dispatch.getGate(0);
    for (const [step, flow] of flowSteps.entries()) {
      const name = `step-${step}`;
      const {depth, waterSources} = flow;
      const duration = flow.timeStep ? [read('durationValues', flow.timeStep)] : [];
      const durationWGSL = getSedimentDurationWGSL(Boolean(flow.timeStep));
      const usesVelocity = flow.velocity !== undefined;
      const usesSources = waterSources !== undefined;
      const sourcesAfterAdvection = waterSources?.sourceOrder === 'after-advection';
      const depthRemainder = sourcesAfterAdvection ? waterSources?.depthRemainder : undefined;
      const sourcesBeforeAdvection = usesSources && !sourcesAfterAdvection;
      const stepFlowCells = sourcesBeforeAdvection && sourcedCells ? sourcedCells : flowCells;
      const flowWGSL = sourcesBeforeAdvection ? SEDIMENT_SOURCED_FLOW_WGSL : SEDIMENT_FLOW_WGSL;
      append(`${name}-prepare-flow`, {
        invocationCount: cellCount,
        bindings: [
          read('state', state),
          read('depthValues', depth.storage.values),
          ...(depth.validity ? [read('depthMask', depth.validity)] : []),
          ...(flow.velocity ? [read('velocityValues', flow.velocity)] : []),
          ...(depthRemainder ? [read('depthRemainder', depthRemainder)] : []),
          settings,
          write('flow', flowCells)
        ],
        declarations: SEDIMENT_SETTINGS_WGSL + SEDIMENT_NODATA_WGSL + SEDIMENT_STATE_WGSL,
        body: getSedimentPrepareFlowBody(depth, usesVelocity, usesSources, Boolean(depthRemainder)),
        ...cellGate
      });
      const appendWaterSources = () => {
        if (!waterSources || !sourcedCells) return;
        append(`${name}-apply-water-sources`, {
          invocationCount: cellCount,
          bindings: [
            settings,
            ...duration,
            read('flow', flowCells),
            write('sourcedFlow', sourcedCells),
            ...SEDIMENT_SOURCE_VIEW_FIELDS.flatMap(field => {
              if (sourcesAfterAdvection && field === 'depthRemainder') return [];
              const view = waterSources[field];
              return view ? [read(field, view)] : [];
            })
          ],
          declarations:
            SEDIMENT_SETTINGS_WGSL +
            SEDIMENT_FLOW_WGSL +
            durationWGSL +
            RUNOFF_DEPTH_ARITHMETIC_WGSL +
            SEDIMENT_SOURCED_WATER_LIMIT_WGSL,
          body: getSedimentWaterSourcesBody(waterSources),
          ...cellGate
        });
      };
      if (sourcesBeforeAdvection) appendWaterSources();
      append(`${name}-face-flux`, {
        invocationCount: faceCount,
        bindings: [
          settings,
          ...duration,
          read('state', state),
          read('flow', stepFlowCells),
          ...(flow.faceDischarge ? [read('waterDischarge', flow.faceDischarge)] : []),
          write('faces', faces)
        ],
        declarations:
          simulation +
          flowWGSL +
          durationWGSL +
          (usesSources ? SEDIMENT_SOURCED_ADVECTION_WGSL : ''),
        body: usesSources ? SEDIMENT_SOURCED_FACE_BODY : getSedimentFaceBody(usesVelocity),
        ...dispatch.getGate(1)
      });
      append(`${name}-${sourcesAfterAdvection ? 'advect' : 'trial'}`, {
        invocationCount: cellCount,
        bindings: [
          settings,
          ...duration,
          read('state', state),
          sourcesAfterAdvection ? write('flow', stepFlowCells) : read('flow', stepFlowCells),
          read('faces', faces),
          ...(sourcesAfterAdvection ? [] : [write('trial', trial)]),
          write('flags', flags),
          ...(usesSources && flow.faceDischarge ? [read('waterDischarge', flow.faceDischarge)] : [])
        ],
        declarations:
          simulation +
          flowWGSL +
          getSedimentTrialWGSL(usesSources ? SEDIMENT_SOURCED_ADVECTION_WGSL : undefined) +
          durationWGSL,
        body: getSedimentTrialBody(usesVelocity, usesSources, sourcesAfterAdvection),
        ...cellGate
      });
      if (sourcesAfterAdvection && sourcedCells) {
        // Each cell has replaced its starting flow record with its transported water and sediment.
        appendWaterSources();
        append(`${name}-trial`, {
          invocationCount: cellCount,
          bindings: [
            settings,
            ...duration,
            read('state', state),
            read('flow', sourcedCells),
            read('faces', faces),
            write('trial', trial),
            write('flags', flags)
          ],
          declarations:
            simulation + SEDIMENT_SOURCED_FLOW_WGSL + getSedimentTrialWGSL() + durationWGSL,
          body: getSedimentPostSourceProposalBody(),
          ...cellGate
        });
      }
      append(`${name}-apply-exchange`, {
        invocationCount: cellCount,
        bindings: [settings, read('state', state), write('trial', trial), write('flags', flags)],
        declarations: SEDIMENT_SETTINGS_WGSL + SEDIMENT_STATE_WGSL + SEDIMENT_APPLY_EXCHANGE_WGSL,
        body: SEDIMENT_APPLY_EXCHANGE_BODY,
        ...cellGate
      });
      const reductions = reduceFailure(`${name}-check-trial`);
      validateRequirement(
        id,
        reductions.length === reductionShapes.length,
        'GPUReduction must match the documented 256-row hierarchy and finalizer'
      );
      for (const [level, node] of reductions.entries()) {
        validateRequirement(
          id,
          node.type === 'compute',
          'GPUReduction step nodes must be compute nodes'
        );
        const gate = dispatch.getGate(level + 2);
        nodes.push({
          ...node,
          condition: gate.condition,
          resources: [...(node.resources ?? []), ...gate.extraResources]
        });
      }
      append(`${name}-accept`, {
        invocationCount: 1,
        bindings: [
          settings,
          ...duration,
          ...(waterSources
            ? [
                read('runoffComplete', waterSources.status.complete),
                read('runoffSteps', waterSources.status.iterationCount)
              ]
            : []),
          read('failure', failure),
          write('control', control),
          dispatch.binding
        ],
        declarations: SEDIMENT_SETTINGS_WGSL + durationWGSL,
        body: /* wgsl */ `
  if (control[controlOffset] != 0u) { return; }
  let code = failure[failureOffset];${
    usesSources
      ? /* wgsl */ `
  let runoffAccepted = runoffComplete[runoffCompleteOffset] == 1u && runoffSteps[runoffStepsOffset] == 1u;`
      : ''
  }
  if (code != 0u || !hasUsableDuration(getStepDuration())${usesSources ? ' || !runoffAccepted' : ''}) {
    control[controlOffset] = 1u;
    control[controlOffset + 3u] = u32(code == 2u${usesSources ? ' && runoffAccepted' : ''});
    ${dispatch.disarmWGSL}
    return;
  }
  control[controlOffset + 1u] += 1u;
`
      });
      append(`${name}-commit`, {
        invocationCount: cellCount,
        bindings: [
          read('trial', trial),
          write('state', state),
          ...(usesSources && sourcedCells
            ? [settings, read('flow', sourcedCells), accumulateMaterial]
            : []),
          ...(sourcesAfterAdvection ? [read('transportedFlow', flowCells)] : [])
        ],
        declarations: usesSources ? geometry + EROSION_ACCUMULATE_MATERIAL_WGSL : undefined,
        body:
          (usesSources ? getSedimentAccumulateSourcesBody(sourcesAfterAdvection) : '') +
          SEDIMENT_COMMIT_BODY,
        ...cellGate
      });
    }
  }

  append('publish-cells', {
    invocationCount: cellCount,
    bindings: [
      settings,
      read('state', state),
      accumulateMaterial,
      write('bedOut', output.elevation),
      write('sedimentOut', output.sediment),
      write('validityOut', output.validity)
    ],
    declarations:
      geometry + SEDIMENT_STATE_WGSL + SEDIMENT_NODATA_WGSL + EROSION_ACCUMULATE_MATERIAL_WGSL,
    body: getSedimentPublishCellsBody(bedExchangeLedger)
  });
  append('publish-material', {
    invocationCount: 1,
    bindings: [
      settings,
      read('materialBins', materialBins),
      write('control', control),
      ...SEDIMENT_MASS_FIELDS.map(name => write(name, status.massBalance[name]))
    ],
    declarations: SEDIMENT_SETTINGS_WGSL + EROSION_FINALIZE_MATERIAL_WGSL,
    body: hasWaterSources ? SEDIMENT_PUBLISH_SOURCED_MATERIAL_BODY : EROSION_PUBLISH_MATERIAL_BODY
  });
  if (extraMassFields.length) {
    append('publish-external-material', {
      invocationCount: 1,
      bindings: [
        read('materialBins', materialBins),
        ...extraMassFields.flatMap(name => {
          const view = status.massBalance[name];
          return view ? [write(name, view)] : [];
        })
      ],
      declarations: EROSION_FINALIZE_MATERIAL_WGSL,
      body: extraMassFields
        .map(
          name =>
            `${name}[${name}Offset] = bitcast<f32>(encodeMaterial(readMaterial(${SEDIMENT_EXTENDED_LEDGER_INDEX[name]}u)));`
        )
        .join('\n')
    });
  }
  append('publish-status', {
    invocationCount: 1,
    bindings: [
      read('control', control),
      write('complete', status.complete),
      write('approximation', status.approximation),
      write('validity', status.validity),
      write('stepCount', status.stepCount),
      write('cflExceeded', status.cflExceeded),
      write('massBalanceExceeded', status.massBalanceExceeded)
    ],
    body: /* wgsl */ `
  let usable = control[controlOffset] == 0u;
  let exceeded = control[controlOffset + 2u] != 0u;
  let steps = control[controlOffset + 1u];
  complete[completeOffset] = u32(usable && !exceeded && steps == ${flowSteps.length}u);
  approximation[approximationOffset] = 1u;
  validity[validityOffset] = u32(usable);
  stepCount[stepCountOffset] = steps;
  cflExceeded[cflExceededOffset] = control[controlOffset + 3u];
  massBalanceExceeded[massBalanceExceededOffset] = u32(exceeded);
`
  });
  return nodes;
}
