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
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../../analysis-core/kernels/addition-rounding-error-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_GLOBAL_KRIGING_STATUS} from './global-kriging-kernels';

const OPERATION = 'GPUGlobalKriging';
// The error must stay small relative to the smaller operand, whose signal can otherwise disappear.
const MAXIMUM_RELATIVE_CENTERING_ERROR = 2 ** -20;

export const ORDINARY_REFERENCE_WGSL = /* wgsl */ `
fn readReference() -> f32 {
  let key = referenceKey[referenceKeyOffset];
  if (key == 0xffffffffu) { return 0.0; }
  return bitcast<f32>((key >> 1u) | ((key & 1u) << 31u));
}`;

/** Select the smallest-magnitude admitted observation, preferring positive values on ties. */
export function appendOrdinaryKrigingCentering<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  settings: {
    id: string;
    observations: GraphDataView<'float32'>;
    usable: GraphDataView<'uint32'>;
    fitCode: GraphDataView<'uint32'>;
  }
) {
  const {id, observations, usable, fitCode} = settings;
  const referenceKeys = createTransientView(
    graph,
    `${id}-reference-keys`,
    'uint32',
    observations.length
  );
  const referenceKey = createTransientView(graph, `${id}-reference-key`, 'uint32', 1);
  const centered = createTransientView(
    graph,
    `${id}-centered-observations`,
    'float32',
    observations.length
  );
  const centeringCodes = createTransientView(
    graph,
    `${id}-centering-codes`,
    'uint32',
    observations.length
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-reference-keys`,
      operation: OPERATION,
      variant: 'prepare-ordinary-reference-keys',
      invocationCount: observations.length,
      bindings: [
        {name: 'observations', view: observations, type: 'f32', access: 'read'},
        {name: 'usable', view: usable, type: 'u32', access: 'read'},
        {name: 'fitCode', view: fitCode, type: 'u32', access: 'read'},
        {name: 'referenceKeys', view: referenceKeys, type: 'u32', access: 'read_write'}
      ],
      // IEEE float32 magnitudes are ordered as unsigned words. Move the sign to the
      // low bit to choose a deterministic admitted observation even on a magnitude tie.
      body: /* wgsl */ `
let bits = bitcast<u32>(observations[observationsOffset + index]);
let key = ((bits & 0x7fffffffu) << 1u) | (bits >> 31u);
let included = usable[usableOffset + index] != 0u && fitCode[fitCodeOffset] == 0u;
referenceKeys[referenceKeysOffset + index] = select(0xffffffffu, key, included);`
    }),
    ...new GPUReduction({
      id: `${id}-reduce-reference-key`,
      input: referenceKeys,
      operation: 'min',
      output: referenceKey
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-center-observations`,
      operation: OPERATION,
      variant: 'center-ordinary-observations',
      invocationCount: observations.length,
      bindings: [
        {name: 'observations', view: observations, type: 'f32', access: 'read'},
        {name: 'usable', view: usable, type: 'u32', access: 'read'},
        {name: 'referenceKey', view: referenceKey, type: 'u32', access: 'read'},
        {name: 'centered', view: centered, type: 'f32', access: 'read_write'},
        {name: 'centeringCodes', view: centeringCodes, type: 'u32', access: 'read_write'}
      ],
      declarations: `${ORDINARY_REFERENCE_WGSL}\n${IS_FINITE_VALUE_WGSL}\n${ADDITION_ROUNDING_ERROR_WGSL}`,
      // An error small relative to the larger term can erase the entire smaller term.
      body: /* wgsl */ `
var value = 0.0;
var code = 0u;
if (usable[usableOffset + index] != 0u && referenceKey[referenceKeyOffset] != 0xffffffffu) {
  let observed = observations[observationsOffset + index];
  let reference = readReference();
  let difference = observed - reference;
  let observedBits = bitcast<u32>(observed);
  let negativeReferenceBits = bitcast<u32>(-reference);
  let differenceBits = bitcast<u32>(difference);
  let absorbed = ((observedBits & 0x7fffffffu) != 0u && differenceBits == negativeReferenceBits) ||
    ((negativeReferenceBits & 0x7fffffffu) != 0u && differenceBits == observedBits);
  let error = abs(getAdditionRoundingError(observed, -reference, difference));
  if (!isFiniteValue(difference) || absorbed ||
      error > ${getWGSLFloatLiteral(MAXIMUM_RELATIVE_CENTERING_ERROR)} * min(abs(observed), abs(reference))) {
    code = ${GPU_GLOBAL_KRIGING_STATUS.ordinaryPrecisionLoss}u;
  } else {
    value = difference;
  }
}
centered[centeredOffset + index] = value;
centeringCodes[centeringCodesOffset + index] = code;`
    })
  );
  return {centered, centeringCodes, referenceKey};
}
