// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Layer} from '@deck.gl/core';
import {Buffer} from '@luma.gl/core/api';
import type {ShaderPlugin} from '@luma.gl/shaders';
import {getDisplayStorageBinding} from '../cartography/extension';
import {RetainedAnalysisExtension, type RetainedAnalysisProps} from '../cartography/retained';

export type ReachabilityStyleProps = RetainedAnalysisProps & {
  reachability: {startNode: number; maximumCost: number; nodeCosts: Buffer};
};

const REACHABILITY_PLUGIN: ShaderPlugin = {
  name: 'network-reachability',
  module: {
    name: 'reachability',
    uniformTypes: {startNode: 'u32', maximumCost: 'f32'},
    source: /* wgsl */ `
struct ReachabilityStyle { startNode: u32, maximumCost: f32 };
@group(2) @binding(auto) var<uniform> reachability: ReachabilityStyle;
@group(2) @binding(auto) var<storage, read> nodeCosts: array<f32>;

fn getNetworkColor(node: u32) -> vec3<f32> {
  if (node == reachability.startNode) { return vec3<f32>(1.0, 0.64, 0.05); }
  let cost = nodeCosts[node];
  if (cost > reachability.maximumCost) { return vec3<f32>(0.72, 0.75, 0.78); }
  let fraction = cost / reachability.maximumCost;
  return mix(vec3<f32>(0.04, 0.77, 0.65), vec3<f32>(0.14, 0.19, 0.52), fraction);
}
`
  },
  interStageVariables: {networkColor: {type: 'vec3<f32>', interpolation: 'flat'}},
  injections: {
    'wgsl:vs:#main-start': 'networkColor = getNetworkColor(attributes.instanceIndex);',
    'wgsl:fs:DECKGL_FILTER_COLOR': `
if (picking.isActive < 0.5) { *color = vec4<f32>(networkColor, (*color).a); }`
  }
};

class ReachabilityExtension extends RetainedAnalysisExtension {
  static override extensionName = 'ReachabilityExtension';

  override updateState(this: Layer<ReachabilityStyleProps>) {
    const {nodeCosts, startNode, maximumCost} = this.props.reachability;
    const packedMaximum = Math.fround(maximumCost);
    if (!Number.isFinite(packedMaximum) || packedMaximum <= 0) {
      throw new RangeError('ReachabilityMap maximumCost must be a positive finite float32');
    }
    const costs = getDisplayStorageBinding(
      this.context.device,
      nodeCosts,
      this.getNumInstances(),
      'ReachabilityMap nodeCosts'
    );
    super.updateState.call(this);
    this.setShaderModuleProps({
      reachability: {nodeCosts: costs, startNode, maximumCost: packedMaximum}
    });
  }

  override getShaders() {
    return {plugins: [REACHABILITY_PLUGIN]};
  }
}

/** Use a distinct Deck ID from a plain layer to preserve extension lifecycle hooks. */
export const REACHABILITY_EXTENSIONS = [new ReachabilityExtension()];

export function getNetworkPositions(
  positions: Float32Array | Buffer,
  count: number,
  costs: Buffer
) {
  if (positions.byteLength !== count * 8) {
    throw new Error('ReachabilityMap requires one packed float32 position pair per node');
  }
  if (
    positions instanceof Buffer &&
    (positions.destroyed || positions.device !== costs.device || !(positions.usage & Buffer.VERTEX))
  ) {
    throw new Error(
      'ReachabilityMap requires a live VERTEX position buffer on the analysis device'
    );
  }
  const getPosition = {
    size: 2,
    type: 'float32' as const,
    stride: 8,
    ...(positions instanceof Buffer ? {buffer: positions} : {value: positions})
  };
  return {length: count, attributes: {getPosition}};
}
