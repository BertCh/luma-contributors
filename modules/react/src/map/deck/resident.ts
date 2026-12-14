// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Layer} from '@deck.gl/core';
import type {Buffer, Device} from '@luma.gl/core/api';
import type {ShaderPlugin} from '@luma.gl/shaders';
import {getDisplayStorageBinding, packDisplayDomain} from '../../cartography/extension';
import {RetainedAnalysisExtension, type RetainedAnalysisProps} from '../../cartography/retained';
import {destroyResources, rollbackResources} from '../../core/resources';
import type {MapOverlay} from '../render';
import {parseMapColor} from './attributes';

type ResidentSource = {
  /** One densely packed four-byte element per MapOverlay feature, on the analysis device. */
  buffer: Buffer;
  /** Hold the producer's buffer alive until the returned release function is called. */
  retain: () => () => void;
};

export type ResidentMapColors = ResidentSource &
  (
    | {format: 'rgba8unorm'}
    | {
        format: 'float32';
        scale: {domain: readonly [number, number]; colors: readonly [string, string]};
      }
  );

/** Resident colors apply to the primary fill (or line color); the comparison uses its CSS colors. */
export type ResidentOverlay = MapOverlay & {resident?: ResidentMapColors};

type ResidentBindings = ReturnType<typeof getResidentBindings>;

export function getResidentBindings(device: Device, resident: ResidentMapColors, rowCount: number) {
  const workspaceColorRows = getDisplayStorageBinding(
    device,
    resident.buffer,
    rowCount,
    'Workspace map resident colors'
  );
  if (resident.format === 'rgba8unorm') {
    return {
      workspaceColorRows,
      packed: 1,
      domain: [0, 1],
      lower: [0, 0, 0, 1],
      upper: [1, 1, 1, 1]
    };
  }
  const lower = parseMapColor(resident.scale.colors[0]);
  const upper = parseMapColor(resident.scale.colors[1]);
  if (!lower || !upper) throw new Error('Workspace map resident scale requires two CSS colors');
  return {
    workspaceColorRows,
    packed: 0,
    domain: packDisplayDomain(resident.scale.domain, 'Workspace map resident scale'),
    lower: lower.map(channel => channel / 255),
    upper: upper.map(channel => channel / 255)
  };
}

// A row attribute addresses the producer buffer directly even after Deck's tessellation,
// including holes, multipart paths and multiple points belonging to the same feature.
const RESIDENT_STYLE: ShaderPlugin = {
  name: 'workspace-resident-color',
  module: {
    name: 'workspaceResident',
    uniformTypes: {
      packed: 'u32',
      domain: 'vec2<f32>',
      lower: 'vec4<f32>',
      upper: 'vec4<f32>'
    },
    source: /* wgsl */ `
struct WorkspaceResident {
  packed: u32,
  domain: vec2f,
  lower: vec4f,
  upper: vec4f
};
@group(2) @binding(auto) var<uniform> workspaceResident: WorkspaceResident;
@group(2) @binding(auto) var<storage, read> workspaceColorRows: array<u32>;

fn workspaceGetColor(row: u32) -> vec4f {
  let word = workspaceColorRows[row];
  if (workspaceResident.packed == 1u) {
    return unpack4x8unorm(word);
  }
  if ((word & 0x7f800000u) == 0x7f800000u) {
    return vec4f(0.78, 0.80, 0.82, 1.0);
  }
  let domain = workspaceResident.domain;
  let amount = clamp((bitcast<f32>(word) - domain.x) / (domain.y - domain.x), 0.0, 1.0);
  return mix(workspaceResident.lower, workspaceResident.upper, amount);
}
`
  },
  vertexInputs: {workspaceRow: 'u32'},
  interStageVariables: {workspaceColor: {type: 'vec4<f32>', interpolation: 'flat'}},
  injections: {
    'wgsl:vs:#main-start': 'workspaceColor = workspaceGetColor(workspaceRow);',
    'wgsl:fs:DECKGL_FILTER_COLOR': `
if (picking.isActive < 0.5) {
  *color = vec4f(workspaceColor.rgb, workspaceColor.a * (*color).a);
}
`
  }
};

type ResidentProps = RetainedAnalysisProps & {workspaceResident: ResidentBindings};

class ResidentColorExtension extends RetainedAnalysisExtension {
  static override extensionName = 'WorkspaceResidentColorExtension';

  override initializeState(this: Layer) {
    this.getAttributeManager()?.add({
      workspaceRow: {
        size: 1,
        stepMode: 'dynamic',
        type: 'uint32',
        accessor: ({row}: {row: number}) => row
      }
    });
  }

  override getShaders() {
    return {plugins: [RESIDENT_STYLE]};
  }

  override updateState(this: Layer<ResidentProps>) {
    super.updateState.call(this);
    this.setShaderModuleProps({workspaceResident: this.props.workspaceResident});
  }

  override draw(this: Layer<ResidentProps>) {
    this.setShaderModuleProps({workspaceResident: this.props.workspaceResident});
  }
}

export const RESIDENT_COLOR_EXTENSIONS = [new ResidentColorExtension()];

export function getResidentSource(overlay: MapOverlay) {
  return overlay.features.length ? (overlay as ResidentOverlay).resident : undefined;
}

/** Keep committed producer leases through asynchronous Deck startup and layer handoff. */
export function createResidentLeases() {
  const held = new Map<ResidentMapColors, () => void>();
  return {
    update(overlays: readonly MapOverlay[]) {
      const wanted = new Set(overlays.map(getResidentSource));
      const acquired = new Map<ResidentMapColors, () => void>();
      try {
        for (const source of wanted) {
          if (source && !held.has(source)) acquired.set(source, source.retain());
        }
      } catch (cause) {
        rollbackResources(
          'Workspace map resident leases',
          Array.from(acquired.values(), release => ({destroy: release})),
          cause,
          'retain'
        );
      }
      for (const [source, release] of acquired) held.set(source, release);
      const retired: {destroy: () => void}[] = [];
      for (const [source, release] of held) {
        if (wanted.has(source)) continue;
        held.delete(source);
        retired.push({destroy: release});
      }
      destroyResources('Workspace map resident leases', retired);
    }
  };
}
