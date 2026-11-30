// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {_pathShaderWGSL, LayerExtension, type Layer} from '@deck.gl/core';

const NATIVE_PICKING_PAYLOAD = 'var extensionColor = vec4<f32>(varyings.pathPickingColor, 1.0);';

// Keep Deck's path coverage, dash discards, feature ID and highlight. The attribute pass needs
// the rasterized depth, converted from WebGPU's [0, 1] to the [-1, 1] used by Deck's unproject.
const EDITOR_PATH_SHADER = _pathShaderWGSL.replace(
  NATIVE_PICKING_PAYLOAD,
  `if (picking.isAttribute > 0.5) {
        let depth = 2.0 * varyings.position.z - 1.0;
        var extensionDepth = vec4<f32>(depth, 0.0, 0.0, 1.0);
        DECKGL_FILTER_COLOR(&extensionDepth, fragmentGeometry);
        return vec4<f32>(depth, 0.0, 0.0, 1.0);
      }
      ${NATIVE_PICKING_PAYLOAD}`
);

/** Supplies depth to Deck's WebGPU attribute picking pass for editor strokes. */
export class ResidentEditorPickingExtension extends LayerExtension {
  static override extensionName = 'ResidentEditorPickingExtension';

  override getShaders(this: Layer): {source: string} | null {
    if (
      this.context.device.type !== 'webgpu' ||
      !this.id.startsWith('kepler_editor_layer-') ||
      !this.state ||
      !('pathTesselator' in this.state)
    ) {
      return null;
    }
    if (EDITOR_PATH_SHADER === _pathShaderWGSL) {
      throw new Error('Resident editor cannot locate the native WGSL picking payload');
    }
    // EditablePathLayer widens this source for picking after it calls PathLayer.getShaders().
    return {source: EDITOR_PATH_SHADER};
  }
}
