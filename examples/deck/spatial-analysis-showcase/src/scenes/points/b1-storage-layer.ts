// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type LayerDrawOptions,
  Layer,
  project32,
  type LayerContext,
  type LayerProps,
  type UpdateParameters
} from '@deck.gl/core';
import {Buffer} from '@luma.gl/core/api';
import type {AnalysisFrame} from '../../engine/analysis-frame';
import {Model} from '@luma.gl/engine';
import {STORAGE_MODEL_STYLE_BYTE_LENGTH} from '../../../../spatial-analysis-shared/geometry-helpers';
import {STORAGE_MODEL_BLEND} from '../../../../spatial-analysis-shared/layer-constants';
export {STORAGE_MODEL_BLEND} from '../../../../spatial-analysis-shared/layer-constants';

/** Uniform bytes every layer built on {@link StorageModelLayer} owns (room for a palette and config). */
export {STORAGE_MODEL_STYLE_BYTE_LENGTH};
const STYLE_BYTE_LENGTH = STORAGE_MODEL_STYLE_BYTE_LENGTH;

type StorageLayerState = {model: Model; styleBuffer: Buffer};

/** Shared lifecycle: one instanced model, an owned style uniform, storage bindings from props. */
export abstract class StorageModelLayer<PropsT extends LayerProps> extends Layer<
  PropsT & {analysisFrame?: AnalysisFrame}
> {
  static override layerName = 'StorageModelLayer';
  static override defaultProps = {
    coordinateSystem: 'meter-offsets',
    parameters: STORAGE_MODEL_BLEND
  };

  protected abstract getShaderSource(): string;
  protected abstract getVertexCount(): number;
  protected abstract getInstanceCount(): number;
  protected abstract getBindings(styleBuffer: Buffer): Record<string, Buffer>;
  protected abstract writeStyle(styleBuffer: Buffer): void;

  override getAttributeManager() {
    return null;
  }

  override initializeState({device}: LayerContext): void {
    if (device.type !== 'webgpu') throw new Error(`${this.id} requires WebGPU`);
    const styleBuffer = device.createBuffer({
      id: `${this.id}-style`,
      byteLength: STYLE_BYTE_LENGTH,
      usage: Buffer.UNIFORM | Buffer.COPY_DST
    });
    const model = new Model(device, {
      ...this.getShaders({modules: [project32], source: this.getShaderSource()}),
      id: `${this.id}-model`,
      topology: 'triangle-list',
      isInstanced: true,
      vertexCount: this.getVertexCount(),
      instanceCount: 0,
      bufferLayout: [],
      bindings: this.getBindings(styleBuffer),
      parameters: STORAGE_MODEL_BLEND
    });
    this.setState({model, styleBuffer} satisfies StorageLayerState);
  }

  override updateState(parameters: UpdateParameters<this>): void {
    super.updateState(parameters);
    const {model, styleBuffer} = this.state as StorageLayerState;
    model.setBindings(this.getBindings(styleBuffer));
  }

  override getModels(): Model[] {
    return [(this.state as StorageLayerState).model];
  }

  override _drawLayer(options: Parameters<Layer['_drawLayer']>[0]): void {
    let {shaderModuleProps} = options;
    if (this.props.analysisFrame && shaderModuleProps?.project) {
      shaderModuleProps = {
        ...shaderModuleProps,
        project: {
          ...shaderModuleProps.project,
          coordinateSystem: 'lnglat',
          coordinateOrigin: [0, 0, 0]
        }
      };
    }
    super._drawLayer({...options, shaderModuleProps});
  }

  override draw({
    renderPass,
    modelDrawOptions
  }: Pick<LayerDrawOptions, 'renderPass' | 'modelDrawOptions'>): void {
    const {model, styleBuffer} = this.state as StorageLayerState;
    this.writeStyle(styleBuffer);
    model.setInstanceCount(this.getInstanceCount());
    model.draw(renderPass, modelDrawOptions);
  }

  override finalizeState(context: LayerContext): void {
    const {model, styleBuffer} = this.state as StorageLayerState;
    model.destroy();
    styleBuffer.destroy();
    super.finalizeState(context);
  }
}
