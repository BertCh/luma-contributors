// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  type CompiledGPUGraph,
  CPUVector,
  getGPUVectorFormatInfo,
  getTypedArrayFromDataType,
  type GPUGraphRunOptions,
  type GPUGraphTextureBinding,
  GPUVector
} from '@luma.gl/graph/api';
import {definePipeline, type Pipeline} from './pipeline';
import {createLeases, destroyResources, rollbackResources} from './resources';

type VectorOutputs = Record<string, GPUVector>;

export type GraphPipelineOptions<Setup, Input, Outputs extends VectorOutputs> = {
  /** Return a fresh, session-owned program with fixed-shape GPU results on this device. */
  compile(device: Device, setup: Setup): CompiledGPUGraph<Outputs>;
  /** Bind existing GPU resources and small scalar controls. The caller owns the resources. */
  inputs(input: Input): Readonly<Record<string, GPUVector | GPUGraphTextureBinding | number>>;
  setupKey?(setup: Setup): readonly unknown[];
  inputKey?(input: Input): readonly unknown[];
};

export type GraphPipelineResult<Outputs extends VectorOutputs> = {
  /** Session-owned storage. The next run overwrites these same vectors. */
  readonly outputs: Readonly<Outputs>;
  readonly revision: number;
  /** False after the next execution starts, device loss or session retirement. */
  isCurrent(): boolean;
  /** Keep storage alive across renderer teardown. Returns an idempotent release function. */
  retain(): () => void;
  /** Explicitly transfer one row. Rejects obsolete results, including reads overtaken by a run. */
  readRow(name: keyof Outputs & string, index: number): Promise<readonly number[]>;
};

/**
 * Run a logical GPUGraph as a shared React pipeline. luma handles lowering, transient
 * allocation, encoding and submission. Only the selected outputs escape each invocation.
 */
export function defineGraphPipeline<Setup, Input, Outputs extends VectorOutputs>({
  compile,
  inputs,
  setupKey,
  inputKey
}: GraphPipelineOptions<Setup, Input, Outputs>): Pipeline<
  Setup,
  Input,
  GraphPipelineResult<Outputs>
> {
  return definePipeline({
    setupKey,
    inputKey,
    create(device, setup) {
      if (device.isLost) throw new Error('Graph pipeline is unavailable');
      const compiled = compile(device, setup);
      if (compiled.device !== device || !compiled.supportsCallerOwnedEncoding) {
        compiled.destroy();
        throw new Error('Graph pipeline requires a GPU-only graph on the analysis device');
      }
      let targets: Outputs | undefined;
      const outputChunks = new WeakMap<GPUVector, GPUVector['chunks']>();
      let revision = 0;
      let running = false;
      let destroyed = false;
      const {retain, release} = createLeases('Graph pipeline', () => {
        if (targets) destroyResources('Graph pipeline', Object.values(targets));
      });
      const retirement = [{destroy: release}, compiled];

      function dispose() {
        destroyResources('Graph pipeline', retirement.splice(0));
      }

      return {
        destroy() {
          if (destroyed) return;
          destroyed = true;
          if (!running) dispose();
        },

        async run(input) {
          if (destroyed || device.isLost) throw new Error('Graph pipeline is unavailable');
          if (running) throw new Error('Graph pipeline is already running');
          running = true;
          try {
            const bindings = inputs(input);
            const borrowed = Object.values(bindings);
            // A CPUVector switches luma to mixed execution even for an otherwise GPU-only graph.
            if (borrowed.some(value => value instanceof CPUVector)) {
              throw new Error('Graph pipeline requires GPU-resident inputs');
            }
            if (targets && Object.values(targets).some(target => borrowed.includes(target))) {
              throw new Error('Graph pipeline cannot bind its own output target as input');
            }
            const current = ++revision;
            // The upstream conditional type excludes CPU outputs, already ruled out above.
            const outputs = await compiled.run({
              inputs: bindings,
              outputTargets: targets as GPUGraphRunOptions<Outputs>['outputTargets']
            });
            if (!targets) {
              const selected = Object.values(outputs);
              if (
                selected.some(value => !(value instanceof GPUVector) || borrowed.includes(value))
              ) {
                destroyResources(
                  'Graph pipeline',
                  selected.filter(value => !borrowed.includes(value))
                );
                throw new Error('Select only graph-produced GPU vectors as pipeline outputs');
              }
              targets = Object.freeze(outputs);
            }

            const isCurrent = () => !destroyed && !device.isLost && current === revision;
            function checkCurrent() {
              if (!isCurrent()) throw new Error('Graph pipeline result is no longer current');
            }
            checkCurrent();
            return {
              outputs: targets,
              revision: current,
              isCurrent,
              retain,
              async readRow(name, index) {
                checkCurrent();
                const vector = outputs[name];
                if (
                  !Object.hasOwn(outputs, name) ||
                  !Number.isInteger(index) ||
                  index < 0 ||
                  index >= vector.length
                ) {
                  throw new RangeError(`Invalid graph output row ${name}[${index}]`);
                }
                // The session reuses these fixed-shape vectors. luma builds new descriptors
                // on every chunks access, so cache their layout on first inspection.
                let chunks = outputChunks.get(vector);
                if (!chunks) {
                  chunks = vector.chunks;
                  outputChunks.set(vector, chunks);
                }
                const chunk = chunks.find(
                  part => index >= part.offset && index < part.offset + part.length
                );
                if (!chunk || !vector.format) throw new Error(`Missing row layout for ${name}`);
                const {data, offset} = chunk;
                const layout = getGPUVectorFormatInfo(vector.format);
                if (layout.vertexList || layout.valueList) {
                  throw new Error(`Graph output ${name} requires variable-length row offsets`);
                }
                const RowArray = getTypedArrayFromDataType(layout.type);
                const releaseRead = retain();
                let row: number[];
                try {
                  const bytes = await data.buffer.readAsync(
                    data.byteOffset + (index - offset) * data.byteStride,
                    layout.byteLength
                  );
                  checkCurrent();
                  row = Array.from(
                    new RowArray(
                      bytes.buffer as ArrayBuffer,
                      bytes.byteOffset,
                      layout.byteLength / RowArray.BYTES_PER_ELEMENT
                    )
                  );
                } catch (cause) {
                  rollbackResources('Graph pipeline', [{destroy: releaseRead}], cause, 'row read');
                }
                releaseRead();
                return row;
              }
            };
          } catch (cause) {
            if (destroyed) rollbackResources('Graph pipeline', retirement.splice(0), cause, 'run');
            throw cause;
          } finally {
            running = false;
            if (destroyed && retirement.length) dispose();
          }
        }
      };
    }
  });
}
