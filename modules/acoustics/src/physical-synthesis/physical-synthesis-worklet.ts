// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * With Vite, bundle the worklet and its imports into one file.
 * `import workletUrl from '@luma-contributors/acoustics/physical-synthesis/worklet?worker&url'`
 * `await context.audioWorklet.addModule(workletUrl)`
 * `new AudioWorkletNode(context, PHYSICAL_SYNTHESIS_PROCESSOR_NAME, {outputChannelCount: [2]})`
 *
 * For apps that alias the package's source directory, use the source module path.
 * `import workletUrl from '@luma-contributors/acoustics/src/physical-synthesis/physical-synthesis-worklet.ts?worker&url'`
 */
import {
  createPhysicalSynthesisProcessorClass,
  type PhysicalSynthesisProcessorOptions,
  type PhysicalSynthesisProcessorPort
} from './physical-synthesis-processor';
import {PHYSICAL_SYNTHESIS_PROCESSOR_NAME} from './worklet-protocol';

declare class AudioWorkletProcessor {
  readonly port: PhysicalSynthesisProcessorPort;
  constructor(options?: PhysicalSynthesisProcessorOptions);
}

declare function registerProcessor(name: string, processor: typeof AudioWorkletProcessor): void;

if (typeof registerProcessor === 'function') {
  registerProcessor(
    PHYSICAL_SYNTHESIS_PROCESSOR_NAME,
    createPhysicalSynthesisProcessorClass(AudioWorkletProcessor)
  );
}

/** Name to pass to AudioWorkletNode after loading this module. */
export {PHYSICAL_SYNTHESIS_PROCESSOR_NAME};
