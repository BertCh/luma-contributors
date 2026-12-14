// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Resource, type Device} from '@luma.gl/core/api';

/** GPUData adopts its buffers and releases them through the luma.gl resource tree. */
class RecordedUploadBuffer extends Resource {
  readonly data: Uint32Array;
  readonly byteLength: number;
  readonly usage: number;
  destroyCount = 0;

  constructor(props: {data: Uint32Array; usage: number}) {
    super();
    this.data = new Uint32Array(props.data);
    this.byteLength = props.data.byteLength;
    this.usage = props.usage;
  }

  protected override onDestroy(): void {
    this.destroyCount++;
  }
}

/** Records uploaded words and ownership without a GPU; failures identify the original allocation error. */
export function createWideNumericUploadDevice(failAllocation?: number) {
  const buffers: RecordedUploadBuffer[] = [];
  const failure = new Error('injected buffer allocation failure');
  let allocationCount = 0;
  const device = {
    createBuffer(props: {data: Uint32Array; usage: number}) {
      allocationCount++;
      if (allocationCount === failAllocation) throw failure;
      const buffer = new RecordedUploadBuffer(props);
      buffers.push(buffer);
      return buffer;
    }
  } as unknown as Device;
  return {device, buffers, failure};
}
