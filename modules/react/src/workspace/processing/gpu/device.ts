// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';

const IDLE_MILLISECONDS = 1000;
type DeviceLifetime = {device: Device; controller: AbortController};
type OwnedDevice = DeviceLifetime & {references: number; idle?: ReturnType<typeof setTimeout>};
type WorkspaceLoan = DeviceLifetime & {maps: number};
let provided: DeviceLifetime | undefined;
let workspaceLoan: WorkspaceLoan | undefined;
let owned: OwnedDevice | undefined;
let creating: Promise<OwnedDevice> | undefined;
const watchedDevices = new WeakSet<Device>();

/** Lend a host-owned device. The returned cleanup withdraws only this loan. */
export function provideSharedDevice(device: Device | null) {
  if (device && device.type !== 'webgpu') throw new Error('Provide a WebGPU analysis device.');
  const previous = provided;
  const loan = device ? {device, controller: new AbortController()} : undefined;
  provided = loan;
  if (workspaceLoan && (previous || (device && workspaceLoan.device !== device))) {
    closeWorkspaceLoan(
      workspaceLoan,
      device
        ? 'The host changed the shared WebGPU device.'
        : 'The host withdrew the shared WebGPU device.'
    );
  }
  if (previous) withdrawLoan(previous);
  if (loan) watchDevice(loan.device);
  return () => {
    if (loan && provided === loan) {
      provided = undefined;
      if (workspaceLoan) {
        closeWorkspaceLoan(workspaceLoan, 'The host withdrew the shared WebGPU device.');
      }
      withdrawLoan(loan);
    }
  };
}

function closeWorkspaceLoan(loan: WorkspaceLoan, reason?: string) {
  if (workspaceLoan !== loan) return;
  workspaceLoan = undefined;
  withdrawLoan(loan, reason);
}

function withdrawLoan(loan: DeviceLifetime, reason = 'The shared WebGPU device was withdrawn.') {
  const record = owned?.device === loan.device ? owned : undefined;
  const startupController = record?.controller;
  // Runs can acquire the pooled device while the map is still initializing.
  if (record) record.controller = new AbortController();
  const error = new Error(reason);
  loan.controller.abort(error);
  startupController?.abort(error);
  if (record) retireWhenIdle(record);
}

function watchDevice(device: Device) {
  // Some hosts use lightweight device stand-ins without a loss promise.
  if (!device.lost || watchedDevices.has(device)) return;
  watchedDevices.add(device);
  void device.lost.then(({message}) => {
    const reason = message || 'The WebGPU analysis device was lost.';
    if (workspaceLoan?.device === device) closeWorkspaceLoan(workspaceLoan, reason);
    if (provided?.device === device) {
      const loan = provided;
      provided = undefined;
      withdrawLoan(loan, reason);
    }
    if (owned?.device === device) {
      const record = owned;
      owned = undefined;
      clearTimeout(record.idle);
      record.controller.abort(new Error(reason));
    }
  });
}

function retireWhenIdle(record: OwnedDevice) {
  if (record.device.isLost || record.references || record.idle !== undefined) return;
  record.idle = setTimeout(() => {
    record.idle = undefined;
    if (provided?.device === record.device || workspaceLoan?.device === record.device) return;
    if (owned === record) owned = undefined;
    if (!record.device.isLost) record.device.destroy();
  }, IDLE_MILLISECONDS);
}

async function createSharedDevice() {
  if (!globalThis.navigator?.gpu) throw new Error('No WebGPU adapter is available.');
  const [{luma}, {webgpuAdapter}] = await Promise.all([
    import('@luma.gl/core'),
    import('@luma.gl/core/webgpu')
  ]);
  const device = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
  if (device.isLost) throw new Error('The WebGPU device was lost during initialization.');
  const record = {device, controller: new AbortController(), references: 0};
  owned = record;
  watchDevice(device);
  retireWhenIdle(record);
  return record;
}

function waitForDevice(pending: Promise<OwnedDevice>, signal?: AbortSignal) {
  if (!signal) return pending;
  return new Promise<OwnedDevice>((resolve, reject) => {
    const abort = () => reject(signal.reason);
    signal.addEventListener('abort', abort, {once: true});
    void pending.then(
      record => {
        signal.removeEventListener('abort', abort);
        resolve(record);
      },
      error => {
        signal.removeEventListener('abort', abort);
        reject(error);
      }
    );
  });
}

type SharedDeviceLease = {
  device: Device;
  release: () => void;
  /** Aborts when the device is lost or its host withdraws the loan. */
  signal?: AbortSignal;
};

/** Lease the page's analysis device. Release the lease in a finally block. */
export async function acquireSharedDevice(signal?: AbortSignal): Promise<SharedDeviceLease> {
  signal?.throwIfAborted();
  const loan = workspaceLoan ?? provided;
  if (loan && !loan.device.isLost) return leaseDevice(loan);

  let record = owned;
  if (!record || record.device.isLost) {
    creating ??= createSharedDevice().finally(() => {
      creating = undefined;
    });
    record = await waitForDevice(creating, signal);
  }
  signal?.throwIfAborted();
  const currentLoan = workspaceLoan ?? provided;
  if (currentLoan && !currentLoan.device.isLost) return leaseDevice(currentLoan);
  if (record.device.isLost) throw new Error('The WebGPU analysis device was lost.');
  return leaseDevice(record);
}

/** Register the renderer's loan before exposing its device to workspace consumers. */
export async function acquireWorkspaceDevice(signal: AbortSignal) {
  const lease = await acquireSharedDevice(signal);
  try {
    signal.throwIfAborted();
    lease.signal?.throwIfAborted();
    const current = workspaceLoan ?? provided;
    if (lease.device.isLost || (current && current.device !== lease.device)) {
      throw new Error('The shared WebGPU device changed during map startup.');
    }
    // Keep the host registration intact. Tool leases taken while a map is present
    // use the workspace lifetime, while earlier host borrowers retain their own.
    workspaceLoan ??= {
      device: lease.device,
      controller: new AbortController(),
      maps: 0
    };
    const loan = workspaceLoan;
    loan.maps++;
    let released = false;
    return {
      device: loan.device,
      signal: loan.controller.signal,
      release() {
        if (released) return;
        released = true;
        if (--loan.maps === 0) closeWorkspaceLoan(loan);
        lease.release();
      }
    };
  } catch (error) {
    lease.release();
    throw error;
  }
}

function leaseDevice(lifetime: DeviceLifetime): SharedDeviceLease {
  const {device} = lifetime;
  const signal = lifetime.controller.signal;
  const record = owned?.device === device ? owned : undefined;
  if (!record) return {device, signal, release() {}};
  clearTimeout(record.idle);
  record.idle = undefined;
  record.references++;
  let released = false;
  return {
    device,
    signal,
    release() {
      if (released) return;
      released = true;
      record.references--;
      retireWhenIdle(record);
    }
  };
}
