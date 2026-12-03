// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fork, spawn} from 'node:child_process';

function killProcessTree(child) {
  if (!child.pid) return;
  if (process.platform === 'win32') {
    const terminate = spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], {stdio: 'ignore'});
    terminate.once('error', () => child.kill('SIGKILL'));
    return;
  }
  try {
    process.kill(-child.pid, 'SIGKILL');
  } catch (error) {
    if (error.code !== 'ESRCH') throw error;
  }
}

function createBrowserOwner(headed) {
  let active;
  let retiring = Promise.resolve();
  const cleanups = new Set();

  function terminate(lease) {
    const server = lease.server;
    const child = server.process();
    // Playwright kills the process tree independently of the renderer or protocol connection.
    const cleanup = server.kill().catch(error => {
      console.error(`Chromium pid ${child.pid} cleanup failed: ${error.message}`);
      if (child.exitCode === null && child.signalCode === null) {
        try {
          killProcessTree(child);
        } catch (killError) {
          console.error(killError.message);
        }
      }
    });
    cleanups.add(cleanup);
    void cleanup.then(() => cleanups.delete(cleanup));
    return lease.exited;
  }

  function discard() {
    if (!active) return retiring;
    const lease = active;
    active = undefined;
    lease.discarded = true;
    // If launch has not returned yet, its completion path terminates the late browser.
    retiring = lease.server ? terminate(lease) : lease.ready.then(() => {}, () => {});
    return retiring;
  }

  function acquire(milliseconds) {
    if (milliseconds <= 0) return Promise.reject(new Error('Chromium acquisition deadline expired'));
    if (active?.server) {
      const child = active.server.process();
      if (child.exitCode !== null || child.signalCode !== null) discard();
    }
    if (active) return active.ready;
    const deadline = performance.now() + milliseconds;
    const previous = retiring;
    const lease = {discarded: false};
    active = lease;
    lease.ready = (async () => {
      await previous;
      if (lease.discarded) throw new Error('Chromium acquisition cancelled');
      const {chromium} = await import('playwright');
      const remaining = Math.floor(deadline - performance.now());
      if (lease.discarded || remaining <= 0) throw new Error('Chromium acquisition deadline expired');
      const server = await chromium.launchServer({
        host: '127.0.0.1',
        headless: !headed,
        timeout: remaining,
        handleSIGINT: false,
        handleSIGTERM: false,
        handleSIGHUP: false,
        args: [
          '--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--enable-features=Vulkan,WebGPUService',
          ...(process.platform === 'darwin' ? ['--use-angle=metal'] : [])
        ]
      });
      lease.server = server;
      const child = server.process();
      console.log(`Chromium started (pid ${child.pid})`);
      lease.exited = new Promise(resolve => {
        const onExit = () => {
          console.log(`Chromium exited (pid ${child.pid})`);
          resolve();
        };
        if (child.exitCode !== null || child.signalCode !== null) onExit();
        else child.once('exit', onExit);
      });
      if (lease.discarded) {
        await terminate(lease);
        throw new Error('Chromium acquisition cancelled');
      }
      return server.wsEndpoint();
    })();
    return lease.ready;
  }

  return {
    acquire,
    discard,
    async close() {
      await discard();
      await Promise.all(cleanups);
    }
  };
}

/** Own the overall timer and browser. The worker's process group also owns Vite and esbuild. */
export function superviseVerification(workerFile, args, milliseconds, headed = false) {
  const browser = createBrowserOwner(headed);
  const deadline = performance.now() + milliseconds;
  const worker = fork(workerFile, args, {
    detached: process.platform !== 'win32',
    stdio: ['ignore', 'inherit', 'inherit', 'ipc']
  });
  let phase = 'starting the worker';
  let stopping = false;

  return new Promise(resolve => {
    function finish(code, force = false) {
      if (stopping) return;
      stopping = true;
      clearTimeout(timer);
      process.removeListener('SIGHUP', hangup);
      process.removeListener('SIGINT', interrupt);
      process.removeListener('SIGTERM', terminate);
      if (force) {
        try {
          killProcessTree(worker);
        } catch (error) {
          console.error(error.message);
        }
        void browser.discard();
      }
      resolve(code);
    }

    const timeout = () => {
      finish(1, true);
      console.error(`Verification while ${phase} exceeded its ${milliseconds} ms wall-clock deadline`);
    };
    const timer = setTimeout(timeout, Math.max(0, deadline - performance.now()));
    const hangup = () => finish(129, true);
    const interrupt = () => finish(130, true);
    const terminate = () => finish(143, true);
    process.once('SIGHUP', hangup);
    process.once('SIGINT', interrupt);
    process.once('SIGTERM', terminate);

    function reply(message) {
      if (!stopping && worker.connected) worker.send(message, () => {});
    }

    worker.on('message', message => {
      if (stopping) return;
      if (message.type === 'phase') phase = message.phase;
      if (message.type === 'discard-browser') void browser.discard();
      if (message.type === 'acquire-browser') {
        const remaining = Math.min(message.milliseconds, Math.floor(deadline - performance.now()));
        void browser.acquire(remaining).then(
          endpoint => reply({request: message.request, endpoint}),
          error => reply({request: message.request, error: error.message})
        );
      }
    });
    worker.once('error', error => {
      console.error(error.message);
      finish(1, true);
    });
    worker.once('exit', code => {
      if (stopping) return;
      if (process.platform !== 'win32') killProcessTree(worker);
      void browser.close().then(() => {
        if (!stopping && performance.now() >= deadline) timeout();
        else finish(code ?? 1);
      });
    });
  });
}

/** The worker borrows the browser from the supervisor and never owns its process. */
export function createVerificationBrowserClient() {
  let browser;
  let nextRequest = 0;

  return {
    async acquire(signal, remainingMilliseconds) {
      if (browser?.isConnected()) return browser;
      signal.throwIfAborted();
      const request = ++nextRequest;
      const endpoint = await new Promise((resolve, reject) => {
        const receive = message => {
          if (message.request !== request) return;
          cleanup();
          if (message.error) reject(new Error(message.error));
          else resolve(message.endpoint);
        };
        const abort = () => {
          cleanup();
          reject(signal.reason);
        };
        function cleanup() {
          process.removeListener('message', receive);
          signal.removeEventListener('abort', abort);
        }
        process.on('message', receive);
        signal.addEventListener('abort', abort, {once: true});
        process.send({type: 'acquire-browser', request, milliseconds: remainingMilliseconds()}, error => {
          if (!error) return;
          cleanup();
          reject(error);
        });
      });
      const {chromium} = await import('playwright');
      signal.throwIfAborted();
      const remaining = remainingMilliseconds();
      if (remaining <= 0) throw new Error('Chromium connection deadline expired');
      const connected = await chromium.connect(endpoint, {timeout: remaining});
      signal.throwIfAborted();
      browser = connected;
      return browser;
    },
    discard() {
      browser = undefined;
      process.send({type: 'discard-browser'}, () => {});
    }
  };
}
