// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash, randomUUID} from 'node:crypto';
import {spawn} from 'node:child_process';
import {
  appendFileSync,
  mkdirSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  statfsSync,
  writeFileSync
} from 'node:fs';
import {join} from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';
import {acquireHeadlessLock, getHeadlessLockPath} from './test-selection/headless-lock.mjs';
import {readTestTiers} from './test-selection/tiers.mjs';
import {
  buildTestChunkArguments,
  buildTestDiscoveryArguments,
  buildTypecheckTestsArguments,
  buildVerificationStepArguments,
  captureQualificationIdentity,
  getChildNodeOptions,
  getTestReportSummary,
  getVerificationBrowserConfiguration,
  isFullQualificationReceipt,
  listCommandGroupProcesses,
  listProcessTrees,
  listTestFiles,
  matchProcessIdentities,
  MAXIMUM_RSS_GIBIBYTES,
  MINIMUM_FREE_DISK_GIBIBYTES,
  NODE_TEST_AREAS,
  planHeadlessChunks,
  planNodeChunks,
  readHeadlessDurations,
  readLatestVerificationReceipt,
  readProcessTable,
  readTreeRSS,
  readTypecheckTestsEvidence,
  reconcileTestDiscovery,
  reconcileTestReport,
  RSS_SAMPLING_MILLISECONDS,
  signalMatchingProcesses,
  VERIFICATION_STEPS,
  VITEST_WORKER_ENV_OVERRIDES
} from './verification-policy.mjs';

const ROOT = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
const GIBIBYTE = 1024 ** 3;
const STEPS = VERIFICATION_STEPS;
const HEAVY_STEPS = new Set(
  STEPS.filter(
    step =>
      ![
        'lint',
        'check-upstream-first',
        'check-format-parser-imports',
        'check-contributor-contract'
      ].includes(step)
  )
);
const summaries = [];
const identityMemo = new Map();
let receipt;
let environment;
let interruptCommand;
const reportDirectory = join(ROOT, '.typecheck/verify');
function publishReceipt() {
  mkdirSync(reportDirectory, {recursive: true});
  const contents = `${JSON.stringify(receipt, null, 2)}\n`;
  // Keep a run-specific record as well as the latest pointer. A crash leaves "running", not full.
  for (const file of [
    join(reportDirectory, `${receipt.id}.json`),
    join(reportDirectory, 'latest.json')
  ]) {
    const temporary = `${file}.${randomUUID()}.tmp`;
    try {
      writeFileSync(temporary, contents, {flag: 'wx'});
      renameSync(temporary, file);
    } finally {
      rmSync(temporary, {force: true});
    }
  }
}

function parseOptions(arguments_) {
  const options = {};
  for (let index = 0; index < arguments_.length; index++) {
    const option = arguments_[index];
    if (option === '--help') {
      process.stdout.write(
        `Usage: yarn verify [--from <step> | --only <step>] [--minimum-free-disk-gib <GiB>] [--chunking directory|packed] [--plan [--verbose]]\nSteps: ${STEPS.join(', ')}\nHeadless chunking defaults to packed. --plan prints the Node and headless chunk plans (labels and counts) without running commands; add --verbose to list every file in each chunk.\nVerify checks every typecheck-tests stage with --no-skip.\nDisk floor: 8 GiB; sampled process-tree RSS ceiling: 12 GiB; default V8 heap: 8192 MiB.\n`
      );
      process.exit(0);
    }
    if (options[option]) throw new Error(`Duplicate option: ${option}`);
    if (option === '--plan' || option === '--verbose') {
      options[option] = true;
      continue;
    }
    if (
      !['--from', '--only', '--minimum-free-disk-gib', '--chunking'].includes(option) ||
      !arguments_[index + 1]
    )
      throw new Error(`Invalid option: ${option}`);
    options[option] = arguments_[++index];
  }
  if (options['--from'] && options['--only']) throw new Error('Use either --from or --only');
  if (options['--verbose'] && !options['--plan']) throw new Error('--verbose requires --plan');
  for (const option of ['--from', '--only']) {
    if (options[option] && !STEPS.includes(options[option]))
      throw new Error(`Unknown step: ${options[option]}`);
  }
  const minimumDisk = Number(options['--minimum-free-disk-gib'] ?? MINIMUM_FREE_DISK_GIBIBYTES);
  if (!Number.isFinite(minimumDisk) || minimumDisk < MINIMUM_FREE_DISK_GIBIBYTES)
    throw new Error('minimum free disk must be at least 8 GiB');
  const headlessChunking = options['--chunking'] ?? 'packed';
  if (!['directory', 'packed'].includes(headlessChunking))
    throw new Error(`Invalid --chunking value: ${headlessChunking}; use directory or packed`);
  return {
    steps: options['--only']
      ? [options['--only']]
      : STEPS.slice(options['--from'] ? STEPS.indexOf(options['--from']) : 0),
    minimumDisk,
    headlessChunking,
    printPlan: Boolean(options['--plan']),
    verbose: Boolean(options['--verbose'])
  };
}

function planPackedHeadless(files, historicalDurations, manifestSeconds) {
  let filesWithDurations = 0;
  let filesWithManifestSeconds = 0;
  const durations = Object.fromEntries(
    files.map(file => {
      if (Object.hasOwn(historicalDurations, file)) {
        filesWithDurations++;
        return [file, historicalDurations[file]];
      }
      if (manifestSeconds.has(file)) {
        filesWithManifestSeconds++;
        return [file, manifestSeconds.get(file)];
      }
      return [file, 1];
    })
  );
  return {
    plan: planHeadlessChunks(files, {durations, slowFiles: new Set(manifestSeconds.keys())}),
    durations,
    filesWithDurations,
    filesWithManifestSeconds
  };
}

function printTestPlans(environment, headlessChunking, durations, manifestSeconds, verbose) {
  const nodeFiles = listTestFiles(ROOT, 'node', environment);
  const headlessFiles = listTestFiles(ROOT, 'headless', environment);
  const nodePlan = planNodeChunks(nodeFiles);
  const directoryPlan = planHeadlessChunks(headlessFiles, {mode: 'directory'});
  const {plan: packedPlan} = planPackedHeadless(headlessFiles, durations, manifestSeconds);
  const headlessPlan = headlessChunking === 'packed' ? packedPlan : directoryPlan;
  function printFiles(files) {
    if (verbose) for (const file of files) process.stdout.write(`  ${file}\n`);
  }
  for (const {name, files} of nodePlan) {
    process.stdout.write(`test-node ${name}: ${files.length} files\n`);
    printFiles(files);
  }
  for (const {label, files, predictedSeconds} of headlessPlan) {
    process.stdout.write(
      `test-headless ${label}: ${files.length} files, ${predictedSeconds.toFixed(2)} s predicted\n`
    );
    printFiles(files);
  }
  process.stdout.write(
    `verify plan: Node ${nodeFiles.length} files in ${nodePlan.length} area chunks\n` +
      `verify plan: headless ${headlessFiles.length} files in ${headlessPlan.length} ${headlessChunking} chunks, ` +
      `${headlessPlan.reduce((seconds, chunk) => seconds + chunk.predictedSeconds, 0).toFixed(2)} s predicted\n` +
      `verify plan: headless chunk counts: ${packedPlan.length} packed, ${directoryPlan.length} directory\n`
  );
}

function checkFreeDisk(minimumDisk) {
  const information = statfsSync(ROOT);
  const available = (information.bavail * information.bsize) / GIBIBYTE;
  if (available < minimumDisk)
    throw new Error(
      `Free disk ${available.toFixed(2)} GiB is below the ${minimumDisk} GiB floor; no heavy command started`
    );
}

function checkpointInputs(label) {
  const identity = captureQualificationIdentity(ROOT, {
    mode: 'memo',
    memo: identityMemo,
    environment
  });
  if (identity.identitySha256 !== receipt.startedIdentity.identitySha256) {
    receipt.inputChanges.push({checkpoint: label, observedAt: new Date().toISOString(), identity});
    publishReceipt();
    if (receipt.requestedSteps.length === STEPS.length)
      throw new Error(`tested inputs changed at ${label}; receipt cannot qualify a release`);
  }
  return identity.identitySha256;
}

function failVerification(message) {
  if (receipt) {
    receipt.qualification = 'failed';
    receipt.failure = message;
    receipt.finishedAt = new Date().toISOString();
    try {
      receipt.finishedIdentity = captureQualificationIdentity(ROOT, {environment});
    } catch (identityError) {
      receipt.identityError = identityError.message;
    }
    publishReceipt();
  }
  process.stderr.write(
    `\nverify: FAILED ${message}\n${summaries.join('\n')}\nRemaining steps were not run.\n`
  );
}

function interrupt(signal) {
  const message = `interrupted (${signal})`;
  if (interruptCommand) {
    interruptCommand(message);
  } else {
    failVerification(message);
    process.exit(1);
  }
}

function killProcess(processId, signal) {
  try {
    return process.kill(processId, signal);
  } catch {
    // The process may have exited between ps and kill. Cleanup checks the same identity again.
    return false;
  }
}

function rememberProcessIdentities(targets, records) {
  for (const {pid, startTime} of records) {
    if (pid > 0 && startTime) targets.set(`${pid}:${startTime}`, {pid, startTime});
  }
}

async function cleanUpProcesses(targets, records, cleanedProcesses) {
  let survivors = matchProcessIdentities(targets, records);
  if (!survivors.length) return;
  const signalled = [];
  for (const target of survivors)
    signalled.push(...signalMatchingProcesses([target], readProcessTable, killProcess));
  survivors = matchProcessIdentities(survivors, readProcessTable());
  const deadline = Date.now() + 10_000;
  while (survivors.length && Date.now() < deadline) {
    await delay(100);
    survivors = matchProcessIdentities(survivors, readProcessTable());
  }
  const remaining = new Set(survivors);
  cleanedProcesses.push(...signalled.filter(target => !remaining.has(target)));
  if (survivors.length)
    throw new Error(`descendant processes survived: ${survivors.map(({pid}) => pid).join(', ')}`);
}

async function runCommand(label, arguments_, environment, checkResult, metadata = {}) {
  const started = Date.now();
  const command = {
    label,
    arguments: arguments_,
    startedAt: new Date(started).toISOString(),
    outcome: 'running',
    durationSeconds: null,
    peakRSSBytes: 0,
    observedProcesses: 0,
    cleanedProcesses: [],
    sweepFailure: null,
    lockRetained: false,
    ...metadata,
    inputIdentityBefore: checkpointInputs(`before ${label}`)
  };
  command.outputFile = join(
    reportDirectory,
    `${receipt.id}-command-${receipt.commands.length + 1}.log`
  );
  command.deviceBackendOutput = [];
  receipt.commands.push(command);
  publishReceipt();
  process.stdout.write(`\nverify: START ${label}\n`);
  // Yarn prepends its executable shim directory to PATH; npm_execpath may be a shell script.
  const child = spawn('yarn', arguments_, {
    cwd: ROOT,
    stdio: ['inherit', 'pipe', 'pipe'],
    env: environment,
    detached: true
  });
  let peakRSS = 0;
  let failure;
  let appendLog = true;
  let childLeader;
  let exitedAt;
  const observed = new Map();
  let terminationSweepComplete = false;
  function rememberLeader(records) {
    childLeader ??= records.find(
      ({pid, ppid, pgid, startTime}) =>
        pid === child.pid && ppid === process.pid && pgid === pid && startTime
    );
  }
  function getAdditionalCommandRoots(records) {
    return [
      ...listCommandGroupProcesses(records, childLeader, exitedAt),
      ...matchProcessIdentities([...observed.values()], records)
    ].map(({pid}) => pid);
  }
  function listCommandProcesses(records) {
    return listProcessTrees([process.pid, ...getAdditionalCommandRoots(records)], records).filter(
      ({pid}) => pid !== process.pid
    );
  }
  function terminate() {
    if (terminationSweepComplete) return;
    try {
      const records = readProcessTable();
      if (exitedAt === undefined) rememberLeader(records);
      const fresh = new Map();
      rememberProcessIdentities(fresh, listCommandProcesses(records));
      const targets = [...fresh.values()];
      rememberProcessIdentities(observed, targets);
      signalMatchingProcesses(targets, readProcessTable, killProcess);
      terminationSweepComplete = targets.length > 0 || exitedAt !== undefined;
    } catch (error) {
      failure ??= `cannot terminate command processes: ${error.message}`;
    }
  }
  function sample() {
    if (!child.pid) return;
    try {
      const records = readProcessTable();
      rememberLeader(records);
      const sampledProcesses = new Set();
      const currentRSS = readTreeRSS(
        process.pid,
        sampledProcesses,
        records,
        getAdditionalCommandRoots(records)
      );
      rememberProcessIdentities(
        observed,
        records.filter(({pid}) => sampledProcesses.has(pid))
      );
      peakRSS = Math.max(peakRSS, currentRSS);
      if (peakRSS > MAXIMUM_RSS_GIBIBYTES * GIBIBYTE) {
        failure ??= `process-tree RSS exceeded ${MAXIMUM_RSS_GIBIBYTES} GiB`;
        terminate();
      }
    } catch (error) {
      failure ??= `cannot monitor process-tree RSS: ${error.message}`;
      terminate();
    }
  }
  function handleLogFailure(error) {
    failure ??= `cannot write command log ${command.outputFile}: ${error.message}`;
    appendLog = false;
    if (exitedAt === undefined) terminate();
  }
  function destroyOutputStreams() {
    for (const stream of [child.stdout, child.stderr]) {
      try {
        stream.destroy();
      } catch (error) {
        command.sweepFailure ??= error.message;
      }
    }
  }
  const outputStreams = [
    [child.stdout, process.stdout],
    [child.stderr, process.stderr]
  ];
  for (const [stream, output] of outputStreams) {
    output.on('error', handleLogFailure);
    stream.on('error', handleLogFailure);
    stream.on('data', chunk => {
      try {
        output.write(chunk);
        if (appendLog) appendFileSync(command.outputFile, chunk);
        for (const line of chunk.toString().split('\n')) {
          if (
            /webgpu|adapter|backend|device|chromium|metal|vulkan|swiftshader/i.test(line) &&
            command.deviceBackendOutput.length < 200
          )
            command.deviceBackendOutput.push(line.slice(0, 2000));
        }
      } catch (error) {
        handleLogFailure(error);
      }
    });
  }
  interruptCommand = message => {
    failure ??= message;
    if (exitedAt === undefined) terminate();
  };
  const monitor = setInterval(sample, RSS_SAMPLING_MILLISECONDS);
  sample();
  const closed = new Promise(resolveClose => child.once('close', resolveClose));
  const code = await new Promise(resolveExit => {
    child.once('error', error => {
      failure ??= error.message;
      exitedAt = Date.now();
      resolveExit(1);
    });
    child.once('exit', status => {
      exitedAt = Date.now();
      resolveExit(status ?? 1);
    });
  });
  clearInterval(monitor);
  try {
    // Sweep after Yarn exits even if its pipes remain open. Remembered identities can include
    // workers that changed groups and reparented. A worker that does this before any observation
    // can still escape the sweep.
    const records = readProcessTable();
    rememberProcessIdentities(observed, listCommandProcesses(records));
    await cleanUpProcesses([...observed.values()], records, command.cleanedProcesses);
  } catch (error) {
    command.sweepFailure = error.message;
    destroyOutputStreams();
  } finally {
    command.observedProcesses = observed.size;
    let closeTimeout;
    const closeDeadline = new Promise(resolveCloseDeadline => {
      closeTimeout = setTimeout(() => {
        command.sweepFailure ??= 'command output did not close after Yarn exited';
        destroyOutputStreams();
        resolveCloseDeadline();
      }, 10_000);
    });
    try {
      await Promise.race([closed, closeDeadline]);
    } finally {
      clearTimeout(closeTimeout);
      interruptCommand = undefined;
      for (const [, output] of outputStreams) output.off('error', handleLogFailure);
    }
  }
  let summaryDetail;
  if (checkResult) {
    try {
      summaryDetail = checkResult(code);
    } catch (error) {
      failure ??= error.message;
    }
  }
  try {
    command.inputIdentityAfter = checkpointInputs(`after ${label}`);
  } catch (error) {
    failure ??= error.message;
  }
  if (code !== 0) failure ||= `exit ${code}`;
  if (command.sweepFailure)
    failure ??= `process sweep failed after ${label}: ${command.sweepFailure}`;
  const summary = `${label}: ${failure ? 'FAIL' : 'PASS'} ${(Date.now() - started) / 1000}s; ${summaryDetail ? `${summaryDetail}; ` : ''}sampled peak child-tree RSS ${(peakRSS / GIBIBYTE).toFixed(2)} GiB`;
  Object.assign(command, {
    outcome: code === 0 && !failure ? 'passed' : 'failed',
    exitCode: code,
    failure: failure ?? null,
    durationSeconds: (Date.now() - started) / 1000,
    peakRSSBytes: peakRSS
  });
  publishReceipt();
  summaries.push(summary);
  process.stdout.write(`verify: ${summary}\n`);
  if (failure) throw new Error(`${label}: ${failure}`);
}

async function runTestDiscovery(kind, files, environment) {
  const file = join(reportDirectory, `${receipt.id}-${kind}-discovery.json`);
  rmSync(file, {force: true});
  await runCommand(
    `test-${kind} discovery`,
    buildTestDiscoveryArguments(kind, file),
    environment,
    code => {
      if (code !== 0) return;
      const contents = readFileSync(file);
      const count = reconcileTestDiscovery(
        ROOT,
        files,
        JSON.parse(contents.toString('utf8')),
        kind
      );
      receipt.inventories[kind].discovery = {
        file,
        sha256: createHash('sha256').update(contents).digest('hex'),
        count
      };
    }
  );
}

function checkReport(files, reportFile, kind, options) {
  const inventory = receipt.inventories[kind];
  const evidence = {file: reportFile, outcome: 'failed'};
  inventory.reports.push(evidence);
  try {
    const contents = readFileSync(reportFile);
    Object.assign(evidence, {
      sha256: createHash('sha256').update(contents).digest('hex'),
      byteLength: contents.byteLength
    });
    const report = JSON.parse(contents.toString('utf8'));
    evidence.summary = getTestReportSummary(report);
    const result = reconcileTestReport(ROOT, files, report, kind, options);
    inventory.suites.push(...result.suites);
    Object.assign(evidence, {
      outcome: 'passed',
      deviceEvidence: result.deviceEvidence,
      backendEvidence: result.backendEvidence
    });
  } catch (error) {
    evidence.error = error.message;
    throw error;
  } finally {
    publishReceipt();
  }
}

async function runHeadlessChunk(chunk, index, environment, minimumDisk, packed) {
  const label = `test-headless ${chunk.label}`;
  const reportFile = join(reportDirectory, `${receipt.id}-headless-${index + 1}.json`);
  const arguments_ = buildTestChunkArguments({
    kind: 'headless',
    files: chunk.files,
    maxWorkers: 1,
    reportFile
  });
  const metadata = {selectedFiles: chunk.files, reportFile};
  const lockPath = getHeadlessLockPath(environment);
  const startedWaiting = Date.now();
  const commandIndex = receipt.commands.length;
  try {
    const release = await acquireHeadlessLock({
      lockPath,
      waitMilliseconds: Infinity,
      command: `verify ${label}`,
      onWait: ({ownerDescription}) => {
        process.stdout.write(
          `verify: waiting for headless GPU lock ${lockPath} (held by ${ownerDescription})\n`
        );
      }
    });
    metadata.headlessLock = {path: lockPath, waitedSeconds: (Date.now() - startedWaiting) / 1000};
    let chunkError;
    try {
      checkFreeDisk(minimumDisk);
      rmSync(reportFile, {force: true});
      await runCommand(
        label,
        arguments_,
        environment,
        () => checkReport(chunk.files, reportFile, 'headless'),
        metadata
      );
    } catch (error) {
      chunkError = error;
    }
    const command = receipt.commands[commandIndex];
    if (command?.sweepFailure) {
      const reason = `process sweep failed after ${label}: ${command.sweepFailure}; check that no test browser survives, then run node scripts/test-changed.mjs --clear-stale-lock`;
      if (typeof release.retain === 'function') {
        try {
          release.retain(reason);
          command.lockRetained = true;
        } catch (error) {
          command.lockRetainFailure = error.message;
          process.stderr.write(`verify: headless GPU lock retention failed: ${error.message}\n`);
        }
      } else {
        command.lockRetainUnsupported = true;
        process.stderr.write(
          'verify: WARNING headless lock retention unsupported; the exit hook may release the lock\n'
        );
      }
      process.stderr.write(`verify: ${reason}\n`);
      publishReceipt();
    } else {
      try {
        release();
      } catch (releaseError) {
        // A leaked lock fails an otherwise passing chunk and preserves a prior chunk failure.
        const message = `headless GPU lock release failed for ${lockPath}: ${releaseError.message}`;
        if (command) {
          command.lockReleaseFailure = message;
          if (!chunkError) {
            command.outcome = 'failed';
            command.failure = message;
          }
        }
        receipt.lockReleaseFailures = [...(receipt.lockReleaseFailures ?? []), {label, message}];
        publishReceipt();
        process.stderr.write(`verify: ${message}\n`);
        chunkError ??= new Error(`${label}: ${message}`);
      }
    }
    if (chunkError) throw chunkError;
  } catch (error) {
    if (!packed) throw error;
    const command = receipt.commands[commandIndex] ?? {
      label,
      arguments: arguments_,
      ...metadata,
      startedAt: new Date(startedWaiting).toISOString(),
      durationSeconds: (Date.now() - startedWaiting) / 1000,
      peakRSSBytes: 0,
      observedProcesses: 0,
      cleanedProcesses: [],
      sweepFailure: null,
      lockRetained: false,
      exitCode: null
    };
    const hint = `to tell a cross-file interaction from a real failure, rerun these directories one per process: yarn verify --only test-headless --chunking directory (directories: ${chunk.directories.join(', ')})`;
    command.failure = `${command.failure ?? error.message}; ${hint}`;
    command.outcome = 'failed';
    receipt.commands[commandIndex] = command;
    throw new Error(`${label}: ${command.failure}`);
  }
}

try {
  const {steps, minimumDisk, headlessChunking, printPlan, verbose} = parseOptions(
    process.argv.slice(2)
  );
  environment = {
    ...process.env,
    NODE_OPTIONS: getChildNodeOptions()
  };
  delete environment.LUMA_CONTRIBUTORS_BENCHMARKS;
  for (const name of VITEST_WORKER_ENV_OVERRIDES) delete environment[name];
  const startedIdentity = printPlan
    ? null
    : captureQualificationIdentity(ROOT, {memo: identityMemo, environment});
  const manifestSeconds = new Map(
    readTestTiers(ROOT)
      .slow.filter(entry => entry.project === 'headless')
      .map(({file, seconds}) => [file, seconds])
  );
  const previousReceipt = readLatestVerificationReceipt(ROOT);
  const durations = readHeadlessDurations(ROOT, previousReceipt);
  if (printPlan) {
    printTestPlans(environment, headlessChunking, durations, manifestSeconds, verbose);
    await new Promise(resolveOutput => process.stdout.write('', resolveOutput));
    process.exit(0);
  }
  receipt = {
    schemaVersion: 1,
    id: `run-${randomUUID()}`,
    startedAt: new Date().toISOString(),
    finishedAt: null,
    qualification: 'running',
    startedIdentity,
    finishedIdentity: null,
    requestedSteps: steps,
    executedSteps: [],
    attemptedSteps: [],
    inputChanges: [],
    commands: [],
    inventories: {},
    options: {
      maxWorkers: 1,
      nodeAreas: NODE_TEST_AREAS,
      headlessChunking,
      typecheckNoSkip: true,
      clearedVitestWorkerOverrides: VITEST_WORKER_ENV_OVERRIDES,
      identityCheckpoints: 'stat-memo',
      identityStartFinish: 'exact',
      configuredBrowser: getVerificationBrowserConfiguration(environment),
      minimumFreeDiskGiB: minimumDisk,
      maximumRSSGiB: MAXIMUM_RSS_GIBIBYTES,
      rssSamplingMilliseconds: RSS_SAMPLING_MILLISECONDS,
      nodeOptions: environment.NODE_OPTIONS,
      optIns: Object.fromEntries(
        [
          'A5_AB',
          'VITE_VECCHIA_FLOAT32_STUDY',
          'VITE_CAPTURE_LENS_RECORDS',
          'LUMA_CONTRIBUTORS_RUN_EXCLUDED_SPECS'
        ].map(name => [name, environment[name] ?? null])
      )
    },
    deviceEvidence: 'Not reported by Vitest JSON unless supplied by the runner'
  };
  process.on('SIGINT', () => interrupt('SIGINT'));
  process.on('SIGTERM', () => interrupt('SIGTERM'));
  publishReceipt();
  process.stdout.write(
    `verify: sequential; disk floor ${minimumDisk} GiB; sampled child-tree RSS ceiling ${MAXIMUM_RSS_GIBIBYTES} GiB; NODE_OPTIONS=${environment.NODE_OPTIONS}\n`
  );
  for (const step of steps) {
    if (HEAVY_STEPS.has(step)) checkFreeDisk(minimumDisk);
    receipt.attemptedSteps.push(step);
    publishReceipt();
    if (step === 'test-node') {
      const files = listTestFiles(ROOT, 'node', environment);
      const plan = planNodeChunks(files);
      receipt.inventories.node = {selected: files, plan, suites: [], reports: []};
      publishReceipt();
      if (!plan.length) throw new Error('No Node specs found');
      await runTestDiscovery('node', files, environment);
      for (const [index, chunk] of plan.entries()) {
        checkFreeDisk(minimumDisk);
        const reportFile = join(reportDirectory, `${receipt.id}-node-${index + 1}.json`);
        rmSync(reportFile, {force: true});
        await runCommand(
          `test-node ${chunk.name}`,
          buildTestChunkArguments({
            kind: 'node',
            files: chunk.files,
            maxWorkers: chunk.maxWorkers,
            reportFile
          }),
          environment,
          () =>
            checkReport(chunk.files, reportFile, 'node', {
              requirePassingAssertion: true,
              area: chunk.name
            }),
          {selectedFiles: chunk.files, reportFile}
        );
      }
      if (JSON.stringify(listTestFiles(ROOT, 'node', environment)) !== JSON.stringify(files))
        throw new Error('Node files changed during verification; rerun test-node');
      receipt.executedSteps.push(step);
      publishReceipt();
      continue;
    }
    if (step !== 'test-headless') {
      if (step === 'typecheck-tests') {
        const summaryFile = join(reportDirectory, `${receipt.id}-typecheck-tests-summary.json`);
        rmSync(summaryFile, {force: true});
        await runCommand(step, buildTypecheckTestsArguments(summaryFile), environment, code => {
          if (code !== 0) return;
          receipt.typecheckTests = readTypecheckTestsEvidence(summaryFile, ROOT);
          const {total, skipped} = receipt.typecheckTests;
          return `checked all ${total} stages (--no-skip); skipped ${skipped}`;
        });
      } else {
        await runCommand(step, buildVerificationStepArguments(step), environment);
      }
      receipt.executedSteps.push(step);
      publishReceipt();
      continue;
    }
    const files = listTestFiles(ROOT, 'headless', environment);
    if (!files.length) throw new Error('No headless specs found');
    const packed = headlessChunking === 'packed';
    const {
      plan,
      durations: predictedDurations,
      filesWithDurations,
      filesWithManifestSeconds
    } = packed
      ? planPackedHeadless(files, durations, manifestSeconds)
      : {
          plan: planHeadlessChunks(files, {mode: 'directory'}),
          durations: {},
          filesWithDurations: 0,
          filesWithManifestSeconds: 0
        };
    receipt.inventories.headless = {
      selected: plan.flatMap(chunk => chunk.files),
      plan,
      planSource: {
        durationsFromReceipt: filesWithDurations ? (previousReceipt?.id ?? null) : null,
        filesWithDurations,
        filesWithManifestSeconds,
        slowFiles: [...manifestSeconds.keys()].sort(),
        durations: predictedDurations
      },
      suites: [],
      reports: []
    };
    writeFileSync(
      join(reportDirectory, `${receipt.id}-headless-files.json`),
      `${JSON.stringify(files, null, 2)}\n`
    );
    publishReceipt();
    await runTestDiscovery('headless', files, environment);
    for (const [index, chunk] of plan.entries())
      await runHeadlessChunk(chunk, index, environment, minimumDisk, packed);
    const currentFiles = listTestFiles(ROOT, 'headless', environment);
    const selected = [...receipt.inventories.headless.selected].sort();
    if (
      JSON.stringify(selected) !== JSON.stringify(files) ||
      JSON.stringify(currentFiles) !== JSON.stringify(selected)
    )
      throw new Error('Headless files changed during verification; rerun test-headless');
    receipt.executedSteps.push(step);
    publishReceipt();
    process.stdout.write(
      `verify: headless inventory matched ${files.length} files in ${plan.length} ${headlessChunking} chunks\n`
    );
  }
  receipt.finishedIdentity = captureQualificationIdentity(ROOT, {environment});
  receipt.finishedAt = new Date().toISOString();
  if (
    steps.length === STEPS.length &&
    receipt.finishedIdentity.identitySha256 !== receipt.startedIdentity.identitySha256
  )
    throw new Error('tested inputs changed during verification; receipt cannot qualify a release');
  receipt.qualification = steps.length === STEPS.length ? 'full' : 'partial';
  if (
    receipt.qualification === 'full' &&
    !isFullQualificationReceipt(receipt, receipt.startedIdentity)
  )
    throw new Error('incomplete full-run evidence');
  publishReceipt();
  process.stdout.write(
    `\nverify summary (${steps.length === STEPS.length ? 'full' : 'partial'}):\n${summaries.join('\n')}\n`
  );
} catch (error) {
  failVerification(error.message);
  process.exitCode = 1;
}
