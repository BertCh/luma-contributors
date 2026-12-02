// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {join, posix} from 'node:path';
import {compileGlob, exportNames, isCodeFile, normalizePath} from './graph.mjs';

/** @typedef {import('./graph.mjs').DependencyGraph} DependencyGraph */
/** @typedef {'static'|'focused'|'affected'|'broad'} Tier */
/** @typedef {'full'|'broad'|'affected'|'typecheck-full'|'lint-full'} RuleTier */
/** @typedef {'build'|'verify-package-exports'|'check-packed-consumer'|'typecheck-full'|'lint-full'} Step */
/** @typedef {'check-upstream-first'|'check-contributor-contract'} Check */
/** @typedef {{path: string, status: 'M'|'A'|'D'|'R', previousPath?: string, exportsChanged?: boolean, previousExportNames?: string[], outsideRepository?: boolean}} Change */
/** @typedef {'always'|'structural'|'wgsl'} RuleTrigger */
/** @typedef {{glob: string[], reason: string, when?: RuleTrigger, tier?: RuleTier, checks?: Check[], steps?: Step[], specs?: string[], specsMatching?: string[]}} Rule */
/** @typedef {{module: string, focusedReplacement: string[], reason: string}} Hub */
/** @typedef {{schemaVersion: 1, $comment?: string, escalate: Rule[], rules: Rule[], hubs: Hub[], ignore: string[], fsSelfContained?: {glob: string[], reason: string}[]}} SelectionRules */
/** @typedef {{node: string[], headless: string[]}} TestFiles */
/** @typedef {{maxNode?: number, maxHeadless?: number, headlessSeconds?: number, durations?: Map<string, number>}} Budget */
/** @typedef {{tier: 'broad'|'full', reasons: string[], suggested?: true}} Escalation */
/** @typedef {{tier: Tier, escalation: Escalation|null, reasons: string[], node: string[], headless: string[], deferredSlow: string[], deferredStructure: string[], dropped: string[], typecheckRoots: string[], lintFiles: string[], checks: Check[], steps: Step[], uncovered: string[], explanations: Record<string, string[]>}} Selection */
/** @typedef {{path: string, distance: number, parent?: Visit, barrel?: string, notes: string[], watchRoute?: boolean, structureWatch?: boolean, changedInput?: boolean, typeReference?: boolean, structural?: boolean, stop?: boolean}} Visit */

const TIERS = ['static', 'focused', 'affected', 'broad'];
const SPEC_FILE = /\.spec\.[^/]+$/;
const SCOPED_TREES = /^(scripts|website|examples)\//;
const TYPESCRIPT_FILE = /\.(?:[cm]?ts|tsx)$/;
const sorted = values => [...new Set(values)].sort();
const isSpec = path => SPEC_FILE.test(path);
const compare = (left, right) => (left < right ? -1 : Number(left > right));

function compilePatterns(patterns) {
  const matchers = patterns.map(compileGlob);
  return path => matchers.some(matches => matches(path));
}

/**
 * Read the repository's selection rules.
 * @param {string} root
 * @returns {SelectionRules}
 */
export function readSelectionRules(root) {
  return JSON.parse(readFileSync(join(root, 'scripts/test-selection-rules.json'), 'utf8'));
}

function normalizeChanges(changed, rules, graph, inventory, reasons) {
  const ignored = compilePatterns(rules.ignore);
  const entries = new Map();
  const hasRule = [...rules.rules, ...rules.escalate].map(rule => compilePatterns(rule.glob));
  function add(path, status, exportsChanged, previousExportNames, flaggedOutside = false) {
    const lexical = normalizePath(path);
    const outsideRepository =
      flaggedOutside ||
      graph.outsideRepository?.some(
        entry => lexical === entry.path || lexical.startsWith(entry.path + '/')
      );
    const identity = outsideRepository ? lexical : (graph.canonicalPath?.(lexical) ?? lexical);
    if (
      !outsideRepository &&
      ignored(lexical) &&
      !inventory.has(lexical) &&
      !hasRule.some(match => match(lexical)) &&
      !graph.importersOf(identity, {includeBarrelConsumers: true}).size &&
      !graph.syntacticImportersOf?.(identity)?.size &&
      !graph.watchersOf(identity).size &&
      !(
        status === 'D' &&
        (graph.deletedImportersOf?.(identity)?.size ||
          graph.unresolved.some(entry => entry.candidates?.includes(identity)))
      )
    ) {
      reasons.add(`Ignored: ${lexical}`);
    } else {
      entries.set(`${lexical}\0${status}`, {
        path: lexical,
        identity,
        status,
        exportsChanged,
        previousExportNames,
        outsideRepository
      });
    }
  }
  for (const {
    path,
    status,
    previousPath,
    exportsChanged,
    previousExportNames,
    outsideRepository
  } of changed) {
    if (status === 'R' && previousPath) add(previousPath, 'D', undefined, previousExportNames);
    add(
      path,
      status === 'R' ? 'A' : status,
      exportsChanged,
      status === 'A' || status === 'R' ? [] : previousExportNames,
      outsideRepository
    );
  }
  return [...entries.values()].sort((left, right) => compare(left.path, right.path));
}

function scanRules(changes, requestedTier, rules, graph, reasons) {
  /** @type {Tier} */
  let tier = requestedTier;
  const checks = new Set();
  const steps = new Set();
  const broadReasons = new Set();
  const fullReasons = new Set();
  const unresolvedFiles = new Set(graph.unresolved.map(({file}) => file));
  /** @param {RuleTier} minimum */
  function raise(minimum, reason) {
    reasons.add(reason);
    if (minimum === 'typecheck-full' || minimum === 'lint-full') steps.add(minimum);
    if (minimum === 'lint-full') return;
    if (minimum === 'full') fullReasons.add(reason);
    if (minimum === 'broad') broadReasons.add(reason);
    const effective =
      minimum === 'full' ? 'broad' : minimum === 'typecheck-full' ? 'affected' : minimum;
    if (TIERS.indexOf(effective) > TIERS.indexOf(tier)) tier = effective;
  }

  function matchesByRule(entries) {
    return entries.flatMap(rule => {
      const matchesPath = compilePatterns(rule.glob);
      const matches = changes.filter(({path}) => matchesPath(path));
      return matches.length ? [{rule, matches, paths: sorted(matches.map(({path}) => path))}] : [];
    });
  }

  function applyRule(rule, paths, allowTierRaise) {
    for (const check of rule.checks ?? []) checks.add(check);
    for (const step of rule.steps ?? []) steps.add(step);
    if (rule.tier && allowTierRaise) raise(rule.tier, `${rule.reason}: ${paths.join(', ')}`);
    else if (rule.tier === 'lint-full' || rule.tier === 'typecheck-full') steps.add(rule.tier);
  }

  for (const {rule, paths} of matchesByRule(rules.escalate)) applyRule(rule, paths, true);
  for (const {path, identity, status, outsideRepository} of changes) {
    if (status === 'D') raise('affected', `Deleted or renamed away: ${path}`);
    if (outsideRepository) continue;
    const record = graph.files.get(identity) ?? graph.files.get(path);
    if (record?.parseDiagnostics) raise('affected', `Parse diagnostics: ${path}`);
    if (isCodeFile(path) && (unresolvedFiles.has(identity) || unresolvedFiles.has(path))) {
      raise('affected', `Unresolved local imports: ${path}`);
    }
  }
  let pending = matchesByRule(rules.rules).map(({rule, matches, paths}) => ({
    rule,
    paths,
    firesShallow:
      (rule.when ?? 'always') === 'always' ||
      matches.some(
        ({path, identity, exportsChanged}) =>
          exportsChanged !== false ||
          (rule.when === 'wgsl' &&
            (graph.files.get(identity) ?? graph.files.get(path))?.containsWgsl)
      )
  }));
  // A promotion can activate rules that were deferred in the requested tier.
  const active = [];
  for (;;) {
    const previousTier = tier;
    pending = pending.filter(entry => {
      if (!entry.firesShallow && (tier === 'static' || tier === 'focused')) return true;
      applyRule(entry.rule, entry.paths, tier !== 'static');
      active.push(entry);
      return false;
    });
    if (tier === previousTier || !pending.length) break;
  }
  /** @type {Escalation|null} */
  const escalation = fullReasons.size
    ? {tier: 'full', reasons: sorted([...fullReasons, ...broadReasons])}
    : broadReasons.size
      ? {tier: 'broad', reasons: sorted(broadReasons)}
      : null;
  return {tier, escalation, activeRules: active, inactiveRules: pending, checks, steps};
}

function explainVisit(visit) {
  const chain = [visit.path];
  for (let current = visit; current.parent; current = current.parent) {
    if (current.barrel) chain.push(`${current.barrel} (barrel)`);
    chain.push(current.parent.path);
  }
  return [chain.reverse().join(' <- '), ...visit.notes];
}

function getContentOnly({path, status, exportsChanged}, record, reasons, unknownExports) {
  if (!record) return false;
  if (status !== 'M') {
    reasons.add(`${path}: structural change: added`);
    return false;
  }
  if (exportsChanged === undefined) {
    unknownExports.add(path);
    reasons.add(`${path}: structural change assumed (export names unavailable)`);
  } else if (exportsChanged) {
    reasons.add(`${path}: structural change: exports differ`);
  } else {
    reasons.add(`${path}: content-only change: structure watchers deferred to affected`);
  }
  return exportsChanged === false;
}

function createSeeds(
  {identity: path, status},
  graph,
  deletedImporters,
  contentOnly,
  defer,
  shallow,
  structuralVisits
) {
  /** @type {Visit} */
  const start = {path, distance: 0, notes: [], changedInput: true};
  const watchers =
    graph.watchEntries?.(path, {kind: contentOnly ? 'specific' : 'all'}) ??
    new Map([...graph.watchersOf(path)].map(watcher => [watcher, [`watch: ${path}`]]));
  const seeds =
    graph.files.has(path) ||
    !isCodeFile(path) ||
    watchers.size ||
    graph.importersOf(path, {includeBarrelConsumers: true}).size
      ? [start]
      : [];
  if (contentOnly) {
    for (const [watcher, watches] of graph.watchEntries?.(path, {kind: 'structure'}) ?? []) {
      if (watcher === path) continue;
      for (const note of watches) {
        const watched = note.replace(/^watch: (?:literal|glob) /, '');
        defer(
          watcher,
          `deferred structure watch: ${watcher} watches ${watched} (content-only change of ${path}; runs at affected)`
        );
      }
    }
  }
  const specific =
    shallow && !contentOnly && isCodeFile(path) && graph.watchEntries?.(path, {kind: 'specific'});
  for (const [watcher, notes] of watchers) {
    if (watcher === path) continue;
    seeds.push({
      path: watcher,
      distance: 1,
      parent: start,
      notes,
      watchRoute: true,
      structureWatch: Boolean(specific && !specific.has(watcher))
    });
  }
  const directSeeds = new Map();
  if (status === 'D') {
    for (const importer of deletedImporters.get(path) ?? []) {
      directSeeds.set(importer, {
        path: importer,
        distance: 1,
        parent: start,
        notes: [`deleted file importer: ${path}`],
        changedInput: true
      });
    }
  }
  if (structuralVisits) {
    const regular = graph.importersOf(path, {
      includeGlobs: false,
      includeBarrelConsumers: true,
      includeTypeReferences: !shallow
    });
    for (const barrel of graph.reexportersOf?.(path) ?? []) {
      if (barrel === path || structuralVisits.has(barrel)) continue;
      // Record the dependency without walking every consumer of this barrel.
      directSeeds.set(barrel, {
        path: barrel,
        distance: 1,
        parent: start,
        notes: [],
        structural: true,
        stop: true
      });
    }
    for (const [importer, {chain, kind}] of structuralVisits) {
      if (kind === 'type-reference' && shallow) continue;
      const deletedSeed = directSeeds.get(importer);
      if (deletedSeed && kind !== 'broken' && kind !== 'forward') continue;
      const alreadyReached = regular.has(importer);
      if (alreadyReached && chain.length > 2 && kind === 'import') continue;
      let parent = start;
      for (const barrel of chain.slice(1, -1)) {
        parent = {path: barrel, distance: 0, parent, notes: []};
      }
      directSeeds.set(importer, {
        path: importer,
        distance: chain.length - 1,
        parent,
        notes: [
          ...(deletedImporters.get(path)?.has(chain[1]) ? [`deleted file importer: ${path}`] : []),
          `structural import: ${importer} depends on ${path}`
        ],
        structural: true,
        // The structural tracer already follows runtime imports and module globs from broken modules.
        stop: kind === 'forward' || kind === 'broken' || alreadyReached
      });
    }
  }
  seeds.push(...directSeeds.values());
  return seeds;
}

function collectChangeRoots(
  change,
  graph,
  shallow,
  inventory,
  structuralVisits,
  roots,
  directTypeRoots
) {
  const {path, identity, status} = change;
  if (status !== 'D' && (graph.files.has(path) || graph.files.has(identity))) roots.add(path);
  for (const importer of graph.typeReferenceImportersOf?.(identity, {direct: true}) ?? []) {
    directTypeRoots.add(importer);
  }
  for (const importer of graph.typeReferenceImportersOf?.(identity) ?? []) roots.add(importer);
  if (
    shallow &&
    (isCodeFile(path) || TYPESCRIPT_FILE.test(path)) &&
    !isSpec(path) &&
    !inventory.has(path)
  ) {
    for (const importer of graph.importersOf(identity, {
      includeGlobs: false,
      includeByteReaders: false,
      includeTransitiveWholeImports: false,
      includeBarrelConsumers: true,
      includeTypeReferences: false
    }))
      roots.add(importer);
  }
  if (!structuralVisits) return;
  const regular = graph.importersOf(identity, {
    includeGlobs: false,
    includeBarrelConsumers: true,
    includeTypeReferences: !shallow
  });
  for (const importer of graph.reexportersOf?.(identity) ?? []) roots.add(importer);
  for (const [importer, {chain, kind}] of structuralVisits) {
    if (kind !== 'import' || chain.length === 2 || !regular.has(importer)) roots.add(importer);
  }
}

/**
 * Traverse a seed's reverse edges one layer at a time. Focused walks can continue
 * from the same frontier when the first two layers have too few inventory specs.
 */
function walkSeed({
  seed,
  graph,
  importersOf,
  focused,
  adapt,
  accept,
  isEligible,
  hubAt,
  reasons,
  deferAtLimit
}) {
  const seen = new Set([seed.path]);
  const seenViaWatch = new Set(seed.watchRoute ? [seed.path] : []);
  const seenViaStructureWatch = new Set(seed.structureWatch ? [seed.path] : []);
  if (seed.structureWatch) seenViaWatch.delete(seed.path);
  const seenViaType = new Set();
  if (seed.watchRoute) seen.delete(seed.path);
  const reachedSpecs = new Set();
  let frontier = [seed];
  let depth = 0;
  let deepest = 0;
  let recordDepth = false;
  const maxDepth = seed.structural ? Math.max(0, 2 - seed.distance) : 2;
  while (frontier.length) {
    const next = [];
    for (const visit of frontier) {
      accept(visit);
      if (isEligible(visit.path)) reachedSpecs.add(visit.path);
    }
    deepest = depth;
    if (focused && depth === 2 && adapt && reachedSpecs.size < 3) recordDepth = true;
    const stop = seed.stop || (focused && depth >= maxDepth && (!adapt || reachedSpecs.size >= 3));
    for (const visit of frontier) {
      const hub = !visit.changedInput && !seed.stop && hubAt(visit.path);
      if (hub) {
        reasons.add(
          `${focused ? 'Focused hub replacement' : 'Included focused hub specs'}: ${hub.module} (${hub.reason})`
        );
        for (const path of hub.specs) {
          accept(
            {
              path,
              distance: visit.distance + 1,
              parent: visit,
              notes: [...visit.notes, `hub replacement: ${hub.module}`]
            },
            true
          );
        }
      }
      if (focused && visit.structureWatch && visit.distance >= 2 && !hub) {
        for (const {path: importer} of importersOf(visit)) deferAtLimit(importer, visit);
      } else if (!stop && !(focused && hub)) {
        for (const {path: importer, watchRoute, structureWatch, typeReference} of importersOf(
          visit
        )) {
          const previouslySeen = typeReference ? seenViaType.has(importer) : seen.has(importer);
          if (
            previouslySeen ||
            (watchRoute && seenViaWatch.has(importer)) ||
            (structureWatch && seenViaStructureWatch.has(importer))
          )
            continue;
          (typeReference
            ? seenViaType
            : structureWatch
              ? seenViaStructureWatch
              : watchRoute
                ? seenViaWatch
                : seen
          ).add(importer);
          next.push({
            path: importer,
            distance: visit.distance + 1,
            parent: visit,
            barrel: graph.barrelThrough?.(visit.path, importer),
            watchRoute,
            structureWatch,
            typeReference,
            notes: visit.notes
          });
        }
      }
    }
    if (stop) break;
    frontier = next;
    depth++;
  }
  if (recordDepth || (focused && adapt && deepest < 2 && reachedSpecs.size < 3)) {
    reasons.add(`Focused depth ${deepest} for ${seed.path} (${reachedSpecs.size} reachable specs)`);
  }
}

function* reachablePaths(seeds, graph) {
  const queue = [...new Set(seeds)];
  const seen = new Set(queue);
  for (const path of queue) {
    yield path;
    for (const importer of graph.importersOf(path, {includeByteReaders: false})) {
      if (!seen.has(importer)) {
        seen.add(importer);
        queue.push(importer);
      }
    }
  }
}

function reportDynamicImports(graph, path, reasons) {
  for (const {file, prefix} of graph.dynamicImports ?? []) {
    const directory = posix.dirname(file);
    if (
      prefix === '.' ||
      (prefix ? path.startsWith(prefix) : directory === '.' || path.startsWith(directory + '/'))
    ) {
      reasons.add(`Undecidable dynamic import: ${file} may reference ${path}`);
    }
  }
}

function indexDeletedImporters(graph, changes) {
  const deleted = new Map(
    changes
      .filter(({status, outsideRepository}) => status === 'D' && !outsideRepository)
      .map(({identity}) => [identity, new Set()])
  );
  for (const [path, importers] of deleted) {
    for (const importer of graph.deletedImportersOf?.(path) ?? []) importers.add(importer);
  }
  if (deleted.size && !graph.deletedImportersOf) {
    for (const {file, candidates} of graph.unresolved) {
      for (const candidate of candidates ?? []) deleted.get(candidate)?.add(file);
    }
  }
  return deleted;
}

function applyBudget(paths, selected, limit, limitName, seconds, durationFor, drop, reserved) {
  if (limit === undefined && seconds === undefined) return paths;
  const ordered = paths.sort((left, right) => {
    const first = selected.get(left);
    const second = selected.get(right);
    return (
      Number(reserved?.has(right) ?? false) - Number(reserved?.has(left) ?? false) ||
      first.priority - second.priority ||
      compare(first.distance, second.distance) ||
      compare(left, right)
    );
  });
  const kept = [];
  let elapsed = 0;
  for (const path of ordered) {
    const duration = durationFor?.(path) ?? 0;
    const cuts = [];
    if (limit !== undefined && kept.length >= limit) cuts.push(limitName);
    if (seconds !== undefined && elapsed + duration > seconds) cuts.push('headlessSeconds');
    if (cuts.length && selected.get(path).priority !== 0 && !reserved?.has(path)) {
      drop(path, `budget: ${cuts.join(', ')}`);
    } else {
      kept.push(path);
      elapsed += duration;
    }
  }
  return kept;
}

/**
 * Select tests and verification scopes from a normalized change set and a graph snapshot.
 * Changed specs are always kept, even above a count or time budget, and their
 * time counts against optional specs. Unknown headless durations are estimated
 * using the median of known durations in the budget, or zero without timings.
 * Affected and broad plans reserve the focused runs before allocating the rest
 * of a limiting budget.
 * Pass previousExportNames from listExportNames on the previous version to
 * preserve removed names during structural forwarding.
 * @param {{changed: Change[], tier: Tier, rules: SelectionRules, graph: DependencyGraph, testFiles: TestFiles, slowFiles: Set<string>, budget?: Budget}} options
 * @returns {Selection}
 */
export function selectTests({
  changed,
  tier: requestedTier,
  rules,
  graph,
  testFiles,
  slowFiles,
  budget
}) {
  const reasons = new Set();
  const nodeInventory = new Set(testFiles.node);
  const headlessInventory = new Set(testFiles.headless);
  const inventory = new Set([...nodeInventory, ...headlessInventory]);
  const changes = normalizeChanges(changed, rules, graph, inventory, reasons).map(change => {
    const {path, identity, status, outsideRepository} = change;
    const record =
      !outsideRepository && status === 'M' && (graph.files.get(identity) ?? graph.files.get(path));
    let changedExports = change.exportsChanged;
    if (record && changedExports === undefined) {
      const cachedChange = graph.exportsChanged?.(path) ?? graph.exportsChanged?.(identity);
      if (change.previousExportNames) {
        const previous = sorted(change.previousExportNames);
        const current = exportNames(record);
        changedExports =
          previous.length !== current.length ||
          previous.some((name, index) => name !== current[index]);
        if (!changedExports && cachedChange) {
          const cachedNames =
            graph.previousExportNames?.(path) ?? graph.previousExportNames?.(identity);
          // The cache can supply kinds if it describes the same previous names.
          changedExports =
            cachedNames?.length === previous.length &&
            cachedNames.every((name, index) => name === previous[index]);
        }
      } else {
        changedExports = cachedChange;
      }
    }
    return {
      ...change,
      exportsChanged: record ? changedExports : true
    };
  });
  const exportHistory = new Map(
    changes
      .filter(({outsideRepository}) => !outsideRepository)
      .map(change => [change.identity, change])
  );
  const {tier, escalation, activeRules, inactiveRules, checks, steps} = scanRules(
    changes,
    requestedTier,
    rules,
    graph,
    reasons
  );
  const focused = tier === 'focused';
  const staticTier = tier === 'static';
  const shallow = focused || staticTier;
  const hasLimit =
    budget?.maxNode !== undefined ||
    budget?.maxHeadless !== undefined ||
    budget?.headlessSeconds !== undefined;
  // A focused request can itself escalate. It supplies the reservation and
  // must not recursively request another focused plan.
  const focusedPlan =
    !shallow && requestedTier !== 'focused' && hasLimit
      ? selectTests({changed, tier: 'focused', rules, graph, testFiles, slowFiles, budget})
      : undefined;
  const changedTrees = new Set(
    changes.map(({path}) => SCOPED_TREES.exec(path)?.[1]).filter(Boolean)
  );
  function allowsTree(path) {
    const tree = SCOPED_TREES.exec(path)?.[1];
    return !shallow || !tree || changedTrees.has(tree);
  }
  const live = new Set(changes.filter(({status}) => status !== 'D').map(({path}) => path));
  const deletedImporters = indexDeletedImporters(graph, changes);
  const deletedPaths = new Set(changes.filter(({status}) => status === 'D').map(({path}) => path));
  const isEligible = path => inventory.has(path) && (!deletedPaths.has(path) || live.has(path));

  const lintFiles = new Set();
  const roots = new Set();
  const directTypeRoots = new Set();
  const selected = new Map();
  const staticGraphSpecs = new Set();
  const deferredSeeds = new Map();
  const unknownExports = new Set();
  const walkReasons = staticTier ? new Set() : reasons;
  const omitted = new Set();
  const uncovered = new Set();
  const explanations = new Map();
  const hubMatches = new Map();
  const hubs = new Map(rules.hubs.map(hub => [hub.module, hub]));
  const matchSpecs = patterns => [...inventory].filter(compilePatterns(patterns));

  function recordDeferral(index, path, reason) {
    if (!index.has(path)) index.set(path, new Set());
    index.get(path).add(reason);
  }

  function explain(path, lines) {
    if (!explanations.has(path)) explanations.set(path, new Set());
    for (const line of lines) explanations.get(path).add(line);
  }

  function select(path, priority, distance, lines) {
    if (!isEligible(path)) return;
    const entry = selected.get(path);
    selected.set(path, {
      priority: Math.min(entry?.priority ?? Infinity, priority),
      distance: Math.min(entry?.distance ?? Infinity, distance)
    });
    explain(path, lines);
  }

  function hubAt(path) {
    const hub = hubs.get(path);
    if (!hub) return undefined;
    if (!hubMatches.has(path)) {
      hubMatches.set(path, {...hub, specs: matchSpecs(hub.focusedReplacement)});
    }
    return hubMatches.get(path);
  }

  const structuralByChange = new Map();
  for (const change of changes) {
    const {path, identity, status, outsideRepository, exportsChanged, previousExportNames} = change;
    if (outsideRepository) continue;
    let structuralVisits;
    if (exportsChanged !== false && (isCodeFile(identity) || status === 'D')) {
      const previous =
        previousExportNames ??
        graph.previousExportNames?.(path) ??
        graph.previousExportNames?.(identity);
      structuralVisits =
        graph.structuralConsumersOf?.(identity, previous, {history: exportHistory}) ?? new Map();
      structuralByChange.set(change, structuralVisits);
    }
    collectChangeRoots(change, graph, shallow, inventory, structuralVisits, roots, directTypeRoots);
  }

  for (const change of changes) {
    const {path, identity, status, outsideRepository} = change;
    if (outsideRepository) {
      reasons.add(`Outside repository: ${path}`);
      continue;
    }
    const record = graph.files.get(path) ?? graph.files.get(identity);
    reportDynamicImports(graph, path, reasons);
    const contentOnly = shallow && getContentOnly(change, record, reasons, unknownExports);
    const deferredForChange = new Set();
    function deferForChange(candidate, reason) {
      deferredForChange.add(candidate);
      recordDeferral(deferredSeeds, candidate, reason);
    }

    function permitsVisit(candidate, watchRoute) {
      if (!watchRoute || allowsTree(candidate)) return true;
      deferForChange(
        candidate,
        `deferred tree boundary: ${candidate} is outside the changed trees (${path}; runs at affected)`
      );
      return false;
    }

    if (status !== 'D') {
      if (record || (graph.hasFile?.(path) ?? !isCodeFile(path))) lintFiles.add(path);
      if (!staticTier) select(path, 0, 0, ['changed spec']);
    }
    const seeds = createSeeds(
      change,
      graph,
      deletedImporters,
      contentOnly,
      deferForChange,
      shallow,
      structuralByChange.get(change)
    );
    let covered = false;
    for (const seed of seeds) {
      if (!permitsVisit(seed.path, seed.watchRoute)) continue;
      walkSeed({
        seed,
        graph,
        *importersOf(visit) {
          const target = graph.canonicalPath?.(visit.path) ?? visit.path;
          const options = {
            includeStructureWatches: !contentOnly || visit.distance !== 0,
            includeBarrelConsumers: visit.changedInput || visit.typeReference,
            includeByteReaders: visit.distance === 0,
            includeTypeReferences: !shallow
          };
          const references = shallow ? undefined : graph.typeReferenceImportersOf?.(target);
          const real = graph.importersOf(target, {...options, includeGlobs: false});
          for (const importer of real) {
            if (permitsVisit(importer, visit.watchRoute)) {
              yield {
                path: importer,
                watchRoute: visit.watchRoute,
                structureWatch: visit.structureWatch,
                typeReference: references?.has(importer)
              };
            }
          }
          for (const watcher of graph.importersOf(target, options)) {
            if (!real.has(watcher) && permitsVisit(watcher, true)) {
              const structureWatch =
                visit.structureWatch ||
                (shallow &&
                  !contentOnly &&
                  isCodeFile(identity) &&
                  graph.globWatchKindOf?.(target, watcher) === 'structure');
              yield {path: watcher, watchRoute: true, structureWatch};
            }
          }
        },
        focused: shallow,
        isEligible,
        hubAt,
        reasons: walkReasons,
        adapt:
          !seed.structural &&
          !seed.structureWatch &&
          isCodeFile(seed.path) &&
          !isSpec(seed.path) &&
          !inventory.has(seed.path),
        deferAtLimit: (importer, visit) =>
          deferForChange(
            importer,
            `deferred structure watch: ${visit.path} exceeds focused depth for ${path} (runs at affected)`
          ),
        accept(visit, replacement = false) {
          if (!shallow && (visit.path !== path || status !== 'D')) roots.add(visit.path);
          if (isEligible(visit.path)) {
            if (!replacement) covered = true;
            if (staticTier) staticGraphSpecs.add(visit.path);
            else select(visit.path, 2, visit.distance, explainVisit(visit));
          } else if (!staticTier && isSpec(visit.path) && !inventory.has(visit.path)) {
            omitted.add(visit.path);
          }
        }
      });
    }
    const needsCoverage =
      status !== 'D' && path.startsWith('modules/') && !isSpec(path) && !inventory.has(path);
    if (needsCoverage && !covered) {
      let reachable = false;
      if (shallow) {
        for (const candidate of reachablePaths(
          [...seeds.map(seed => seed.path), ...deferredForChange],
          graph
        )) {
          if (isEligible(candidate)) {
            reachable = true;
            break;
          }
        }
      }
      if (!reachable) {
        uncovered.add(path);
        reasons.add(`UNCOVERED: ${path}`);
      }
    }
  }
  if (unknownExports.size) {
    const label = unknownExports.size === 1 ? 'file' : 'files';
    reasons.add(
      `export change unknown; structure watchers included (${unknownExports.size} ${label})`
    );
  }

  function ruleSpecs(rule) {
    return [
      ...(rule.specs ?? []).flatMap(path => (inventory.has(path) ? [path] : matchSpecs([path]))),
      ...(rule.specsMatching ? matchSpecs(rule.specsMatching) : [])
    ];
  }
  for (const {rule} of activeRules) {
    for (const path of ruleSpecs(rule)) {
      if (staticTier) staticGraphSpecs.add(path);
      else select(path, 1, Infinity, [`rule: ${rule.reason}`]);
    }
  }
  if (tier === 'broad') {
    for (const path of nodeInventory) select(path, 2, Infinity, ['broad: all Node specs']);
  }
  if (focusedPlan) {
    for (const path of [...focusedPlan.node, ...focusedPlan.headless]) {
      if (!selected.has(path)) select(path, 2, Infinity, focusedPlan.explanations[path]);
    }
  }
  if (!shallow) for (const path of selected.keys()) roots.add(path);
  if (omitted.size)
    reasons.add(`Omitted ${omitted.size} graph-reached specs outside the test inventory`);

  // These walks only account for affected specs behind excluded routes. They
  // never enter the active walk, its adaptive depth count, or its typecheck scope.
  const deferredStructure = new Set();
  function deferSpec(path, notes) {
    if (!isEligible(path) || selected.has(path) || staticGraphSpecs.has(path)) return;
    deferredStructure.add(path);
    explain(path, notes);
  }
  for (const [seed, notes] of deferredSeeds) {
    for (const path of reachablePaths([seed], graph)) deferSpec(path, notes);
  }
  for (const {rule, paths} of inactiveRules) {
    const reason =
      rule.when === 'wgsl'
        ? `deferred WGSL rule: ${rule.reason}: ${paths.join(', ')} (changed file has no WGSL)`
        : `deferred structure rule: ${rule.reason} (content-only change of ${paths.join(', ')}; runs at affected)`;
    for (const path of ruleSpecs(rule)) deferSpec(path, [reason]);
  }

  const deferredSlow = [];
  let node = [];
  let headless = [];
  for (const path of selected.keys()) {
    if (focused && slowFiles.has(path) && !live.has(path)) {
      deferredSlow.push(path);
      explain(path, ['slow: deferred in focused tier']);
    } else if (nodeInventory.has(path)) {
      node.push(path);
    } else {
      headless.push(path);
    }
  }

  const durations = budget?.durations;
  const knownDuration = seconds => Number.isFinite(seconds) && seconds >= 0;
  const known = [...(durations?.values() ?? [])]
    .filter(knownDuration)
    .sort((left, right) => left - right);
  const estimate = known.length
    ? (known[Math.floor((known.length - 1) / 2)] + known[Math.floor(known.length / 2)]) / 2
    : 0;
  function durationFor(path) {
    const duration = durations?.get(path);
    return knownDuration(duration) ? duration : estimate;
  }
  if (budget) {
    const unknown = headless.filter(path => !knownDuration(durations?.get(path))).length;
    if (unknown)
      reasons.add(
        `Headless duration unknown for ${unknown} ${unknown === 1 ? 'spec' : 'specs'}; estimated ${estimate} seconds each`
      );
  }
  const suggestions = [];
  if (new Set(changes.map(({path}) => path)).size > 40)
    suggestions.push('More than 40 changed files');
  if (headless.length > 400) suggestions.push('More than 400 selected headless specs');
  if (headless.reduce((sum, path) => sum + durationFor(path), 0) > 900) {
    suggestions.push('Predicted headless time exceeds 900 seconds');
  }
  const suggestedEscalation =
    !escalation && suggestions.length
      ? {tier: 'broad', reasons: sorted(suggestions), suggested: true}
      : null;

  const dropped = [];
  if (budget) {
    const drop = (path, reason) => {
      dropped.push(path);
      explain(path, [reason]);
    };
    node = applyBudget(
      node,
      selected,
      budget.maxNode,
      'maxNode',
      undefined,
      undefined,
      drop,
      focusedPlan && new Set(focusedPlan.node)
    );
    headless = applyBudget(
      headless,
      selected,
      budget.maxHeadless,
      'maxHeadless',
      budget.headlessSeconds,
      durationFor,
      drop,
      focusedPlan && new Set(focusedPlan.headless)
    );
  }
  for (const path of [...node, ...headless]) roots.add(path);

  return {
    tier,
    escalation: escalation ?? suggestedEscalation,
    reasons: sorted([...reasons, ...suggestions]),
    node: sorted(node),
    headless: sorted(headless),
    deferredSlow: sorted(deferredSlow),
    deferredStructure: sorted(deferredStructure),
    dropped: sorted(dropped),
    typecheckRoots: sorted(
      [...roots].filter(
        path =>
          TYPESCRIPT_FILE.test(path) &&
          graph.files.has(path) &&
          (allowsTree(path) || directTypeRoots.has(path))
      )
    ),
    lintFiles: sorted(lintFiles),
    checks: sorted(checks),
    steps: sorted(steps),
    uncovered: sorted(uncovered),
    explanations: Object.fromEntries(
      sorted(explanations.keys()).map(path => [path, sorted(explanations.get(path))])
    )
  };
}
