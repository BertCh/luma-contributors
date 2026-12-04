import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{D as t,N as n,O as r,_ as i,j as a,p as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as u}from"./raster-band-utils-CSuUYOxG.js";import{d,n as f,r as p}from"./construction-snapshot-DoJVhTks.js";import{i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./weak-component-forest-DgpVziQK.js";import{b as g,d as _,m as v,o as y,s as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as x,n as S}from"./raster-grid-metadata-DO6MhI3g.js";import{r as C}from"./raster-storage-preflight-7PdhsIKy.js";import{t as w}from"./raster-component-forest-D3t3vqRS.js";import{p as T}from"./wgsl-common-BKrfDSni.js";import{t as E}from"./gpu-reduction-3lRYdrui.js";import{t as D}from"./raster-band-CkYV6eRc.js";import{t as O}from"./gpu-raster-grid-Czdi1kaA.js";import{n as k}from"./define-run-CmSjKmXo.js";import{a as A}from"./pointer-overlay-BrluZLp7.js";import{jc as j}from"./entry-preview-BpX85BBF.js";import{t as M}from"./bands-B1XJ904f.js";var N={missing:0,classified:1,noSeedPath:2,tied:3,conflictingSeeds:4,invalidSeed:5},P=3072;function F(e){return 7+3*e+8}var I=2**50,L=2**-58,R=2**22,z=2064;function B(t,n=new Float32Array(9)){let r=`getGPURasterSuperpixelsParameterValues`;e(r,o(n)===`Float32Array`,`destination must be a Float32Array`),u(r,n,9);let{compactness:a,noDataValues:s=[]}=t,c=typeof a==`number`?Math.fround(a):NaN;e(r,a===0||c>=L&&c<=I,`compactness must be zero or a finite float32 in [2^-58, 2^50]`),e(r,Array.isArray(s),`noDataValues must be an array`);let d=s.length;i(r,`noDataValues length`,d,0,4);let f=Array.from({length:d},(e,t)=>{let n=s[t];if(!(n===void 0||Number.isNaN(n)))return l(r,`noDataValues[${t}]`,n),n});n[0]=a;for(let e=0;e<4;e++){let t=f[e],r=V(e);n[r]=Number(t!==void 0),n[r+1]=t??0}return n}function V(e){return 1+2*e}var H=`${w}u`,U=`${T}
fn acceptsMagnitude(value: f32) -> bool {
  return isFiniteValue(value) && abs(value) <= ${I}.0;
}`,W=`${U}
fn acceptsCompactness(value: f32) -> bool {
  // Test for signed zero by its bits so a positive subnormal cannot pass on a flushing backend.
  return (bitcast<u32>(value) & 0x7fffffffu) == 0u ||
    (acceptsMagnitude(value) && value >= ${L});
}`,G=`
const PARAMETERS_VALID: u32 = 0u;
const CONVERGED: u32 = 1u;
const ITERATION_COUNT: u32 = 2u;
const CHANGED: u32 = 3u;
`;function ee(e,t,n,r){return`
const WIDTH: u32 = ${e}u;
const HEIGHT: u32 = ${t}u;
const SEED_SPACING: u32 = ${n}u;
const SEED_COLUMNS: u32 = ${Math.ceil(e/n)}u;
const SEED_ROWS: u32 = ${Math.ceil(t/n)}u;
const CENTER_WORDS: u32 = 6u;

fn seedTile(seed: u32) -> vec2u {
  return vec2u(seed % SEED_COLUMNS, seed / SEED_COLUMNS);
}

fn firstTile(tile: vec2u) -> vec2u {
  return vec2u(max(vec2i(tile) - vec2i(1), vec2i(0)));
}

fn pastTile(tile: vec2u) -> vec2u {
  return min(tile + vec2u(2u), vec2u(SEED_COLUMNS, SEED_ROWS));
}

fn loadFeatures(cell: u32) -> vec4f {
  let base = featuresOffset + cell * ${r}u;
  return vec4f(${Array.from({length:4},(e,t)=>t<r?`features[base + ${t}u]`:`0.0`).join(`, `)});
}
`}var K=`
fn storeCenter(seed: u32, coordinates: vec2f, centerFeatures: vec4f) {
  let base = centersOffset + seed * CENTER_WORDS;
  centers[base] = coordinates.x;
  centers[base + 1u] = coordinates.y;
  centers[base + 2u] = centerFeatures.x;
  centers[base + 3u] = centerFeatures.y;
  centers[base + 4u] = centerFeatures.z;
  centers[base + 5u] = centerFeatures.w;
}
`,te=`
  let origin = seedTile(index) * SEED_SPACING;
  let pixel = min(origin + vec2u(SEED_SPACING / 2u), vec2u(WIDTH - 1u, HEIGHT - 1u));
  let cell = pixel.y * WIDTH + pixel.x;
  var centerFeatures = vec4f(0.0);
  if (featureValidity[featureValidityOffset + cell] != 0u) {
    centerFeatures = loadFeatures(cell);
  }
  storeCenter(index, vec2f(pixel - origin), centerFeatures);
`,ne=`
var<workgroup> workgroupChanged: atomic<u32>;

fn chooseSeed(cell: u32) -> u32 {
  let pixel = vec2u(cell % WIDTH, cell / WIDTH);
  let home = pixel / SEED_SPACING;
  let first = firstTile(home);
  let past = pastTile(home);
  let pointFeatures = loadFeatures(cell);
  let spatialScale = parameters[parametersOffset] / f32(SEED_SPACING);
  let spatialWeight = spatialScale * spatialScale;
  var bestSeed = ${H};
  var bestDistance = bitcast<f32>(0x7f7fffffu);
  for (var tileRow = first.y; tileRow < past.y; tileRow += 1u) {
    for (var tileColumn = first.x; tileColumn < past.x; tileColumn += 1u) {
      let seed = tileRow * SEED_COLUMNS + tileColumn;
      let origin = vec2u(tileColumn, tileRow) * SEED_SPACING;
      let base = centersOffset + seed * CENTER_WORDS;
      let delta = vec2f(vec2i(pixel) - vec2i(origin)) - vec2f(centers[base], centers[base + 1u]);
      let featureDelta = pointFeatures - vec4f(
        centers[base + 2u], centers[base + 3u], centers[base + 4u], centers[base + 5u]
      );
      let distanceSquared = dot(featureDelta, featureDelta) + spatialWeight * dot(delta, delta);
      if (distanceSquared < bestDistance) {
        bestDistance = distanceSquared;
        bestSeed = seed;
      }
    }
  }
  return bestSeed;
}
`,re=`
  if (localInvocationIndex == 0u) { atomicStore(&workgroupChanged, 0u); }
  workgroupBarrier();
  if (index < INVOCATION_COUNT && featureValidity[featureValidityOffset + index] != 0u) {
    let address = assignmentsOffset + index;
    let assigned = chooseSeed(index);
    if (assignments[address] != assigned) {
      assignments[address] = assigned;
      atomicOr(&workgroupChanged, 1u);
    }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u && atomicLoad(&workgroupChanged) != 0u) {
    atomicStore(&state[stateOffset + CHANGED], 1u);
  }
`,ie=`
var<workgroup> coordinatePartials: array<vec3f, 64>;
var<workgroup> featurePartials: array<vec4f, 64>;
var<workgroup> referenceCell: atomic<u32>;
`,ae=`
  // One group per seed. Padded groups return uniformly before any barrier.
  if (workgroupIndex >= INVOCATION_COUNT / 64u) { return; }
  let tile = seedTile(workgroupIndex);
  let origin = tile * SEED_SPACING;
  let first = firstTile(tile) * SEED_SPACING;
  let past = min(pastTile(tile) * SEED_SPACING, vec2u(WIDTH, HEIGHT));
  let extent = past - first;
  let lane = localInvocationIndex;
  let area = extent.x * extent.y;
  // Use the first assigned pixel, even if the original midpoint was masked.
  if (lane == 0u) { atomicStore(&referenceCell, ${H}); }
  workgroupBarrier();
  for (var offset = lane; offset < area; offset += 64u) {
    let pixel = first + vec2u(offset % extent.x, offset / extent.x);
    let cell = pixel.y * WIDTH + pixel.x;
    if (assignments[assignmentsOffset + cell] == workgroupIndex) {
      atomicMin(&referenceCell, cell);
      break;
    }
  }
  workgroupBarrier();
  let firstMember = atomicLoad(&referenceCell);
  var featureReference = vec4f(0.0);
  if (firstMember != ${H}) { featureReference = loadFeatures(firstMember); }
  var coordinatesAndCount = vec3f(0.0);
  var featureDeviation = vec4f(0.0);
  // Only this clipped 3-by-3 tile block can have selected the seed.
  for (var offset = lane; offset < area; offset += 64u) {
    let pixel = first + vec2u(offset % extent.x, offset / extent.x);
    let cell = pixel.y * WIDTH + pixel.x;
    if (assignments[assignmentsOffset + cell] == workgroupIndex) {
      let coordinates = vec2f(vec2i(pixel) - vec2i(origin));
      coordinatesAndCount += vec3f(coordinates, 1.0);
      featureDeviation += loadFeatures(cell) - featureReference;
    }
  }
  coordinatePartials[lane] = coordinatesAndCount;
  featurePartials[lane] = featureDeviation;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      coordinatePartials[lane] += coordinatePartials[lane + stride];
      featurePartials[lane] += featurePartials[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let total = coordinatePartials[0];
    if (total.z > 0.0) {
      storeCenter(workgroupIndex, total.xy / total.z, featureReference + featurePartials[0] / total.z);
    }
  }
`,q=`
const COMPONENT_ROUNDS: u32 = 0u;
const COMPONENT_CONVERGED: u32 = 1u;
const COMPONENT_PENDING: u32 = 2u;
`;function oe(e,t,n,r,i,a,o){let s=a.length,c=d(e,`${t}-parents`,`uint32`,s),l=d(e,`${t}-snapshot`,`uint32`,s),u=d(e,`${t}-proposals`,`uint32`,s),f=d(e,`${t}-state`,`uint32`,3),p=y(e,{id:`${t}-gate`,operation:n,shapes:[[s,64]]}),m=p.getGate(0),g=_,v=[b(e,{id:`${t}-start`,operation:n,variant:`start-four-connected-superpixels`,invocationCount:s,workgroupSize:64,bindings:[g(`assignments`,a),g(`clusteringState`,o),g(`parents`,c,`read_write`),g(`componentState`,f,`read_write`),p.binding],declarations:G+q,body:`let assigned = assignments[assignmentsOffset + index];
  parents[parentsOffset + index] = select(index, ${H}, assigned == ${H});
  if (index == 0u) {
    componentState[componentStateOffset + COMPONENT_ROUNDS] = 0u;
    componentState[componentStateOffset + COMPONENT_CONVERGED] = 0u;
    componentState[componentStateOffset + COMPONENT_PENDING] = 0u;
    ${p.armWGSL}
    if (clusteringState[clusteringStateOffset + PARAMETERS_VALID] == 0u) {
      ${p.disarmWGSL}
    }
  }`})];for(let o=0;o<i;o++){let i=`${t}-round-${o}`;v.push(b(e,{id:`${i}-snapshot`,operation:n,variant:`snapshot-superpixel-parents`,invocationCount:s,workgroupSize:64,...m,bindings:[g(`parents`,c),g(`snapshot`,l,`read_write`),g(`proposals`,u,`read_write`)],body:`snapshot[snapshotOffset + index] = parents[parentsOffset + index];
  proposals[proposalsOffset + index] = ${H};`}),b(e,{id:`${i}-offer`,operation:n,variant:`propose-equal-seed-joins`,invocationCount:s,workgroupSize:64,...m,bindings:[g(`assignments`,a),g(`snapshot`,l),g(`proposals`,u,`atomic`),g(`componentState`,f,`atomic`)],declarations:q+`
const WIDTH: u32 = ${r}u;

fn offerJoin(firstParent: u32, neighbor: u32, assigned: u32) {
  if (assignments[assignmentsOffset + neighbor] != assigned) { return; }
  let secondParent = snapshot[snapshotOffset + neighbor];
  if (firstParent == secondParent) { return; }
  // Defer an edge until both direct parents are verified roots of the snapshot.
  atomicStore(&componentState[componentStateOffset + COMPONENT_PENDING], 1u);
  if (snapshot[snapshotOffset + firstParent] == firstParent &&
      snapshot[snapshotOffset + secondParent] == secondParent) {
    let higher = max(firstParent, secondParent);
    atomicMin(&proposals[proposalsOffset + higher], min(firstParent, secondParent));
  }
}`,body:`let assigned = assignments[assignmentsOffset + index];
  if (assigned == ${H}) { return; }
  let firstParent = snapshot[snapshotOffset + index];
  if (index % WIDTH + 1u < WIDTH) { offerJoin(firstParent, index + 1u, assigned); }
  if (index + WIDTH < INVOCATION_COUNT) { offerJoin(firstParent, index + WIDTH, assigned); }`}),b(e,{id:`${i}-commit`,operation:n,variant:`commit-connected-superpixel-groups`,invocationCount:s,workgroupSize:64,...m,bindings:[g(`snapshot`,l),g(`proposals`,u),g(`parents`,c,`read_write`)],body:`let previous = snapshot[snapshotOffset + index];
  var parent = previous;
  if (previous == index) {
    parent = min(index, proposals[proposalsOffset + index]);
  } else if (previous != ${H}) {
    parent = snapshot[snapshotOffset + previous];
  }
  parents[parentsOffset + index] = parent;`}),b(e,{id:`${i}-advance`,operation:n,variant:`advance-superpixel-connectivity`,invocationCount:1,bindings:[g(`componentState`,f,`read_write`),p.binding],declarations:q,body:`if (dispatch[dispatchOffset] != 0u) {
    componentState[componentStateOffset + COMPONENT_ROUNDS] += 1u;
    if (componentState[componentStateOffset + COMPONENT_PENDING] == 0u) {
      componentState[componentStateOffset + COMPONENT_CONVERGED] = 1u;
      ${p.disarmWGSL}
    }
    componentState[componentStateOffset + COMPONENT_PENDING] = 0u;
  }`}))}let x=h(s);for(let r=0;r<x;r++){let[i,a]=r%2==0?[c,l]:[l,c];v.push(b(e,{id:`${t}-flatten-${r}`,operation:n,variant:`flatten-connected-superpixel-groups`,invocationCount:s,workgroupSize:64,...m,bindings:[g(`source`,i),g(`destination`,a,`read_write`)],body:`var parent = source[sourceOffset + index];
  if (parent != ${H}) { parent = source[sourceOffset + parent]; }
  destination[destinationOffset + index] = parent;`}))}return{nodes:v,parents:c,state:f}}var J=`
const SOURCE_USABLE: u32 = 0u;
const SOURCE_COMPLETE: u32 = 1u;
const PROPAGATION_ROUNDS: u32 = 2u;
const PROPAGATION_CONVERGED: u32 = 3u;
const PROPAGATION_CHANGED: u32 = 4u;
const INVALID_ROWS: u32 = 5u;
const UNRESOLVED_REGIONS: u32 = 6u;
`;function se(e,t){return`
const RASTER_WIDTH: u32 = ${e}u;
const CLASS_COUNT: u32 = ${t}u;
const NO_REGION: u32 = ${H};
// The positive infinity bit pattern is greater than every accepted finite face strength.
const SEED_STRENGTH: u32 = 0x7f800000u;
`}var Y=`
fn getFaceNeighbor(cell: u32, face: u32) -> u32 {
  if (face == 0u) {
    if (cell % RASTER_WIDTH + 1u < RASTER_WIDTH) { return cell + 1u; }
  } else if (cell + RASTER_WIDTH < INVOCATION_COUNT) {
    return cell + RASTER_WIDTH;
  }
  return NO_REGION;
}

fn isRegionBoundary(region: u32, neighbor: u32) -> bool {
  return neighbor != NO_REGION && neighbor != region;
}

fn isInvalidWeight(weightBits: u32) -> bool {
  // Unsigned bit order agrees with numeric order on the positive finite float32 domain.
  // Treat both signed zeros as disabled faces.
  return weightBits >= SEED_STRENGTH && weightBits != 0x80000000u;
}
`,ce=`
  let region = regions[regionsOffset + index];
  if (region == NO_REGION) {
    rowFlags[rowFlagsOffset + index] = 0u;
    return;
  }
  let seed = seeds[seedsOffset + index];
  var invalidRow = false;
  if (seed != NO_REGION) {
    let seedWord = regionSeedsOffset + region * 2u;
    atomicMin(&regionSeeds[seedWord], seed);
    atomicMax(&regionSeeds[seedWord + 1u], seed);
    invalidRow = seed >= CLASS_COUNT;
  }
  for (var face = 0u; face < 2u; face++) {
    let neighborCell = getFaceNeighbor(index, face);
    if (neighborCell == NO_REGION) { continue; }
    let neighbor = regions[regionsOffset + neighborCell];
    if (isRegionBoundary(region, neighbor)) {
      invalidRow = invalidRow || isInvalidWeight(weights[weightsOffset + 2u * index + face]);
    }
  }
  rowFlags[rowFlagsOffset + index] = u32(invalidRow);
`,le=`
  let region = index / CLASS_COUNT;
  let classIndex = index % CLASS_COUNT;
  let seedWord = regionSeedsOffset + region * 2u;
  let minimumSeed = regionSeeds[seedWord];
  let maximumSeed = regionSeeds[seedWord + 1u];
  let strength = select(0u, SEED_STRENGTH, minimumSeed == classIndex && maximumSeed == classIndex);
  scores[scoresOffset + index] = strength;
  proposals[proposalsOffset + index] = strength;
`,ue=`
// An incoming influence cannot alter a clamped region or pass through a blocked seed region.
fn offerStrength(sourceRegion: u32, destinationRegion: u32, weight: u32) {
  if (regionSeeds[regionSeedsOffset + destinationRegion * 2u] != NO_REGION) { return; }
  for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
    let strength = min(weight, scores[scoresOffset + sourceRegion * CLASS_COUNT + classIndex]);
    if (strength != 0u) {
      atomicMax(&proposals[proposalsOffset + destinationRegion * CLASS_COUNT + classIndex], strength);
    }
  }
}
`,de=`
  let region = regions[regionsOffset + index];
  if (region == NO_REGION) { return; }
  for (var face = 0u; face < 2u; face++) {
    let neighborCell = getFaceNeighbor(index, face);
    if (neighborCell == NO_REGION) { continue; }
    let neighbor = regions[regionsOffset + neighborCell];
    if (!isRegionBoundary(region, neighbor)) { continue; }
    let weight = weights[weightsOffset + 2u * index + face];
    if (weight == 0u || weight >= SEED_STRENGTH) { continue; }
    offerStrength(region, neighbor, weight);
    offerStrength(neighbor, region, weight);
  }
`,fe=`
  let proposed = proposals[proposalsOffset + index];
  let previous = scores[scoresOffset + index];
  if (proposed > previous) {
    scores[scoresOffset + index] = proposed;
    atomicOr(&control[controlOffset + PROPAGATION_CHANGED], 1u);
  }
`,pe=`
  // One writer and one unresolved-count contribution per live region root.
  if (regions[regionsOffset + index] != index) {
    rowFlags[rowFlagsOffset + index] = 0u;
    return;
  }
  let seedWord = regionSeedsOffset + index * 2u;
  let minimumSeed = regionSeeds[seedWord];
  let maximumSeed = regionSeeds[seedWord + 1u];
  var chosen = NO_REGION;
  var reason = ${N.noSeedPath}u;
  if (minimumSeed != NO_REGION && maximumSeed >= CLASS_COUNT) {
    reason = ${N.invalidSeed}u;
  } else if (minimumSeed != NO_REGION && minimumSeed != maximumSeed) {
    reason = ${N.conflictingSeeds}u;
  } else {
    var strongest = 0u;
    var tied = false;
    for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
      let strength = scores[scoresOffset + index * CLASS_COUNT + classIndex];
      if (strength > strongest) {
        strongest = strength;
        chosen = classIndex;
        tied = false;
      } else if (strength != 0u && strength == strongest) {
        tied = true;
      }
    }
    if (tied) {
      chosen = NO_REGION;
      reason = ${N.tied}u;
    } else if (chosen != NO_REGION) {
      reason = ${N.classified}u;
    }
  }
  let resultWord = regionResultsOffset + index * 2u;
  regionResults[resultWord] = chosen;
  regionResults[resultWord + 1u] = reason;
  rowFlags[rowFlagsOffset + index] = u32(chosen == NO_REGION);
`,me=`
  let region = regions[regionsOffset + index];
  var chosen = NO_REGION;
  var reason = ${N.missing}u;
  if (region != NO_REGION) {
    let resultWord = regionResultsOffset + region * 2u;
    chosen = regionResults[resultWord];
    reason = regionResults[resultWord + 1u];
  }
  classLabels[classLabelsOffset + index] = chosen;
  classValidity[classValidityOffset + index] = u32(chosen != NO_REGION);
  classDiagnostics[classDiagnosticsOffset + index] = reason;
`;function he(e,t,n,r){let{width:i,refinement:a,output:o,regions:s,clusteringState:c,componentState:l}=r,{seeds:u,weights:d,classCount:f,maximumIterations:p}=a,{status:m}=o,h=s.length,v=h*f,x=h*2,S=(n,r)=>g(e,`${t}-internal-refinement-${n}`,`uint32`,r),C=S(`seeds`,x),w=S(`scores`,v),T=S(`proposals`,v),D=S(`results`,x),O=S(`control`,7),k=S(`row-flags`,h),A=y(e,{id:`${t}-internal-refinement-gate`,operation:n,shapes:[[h,64],[v,64]]}),j=A.getGate(0),M=A.getGate(1),N=(r,i)=>b(e,{id:`${t}-refinement-${r}`,operation:n,workgroupSize:64,variant:`superpixel-refinement-${r.replace(/-\d+$/,``)}`,...i}),P=_,F=se(i,f),I=P(`regions`,s),L={name:`weights`,view:d,type:`u32`,access:`read`},R=P(`regionSeeds`,C),z=P(`scores`,w),B=P(`control`,O,`read_write`),V=P(`control`,O,`atomic`),H=P(`rowFlags`,k,`read_write`),U=(n,r)=>new E({id:`${t}-internal-refinement-${n}`,input:k,output:e.createDataView(O.buffer,{format:`uint32`,length:1,byteOffset:O.byteOffset+r*4}),operation:`sum`}).getCommandNodes(e),W=[N(`start`,{invocationCount:1,bindings:[P(`clusteringState`,c),P(`componentState`,l),B,A.binding],declarations:G+q+J,body:`let usable = clusteringState[clusteringStateOffset + PARAMETERS_VALID] != 0u;
  let stable = clusteringState[clusteringStateOffset + CONVERGED] != 0u &&
    componentState[componentStateOffset + COMPONENT_CONVERGED] != 0u;
  control[controlOffset + SOURCE_USABLE] = u32(usable);
  control[controlOffset + SOURCE_COMPLETE] = u32(usable && stable);
  control[controlOffset + PROPAGATION_ROUNDS] = 0u;
  control[controlOffset + PROPAGATION_CONVERGED] = 0u;
  control[controlOffset + PROPAGATION_CHANGED] = 0u;
  ${A.armWGSL}
  if (!usable) { ${A.disarmWGSL} }`}),N(`clear-seeds`,{invocationCount:h,bindings:[P(`regionSeeds`,C,`read_write`)],declarations:F,body:`regionSeeds[regionSeedsOffset + 2u * index] = NO_REGION;
  regionSeeds[regionSeedsOffset + 2u * index + 1u] = 0u;`}),N(`gather-inputs`,{invocationCount:h,bindings:[I,P(`seeds`,u),L,P(`regionSeeds`,C,`atomic`),H],declarations:F+Y,body:ce}),...U(`count-invalid-rows`,5),N(`initialize-scores`,{invocationCount:v,bindings:[R,P(`scores`,w,`read_write`),P(`proposals`,T,`read_write`)],declarations:F,body:le})];for(let e=0;e<p;e++)W.push(N(`offer-${e}`,{...j,invocationCount:h,bindings:[I,L,R,z,P(`proposals`,T,`atomic`)],declarations:F+Y+ue,body:de}),N(`commit-${e}`,{...M,invocationCount:v,bindings:[P(`proposals`,T),P(`scores`,w,`read_write`),V],declarations:J,body:fe}),N(`advance-${e}`,{invocationCount:1,bindings:[B,A.binding],declarations:J,body:`if (dispatch[dispatchOffset] != 0u) {
    control[controlOffset + PROPAGATION_ROUNDS] += 1u;
    if (control[controlOffset + PROPAGATION_CHANGED] == 0u) {
      control[controlOffset + PROPAGATION_CONVERGED] = 1u;
      ${A.disarmWGSL}
    }
    control[controlOffset + PROPAGATION_CHANGED] = 0u;
  }`}));return W.push(N(`resolve-regions`,{invocationCount:h,bindings:[I,R,z,P(`regionResults`,D,`read_write`),H],declarations:F,body:pe}),...U(`count-unresolved-regions`,6),N(`publish-raster`,{invocationCount:h,bindings:[I,P(`regionResults`,D),P(`classLabels`,o.classLabels,`read_write`),P(`classValidity`,o.validity,`read_write`),P(`classDiagnostics`,o.diagnostics,`read_write`)],declarations:F,body:me}),N(`publish-status`,{invocationCount:1,bindings:[P(`control`,O),P(`iterationCount`,m.iterationCount,`read_write`),P(`converged`,m.converged,`read_write`),P(`iterationLimitReached`,m.iterationLimitReached,`read_write`),P(`complete`,m.complete,`read_write`),P(`unresolvedCount`,m.unresolvedCount,`read_write`),P(`invalidCount`,m.invalidCount,`read_write`)],declarations:J,body:`let usable = control[controlOffset + SOURCE_USABLE] != 0u;
  let stable = control[controlOffset + PROPAGATION_CONVERGED] != 0u;
  let unresolved = control[controlOffset + UNRESOLVED_REGIONS];
  let invalid = control[controlOffset + INVALID_ROWS];
  iterationCount[iterationCountOffset] = control[controlOffset + PROPAGATION_ROUNDS];
  converged[convergedOffset] = u32(usable && stable);
  iterationLimitReached[iterationLimitReachedOffset] = u32(usable && !stable);
  complete[completeOffset] = u32(
    control[controlOffset + SOURCE_COMPLETE] != 0u && stable && unresolved == 0u && invalid == 0u
  );
  unresolvedCount[unresolvedCountOffset] = unresolved;
  invalidCount[invalidCountOffset] = invalid;`})),W}function ge(e,t,n,r,i,a){let{grid:o,parameters:s,bands:c,seedSpacing:l,connectivity:u,maximumConnectivityIterations:f=32,maximumIterations:p,refinement:m,output:h}=r,g=d(e,`${t}-features`,`float32`,i*c.length),_=d(e,`${t}-feature-validity`,`uint32`,i),v=d(e,`${t}-assignments`,`uint32`,i),x=d(e,`${t}-centers`,`float32`,a*6),S=d(e,`${t}-state`,`uint32`,4),C=a*64,w=y(e,{id:`${t}-gate`,operation:n,shapes:[[i,64],[C,64]]}),T=ee(o.width,o.height,l,c.length),E=(r,i)=>b(e,{id:`${t}-${r}`,operation:n,workgroupSize:64,...i}),D=X(`features`,g,`f32`),O=X(`featureValidity`,_),k=X(`assignments`,v),A=Z(`centers`,x,`f32`),j=X(`parameters`,s,`f32`),M=c.map((e,t)=>{let n=V(t),r=t>0;return E(`band-${t}`,{variant:`gather-feature-band`,invocationCount:i,bindings:[X(`bandValues`,e.storage.values,`f32`),j,...e.validity?[X(`bandValidity`,e.validity)]:[],Z(`features`,g,`f32`),Z(`featureValidity`,_),...r?[]:[Z(`assignments`,v)]],declarations:U,body:`let value = bandValues[bandValuesOffset + index];
  let usable = acceptsMagnitude(value)
    ${e.validity?`&& bandValidity[bandValidityOffset + index] != 0u`:``}
    && (parameters[parametersOffset + ${n}u] == 0.0 ||
        value != parameters[parametersOffset + ${n+1}u])
    ${r?`&& featureValidity[featureValidityOffset + index] != 0u`:``};
  features[featuresOffset + index * ${c.length}u + ${t}u] = select(0.0, value, usable);
  featureValidity[featureValidityOffset + index] = u32(usable);
  ${r?``:`assignments[assignmentsOffset + index] = ${H};`}`})});M.push(E(`seed`,{variant:`grid-seed-initialization`,invocationCount:a,bindings:[D,O,A],declarations:T+K,body:te}),E(`start`,{variant:`iteration-start`,invocationCount:1,bindings:[j,Z(`state`,S),w.binding],declarations:W+G,body:`let compactness = parameters[parametersOffset];
  let usable = acceptsCompactness(compactness);
  state[stateOffset + PARAMETERS_VALID] = u32(usable);
  state[stateOffset + CONVERGED] = 0u;
  state[stateOffset + ITERATION_COUNT] = 0u;
  state[stateOffset + CHANGED] = 0u;
  ${w.armWGSL}
  if (!usable) { ${w.disarmWGSL} }`}));let N=w.getGate(0),P=w.getGate(1);for(let e=0;e<p;e++)M.push(E(`assign-${e}`,{...N,variant:`assign-neighboring-seeds`,invocationCount:i,guardIndex:!1,bindings:[D,O,X(`centers`,x,`f32`),j,Z(`assignments`,v),Z(`state`,S,`atomic<u32>`)],declarations:T+G+ne,body:re}),E(`centroid-${e}`,{...P,variant:`recompute-centers`,invocationCount:C,guardIndex:!1,bindings:[D,k,A],declarations:T+K+ie,body:ae}),E(`advance-${e}`,{variant:`iteration-advance`,invocationCount:1,bindings:[Z(`state`,S),w.binding],declarations:G,body:`if (dispatch[dispatchOffset] != 0u) {
    state[stateOffset + ITERATION_COUNT] += 1u;
    if (state[stateOffset + CHANGED] == 0u) {
      state[stateOffset + CONVERGED] = 1u;
      ${w.disarmWGSL}
    }
    state[stateOffset + CHANGED] = 0u;
  }`}));let F=u===4?oe(e,`${t}-connectivity`,n,o.width,f,v,S):void 0;return F&&M.push(...F.nodes),M.push(E(`publish-labels`,{variant:`publish-superpixel-raster`,invocationCount:i,bindings:[F?X(`sourceLabels`,F.parents):X(`sourceLabels`,v),Z(`labels`,h.labels),Z(`validity`,h.validity)],body:`let label = sourceLabels[sourceLabelsOffset + index];
  labels[labelsOffset + index] = label;
  validity[validityOffset + index] = u32(label != ${H});`}),E(`publish-status`,{variant:`publish-superpixel-status`,invocationCount:1,bindings:[X(`state`,S),...F?[X(`componentState`,F.state)]:[],Z(`iterationCount`,h.status.iterationCount),Z(`converged`,h.status.converged),Z(`iterationLimitReached`,h.status.iterationLimitReached),Z(`complete`,h.status.complete),Z(`approximation`,h.status.approximation)],declarations:G+(F?q:``),body:`let usable = state[stateOffset + PARAMETERS_VALID] != 0u;
  let stable = state[stateOffset + CONVERGED] != 0u
    ${F?`&& componentState[componentStateOffset + COMPONENT_CONVERGED] != 0u`:``};
  let rounds = state[stateOffset + ITERATION_COUNT]
    ${F?`+ componentState[componentStateOffset + COMPONENT_ROUNDS]`:``};
  iterationCount[iterationCountOffset] = rounds;
  converged[convergedOffset] = u32(usable && stable);
  iterationLimitReached[iterationLimitReachedOffset] = u32(usable && !stable);
  complete[completeOffset] = u32(usable && stable);
  approximation[approximationOffset] = u32(usable);`})),m&&F&&h.refinement&&M.push(...he(e,t,n,{width:o.width,refinement:m,output:h.refinement,regions:F.parents,clusteringState:S,componentState:F.state})),M}function X(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read`}}function Z(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read_write`}}var _e=`GPURasterSuperpixels`,Q=[`iterationCount`,`converged`,`iterationLimitReached`,`complete`,`approximation`],$=[`iterationCount`,`converged`,`iterationLimitReached`,`complete`,`unresolvedCount`,`invalidCount`],ve=class{id;estimatedCommandNodeCount;props;cellCount;seedCount;views;constructor(t){let o=f(t,[`id`,`grid`,`bands`,`seedSpacing`,`parameters`,`connectivity`,`maximumIterations`,`maximumConnectivityIterations`,`refinement`,`output`]),l=o.id??`raster-superpixels`;this.id=l,e(l,o.grid!=null,`grid must supply raster dimensions and affine`);let u=f(o.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(l,Array.isArray(u.affine),`grid affine must be six finite values`);let d=S(u),g=x(l,d);r(l,`grid cell count`,g,R);let{seedSpacing:_,parameters:v,connectivity:y=4,maximumIterations:b=10}=o;i(l,`seedSpacing`,_,1,32),i(l,`maximumIterations`,b,1,64),e(l,y===4||y===`none`,`connectivity must be 4 or 'none'`),e(l,y===4||o.maximumConnectivityIterations===void 0,`maximumConnectivityIterations requires connectivity 4`);let C=o.maximumConnectivityIterations??32;y===4&&i(l,`maximumConnectivityIterations`,C,1,64);let w=o.bands;e(l,Array.isArray(w),`bands must be an array`);let T=w.length;i(l,`bands length`,T,1,4);let E=Array.from({length:T},(e,t)=>be(l,w[t],t,g));a(v,[`float32`],`${l} parameters`),n(l,`parameters`,v,9),e(l,o.output!=null,`output must contain labels, validity and status`);let D=f(o.output,[`labels`,`validity`,`status`,`refinement`]);e(l,D.status!=null,`output.status must contain one-row uint32 views`);let O=p(l,D.status,Q),{refinement:k,refinementOutput:A,refinementRasters:j,refinementStatusOutputs:M}=ye(l,o.refinement,D.refinement,y,g),N={...D,status:O,refinement:A},P={"output.labels":N.labels,"output.validity":N.validity},I=Object.fromEntries(Q.map(e=>[`output.status.${e}`,O[e]]));for(let[e,t]of Object.entries({...P,...I}))a(t,[`uint32`],`${l} ${e}`),n(l,e,t,e.startsWith(`output.status.`)?1:g);let L=Object.fromEntries([[`parameters`,v],...E.flatMap((e,t)=>[[`bands[${t}].storage.values`,e.storage.values],[`bands[${t}].validity`,e.validity]])]),z=k?{...L,"refinement.seeds":k.seeds,"refinement.weights":k.weights}:L,B={...P,...I,...j,...M};c(l,B,z),m(l,B,{separateDispatches:!0}),m(l,P,{strictAlignedBindings:!0}),m(l,I,{strictAlignedBindings:!0}),k&&(m(l,j,{strictAlignedBindings:!0}),m(l,M,{strictAlignedBindings:!0})),this.cellCount=g,this.seedCount=Math.ceil(d.width/_)*Math.ceil(d.height/_),this.estimatedCommandNodeCount=E.length+4+b*3+(y===4?1+4*C+h(g):0)+(k?F(k.maximumIterations):0),s(l,this.estimatedCommandNodeCount),this.views=[...Object.values(z),...Object.values(B)],this.props={grid:d,bands:E,seedSpacing:_,parameters:v,connectivity:y,maximumIterations:b,maximumConnectivityIterations:y===4?C:void 0,refinement:k,output:N}}getCommandNodes(n){let{id:i,props:a,cellCount:o,seedCount:s,views:c}=this;t(i,n,c),e(i,n.device.type===`webgpu`,`device must support WebGPU`);let l=a.refinement?o*a.refinement.classCount:0;C(n,i,c,{"packed feature raster":o*a.bands.length*4,"raster cell plane":o*4,"seed centers":s*6*4,"iteration state":16,"indirect gates":24,...a.connectivity===4?{"component state":12,"component gate":12}:{},...a.refinement?{"refinement seed or result plane":o*2*4,"refinement score or proposal plane":l*4,"refinement state":28,"refinement gate":24}:{}});let{limits:u}=n.device;r(i,`storage bindings per shader stage`,a.connectivity===4?7:6,u.maxStorageBuffersPerShaderStage),r(i,`centroid workgroup storage bytes`,z,u.maxComputeWorkgroupStorageSize);let d=(e,t=64)=>v(n,{id:i,operation:i,bindings:[],invocationCount:e,workgroupSize:t});return d(o),d(s*64),a.refinement&&(r(i,`refinement reduction workgroup storage bytes`,P,u.maxComputeWorkgroupStorageSize),d(l),d(o,256)),ge(n,i,_e,a,o,s)}};function ye(t,r,o,s,c){if(r===void 0)return e(t,o===void 0,`output.refinement requires refinement`),{};e(t,typeof r==`object`&&!!r,`refinement must be an object with seeds, weights and classCount`),e(t,s===4,`refinement requires connectivity 4`);let{seeds:l,weights:u,classCount:d,maximumIterations:m=32}=f(r,[`seeds`,`weights`,`classCount`,`maximumIterations`]);i(t,`refinement.classCount`,d,1,8),i(t,`refinement.maximumIterations`,m,0,64),a(l,[`uint32`],`${t} refinement.seeds`),n(t,`refinement.seeds`,l,c),a(u,[`float32x2`],`${t} refinement.weights`),n(t,`refinement.weights`,u,c),e(t,typeof o==`object`&&!!o,`output.refinement must be an object with classLabels, validity, diagnostics and status`);let h=f(o,[`classLabels`,`validity`,`diagnostics`,`status`]);e(t,h.status!==null&&typeof h.status==`object`,`output.refinement.status must be an object with one-row uint32 views`);let g=p(t,h.status,$,`output.refinement.status`),_={"output.refinement.classLabels":h.classLabels,"output.refinement.validity":h.validity,"output.refinement.diagnostics":h.diagnostics},v=Object.fromEntries($.map(e=>[`output.refinement.status.${e}`,g[e]]));for(let[e,r]of Object.entries({..._,...v}))a(r,[`uint32`],`${t} ${e}`),n(t,e,r,e.startsWith(`output.refinement.status.`)?1:c);return{refinement:{seeds:l,weights:u,classCount:d,maximumIterations:m},refinementOutput:{...h,status:g},refinementRasters:_,refinementStatusOutputs:v}}function be(t,r,i,o){let s=`bands[${i}]`;e(t,r!=null,`${s} must be a buffer-backed float32 band`);let c=f(r,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]),l=c.storage&&f(c.storage,[`kind`,`values`]);e(t,l?.kind===`buffer`,`${s}.storage.kind must be buffer`),e(t,c.format===`float32`,`${s}.format must be float32`),e(t,(c.scale??1)===1&&(c.offset??0)===0,`${s}.scale and offset must be identity (1 and 0)`),e(t,c.noDataValue===void 0,`${s}.noDataValue must be omitted; pack raw sentinels with noDataValues`);let{values:u}=l;return a(u,[`float32`],`${t} ${s}.storage.values`),n(t,`${s}.storage.values`,u,o),c.validity!==void 0&&(a(c.validity,[`uint32`],`${t} ${s}.validity`),n(t,`${s}.validity`,c.validity,o)),{id:c.id,format:`float32`,storage:{kind:`buffer`,values:u},validity:c.validity}}var xe=k({parameters:j,rebuildOn:[`seedSpacing`],buildCache:3,caption:`Raise compactness to favor regular tiles over the stripe boundary.`,createInputs({world:e}){return{columns:18,rows:18,features:Float32Array.from({length:324},(e,t)=>Number(t%18<3)),grid:O({width:18,height:18,cellSize:[e.width/18,e.height/18],origin:[0,e.height]})}},build(e,t,n){let r=e.upload(`features`,`float32`,t.features),i=e.allocate(`settings`,`float32`,9),a=e.allocate(`labels`,`uint32`,t.features.length),o=e.allocate(`validity`,`uint32`,t.features.length),s=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new ve({grid:t.grid,bands:[D(r.view,t.grid,{id:`features`})],seedSpacing:n.seedSpacing,parameters:i.view,connectivity:`none`,output:{labels:a.view,validity:o.view,status:{iterationCount:s(`iteration-count`),converged:s(`converged`),iterationLimitReached:s(`iteration-limit-reached`),complete:s(`complete`),approximation:s(`approximation`)}}})),{outputs:{features:r,labels:a},update:({compactness:e})=>i.write(B({compactness:e}))}},interaction:A(j,{kind:`pad`,hint:`adjust compactness`,x:`compactness`,decorate:(e,t,{world:n})=>({glyphs:[{shape:`line`,from:[t.x,0],to:[t.x,n.height]}]})}),draw:({inputs:e,outputs:t})=>[M(e,t.features,{context:!0,range:[0,1]}),M(e,t.labels,{ramp:`categorical`,alpha:.78})]});export{xe as default};