import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,N as n,_ as r,j as i,v as a,w as o,x as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as c,s as l}from"./spatial-context-DmS4L1rK.js";import{d as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./gpu-reduction-3lRYdrui.js";import{o as g,p as _}from"./wgsl-common-BKrfDSni.js";import{o as v,s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as b,i as x,s as S}from"./regression-row-tiles-DVPh92kO.js";import{t as C}from"./rounded-difference-wgsl-DgXXQtNj.js";import{n as w}from"./define-run-CmSjKmXo.js";import{s_ as T}from"./entry-preview-BpX85BBF.js";var E=`point-cloud-sinkhorn`,D=`GPUPointCloudSinkhorn`,ee=16384,te=1e3,O=2**-126,k=2**126,A=2**48,j=2**-63,M=16384,N=-10000000150474662e14;function ne(t,n=new Float32Array(4)){let r=t.epsilon,i=t.tolerance??1e-4;return s(E,`epsilon`,r,O,k),s(E,`tolerance`,i,O,2),e(E,n.length>=4,`destination must hold at least 4 float32 rows`),n[0]=r,n[1]=i,n[2]=Math.fround(1/Math.fround(r)),n[3]=0,n}var P=`
const VALIDITY: u32 = 0u;
const CONVERGED: u32 = 1u;
const ITERATION_COUNT: u32 = 2u;
const INVALID_COUNT: u32 = 3u;
`,F=`
const MASKED_LOG_MASS: f32 = ${N};
`,re=`
const MAXIMUM_COORDINATE: f32 = ${A}.0;

fn validCoordinate(bits: u32) -> bool {
  let magnitude = bits & 0x7fffffffu;
  return magnitude == 0u ||
    (magnitude >= 0x00800000u && magnitude <= bitcast<u32>(MAXIMUM_COORDINATE));
}
`,ie=`
${F}
// Give subnormal masses the same mantissa/exponent representation as normal ones. Decode by
// bits so mass normalization is independent of hardware flush-to-zero behavior on inputs.
fn decomposeMass(bits: u32) -> vec2<f32> {
  let exponent = bits >> 23u;
  let fraction = bits & 0x007fffffu;
  if (exponent == 0u) {
    let shift = countLeadingZeros(fraction) - 8u;
    let mantissa = bitcast<f32>(0x3f800000u | ((fraction << shift) & 0x007fffffu));
    return vec2<f32>(mantissa, -126.0 - f32(shift));
  }
  return vec2<f32>(bitcast<f32>(0x3f800000u | fraction), f32(exponent) - 127.0);
}

fn logMassRatio(bits: u32, maximumBits: u32) -> f32 {
  let massParts = decomposeMass(bits);
  let maximumParts = decomposeMass(maximumBits);
  return log(massParts.x / maximumParts.x) + (massParts.y - maximumParts.y) * 0.6931471805599453;
}
`,ae=F,oe=`
${_}
const MINIMUM_NORMAL: f32 = ${O};
const MAXIMUM_EPSILON: f32 = ${k};

fn validParameters(epsilon: f32, tolerance: f32, inverseEpsilon: f32, roundingMask: u32) -> bool {
  if (!isFiniteValue(epsilon) || epsilon < MINIMUM_NORMAL || epsilon > MAXIMUM_EPSILON ||
      !isFiniteValue(tolerance) || tolerance < MINIMUM_NORMAL || tolerance > 2.0 ||
      !isFiniteValue(inverseEpsilon) || inverseEpsilon < MINIMUM_NORMAL ||
      inverseEpsilon > MAXIMUM_EPSILON || roundingMask != 0u) {
    return false;
  }
  // Check exponents before multiplying to reject malformed reciprocal slots without overflow.
  let exponentSum = (bitcast<u32>(epsilon) >> 23u) + (bitcast<u32>(inverseEpsilon) >> 23u);
  return exponentSum >= 252u && exponentSum <= 254u &&
    abs(epsilon * inverseEpsilon - 1.0) <= 0.00000024;
}
`,se=`
const EMPTY_LOG_COST: f32 = ${N};
`,ce=`
const LOG_MINIMUM_NORMAL_COST: f32 = ${Math.log(O)};
// Last float32 below log(max finite float32), so exp's input stays in a finite output range.
const LOG_MAXIMUM_FINITE_COST: f32 = 88.72283172607421875;
`,I=`
const PARTIAL_STRIDE: u32 = 4u;
${se}

fn mergeLogCosts(first: f32, second: f32) -> f32 {
  if (first == EMPTY_LOG_COST) { return second; }
  if (second == EMPTY_LOG_COST) { return first; }
  let largest = max(first, second);
  return largest + log(1.0 + exp(min(first, second) - largest));
}

fn mergeSummaries(first: vec4<f32>, second: vec4<f32>) -> vec4<f32> {
  let badPair = max(first.w, second.w);
  if (first.y == 0.0) {
    return vec4<f32>(second.xyz, badPair);
  }
  if (second.y == 0.0) {
    return vec4<f32>(first.xyz, badPair);
  }
  let largest = max(first.x, second.x);
  let shiftedMass = first.y * exp(first.x - largest) + second.y * exp(second.x - largest);
  return vec4<f32>(largest, shiftedMass, mergeLogCosts(first.z, second.z), badPair);
}
`,le=`
override PARTITION_COUNT: u32;
override TILES_PER_PARTITION: u32;
override OPPOSITE_COUNT: u32;
override MEASURE_COUPLING: u32;
override MEASURE_COST: u32;

const TILE_SIZE: u32 = 64u;
const MINIMUM_DISPLACEMENT: f32 = ${j};
const MAXIMUM_SCALED_COST: f32 = ${M}.0;
const INVERSE_MAXIMUM_SCALED_COST: f32 = ${1/M};
const MINIMUM_NORMAL_COST: f32 = ${O};
${F}
${I}
${C}

var<workgroup> summaries: array<vec4<f32>, TILE_SIZE>;

fn getCouplingExponent(own: f32, other: f32, scaledCost: f32, roundingMask: u32) -> f32 {
  // Cancel the larger potential against the larger opposing term before adding the small terms.
  // The ordering is symmetric in the two potentials, so both marginal passes see the same score.
  let larger = max(own, other);
  let smaller = min(own, other);
  if (-smaller > scaledCost) {
    let remaining = getRoundedDifference(larger, -smaller, roundingMask);
    return getRoundedDifference(remaining, scaledCost, roundingMask);
  }
  let remaining = getRoundedDifference(larger, scaledCost, roundingMask);
  return getRoundedDifference(remaining, -smaller, roundingMask);
}
`,ue=`
  // All lanes execute the barriers, including the masked tail lanes of a tile.
  if (workgroupIndex >= INVOCATION_COUNT / TILE_SIZE) { return; }
  let row = workgroupIndex / PARTITION_COUNT;
  let partitionIndex = workgroupIndex % PARTITION_COUNT;
  let lane = localInvocationIndex;
  var summary = vec4<f32>(0.0, 0.0, EMPTY_LOG_COST, 0.0);

  let queryLogMass = ownLogMass[ownLogMassOffset + row];
  if (queryLogMass != MASKED_LOG_MASS) {
    let queryOffset = ownPositionsOffset + 2u * row;
    let query = vec2<f32>(ownPositions[queryOffset], ownPositions[queryOffset + 1u]);
    let epsilon = parameters[parametersOffset];
    let inverseEpsilon = parameters[parametersOffset + 2u];
    let roundingMask = bitcast<u32>(parameters[parametersOffset + 3u]);
    let queryPotential = ownPotential[ownPotentialOffset + row];
    for (var tile = 0u; tile < TILES_PER_PARTITION; tile++) {
      let oppositeRow = (tile * PARTITION_COUNT + partitionIndex) * TILE_SIZE + lane;
      if (oppositeRow < OPPOSITE_COUNT) {
        let logMass = otherLogMass[otherLogMassOffset + oppositeRow];
        if (logMass != MASKED_LOG_MASS) {
          let pointOffset = otherPositionsOffset + 2u * oppositeRow;
          let point = vec2<f32>(otherPositions[pointOffset], otherPositions[pointOffset + 1u]);
          let differenceX = getRoundedDifference(query.x, point.x, roundingMask);
          let differenceY = getRoundedDifference(query.y, point.y, roundingMask);
          // Compare the inputs too: the subtraction itself can flush a subnormal difference.
          if ((query.x != point.x && abs(differenceX) < MINIMUM_DISPLACEMENT) ||
              (query.y != point.y && abs(differenceY) < MINIMUM_DISPLACEMENT)) {
            summary.w = 1.0;
            continue;
          }
          let squareX = getRoundedDifference(differenceX * differenceX, 0.0, roundingMask);
          let squareY = getRoundedDifference(differenceY * differenceY, 0.0, roundingMask);
          let cost = getRoundedDifference(squareX, -squareY, roundingMask);
          // Check before multiplying by the reciprocal to avoid overflow on out-of-range pairs.
          if (cost * INVERSE_MAXIMUM_SCALED_COST > epsilon) {
            summary.w = 1.0;
            continue;
          }
          let roundedCost = getRoundedDifference(cost * inverseEpsilon, 0.0, roundingMask);
          if (roundedCost > MAXIMUM_SCALED_COST) {
            summary.w = 1.0;
            continue;
          }
          let scaledCost = select(0.0, roundedCost, roundedCost >= MINIMUM_NORMAL_COST);
          let potential = otherPotential[otherPotentialOffset + oppositeRow];
          var score = logMass + getRoundedDifference(potential, scaledCost, roundingMask);
          if (MEASURE_COUPLING != 0u) {
            let exponent = getCouplingExponent(queryPotential, potential, scaledCost, roundingMask);
            let logMassProduct = getRoundedDifference(queryLogMass, -logMass, roundingMask);
            score = getRoundedDifference(logMassProduct, -exponent, roundingMask);
          }
          var logCost = EMPTY_LOG_COST;
          if (MEASURE_COST != 0u && cost > 0.0) {
            logCost = score + log(cost);
          }
          summary = mergeSummaries(summary, vec4<f32>(score, 1.0, logCost, 0.0));
        }
      }
    }
  }

  summaries[lane] = summary;
  workgroupBarrier();
  for (var stride = TILE_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      summaries[lane] = mergeSummaries(summaries[lane], summaries[lane + stride]);
    }
    workgroupBarrier();
  }

  if (lane == 0u) {
    let result = summaries[0];
    let destination = partialsOffset + workgroupIndex * PARTIAL_STRIDE;
    partials[destination] = result.x;
    partials[destination + 1u] = result.y;
    partials[destination + 2u] = result.z;
    partials[destination + 3u] = result.w;
  }
`,L=`
override PARTITION_COUNT: u32;
${F}
${I}

fn mergePartitions(row: u32) -> vec4<f32> {
  var summary = vec4<f32>(0.0, 0.0, EMPTY_LOG_COST, 0.0);
  for (var partitionIndex = 0u; partitionIndex < PARTITION_COUNT; partitionIndex++) {
    let base = partialsOffset + (row * PARTITION_COUNT + partitionIndex) * PARTIAL_STRIDE;
    let value = vec4<f32>(partials[base], partials[base + 1u], partials[base + 2u], partials[base + 3u]);
    summary = mergeSummaries(summary, value);
  }
  return summary;
}
`,de=L,fe=`
  let summary = mergePartitions(index);
  var nextPotential = 0.0;
  if (summary.y > 0.0) {
    nextPotential = -(summary.x + log(summary.y));
  }
  ownPotential[ownPotentialOffset + index] = nextPotential;
`,pe=`
  let summary = mergePartitions(index);
  let logMass = ownLogMass[ownLogMassOffset + index];
  var marginal = 0.0;
  var error = 0.0;
  if (logMass != MASKED_LOG_MASS) {
    if (summary.y > 0.0) {
      marginal = exp(summary.x + log(summary.y));
    }
    error = abs(marginal - exp(logMass));
  }
  targetMarginal[targetMarginalOffset + index] = marginal;
  targetError[targetErrorOffset + index] = error;
`,me=`
${L}
${_}
const ROW_DIAGNOSTIC_STRIDE: u32 = 2u;
`,he=`
  let summary = mergePartitions(index);
  let logMass = ownLogMass[ownLogMassOffset + index];
  var marginal = 0.0;
  var error = 0.0;
  var badRow = summary.w;
  if (logMass != MASKED_LOG_MASS) {
    let desiredMass = exp(logMass);
    if (summary.y > 0.0) {
      marginal = exp(summary.x + log(summary.y));
      if (!isFiniteValue(summary.z)) {
        badRow = 1.0;
      }
    } else {
      badRow = 1.0;
    }
    error = abs(marginal - desiredMass);
  }
  sourceMarginal[sourceMarginalOffset + index] = marginal;
  rowLogCosts[rowLogCostsOffset + index] = summary.z;
  let destination = rowDiagnosticsOffset + index * ROW_DIAGNOSTIC_STRIDE;
  rowDiagnostics[destination] = error;
  rowDiagnostics[destination + 1u] = badRow;
`;function R(e,t,n=`f32`){return{name:e,view:t,type:n,access:`read`}}function z(e,t,n=`f32`){return{name:e,view:t,type:n,access:`read_write`}}function ge(e,t){let n=Math.ceil(t/64),r=Math.min(n,16);return{partitionCount:r,tilesPerPartition:Math.ceil(n/r),workgroupCount:e*r}}function B(e,n,r,i){let{sourcePositions:a,targetPositions:o,sourceMass:s,targetMass:c,parameters:l,output:d}=r,{status:f,...m}=d;p(e,n,{sourcePositions:a,targetPositions:o,sourceMass:s,targetMass:c,parameters:l,...Object.fromEntries(Object.entries(m).map(([e,t])=>[`output.${e}`,t])),...Object.fromEntries(Object.entries(f).map(([e,t])=>[`output.status.${e}`,t]))});let C=a.length,w=o.length,T=ge(C,w),E=ge(w,C),ee=T.workgroupCount*64,te=E.workgroupCount*64,O=Math.max(T.workgroupCount,E.workgroupCount)*4,k=C*2,A=Math.max(C,w),j=x(A),M=j.tileCount*3,[N,ne]=S(j,3),F=[[ee,64],[C],[te,64],[w],N,ne];for(let[r,i]of Object.entries({partials:O,sourceMassScratch:C,targetMassScratch:w,rowDiagnostics:k,rowLogCosts:C,diagnosticPartials:M,diagnostics:3,state:4,dispatch:3*F.length}))t(e.device,n,r,i*4,`reduce sourcePositions.length or targetPositions.length`);let I=[],L=(t,r)=>u(e,`${n}-${t}`,`float32`,r),B=(t,r)=>u(e,`${n}-${t}`,`uint32`,r),V=v(e,{id:`${n}-dispatch`,operation:D,shapes:F}),H=(t,r)=>I.push(y(e,{id:`${n}-${t}`,operation:D,...r})),U=(t,r,i)=>{let a=r.length,o=B(`${t}-mass-bits`,a),s=B(`${t}-invalid-rows`,a),c=B(`${t}-maximum-mass-bits`,1),l=B(`${t}-invalid-count`,1),u=L(`${t}-relative-logs`,a),d=L(`${t}-relative-mass`,a),f=L(`${t}-relative-total`,1),p=L(`${t}-log-mass`,a),m=L(`${t}-potential`,a);return H(`${t}-validate`,{variant:`validate-rows`,invocationCount:a,bindings:[R(`positions`,r,`u32`),R(`inputMass`,i,`u32`),z(`massBits`,o,`u32`),z(`invalidRows`,s,`u32`)],declarations:re,body:`
  let bits = inputMass[inputMassOffset + index];
  let magnitude = bits & 0x7fffffffu;
  var valid = magnitude == 0u;
  if (bits == magnitude && magnitude != 0u && magnitude < 0x7f800000u) {
    let positionOffset = positionsOffset + 2u * index;
    valid = validCoordinate(positions[positionOffset]) && validCoordinate(positions[positionOffset + 1u]);
  }
  massBits[massBitsOffset + index] = select(0u, magnitude, valid);
  invalidRows[invalidRowsOffset + index] = select(1u, 0u, valid);`}),I.push(...new h({id:`${n}-${t}-maximum`,input:o,output:c,operation:`max`}).getCommandNodes(e),...new h({id:`${n}-${t}-invalid`,input:s,output:l,operation:`sum`}).getCommandNodes(e)),H(`${t}-scale`,{variant:`scale-masses`,invocationCount:a,bindings:[R(`massBits`,o,`u32`),R(`maximumBits`,c,`u32`),z(`relativeLogs`,u),z(`relativeMass`,d)],declarations:ie,body:`
  let bits = massBits[massBitsOffset + index];
  var relativeLog = MASKED_LOG_MASS;
  var massRatio = 0.0;
  if (bits != 0u) {
    relativeLog = logMassRatio(bits, maximumBits[maximumBitsOffset]);
    massRatio = exp(relativeLog);
  }
  relativeLogs[relativeLogsOffset + index] = relativeLog;
  relativeMass[relativeMassOffset + index] = massRatio;`}),I.push(...new h({id:`${n}-${t}-total`,input:d,output:f,operation:`sum`}).getCommandNodes(e)),H(`${t}-normalize`,{variant:`normalize-masses`,invocationCount:a,bindings:[R(`relativeLogs`,u),R(`relativeTotal`,f),z(`logMass`,p),z(`potential`,m)],declarations:ae,body:`
  var value = relativeLogs[relativeLogsOffset + index];
  if (value != MASKED_LOG_MASS) {
    value -= log(relativeTotal[relativeTotalOffset]);
  }
  logMass[logMassOffset + index] = value;
  potential[potentialOffset + index] = 0.0;`}),{positions:r,maximum:c,invalidCount:l,logMass:p,potential:m}},W=U(`source`,a,s),G=U(`target`,o,c),K=B(`state`,4),q=L(`partials`,O),J=L(`row-diagnostics`,k),Y=L(`diagnostic-partials`,M),X=L(`diagnostics`,3),_e=L(`source-marginal`,C),ve=L(`target-marginal`,w),ye=L(`target-error`,w),Z=L(`row-log-costs`,C);H(`initialize`,{invocationCount:1,bindings:[R(`sourceMaximum`,W.maximum,`u32`),R(`targetMaximum`,G.maximum,`u32`),R(`sourceInvalid`,W.invalidCount,`u32`),R(`targetInvalid`,G.invalidCount,`u32`),R(`parameters`,l),z(`state`,K,`u32`),V.binding],declarations:P+oe,body:`
  let invalidCount = sourceInvalid[sourceInvalidOffset] + targetInvalid[targetInvalidOffset];
  let valid = invalidCount == 0u && sourceMaximum[sourceMaximumOffset] != 0u &&
    targetMaximum[targetMaximumOffset] != 0u &&
    validParameters(
      parameters[parametersOffset], parameters[parametersOffset + 1u],
      parameters[parametersOffset + 2u], bitcast<u32>(parameters[parametersOffset + 3u])
    );
  state[stateOffset + VALIDITY] = select(0u, 1u, valid);
  state[stateOffset + INVALID_COUNT] = invalidCount;
  state[stateOffset + ITERATION_COUNT] = 0u;
  state[stateOffset + CONVERGED] = 0u;
  if (valid) {
    ${V.armWGSL}
  } else {
    ${V.disarmWGSL}
  }`});let Q=(e,t,n,r,i,a,o)=>{let s=o===`measure-source`;H(`${e}-tiles`,{variant:`log-sum-exp-tiles`,invocationCount:r.workgroupCount*64,workgroupSize:64,guardIndex:!1,...V.getGate(i),bindings:[R(`ownPositions`,t.positions),R(`otherPositions`,n.positions),R(`ownLogMass`,t.logMass),R(`otherLogMass`,n.logMass),R(`ownPotential`,t.potential),R(`otherPotential`,n.potential),R(`parameters`,l),z(`partials`,q)],constants:{PARTITION_COUNT:r.partitionCount,TILES_PER_PARTITION:r.tilesPerPartition,OPPOSITE_COUNT:n.positions.length,MEASURE_COUPLING:Number(o!==`update`),MEASURE_COST:Number(s)},declarations:le,body:ue});let c=[R(`partials`,q)],u=de,d=fe;switch(o){case`update`:c.push(z(`ownPotential`,t.potential));break;case`measure-target`:c.push(R(`ownLogMass`,t.logMass),z(`targetMarginal`,ve),z(`targetError`,ye)),d=pe;break;case`measure-source`:c.push(R(`ownLogMass`,t.logMass),z(`sourceMarginal`,_e),z(`rowLogCosts`,Z),z(`rowDiagnostics`,J)),u=me,d=he}H(`${e}-merge`,{variant:o,invocationCount:t.positions.length,...V.getGate(a),constants:{PARTITION_COUNT:r.partitionCount},bindings:c,declarations:u,body:d})};for(let t=0;t<i;t++){let r=`iteration-${t}`;Q(`${r}-rows`,W,G,T,0,1,`update`),Q(`${r}-columns`,G,W,E,2,3,`update`),Q(`${r}-measure-source`,W,G,T,0,1,`measure-source`),Q(`${r}-measure-target`,G,W,E,2,3,`measure-target`),I.push(...b(e,{id:`${n}-${r}-diagnostics`,operation:D,variant:`diagnostics`,rowCount:A,layout:j,sumCount:3,bindings:[R(`rowDiagnostics`,J),R(`targetError`,ye)],declarations:`
const SOURCE_COUNT: u32 = ${C}u;
const TARGET_COUNT: u32 = ${w}u;
const ROW_DIAGNOSTIC_STRIDE: u32 = 2u;
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (row < SOURCE_COUNT) {
    let base = rowDiagnosticsOffset + row * ROW_DIAGNOSTIC_STRIDE;
    (*terms)[0] += rowDiagnostics[base];
    (*terms)[1] += rowDiagnostics[base + 1u];
  }
  if (row < TARGET_COUNT) {
    (*terms)[2] += targetError[targetErrorOffset + row];
  }
}`,partial:Y,output:X,tileGate:V.getGate(4),mergeGate:V.getGate(5)})),H(`${r}-check`,{variant:`check-convergence`,invocationCount:1,bindings:[R(`parameters`,l),R(`diagnostics`,X),z(`state`,K,`u32`),V.binding],declarations:P+_,body:`
  if (state[stateOffset + VALIDITY] == 0u || state[stateOffset + CONVERGED] != 0u) {
    return;
  }
  state[stateOffset + ITERATION_COUNT] += 1u;
  let sourceError = diagnostics[diagnosticsOffset];
  let badRows = diagnostics[diagnosticsOffset + 1u];
  let targetError = diagnostics[diagnosticsOffset + 2u];
  if (badRows != 0.0 || !isFiniteValue(sourceError) || !isFiniteValue(targetError)) {
    state[stateOffset + VALIDITY] = 0u;
    ${V.disarmWGSL}
  } else if (max(sourceError, targetError) <= parameters[parametersOffset + 1u]) {
    state[stateOffset + CONVERGED] = 1u;
    ${V.disarmWGSL}
  }`})}let $=L(`maximum-log-cost`,1),be=L(`shifted-cost-sum`,1),xe=L(`final-cost`,1);I.push(...new h({id:`${n}-find-maximum-log-cost`,input:Z,output:$,operation:`max`}).getCommandNodes(e),...b(e,{id:`${n}-sum-shifted-costs`,operation:D,variant:`sum-shifted-costs`,rowCount:C,layout:x(C),sumCount:1,bindings:[R(`state`,K,`u32`),R(`rowLogCosts`,Z),R(`maximumLogCost`,$)],declarations:`
${P}
${se}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (state[stateOffset + VALIDITY] != 0u) {
    let logCost = rowLogCosts[rowLogCostsOffset + row];
    if (logCost != EMPTY_LOG_COST) {
      (*terms)[0] += exp(logCost - maximumLogCost[maximumLogCostOffset]);
    }
  }
}`,partial:Y,output:be})),H(`finalize-cost`,{invocationCount:1,bindings:[z(`state`,K,`u32`),R(`maximumLogCost`,$),R(`shiftedCostSum`,be),z(`finalCost`,xe)],declarations:P+ce+_,body:`
  finalCost[finalCostOffset] = 0.0;
  if (state[stateOffset + VALIDITY] == 0u || shiftedCostSum[shiftedCostSumOffset] == 0.0) {
    return;
  }
  let logCost = maximumLogCost[maximumLogCostOffset] + log(shiftedCostSum[shiftedCostSumOffset]);
  if (!isFiniteValue(logCost) || logCost > LOG_MAXIMUM_FINITE_COST) {
    state[stateOffset + VALIDITY] = 0u;
    state[stateOffset + CONVERGED] = 0u;
    return;
  }
  if (logCost >= LOG_MINIMUM_NORMAL_COST) {
    var cost = 0.0;
    if (logCost < LOG_MINIMUM_NORMAL_COST + 1.0) {
      // The rounded log of the smallest normal can exponentiate to a subnormal.
      // Exponentiate the offset from that threshold and apply the power of two separately.
      cost = ldexp(max(1.0, exp(logCost - LOG_MINIMUM_NORMAL_COST)), -126);
    } else {
      cost = exp(logCost);
    }
    if (!isFiniteValue(cost)) {
      state[stateOffset + VALIDITY] = 0u;
      state[stateOffset + CONVERGED] = 0u;
      return;
    }
    finalCost[finalCostOffset] = cost;
  }`});for(let e of[`source`,`target`]){let t=e===`source`,n=t?W:G;H(`publish-${e}`,{variant:`publish-${e}`,invocationCount:n.positions.length,bindings:[R(`state`,K,`u32`),R(`logMass`,n.logMass),R(`potential`,n.potential),R(`marginal`,t?_e:ve),z(`outputLogMass`,d[`${e}LogMass`]),z(`outputPotential`,d[`${e}Potential`]),z(`outputMarginal`,d[`${e}Marginal`])],declarations:P+g,body:`
  let valid = state[stateOffset + VALIDITY];
  var rowLogMass = getQuietNaN(valid);
  var rowPotential = rowLogMass;
  var rowMarginal = rowLogMass;
  if (valid != 0u) {
    rowLogMass = logMass[logMassOffset + index];
    rowPotential = potential[potentialOffset + index];
    rowMarginal = marginal[marginalOffset + index];
  }
  outputLogMass[outputLogMassOffset + index] = rowLogMass;
  outputPotential[outputPotentialOffset + index] = rowPotential;
  outputMarginal[outputMarginalOffset + index] = rowMarginal;`})}return H(`publish-values`,{invocationCount:1,bindings:[R(`state`,K,`u32`),R(`diagnostics`,X),R(`finalCost`,xe),z(`validity`,d.validity,`u32`),z(`marginalError`,d.marginalError),z(`transportCost`,d.transportCost)],declarations:P+g,body:`
  let valid = state[stateOffset + VALIDITY];
  validity[validityOffset] = valid;
  var error = getQuietNaN(valid);
  var cost = error;
  if (valid != 0u) {
    error = max(diagnostics[diagnosticsOffset], diagnostics[diagnosticsOffset + 2u]);
    cost = finalCost[finalCostOffset];
  }
  marginalError[marginalErrorOffset] = error;
  transportCost[transportCostOffset] = cost;`}),H(`publish-status`,{invocationCount:1,bindings:[R(`state`,K,`u32`),z(`converged`,f.converged,`u32`),z(`iterationCount`,f.iterationCount,`u32`),z(`iterationLimitReached`,f.iterationLimitReached,`u32`),z(`invalidCount`,f.invalidCount,`u32`)],declarations:P,body:`
  let valid = state[stateOffset + VALIDITY];
  let solved = state[stateOffset + CONVERGED];
  converged[convergedOffset] = solved;
  iterationCount[iterationCountOffset] = state[stateOffset + ITERATION_COUNT];
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, valid != 0u && solved == 0u);
  invalidCount[invalidCountOffset] = state[stateOffset + INVALID_COUNT];`}),I}var V=[`sourceLogMass`,`sourcePotential`,`sourceMarginal`],H=[`targetLogMass`,`targetPotential`,`targetMarginal`],U=[`converged`,`iterationCount`,`iterationLimitReached`,`invalidCount`],W=class{id;props;output;spatialContext;maximumIterations;estimatedCommandNodeCount;constructor(t){let s=d(t,[`id`,`spatialContext`,`sourcePositions`,`targetPositions`,`sourceMass`,`targetMass`,`parameters`,`maximumIterations`,`output`]),u=s.id??`point-cloud-sinkhorn`,p={id:u,contributor:D};e(u,typeof s.output==`object`&&s.output!==null,`output must provide caller-owned coupling and diagnostic views`);let h=d(s.output,[...V,...H,`transportCost`,`marginalError`,`validity`,`status`]);e(u,typeof h.status==`object`&&h.status!==null,`output.status must provide the four named uint32 destinations`);let g=f(u,h.status,U);for(let t of U){let r=`output.status.${t}`,a=g[t];e(u,a!==void 0,`${r} must provide one packed uint32 row`),i(a,[`uint32`],p,r),n(u,r,a,1)}this.id=u,this.output=Object.freeze({...h,status:g}),this.spatialContext=c(`${u} spatialContext (native planar distance)`,s.spatialContext,{...l,metrics:[`native`],measure:`distance`}),this.props=Object.freeze({...s,spatialContext:this.spatialContext,output:this.output}),this.maximumIterations=s.maximumIterations??100,r(u,`maximumIterations`,this.maximumIterations,1,te);let _={sourcePositions:s.sourcePositions,targetPositions:s.targetPositions,sourceMass:s.sourceMass,targetMass:s.targetMass,parameters:s.parameters};for(let e of[`source`,`target`]){let t=`${e}Positions`,a=_[t];i(a,[`float32x2`],p,t),r(u,`${t}.length`,a.length,1,ee);let o=`${e}Mass`;i(_[o],[`float32`],p,o),n(u,o,_[o],a.length);let s=e===`source`?V:H;for(let e of s){let t=`output.${e}`;i(this.output[e],[`float32`],p,t),n(u,t,this.output[e],a.length)}}i(_.parameters,[`float32`],p,`parameters`),e(u,_.parameters.length>=4,`parameters must hold at least 4 float32 rows`);for(let e of[`transportCost`,`marginalError`])i(this.output[e],[`float32`],p,`output.${e}`),n(u,`output.${e}`,this.output[e],1);i(this.output.validity,[`uint32`],p,`output.validity`),n(u,`output.validity`,this.output.validity,1);let v={"output.sourceLogMass":this.output.sourceLogMass,"output.sourcePotential":this.output.sourcePotential,"output.sourceMarginal":this.output.sourceMarginal,"output.targetLogMass":this.output.targetLogMass,"output.targetPotential":this.output.targetPotential,"output.targetMarginal":this.output.targetMarginal,"output.transportCost":this.output.transportCost,"output.marginalError":this.output.marginalError,"output.validity":this.output.validity,"output.status.converged":g.converged,"output.status.iterationCount":g.iterationCount,"output.status.iterationLimitReached":g.iterationLimitReached,"output.status.invalidCount":g.invalidCount};m(u,v,{strictAlignedBindings:!0}),o(u,v,_),this.estimatedCommandNodeCount=42+11*this.maximumIterations,a(u,this.estimatedCommandNodeCount)}getCommandNodes(e){return B(e,this.id,this.props,this.maximumIterations)}},G=[.62,.45],K=Float32Array.of(2,2),q=Float32Array.of(3,3,2),J=K.length,Y=q.length,X=w({parameters:T,caption:`Links show how much mass moves between two synthetic clouds. Dot sizes show the two marginals. Drag the middle target dot to change the coupling.`,createInputs:({world:e})=>({sourcePositions:Float32Array.of(.15*e.width,.76,.29*e.width,.25),targetPositions:Float32Array.of(.75*e.width,.79,.83*e.width,.26,G[0]*e.width,1-G[1])}),build(e,t,n){let r=e.upload(`source-positions`,`float32x2`,t.sourcePositions),i=e.upload(`target-positions`,`float32x2`,t.targetPositions),a=e.allocate(`parameters`,`float32`,4),o=e.allocate(`source-log-mass`,`float32`,J),s=e.allocate(`target-log-mass`,`float32`,Y),c=e.allocate(`source-potential`,`float32`,J),l=e.allocate(`target-potential`,`float32`,Y),u=e.allocate(`source-marginal`,`float32`,J),d=e.allocate(`target-marginal`,`float32`,Y),f=e.allocate(`transport-cost`,`float32`,1),p=e.allocate(`marginal-error`,`float32`,1),m=e.allocate(`iteration-count`,`uint32`,1);return e.graph.add(new W({sourcePositions:r.view,targetPositions:i.view,sourceMass:e.upload(`source-mass`,`float32`,K).view,targetMass:e.upload(`target-mass`,`float32`,q).view,parameters:a.view,maximumIterations:n.maximumIterations,output:{sourceLogMass:o.view,targetLogMass:s.view,sourcePotential:c.view,targetPotential:l.view,sourceMarginal:u.view,targetMarginal:d.view,transportCost:f.view,marginalError:p.view,validity:e.allocate(`validity`,`uint32`,1).view,status:{converged:e.allocate(`converged`,`uint32`,1).view,iterationCount:m.view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view}}})),{outputs:{sourcePositions:r,targetPositions:i,parameterBuffer:a,sourceLogMass:o,targetLogMass:s,sourcePotential:c,targetPotential:l,sourceMarginal:u,targetMarginal:d,transportCost:f,marginalError:p,iterationCount:m},update(e){i.write(t.targetPositions),a.write(ne({epsilon:e.epsilon}))}}},rebuildOn:[`maximumIterations`],async afterRun({outputs:e,read:t,upload:n}){let r=async e=>{let n=e.length*(e.format===`float32x2`?2:1),r=await t(e,0,n*4);return new Float32Array(r.buffer,r.byteOffset,n)},[i,a,o,s,c,l,u]=await Promise.all([r(e.sourcePositions),r(e.targetPositions),r(e.parameterBuffer),r(e.sourceLogMass),r(e.targetLogMass),r(e.sourcePotential),r(e.targetPotential)]),d=new Float32Array(J*Y*4),f=new Float32Array(J*Y),p=Math.fround;for(let e=0;e<J;e++)for(let t=0;t<Y;t++){let n=e*Y+t,r=i[e*2],m=i[e*2+1],h=a[t*2],g=a[t*2+1];d.set([r,m,h,g],n*4);let _=p(r-h),v=p(m-g),y=p(p(p(_**2)+p(v**2))*o[2]),b=y>=2**-126?y:0,x=Math.max(l[e],u[t]),S=Math.min(l[e],u[t]),C=-S>b?p(p(x+S)-b):p(p(x-b)+S);f[n]=Math.exp(p(p(s[e]+c[t])+C))}return{segments:n(`coupling-links`,`float32x4`,d),masses:n(`coupling-mass`,`float32`,f)}},interaction:{kind:`drag`,hint:`move the target`,rest:G,resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let a=Math.fround(Math.max(.08,Math.min(.92,e.unitX))*r.width),o=Math.fround(1-Math.max(.1,Math.min(.76,e.unitY))),s=t.targetPositions[4]!==a||t.targetPositions[5]!==o;t.targetPositions[4]=a,t.targetPositions[5]=o;let c=i(n.transportCost)?.[0],l=i(n.marginalError)?.[0],u=i(n.iterationCount)?.[0];return{rerun:s,glyphs:[{shape:`ring`,at:[a,o],radius:.034}],readout:`cost ${c?.toFixed(3)??`…`} · L1 ${l?.toExponential(1)??`…`} · ${u??`…`} sweeps`}}},draw:({outputs:e,extra:t})=>[{layer:`dots`,context:!0,positions:e.sourcePositions,radius:5},{layer:`dots`,context:!0,positions:e.targetPositions,radius:5},...t?[{layer:`lines`,segments:t.segments,segmentValues:t.masses,range:[0,.375],radius:3,fade:!0}]:[],{layer:`dots`,positions:e.sourcePositions,values:e.sourceMarginal,range:[0,.75],radius:8,sizeByValue:!0},{layer:`dots`,positions:e.targetPositions,values:e.targetMarginal,range:[0,.75],radius:8,sizeByValue:!0}]});export{X as default};