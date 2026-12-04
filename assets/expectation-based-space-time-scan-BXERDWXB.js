import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as n}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as r,d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{C as o,D as s,N as c,_ as l,j as u,v as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as m}from"./statistics-kernel-node-DbH0yRV-.js";import{t as h}from"./wgsl-poisson-observed-term-Q2vh0R0m.js";import{a as g,b as ee,v as _}from"./spatial-context-DmS4L1rK.js";import{t as v}from"./philox-random-CF1QEW4n.js";import{t as y}from"./permutation-random-DeOcgHca.js";import{t as b}from"./separation-wgsl-RXvOl1pe.js";import{i as x,n as S,r as C,t as w}from"./scan-statistic-nearest-index-DU37LLIq.js";import{n as T}from"./uint64-wgsl-j3I60ZlC.js";import{n as E}from"./define-run-CmSjKmXo.js";import{a as D}from"./pointer-overlay-BrluZLp7.js";import{o as O,r as k}from"./events-DmGgYvpl.js";import{n as A}from"./time-window-ayU0wpq1.js";import{n as j,t as te}from"./panel-BovyVgLI.js";import{vi as M}from"./entry-preview-BpX85BBF.js";var N=`${T}
struct ScanRatioParts { significand: u32, exponent: i32 }
fn getScanRatioParts(value: f32) -> ScanRatioParts {
  let bits = bitcast<u32>(value);
  let exponent = i32((bits >> 23u) & 255u);
  let fraction = bits & 0x7fffffu;
  if (exponent != 0i) { return ScanRatioParts(fraction | 0x800000u, exponent); }
  let shift = countLeadingZeros(fraction) - 8u;
  return ScanRatioParts(fraction << shift, 1i - i32(shift));
}
fn compareScanRatios(leftCases: f32, leftBaseline: f32, rightCases: f32, rightBaseline: f32) -> i32 {
  let leftValid = leftBaseline > 0.0;
  let rightValid = rightBaseline > 0.0;
  if (leftValid != rightValid) { return select(-1i, 1i, leftValid); }
  if (!leftValid) { return 0i; }
  if (leftCases == 0.0 || rightCases == 0.0) {
    if (leftCases == rightCases) { return 0i; }
    return select(-1i, 1i, leftCases > rightCases);
  }
  let leftCount = getScanRatioParts(leftCases);
  let rightCount = getScanRatioParts(rightCases);
  let leftWeight = getScanRatioParts(leftBaseline);
  let rightWeight = getScanRatioParts(rightBaseline);
  // Cross-products contain at most 48 significant bits. Their exponent difference decides
  // the order beyond one bit; otherwise align exactly in uint64 (at most 49 bits).
  let difference = leftCount.exponent + rightWeight.exponent - rightCount.exponent - leftWeight.exponent;
  if (difference > 1i) { return 1i; }
  if (difference < -1i) { return -1i; }
  var left = multiplyUint32Wide(leftCount.significand, rightWeight.significand);
  var right = multiplyUint32Wide(rightCount.significand, leftWeight.significand);
  if (difference > 0i) { left = shiftLeftUint64(left, 1u); }
  if (difference < 0i) { right = shiftLeftUint64(right, 1u); }
  return compareUint64(left, right);
}`,ne=`
// Uniform in the open interval (0, 1): the shared 23-bit form of PHILOX_WGSL, which cannot
// return 0 or 1. (The 24-bit form (word >> 8) + 0.5 rounds to exactly 1.0 for the largest word:
// 16777215.5 is not an f32. A draw of 1.0 gave the PTRS step a zero headroom to divide by.)
fn drawPhiloxUniform(stream: ptr<function, PhiloxStream>) -> f32 {
  return philoxOpenUnitFloat(nextPhiloxUint32(stream));
}
fn getLogFactorial(value: f32) -> f32 {
  // Stirling series of ln(value!): exact to f32 for value >= 10; smaller values are summed directly.
  if (value < 10.0) {
    var total = 0.0;
    var term = 2.0;
    loop {
      if (term > value) { break; }
      total += log(term);
      term += 1.0;
    }
    return total;
  }
  let shifted = value + 1.0;
  let inverse = 1.0 / shifted;
  return (shifted - 0.5) * log(shifted) - shifted + 0.9189385332046727 + inverse / 12.0 - inverse * inverse * inverse / 360.0;
}
fn drawPhiloxPoisson(stream: ptr<function, PhiloxStream>, mean: f32) -> u32 {
  if (!(mean > 0.0) || (bitcast<u32>(mean) & 0x7f800000u) == 0x7f800000u) {
    return 0u;
  }
  if (mean < 30.0) {
    let limit = exp(-mean);
    var product = 1.0;
    var count = 0u;
    loop {
      product *= drawPhiloxUniform(stream);
      if (product <= limit) {
        break;
      }
      count++;
      if (count >= 1024u) {
        break;
      }
    }
    return count;
  }
  if (mean >= 1e7) {
    let radius = sqrt(-2.0 * log(drawPhiloxUniform(stream)));
    let angle = 6.283185307179586 * drawPhiloxUniform(stream);
    return u32(max(floor(mean + sqrt(mean) * radius * cos(angle) + 0.5), 0.0));
  }
  let logMean = log(mean);
  let scale = 0.931 + 2.53 * sqrt(mean);
  let offset = -0.059 + 0.02483 * scale;
  let inverseAlpha = 1.1239 + 1.1328 / (scale - 3.4);
  let squeeze = 0.9277 - 3.6224 / (scale - 2.0);
  for (var attempt = 0u; attempt < 64u; attempt++) {
    let offsetUniform = drawPhiloxUniform(stream) - 0.5;
    let acceptance = drawPhiloxUniform(stream);
    let headroom = 0.5 - abs(offsetUniform);
    let candidate = floor((2.0 * offset / headroom + scale) * offsetUniform + mean + 0.43);
    if (headroom >= 0.07 && acceptance <= squeeze) {
      return u32(candidate);
    }
    if (candidate < 0.0 || (headroom < 0.013 && acceptance > headroom)) {
      continue;
    }
    if (log(acceptance) + log(inverseAlpha) - log(offset / (headroom * headroom) + scale) <= -mean + candidate * logMean - getLogFactorial(candidate)) {
      return u32(candidate);
    }
  }
  return u32(mean + 0.5);
}`,P=`GPUExpectationBasedSpaceTimeScan`,re=Object.freeze({...g,measure:`distance`}),ie=v.expectationBasedScan.id,F=256,I=2**25,L=4096,R=1024,z=4,B=99999,V={logLikelihoodRatio:0,observedCases:1,expectedCases:2,pValue:3},ae={found:0,memberCount:1,windowLength:2,centerZone:3,replicateCount:4},H=`modules/analysis/src/gpu-spatial-analysis/scan-statistics/gpu-expectation-based-space-time-scan.ts`,U={package:`@luma-contributors/analysis/gpu-spatial-analysis`,exportName:`GPUExpectationBasedSpaceTimeScan`},W=`Both discovery routes preserve exact separation-key and zone-row ordering. Axis-degenerate indexed queries can still visit every zone.`,G=Object.freeze([{name:`neighbor route`,kind:`auto-crossover`,quantity:`maximumNeighbors`,unit:`rows`,appliesWhen:`all shapes`,conditionExpression:`auto uses indexed when maximumNeighbors < zones, otherwise full-scan`,scope:`domain`,alternative:`full-scan`,accuracyImplications:W,planner:U,source:H},{name:`neighbors`,kind:`hard-limit`,quantity:`maximumNeighbors`,unit:`rows`,maximum:64,appliesWhen:`every neighborhood on both routes; also <= zones`,scope:`domain`,alternative:`reduce maximumNeighbors`,accuracyImplications:`A smaller neighborhood changes the search domain.`,planner:U,source:H},{name:`window length`,kind:`hard-limit`,quantity:`maximumWindowLength`,unit:`elements`,maximum:32,appliesWhen:`both routes; also <= timeBuckets`,scope:`domain`,alternative:`reduce maximumWindowLength`,accuracyImplications:`A shorter window changes the search domain.`,planner:U,source:H},{name:`replicates`,kind:`hard-limit`,quantity:`maximumReplicates`,unit:`elements`,maximum:B,appliesWhen:`both routes, total replicates across batches`,scope:`domain`,alternative:`reduce maximumReplicates`,accuracyImplications:`Fewer draws increase the minimum attainable p-value.`,planner:U,source:H},...[[`case cube`,`zones * timeBuckets * 4`],[`neighbor table`,`zones * maximumNeighbors * 4`],[`count table`,`(batchReplicates + 1) * zones * maximumWindowLength * 4`],[`center records`,`zones * 3 * 4`],[`replicate statistics`,`(maximumReplicates + 1) * 4`],[`fixed control and publication`,`6 * 4`]].map(([e,t])=>({name:e,kind:`allocation`,quantity:t,unit:`bytes`,appliesWhen:`both routes, each individual binding; count table includes observation and one replicate batch`,scope:`binding`,...e===`count table`?{maximum:I*4}:{},byteExpression:`${t} <= min(${e===`count table`?`${I*4}, `:``}maxStorageBufferBindingSize, maxBufferSize)`,alternative:`reduce zones, window length or replicate capacity`,accuracyImplications:`Reducing the search domain or replicate count changes the analysis.`,planner:U,source:H})),{name:`indexed radix bindings`,kind:`allocation`,quantity:`(zones < 2 ? zones : max(zones, 16 * ceil(zones / 256))) * 4`,unit:`bytes`,appliesWhen:`indexed route; per key/value, digit histogram/offset and smaller scan-partial binding`,scope:`binding`,byteExpression:`(zones < 2 ? zones : max(zones, 16 * ceil(zones / 256))) * 4 <= min(maxBufferSize, maxStorageBufferBindingSize)`,alternative:`use nearestZoneSearch full-scan`,accuracyImplications:W,planner:U,source:H}]);function K(t){let{seed:n,replicateCount:r,maximumWindowLength:i}=t;e(`expectation-based scan`,Number.isSafeInteger(n)&&n>=0,`seed received ${n}; must be a non-negative safe integer`),l(`expectation-based scan`,`replicateCount`,r,1,2**31-1),e(`expectation-based scan`,i===void 0||Number.isFinite(i)&&i>0,`maximumWindowLength received ${String(i)}; must be finite and positive when supplied`);let a=new Uint32Array(4);return a[0]=n%2**32,a[1]=Math.floor(n/2**32),a[2]=r,a[3]=i===void 0?0:Math.min(4294967295,Math.max(1,Math.floor(i))),a}var q=class{static limits=G;static getExecutionPlan(t,n){let r=`GPUExpectationBasedSpaceTimeScan.getExecutionPlan`;l(r,`zones`,t.zones),l(r,`timeBuckets`,t.timeBuckets),l(r,`maximumNeighbors`,t.maximumNeighbors,1,Math.min(t.zones,64)),l(r,`maximumWindowLength`,t.maximumWindowLength,1,Math.min(t.timeBuckets,32)),l(r,`maximumReplicates`,t.maximumReplicates,1,B);let i=x(r,t.zones,t.maximumNeighbors,t.nearestZoneSearch),a=t.zones*t.maximumWindowLength,o=Math.floor(I/a)-1;e(r,o>=1,`zones * maximumWindowLength received ${a}; must be <= ${I/2}; reduce zones or maximumWindowLength`);let s=Math.min(t.maximumReplicates,L,o),c=Math.ceil(t.maximumReplicates/s);l(r,`batchCount`,c,1,R);let u=Math.min(n.maxBufferSize,n.maxStorageBufferBindingSize);l(r,`device binding bytes`,u,1,2**53-1);let d={"case cube":t.zones*t.timeBuckets*4,"neighbor table":t.zones*t.maximumNeighbors*4,"count table":(s+1)*a*4,"center records":t.zones*12,"replicate statistics":(t.maximumReplicates+1)*4,"fixed control and publication":24,"indexed radix bindings":C(t.zones)},f=G.filter(e=>e.kind===`allocation`&&(e.name!==`indexed radix bindings`||i.nearestZoneSearch===`indexed`)).map(e=>{let t=Math.min(u,e.maximum??u),n=d[e.name];return{...e,maximum:t,received:n,satisfied:n<=t}});return{route:i.nearestZoneSearch,feasible:f.every(e=>e.satisfied),constraints:f,accuracyImplications:[W],batchReplicates:s,batchCount:c,...i}}id;props;spatialContext;zones;nearestZoneSearch;estimatedFullScanSeparationCount;estimatedIndexedCandidateSeparationCount;estimatedIndexedAxisSeparationCount;estimatedIndexedSeparationCount;indexedRadixSortCount;batchReplicates;batchCount;estimatedCommandNodeCount;constructor(t,i){let o=a(t,[`id`,`positions`,`spatialContext`,`cases`,`baseline`,`timeBuckets`,`maximumNeighbors`,`nearestZoneSearch`,`maximumWindowLength`,`maximumReplicates`,`parameters`,`output`]),s=Object.freeze({...o,...o.spatialContext?{spatialContext:r(o.spatialContext)}:{},output:a(o.output,[`clusterZones`,`clusterStatistics`,`statistics`,`summary`,`zoneStatistics`])}),p=s.id??`expectation-based-scan`;this.id=p,this.props=s,this.spatialContext=ee(p,s.spatialContext,re);let{timeBuckets:m,maximumNeighbors:h,maximumWindowLength:g,maximumReplicates:_,parameters:v}=s,{output:y}=s;u(s.positions,[`float32x2`],`${p} positions`),this.zones=s.positions.length,l(p,`zones`,this.zones),l(p,`timeBuckets`,m),l(p,`maximumNeighbors`,h,1,Math.min(64,this.zones));let b=x(p,this.zones,h,s.nearestZoneSearch);this.nearestZoneSearch=b.nearestZoneSearch,this.estimatedFullScanSeparationCount=b.estimatedFullScanSeparationCount,this.estimatedIndexedCandidateSeparationCount=b.estimatedIndexedCandidateSeparationCount,this.estimatedIndexedAxisSeparationCount=b.estimatedIndexedAxisSeparationCount,this.estimatedIndexedSeparationCount=b.estimatedIndexedSeparationCount,this.indexedRadixSortCount=b.indexedRadixSortCount,l(p,`maximumWindowLength`,g,1,Math.min(32,m)),l(p,`maximumReplicates`,_,1,B);let S=this.zones*m;u(s.cases,[`uint32`],`${p} cases`),c(p,`cases`,s.cases,S),u(s.baseline,[`float32`],`${p} baseline`),c(p,`baseline`,s.baseline,S),u(v,[`uint32`],`${p} parameters`),e(p,v.length>=4,`parameters.length received ${v.length}; needs at least 4 rows`);let C=Math.floor(I/(this.zones*g))-1;e(p,C>=1,`zones * maximumWindowLength received ${this.zones*g}; must be at most ${I/2}; reduce zones or maximumWindowLength`),i!==void 0&&l(p,`batchReplicates`,i),this.batchReplicates=Math.min(_,L,C,i??1/0),this.batchCount=Math.ceil(_/this.batchReplicates),e(p,this.batchCount<=R,`maximumReplicates received ${_}; needs ${this.batchCount} batches, maximum ${R}; reduce maximumReplicates or window cells`),this.estimatedCommandNodeCount=3*this.batchCount+7+(this.nearestZoneSearch===`indexed`?w:0),d(p,this.estimatedCommandNodeCount),u(y.clusterZones,[`uint32`],`${p} clusterZones`),c(p,`clusterZones`,y.clusterZones,h),u(y.clusterStatistics,[`float32`],`${p} clusterStatistics`),c(p,`clusterStatistics`,y.clusterStatistics,4),u(y.statistics,[`float32`],`${p} statistics`),c(p,`statistics`,y.statistics,_+1),u(y.summary,[`uint32`],`${p} summary`),c(p,`summary`,y.summary,5),y.zoneStatistics&&(u(y.zoneStatistics,[`float32`],`${p} zoneStatistics`),c(p,`zoneStatistics`,y.zoneStatistics,this.zones)),f(p,[y.clusterZones,y.clusterStatistics,y.statistics,y.summary,y.zoneStatistics],[s.positions,s.cases,s.baseline,v]),n(p,{clusterZones:s.output.clusterZones,clusterStatistics:s.output.clusterStatistics,statistics:s.output.statistics,summary:s.output.summary,zoneStatistics:s.output.zoneStatistics})}getInferenceMetadata(e){return K(e),{alternative:`greater`,permutationCount:Math.min(e.replicateCount,this.props.maximumReplicates),seed:e.seed,multipleTesting:`none`,pValueConstruction:`upper-tail-count`,testedRowsDefinition:`every center, every subset of the center and its nearest zones, and every window of the last buckets; p-values are Monte Carlo maxima over all of them; no adjustment for earlier analyses`}}getCommandNodes(e){let{id:n,props:r,zones:a,batchReplicates:c,batchCount:l}=this;t(e,n,r,{"neighbor tables":a*r.maximumNeighbors*4,"replicate table":(c+1)*a*r.maximumWindowLength*4,"center records":a*12});let{positions:u,cases:d,baseline:f,parameters:g,output:ee}=r,{timeBuckets:v,maximumNeighbors:x,maximumWindowLength:C,maximumReplicates:w}=r,{clusterZones:T,clusterStatistics:E,statistics:D,summary:O,zoneStatistics:k}=ee;s(n,e,[u,d,f,g,T,E,D,O,k]),o(e.device,n,`cases`,a*v*4,`reduce zones * timeBuckets`),o(e.device,n,`neighbor table`,a*x*4,`reduce zones * maximumNeighbors`);let A={context:this.spatialContext,geographic:this.spatialContext.coordinateSpace===`longitude-latitude`,sphereRadius:_(this.spatialContext)},j=a*C,te=c+1,M=(t,r)=>i(e,`${n}-${t}`,`uint32`,r),N=M(`neighbors`,a*x),re=i(e,`${n}-distances`,`float32`,a*x),I=M(`counts`,te*j),L=M(`center-best`,a*3),R=M(`state`,z),B=Math.ceil(a/F),V=c*j,ae=c*B*F,H=p(e,{id:`${n}-batch-dispatch`,operation:P,shapes:[[V],[ae,F]]}),U=`
const ZONES: u32 = ${a}u;
const BUCKETS: u32 = ${v}u;
const NEIGHBORS: u32 = ${x}u;
const WINDOW_CAPACITY: u32 = ${C}u;
const WINDOW_CELLS: u32 = ${j}u;
const MAXIMUM_REPLICATES: u32 = ${w}u;
const BATCH_REPLICATES: u32 = ${c}u;
const NO_CENTER: u32 = 0xffffffffu;
fn readReplicateCount() -> u32 {
  return clamp(parameters[parametersOffset + 2u], 1u, MAXIMUM_REPLICATES);
}
fn readWindowLimit() -> u32 {
  let requested = parameters[parametersOffset + 3u];
  return select(clamp(requested, 1u, WINDOW_CAPACITY), WINDOW_CAPACITY, requested == 0u);
}`,W={name:`parameters`,view:g,type:`u32`,access:`read`},G=oe(x),K=(t,r)=>m(e,{id:t?`${n}-evaluate`:`${n}-batch-evaluate-${r}`,operation:P,variant:t?`evaluate`:`batch-evaluate`,...t?{}:H.getGate(1),bindings:[W,{name:`neighbors`,view:N,type:`u32`,access:`read`},{name:`baseline`,view:f,type:`f32`,access:`read`},{name:`counts`,view:I,type:`u32`,access:`read`},{name:`statistics`,view:D,type:`atomic<u32>`,access:`read_write`},{name:`centerBest`,view:L,type:`u32`,access:t?`read_write`:`read`},...t?[]:[{name:`state`,view:R,type:`u32`,access:`read`}]],invocationCount:(t?1:c)*B*F,workgroupSize:F,guardIndex:!1,declarations:`${U}
${h}
${G}
const EVALUATE_GROUPS: u32 = ${B}u;
const EVALUATE_SIZE: u32 = ${F}u;
var<workgroup> maxima: array<f32, ${F}>;`,body:`let group = index / EVALUATE_SIZE;
  let localReplicate = group / EVALUATE_GROUPS;
  let center = (group - localReplicate * EVALUATE_GROUPS) * EVALUATE_SIZE + localInvocationIndex;
  ${t?`let slot = 0u;
  let statisticRow = 0u;
  let isLive = index < INVOCATION_COUNT;`:`let replicate = state[stateOffset + 3u] + localReplicate;
  let slot = localReplicate + 1u;
  let statisticRow = replicate + 1u;
  let isLive = index < INVOCATION_COUNT && replicate < readReplicateCount();`}
  var best = 0.0;
  if (isLive && center < ZONES) {
    let found = searchCenter(center, slot);
    best = found.score;
    ${t?`centerBest[centerBestOffset + center * 3u] = bitcast<u32>(best);
    centerBest[centerBestOffset + center * 3u + 1u] = found.windowLength;
    centerBest[centerBestOffset + center * 3u + 2u] = found.memberCount;`:``}
  }
  maxima[localInvocationIndex] = best;
  workgroupBarrier();
  for (var stride = EVALUATE_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      maxima[localInvocationIndex] = max(maxima[localInvocationIndex], maxima[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u && isLive && maxima[0] > 0.0) {
    atomicMax(&statistics[statisticsOffset + statisticRow], bitcast<u32>(maxima[0]));
  }`}),q=[...S(e,{id:`${n}-nearest`,operation:P,positions:u,neighbors:N,distances:re,zones:a,listLength:x,separationWGSL:b(A),geographic:A.geographic,nearestZoneSearch:this.nearestZoneSearch}),m(e,{id:`${n}-init`,operation:P,variant:`init`,bindings:[{name:`cases`,view:d,type:`u32`,access:`read`},{name:`counts`,view:I,type:`u32`,access:`read_write`},{name:`statistics`,view:D,type:`u32`,access:`read_write`},{name:`state`,view:R,type:`u32`,access:`read_write`}],invocationCount:Math.max(j,D.length,z),declarations:`const WINDOW_CELLS: u32 = ${j}u;
const WINDOW_CAPACITY: u32 = ${C}u;
const BUCKETS: u32 = ${v}u;
const STATISTIC_ROWS: u32 = ${D.length}u;`,body:`if (index < WINDOW_CELLS) {
    let zone = index / WINDOW_CAPACITY;
    let windowBucket = index % WINDOW_CAPACITY;
    counts[countsOffset + index] = cases[casesOffset + zone * BUCKETS + BUCKETS - WINDOW_CAPACITY + windowBucket];
  }
  if (index < STATISTIC_ROWS) {
    statistics[statisticsOffset + index] = 0u;
  }
  if (index < ${z}u) {
    state[stateOffset + index] = select(0u, 0xffffffffu, index == 0u);
  }`}),K(!0,0)];for(let t=0;t<l;t++)q.push(m(e,{id:`${n}-batch-control-${t}`,operation:P,variant:`batch-control`,bindings:[W,{name:`state`,view:R,type:`u32`,access:`read_write`},H.binding],invocationCount:1,declarations:U,body:`let base = state[stateOffset + 2u];
  state[stateOffset + 3u] = base;
  state[stateOffset + 2u] = base + BATCH_REPLICATES;
  if (base < readReplicateCount()) {
    ${H.armWGSL}
  } else {
    ${H.disarmWGSL}
  }`}),m(e,{id:`${n}-draw-${t}`,operation:P,variant:`draw`,...H.getGate(0),bindings:[W,{name:`state`,view:R,type:`u32`,access:`read`},{name:`baseline`,view:f,type:`f32`,access:`read`},{name:`counts`,view:I,type:`u32`,access:`read_write`}],invocationCount:V,declarations:`${y}
${ne}
${U}
const SCAN_STREAM: u32 = ${ie}u;`,body:`let localReplicate = index / WINDOW_CELLS;
  let replicate = state[stateOffset + 3u] + localReplicate;
  if (replicate >= readReplicateCount()) {
    return;
  }
  let windowCell = index - localReplicate * WINDOW_CELLS;
  let zone = windowCell / WINDOW_CAPACITY;
  let windowBucket = windowCell % WINDOW_CAPACITY;
  let mean = baseline[baselineOffset + zone * BUCKETS + BUCKETS - WINDOW_CAPACITY + windowBucket];
  var stream = createPhiloxStream(vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]), replicate, windowCell, SCAN_STREAM);
  counts[countsOffset + (localReplicate + 1u) * WINDOW_CELLS + windowCell] = drawPhiloxPoisson(&stream, mean);`}),K(!1,t));return q.push(m(e,{id:`${n}-find-center`,operation:P,variant:`find-center`,bindings:[{name:`centerBest`,view:L,type:`u32`,access:`read`},{name:`statistics`,view:D,type:`u32`,access:`read`},{name:`state`,view:R,type:`atomic<u32>`,access:`read_write`}],invocationCount:a,body:`let bits = centerBest[centerBestOffset + index * 3u];
  if (bits != 0u && bits == statistics[statisticsOffset]) {
    atomicMin(&state[stateOffset], index);
  }`}),m(e,{id:`${n}-exceedance`,operation:P,variant:`exceedance`,bindings:[W,{name:`statistics`,view:D,type:`f32`,access:`read`},{name:`state`,view:R,type:`atomic<u32>`,access:`read_write`}],invocationCount:w,declarations:U,body:`if (index < readReplicateCount() && statistics[statisticsOffset + index + 1u] >= statistics[statisticsOffset]) {
    atomicAdd(&state[stateOffset + 1u], 1u);
  }`}),m(e,{id:`${n}-cluster`,operation:P,variant:`cluster`,bindings:[W,{name:`neighbors`,view:N,type:`u32`,access:`read`},{name:`baseline`,view:f,type:`f32`,access:`read`},{name:`counts`,view:I,type:`u32`,access:`read`},{name:`statistics`,view:D,type:`f32`,access:`read`},{name:`centerBest`,view:L,type:`u32`,access:`read`},{name:`state`,view:R,type:`u32`,access:`read`},{name:`clusterStatistics`,view:E,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`${U}
${h}
${G}`,body:`let center = state[stateOffset];
  for (var row = 0u; row < 4u; row++) {
    clusterStatistics[clusterStatisticsOffset + row] = 0.0;
  }
  if (center != NO_CENTER) {
    let windowLength = centerBest[centerBestOffset + center * 3u + 1u];
    let memberCount = centerBest[centerBestOffset + center * 3u + 2u];
    let totals = getMemberTotals(center, 0u, windowLength, memberCount);
    clusterStatistics[clusterStatisticsOffset] = statistics[statisticsOffset];
    clusterStatistics[clusterStatisticsOffset + 1u] = totals.x;
    clusterStatistics[clusterStatisticsOffset + 2u] = totals.y;
    clusterStatistics[clusterStatisticsOffset + 3u] = f32(state[stateOffset + 1u] + 1u) / f32(readReplicateCount() + 1u);
  }`}),m(e,{id:`${n}-cluster-zones`,operation:P,variant:`cluster-zones`,bindings:[W,{name:`neighbors`,view:N,type:`u32`,access:`read`},{name:`baseline`,view:f,type:`f32`,access:`read`},{name:`counts`,view:I,type:`u32`,access:`read`},{name:`centerBest`,view:L,type:`u32`,access:`read`},{name:`state`,view:R,type:`u32`,access:`read`},{name:`clusterZones`,view:T,type:`u32`,access:`read_write`},{name:`summary`,view:O,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`${U}
${h}
${G}`,body:`let center = state[stateOffset];
  var windowLength = 0u;
  var memberCount = 0u;
  var ordered: array<u32, NEIGHBORS>;
  if (center != NO_CENTER) {
    windowLength = centerBest[centerBestOffset + center * 3u + 1u];
    memberCount = centerBest[centerBestOffset + center * 3u + 2u];
    ordered = getOrderedNeighbors(center, 0u, windowLength);
  }
  for (var row = 0u; row < NEIGHBORS; row++) {
    clusterZones[clusterZonesOffset + row] = select(0xffffffffu, neighbors[neighborsOffset + center * NEIGHBORS + ordered[row]], center != NO_CENTER && row < memberCount);
  }
  summary[summaryOffset] = select(0u, 1u, center != NO_CENTER);
  summary[summaryOffset + 1u] = memberCount;
  summary[summaryOffset + 2u] = windowLength;
  summary[summaryOffset + 3u] = select(0u, center, center != NO_CENTER);
  summary[summaryOffset + 4u] = readReplicateCount();`})),k&&q.push(m(e,{id:`${n}-zone-statistics`,operation:P,variant:`zone-statistics`,bindings:[{name:`centerBest`,view:L,type:`u32`,access:`read`},{name:`zoneStatistics`,view:k,type:`u32`,access:`read_write`}],invocationCount:a,body:`zoneStatistics[zoneStatisticsOffset + index] = centerBest[centerBestOffset + index * 3u];`})),q}};function oe(e){let t=e>1?1<<Math.ceil(Math.log2(e)-1):0;return`
${N}
struct SearchResult {
  score: f32,
  windowLength: u32,
  memberCount: u32
}
struct NeighborhoodSums {
  caseSums: array<f32, ${e}>,
  baselineSums: array<f32, ${e}>
}
fn addWindowBucket(center: u32, slot: u32, windowLength: u32, sums: ptr<function, NeighborhoodSums>) {
  let bucketFromEnd = windowLength - 1u;
  let windowBucket = WINDOW_CAPACITY - 1u - bucketFromEnd;
  let bucket = BUCKETS - 1u - bucketFromEnd;
  for (var neighbor = 0u; neighbor < NEIGHBORS; neighbor++) {
    let zone = neighbors[neighborsOffset + center * NEIGHBORS + neighbor];
    let cellBaseline = baseline[baselineOffset + zone * BUCKETS + bucket];
    let finite = (bitcast<u32>(cellBaseline) & 0x7f800000u) != 0x7f800000u;
    if (finite && cellBaseline > 0.0) {
      (*sums).caseSums[neighbor] += f32(counts[countsOffset + slot * WINDOW_CELLS + zone * WINDOW_CAPACITY + windowBucket]);
      (*sums).baselineSums[neighbor] += cellBaseline;
    }
  }
}
fn getOrder(sums: ptr<function, NeighborhoodSums>) -> array<u32, NEIGHBORS> {
  var order: array<u32, NEIGHBORS>;
  for (var neighbor = 0u; neighbor < NEIGHBORS; neighbor++) {
    order[neighbor] = neighbor;
  }
  ${e>1?se(t):``}
  return order;
}
fn searchCenter(center: u32, slot: u32) -> SearchResult {
  var sums: NeighborhoodSums;
  var result = SearchResult(0.0, 0u, 0u);
  let windowLimit = readWindowLimit();
  for (var windowLength = 1u; windowLength <= windowLimit; windowLength++) {
    addWindowBucket(center, slot, windowLength, &sums);
    let order = getOrder(&sums);
    var caseTotal = 0.0;
    var baselineTotal = 0.0;
    for (var member = 0u; member < NEIGHBORS; member++) {
      let neighbor = order[member];
      if (!(sums.baselineSums[neighbor] > 0.0)) {
        break;
      }
      caseTotal += sums.caseSums[neighbor];
      baselineTotal += sums.baselineSums[neighbor];
      if (caseTotal > baselineTotal) {
        let score = getObservedTerm(caseTotal, baselineTotal);
        if (score > result.score) {
          result = SearchResult(score, windowLength, member + 1u);
        }
      }
    }
  }
  return result;
}
fn getOrderedNeighbors(center: u32, slot: u32, windowLength: u32) -> array<u32, NEIGHBORS> {
  var sums: NeighborhoodSums;
  for (var bucketLength = 1u; bucketLength <= windowLength; bucketLength++) {
    addWindowBucket(center, slot, bucketLength, &sums);
  }
  return getOrder(&sums);
}
fn getMemberTotals(center: u32, slot: u32, windowLength: u32, memberCount: u32) -> vec2<f32> {
  var sums: NeighborhoodSums;
  for (var bucketLength = 1u; bucketLength <= windowLength; bucketLength++) {
    addWindowBucket(center, slot, bucketLength, &sums);
  }
  var order = getOrder(&sums);
  var caseTotal = 0.0;
  var baselineTotal = 0.0;
  for (var member = 0u; member < memberCount; member++) {
    caseTotal += sums.caseSums[order[member]];
    baselineTotal += sums.baselineSums[order[member]];
  }
  return vec2<f32>(caseTotal, baselineTotal);
}`}function se(e){return`var increment = ${e}u;
  loop {
    var bound = ${e}u;
    var mergeBit = 0u;
    var gapWidth = increment;
    loop {
      for (var first = 0u; first + gapWidth < NEIGHBORS; first++) {
        if ((first & increment) == mergeBit) {
          let left = order[first];
          let right = order[first + gapWidth];
          let comparison = compareScanRatios((*sums).caseSums[left], (*sums).baselineSums[left], (*sums).caseSums[right], (*sums).baselineSums[right]);
          if (comparison < 0i || (comparison == 0i && left > right)) {
            order[first] = right;
            order[first + gapWidth] = left;
          }
        }
      }
      if (bound == increment) {
        break;
      }
      gapWidth = bound - increment;
      bound = bound / 2u;
      mergeBit = increment;
    }
    increment = increment / 2u;
    if (increment == 0u) {
      break;
    }
  }`}var J=8,Y=5,X=40,Z=.5,Q=16,ce=8,le=9,ue=8,de=199,fe=99,pe=.25,$=[.06,.04,.94,.16];function me({world:e}){let t=k([0,0,e.width,e.height],4096,0),n=Math.ceil(18/Z),r=new Uint32Array(t.count),i=new Float32Array(X*n);for(let a=0;a<t.count;a++){let o=Math.min(7,Math.floor(t.positions[a*2]/e.width*J)),s=Math.min(4,Math.floor((1-t.positions[a*2+1])*Y));r[a]=s*J+o;let c=Math.min(n-1,Math.floor(t.hours[a]/Z));i[r[a]*n+c]++}let a=Float32Array.from({length:80},(t,n)=>{let r=n>>1;return n%2==0?(r%J+.5)/J*e.width:1-(Math.floor(r/J)+.5)/Y}),o=new Float32Array(n);for(let e of t.hours)o[Math.min(n-1,Math.floor(e/Z))]++;return{...t,world:e,binCount:n,zoneOf:r,counts:i,centers:a,binTotals:o}}var he=e=>Math.round(e/Z)-Q;function ge(e,t){let n=he(t),r=new Uint32Array(640),i=new Float32Array(640);for(let t=0;t<X;t++)for(let a=0;a<Q;a++){let o=n+a;r[t*Q+a]=e.counts[t*e.binCount+o];let s=0;for(let n=o-ce;n<o;n++)n>=0&&(s+=e.counts[t*e.binCount+n]);i[t*Q+a]=Math.max(pe,s/ce)}return{cases:r,baseline:i}}var _e=E({parameters:M,caption:`GOES lightning, May 21–22 2024: expectation-based scan of the latest half hours against each zone’s previous 4 h; boxes and bright flashes are the most likely cluster. 4,096 sampled GLM flashes; p is not adjusted for repeated looks.`,createInputs:me,build(e,t){let n=e.allocate(`cases`,`uint32`,640),r=e.allocate(`baseline`,`float32`,640),i=e.allocate(`parameters`,`uint32`,4),a=e.allocate(`zone-statistics`,`float32`,X),o=e.allocate(`cluster-zones`,`uint32`,le),s=e.allocate(`cluster-statistics`,`float32`,4),c=e.allocate(`summary`,`uint32`,5);e.graph.add(new q({positions:e.upload(`centers`,`float32x2`,t.centers).view,cases:n.view,baseline:r.view,timeBuckets:Q,maximumNeighbors:le,maximumWindowLength:ue,maximumReplicates:de,parameters:i.view,output:{clusterZones:o.view,clusterStatistics:s.view,statistics:e.allocate(`statistics`,`float32`,200).view,summary:c.view,zoneStatistics:a.view}}));let l=e.allocate(`window-flashes`,`float32`,t.count);return{outputs:{positions:e.upload(`positions`,`float32x2`,t.positions),windowFlashes:l,zoneStatistics:a,clusterZones:o,clusterStatistics:s,summary:c,panel:j(e,$,{width:t.world.width,height:1}),bins:e.upload(`bins`,`float32`,t.binTotals)},update:e=>{let a=ge(t,e.windowEnd);n.write(a.cases),r.write(a.baseline),i.write(K({seed:2,replicateCount:fe,maximumWindowLength:e.maximumWindowLength}))}}},interaction:D(M,{kind:`time`,hint:`move now across`,x:`windowEnd`,y:`maximumWindowLength`,decorate:(e,t,{inputs:n,outputs:r,peek:i})=>{let a=[],o=i(r.clusterZones),s=i(r.clusterStatistics),c=i(r.summary),l=n.world.width/J;for(let e of o??[]){if(e===4294967295||e>=X)continue;let t=e%J,n=Math.floor(e/J);a.push({shape:`box`,minimum:[t*l,1-(n+1)/Y],maximum:[(t+1)*l,1-n/Y]})}let u=c?.[ae.windowLength],d=new Set(o??[]),f=e.windowEnd-(u??0)*Z;r.windowFlashes.write(Float32Array.from(n.hours,(t,r)=>d.has(n.zoneOf[r])&&t>=f&&t<e.windowEnd?1:0));let p=e=>($[0]+e/18*($[2]-$[0]))*n.world.width;return a.push({shape:`line`,from:[p(e.windowEnd),$[1]],to:[p(e.windowEnd),$[3]+.02]}),u&&a.push({shape:`box`,minimum:[p(e.windowEnd-u*Z),$[1]],maximum:[p(e.windowEnd),$[3]]}),{glyphs:a,readout:`now ${A(e.windowEnd)} · ${u===void 0?`…`:u*Z} h window · ${O(s?.[V.observedCases],0)} vs ${O(s?.[V.expectedCases],0)} · p ${O(s?.[V.pValue],3)}`}}}),draw:({inputs:e,outputs:t,theme:n})=>[{layer:`raster`,values:t.zoneStatistics,columns:J,rows:Y,range:[0,9],logarithmic:!0,alpha:.8},{layer:`dots`,positions:t.positions,values:t.windowFlashes,range:[0,1],ramp:`grey`,fade:!0,radius:2.5},te(t.panel,n),{layer:`chart`,kind:`bars`,values:t.bins,range:[0,Math.max(...e.binTotals)],rectangle:$,color:[...n.categories[0],.9]}]});export{_e as default};