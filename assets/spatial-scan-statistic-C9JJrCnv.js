import{D as e,N as t,O as n,_ as r,j as i,v as a,w as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as s}from"./analysis-validation-error-CvcPbFHS.js";import{n as c,r as l}from"./scan-total-B7xJNn_n.js";import{t as u}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{rt as f}from"./dist-DkmyNt-b.js";import{c as p,d as m,n as h}from"./construction-snapshot-DoJVhTks.js";import{c as g,o as _,s as v,t as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as b,i as x,n as S,o as C,t as w}from"./scan-statistic-nearest-index-DU37LLIq.js";import{t as T}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{t as E}from"./statistics-kernel-node-DbH0yRV-.js";import{a as D,b as O,v as k}from"./spatial-context-DmS4L1rK.js";import{t as A}from"./separation-wgsl-RXvOl1pe.js";import{t as j}from"./permutation-random-DeOcgHca.js";import{t as M}from"./permutation-shuffle-zu7WXW69.js";import{t as N}from"./philox-random-CF1QEW4n.js";import{t as ee}from"./wgsl-poisson-observed-term-Q2vh0R0m.js";import{r as P}from"./wgsl-common-BKrfDSni.js";import{n as F}from"./uint64-wgsl-j3I60ZlC.js";import{n as te}from"./define-run-CmSjKmXo.js";import{t as I}from"./observed-positions-CQRS0vQQ.js";import{M as ne,N as L}from"./pointer-overlay-BrluZLp7.js";import{br as re}from"./entry-preview-BpX85BBF.js";var R=10;function z(e,t){let{id:n,operation:r,baseline:i,totals:a,cells:o,blocks:s}=t,c=Math.ceil(o/s),l=m(e,`${n}-exact-population-blocks`,`uint32`,s*R),u=[v(e,{id:`${n}-exact-population-blocks`,operation:r,invocationCount:s,bindings:[{name:`baseline`,view:i,type:`u32`,access:`read`},{name:`partials`,view:l,type:`u32`,access:`read_write`}],declarations:b,body:`resetBoundaryPopulation();
  let first = index * ${c}u;
  for (var cell = first; cell < min(first + ${c}u, ${o}u); cell++) {
    addBoundaryPopulationBits(baseline[baselineOffset + cell]);
  }
  for (var word = 0u; word < ${R}u; word++) {
    partials[partialsOffset + index * ${R}u + word] = boundaryPopulationWords[word];
  }`})],d=s,f=0;do{let t=Math.ceil(d/2),i=t===1,o=i?a:m(e,`${n}-exact-population-level-${f}`,`uint32`,t*R);u.push(v(e,{id:`${n}-exact-population-merge-${f}`,operation:r,invocationCount:t,bindings:[{name:`partials`,view:l,type:`u32`,access:`read`},{name:`destination`,view:o,type:`u32`,access:`read_write`}],declarations:b,body:`resetBoundaryPopulation();
  for (var child = index * 2u; child < min(index * 2u + 2u, ${d}u); child++) {
    for (var word = 0u; word < ${R}u; word++) {
      addBoundaryPopulationWord(word, partials[partialsOffset + child * ${R}u + word]);
    }
  }
  ${i?`destination[destinationOffset + 1u] = bitcast<u32>(readBoundaryPopulation());
  for (var word = 0u; word < 10u; word++) {
    destination[destinationOffset + 7u + word] = boundaryPopulationWords[word];
  }`:`for (var word = 0u; word < ${R}u; word++) {
    destination[destinationOffset + index * ${R}u + word] = boundaryPopulationWords[word];
  }`}`})),l=o,d=t,f++}while(d>1);return u}var B=2**24,ie=99999,ae={high:0,low:1,both:2};function oe(e,t,i=`scan statistic`){r(i,`zones`,e);let a=B,o=e*e<=a?e:Math.max(1,Math.floor(a/e)-1),s=Math.min(t??o,e);r(i,`maximumWindowZones (effective)`,s);let c=s<e?s+1:e;return n(i,`zones * listLength (reduce maximumWindowZones)`,c*e,a),{usableZones:s,listLength:c}}var V={center:0,zoneCount:1,firstBucket:2,lastBucket:3},se={logLikelihoodRatio:0,observedCases:1,expectedCases:2,pValue:3,radius:4,observedOverExpected:5,truncatedByZoneCap:6},H={circle:0,nearest:1};function U(e){let{seed:t,permutationCount:n,maximumPopulationFraction:i,maximumWindowZones:a,maximumTimeBuckets:o,windowShape:c,rateDirection:l}=e;r(`scan statistic`,`seed`,t,0,2**53-1),r(`scan statistic`,`permutationCount`,n,1,2**31-1);let u=i??.5;s(`scan statistic`,u>0&&u<=1&&Math.fround(u)>0,`maximumPopulationFraction received ${u}; must remain in (0, 1] after float32 conversion`);for(let[e,t]of[[`maximumWindowZones`,a],[`maximumTimeBuckets`,o]])s(`scan statistic`,t===void 0||Number.isFinite(t)&&t>0,`${e} received ${String(t)}; must be finite and positive when supplied`);for(let[e,t,n]of[[`windowShape`,c,[`circle`,`nearest`]],[`rateDirection`,l,[`high`,`low`,`both`]]])s(`scan statistic`,t===void 0||n.some(e=>e===t),`${e} received ${String(t)}; expected ${n.join(`, `)}`,{code:`INVALID_OPTION`,path:e,received:t,expected:{values:n}});let d=new Uint32Array(8);return d[0]=t%2**32,d[1]=Math.floor(t/2**32),d[2]=n,d[3]=new Uint32Array(new Float32Array([u]).buffer)[0],d[4]=Math.min(4294967295,Math.max(1,Math.floor(a??2**31))),d[5]=o===void 0?0:Math.min(4294967295,Math.max(1,Math.floor(o))),d[6]=H[c??`circle`],d[7]=ae[l??`high`],d}function W(e,t){let{id:n,operation:r,input:i,output:a,rowCount:o}=t,s=t.laneCount??1,l=o*s,u=Math.ceil(Math.log2(o)),d=u>1?m(e,`${n}-scratch`,`uint32`,l):a,f=[],p=i;for(let t=0;t<Math.max(1,u);t++){let i=(u-t)%2==1||u===0?a:d;f.push(v(e,{id:`${n}-${t}`,operation:r,variant:`ordered-prefix`,invocationCount:l,bindings:[{name:`prefixInput`,view:p,type:`u32`,access:`read`},{name:`prefixOutput`,view:i,type:`u32`,access:`read_write`}],declarations:`${c}\noverride PREFIX_DISTANCE: u32;\noverride PREFIX_LANES: u32;`,constants:{PREFIX_DISTANCE:2**t,PREFIX_LANES:s},body:`var value = prefixInput[prefixInputOffset + index];
  if (index / PREFIX_LANES >= PREFIX_DISTANCE) {
    value = getSaturatedScanSum(prefixInput[prefixInputOffset + index - PREFIX_DISTANCE * PREFIX_LANES], value);
  }
  prefixOutput[prefixOutputOffset + index] = value;`})),p=i}return f}var G=`
struct ScanDrawInterval { first: u32, stop: u32 }
fn getScanDrawInterval(total: u32, blocks: u32, blockIndex: u32) -> ScanDrawInterval {
  let chunk = total / blocks + u32(total % blocks != 0u);
  var first = total;
  if (chunk > 0u && blockIndex <= total / chunk) { first = blockIndex * chunk; }
  return ScanDrawInterval(first, first + min(chunk, total - first));
}
`,K=`
// A baseline word is valid when finite and not negative; -0 (0x80000000) counts as zero.
fn isScanBaselineValid(bits: u32) -> bool {
  return (bits & 0x7f800000u) != 0x7f800000u && bits <= 0x80000000u;
}
fn getScanBaselineExponent(bits: u32) -> i32 {
  let encoded = (bits >> 23u) & 255u;
  if (encoded != 0u) { return i32(encoded) - 127; }
  if (bits == 0u) { return 0; }
  return i32(31u - countLeadingZeros(bits)) - 149;
}
// The working exposure table deliberately uses normal float32 values on every backend.
// Report loss before a positive exposure becomes zero, even on devices that flush subnormals.
fn hasScanBaselineScalingLoss(bits: u32, maximumBits: u32) -> bool {
  let magnitude = bits & 0x7fffffffu;
  return isScanBaselineValid(bits) && magnitude != 0u && maximumBits != 0u &&
    getScanBaselineExponent(magnitude) - getScanBaselineExponent(maximumBits) < -126;
}
fn getScaledScanBaseline(bits: u32, maximumBits: u32) -> f32 {
  if (bits == 0u || maximumBits == 0u) { return 0.0; }
  var fraction = bits & 0x7fffffu;
  if ((bits & 0x7f800000u) == 0u) {
    let leading = 31u - countLeadingZeros(bits);
    fraction = (bits << (23u - leading)) & 0x7fffffu;
  }
  let significand = bitcast<f32>(fraction | 0x3f800000u);
  let shift = getScanBaselineExponent(bits) - getScanBaselineExponent(maximumBits);
  // Subnormal normalized contributions are below the working f32 range; avoid out-of-range ldexp.
  if (shift < -126) { return 0.0; }
  return ldexp(significand, shift);
}
`,q=`GPUSpatialScanStatistic`,ce=Object.freeze({...D,measure:`distance`}),le=256,ue=1024,de=64,J=256,Y=N.spatialScanStatistic.id,X=8,Z=256,fe=2**25,pe=4096,me=1024,he=7,ge=4294967294,_e=class{id;props;spatialContext;zones;timeBuckets;model;usableZones;listLength;nearestZoneSearch;estimatedFullScanSeparationCount;estimatedIndexedCandidateSeparationCount;estimatedIndexedAxisSeparationCount;estimatedIndexedSeparationCount;indexedRadixSortCount;estimatedCommandNodeCount;maximumClusters;batchReplicates;batchCount;parallelDraws;temporalMode;constructor(e,n){let c=h(e,[`id`,`spatialContext`,`model`,`positions`,`cases`,`baseline`,`controls`,`timeBuckets`,`maximumWindowZones`,`nearestZoneSearch`,`maximumPermutations`,`maximumClusters`,`parameters`,`output`,`parallelDraws`,`temporalMode`]),l=h(c.output,[`clusterIndices`,`clusterStatistics`,`statistics`,`summary`,`zoneStatistics`,`status`]),u=Object.freeze({...c,...c.spatialContext?{spatialContext:p(c.spatialContext)}:{},output:Object.freeze({...l,...l.status?{status:h(l.status,[`invalidCount`])}:{}})}),f=u.id??`scan-statistic`;this.id=f,this.props=u,this.spatialContext=O(f,u.spatialContext,ce),i(u.positions,[`float32x2`],`${f} positions`),i(u.cases,[`uint32`],`${f} cases`),this.model=u.model===void 0?`poisson`:u.model,s(f,[`poisson`,`bernoulli`,`space-time-permutation`].includes(this.model),`model received ${String(this.model)}; expected poisson, bernoulli, space-time-permutation`,{code:`INVALID_OPTION`,path:`model`,received:this.model,expected:{values:[`poisson`,`bernoulli`,`space-time-permutation`]}}),this.model===`poisson`&&(s(f,!!u.baseline,`baseline received ${String(u.baseline)}; the poisson model needs a baseline`),i(u.baseline,[`float32`],`${f} baseline`)),this.model===`bernoulli`&&(s(f,!!u.controls,`controls received ${String(u.controls)}; the bernoulli model needs controls`),i(u.controls,[`uint32`],`${f} controls`)),i(u.parameters,[`uint32`],`${f} parameters`);let{output:m}=u;i(m.clusterIndices,[`uint32`],`${f} output.clusterIndices`),i(m.clusterStatistics,[`float32`],`${f} output.clusterStatistics`),i(m.statistics,[`float32`],`${f} output.statistics`),i(m.summary,[`uint32`],`${f} output.summary`),this.zones=u.positions.length,this.timeBuckets=u.timeBuckets??1,this.maximumClusters=u.maximumClusters??8;let{maximumPermutations:g}=u;n!==void 0&&r(f,`batchReplicates`,n),r(f,`zones`,this.zones),r(f,`timeBuckets`,this.timeBuckets,1,32);let _=oe(this.zones,u.maximumWindowZones,f);this.usableZones=_.usableZones,this.listLength=_.listLength;let v=x(f,this.zones,this.listLength,u.nearestZoneSearch);this.nearestZoneSearch=v.nearestZoneSearch,this.estimatedFullScanSeparationCount=v.estimatedFullScanSeparationCount,this.estimatedIndexedCandidateSeparationCount=v.estimatedIndexedCandidateSeparationCount,this.estimatedIndexedAxisSeparationCount=v.estimatedIndexedAxisSeparationCount,this.estimatedIndexedSeparationCount=v.estimatedIndexedSeparationCount,this.indexedRadixSortCount=v.indexedRadixSortCount,r(f,`maximumClusters`,this.maximumClusters,1,64),r(f,`maximumPermutations`,g,1,ie);let y=this.zones*this.timeBuckets;t(f,`cases`,u.cases,y),this.model===`poisson`&&t(f,`baseline`,u.baseline,y),this.model===`bernoulli`&&t(f,`controls`,u.controls,y);let b=Math.floor(fe/y)-1;s(f,b>=1,`zones * timeBuckets received ${y}; must be <= ${fe/2}; reduce zones or timeBuckets`),this.batchReplicates=Math.min(g,pe,b,n??1/0),this.batchCount=Math.ceil(g/this.batchReplicates),this.parallelDraws=(u.parallelDraws??!1)&&this.model!==`poisson`,this.temporalMode=u.temporalMode===void 0?`retrospective`:u.temporalMode,s(f,this.temporalMode===`retrospective`||this.temporalMode===`prospective`,`temporalMode received ${String(this.temporalMode)}; expected retrospective, prospective`,{code:`INVALID_OPTION`,path:`temporalMode`,received:this.temporalMode,expected:{values:[`retrospective`,`prospective`]}}),s(f,this.batchCount<=me,`maximumPermutations received ${g}; needs ${this.batchCount} batches of ${this.batchReplicates}, maximum ${me}; reduce maximumPermutations or cells`),this.estimatedCommandNodeCount=2057+(this.nearestZoneSearch===`indexed`?w:1)+4*this.batchCount+4*this.maximumClusters,a(f,this.estimatedCommandNodeCount),r(f,`parameters.length`,u.parameters.length,8),r(f,`output.clusterIndices.length`,m.clusterIndices.length,this.maximumClusters*4),r(f,`output.clusterStatistics.length`,m.clusterStatistics.length,this.maximumClusters*8),r(f,`output.statistics.length`,m.statistics.length,g+1),r(f,`output.summary.length`,m.summary.length,4),m.zoneStatistics&&(i(m.zoneStatistics,[`float32`],`${f} output.zoneStatistics`),r(f,`output.zoneStatistics.length`,m.zoneStatistics.length,this.zones));let S=[m.clusterIndices,m.clusterStatistics,m.statistics,m.summary,...m.zoneStatistics?[m.zoneStatistics]:[]];o(f,S,[u.positions,u.cases,...u.baseline?[u.baseline]:[],...u.controls?[u.controls]:[],u.parameters]),s(f,new Set(S.map(e=>e.buffer)).size===S.length,`outputs must use separate buffers; received ${new Set(S.map(e=>e.buffer)).size} buffers for ${S.length} outputs`),u.output.status&&(i(u.output.status.invalidCount,[`uint32`],`${f} output.status.invalidCount`),r(f,`output.status.invalidCount.length`,u.output.status.invalidCount.length,1),o(f,[u.output.status.invalidCount],[u.positions,u.cases,u.baseline,u.controls,u.parameters])),d(f,{clusterIndices:u.output.clusterIndices,clusterStatistics:u.output.clusterStatistics,statistics:u.output.statistics,summary:u.output.summary,zoneStatistics:u.output.zoneStatistics,invalidCount:u.output.status?.invalidCount})}getInferenceMetadata(e){U(e);let t=e.rateDirection??`high`;return{alternative:t===`high`?`greater`:t===`low`?`lesser`:`two-sided`,permutationCount:Math.min(e.permutationCount,this.props.maximumPermutations),seed:e.seed,multipleTesting:`none`,pValueConstruction:`upper-tail-count`,testedRowsDefinition:this.temporalMode===`prospective`?`every prospective window: a center zone, its nearest zones within maximumPopulationFraction of the population, and a run of consecutive time buckets ending at the last bucket, within maximumTimeBuckets; p-values are Monte Carlo maxima over all those windows; no adjustment for earlier analyses`:`every window: a center zone, its nearest zones within maximumPopulationFraction of the population, and a run of consecutive time buckets within maximumTimeBuckets; p-values are Monte Carlo maxima over all windows`}}getCommandNodes(e){let t=ve(this,e);return ye(t),Se(t,be(t),xe(t)),Ce(t),we(t),t.nodes}};function ve(t,n){let{id:r,props:i,zones:a,timeBuckets:o,listLength:s,usableZones:l,maximumClusters:d,model:p}=t,h=a*s+(l<a?(p===`space-time-permutation`?2:12)*a:0);u(n,r,i,{"cell scratch":a*o*4,"neighbor scratch":a*s*4,"distance scratch":h*4,"replicate table":(t.batchReplicates+1)*a*o*4,"center records":a*10*4});let v=t.temporalMode===`prospective`,y={context:t.spatialContext,geographic:t.spatialContext.coordinateSpace===`longitude-latitude`,sphereRadius:k(t.spatialContext)},b=A(y),{positions:x,cases:C,parameters:w,maximumPermutations:E}=i,{clusterIndices:D,clusterStatistics:O,statistics:j,summary:M,zoneStatistics:N}=i.output;e(r,n,[x,C,...i.baseline?[i.baseline]:[],...i.controls?[i.controls]:[],w,D,O,j,M,...N?[N]:[]]);let P=a*o,F=Math.min(le,P),te=Math.ceil(P/F),I=Math.min(le,a),ne=Math.ceil(a/I),{batchReplicates:L,batchCount:re}=t,R=L+1,z=(e,t)=>m(n,`${r}-${e}`,`uint32`,t),B=(e,t)=>m(n,`${r}-${e}`,`float32`,t),ie=z(`neighbors`,a*s),ae=B(`distances`,h),oe=z(`members`,a),V=B(`weights`,P),se=p===`poisson`?z(`baseline-maximum`,2):null,H=p===`bernoulli`?z(`population`,P):null,U=p===`space-time-permutation`?z(`zone-totals`,a):null,W=p===`space-time-permutation`?z(`bucket-totals`,o):null,G=t.parallelDraws&&p===`space-time-permutation`?z(`zone-cumulative`,a):null,K=t.parallelDraws&&p===`space-time-permutation`?z(`bucket-cumulative`,o):null,ce=p===`space-time-permutation`?z(`bucket-margin-prefixes`,P):null,Y=B(`block-baseline`,F),fe=z(`block-cases`,F),pe=z(`totals`,he+(p===`space-time-permutation`?0:10)),me=z(`cumulative`,P),_e=z(`counts`,R*P),ve=Math.ceil(a/Z),ye=z(`center-best`,a*X+a*2),be=z(`alive`,a),xe=z(`partials`,I*2),Se=z(`state`,8),Ce=[s,a,I],we=Ce.map(g),Q=Ce.map((e,t)=>T(q,Math.max(e,1),we[t],n.device.limits.maxComputeWorkgroupsPerDimension)),$=m(n,`${r}-round-dispatch`,`uint32`,3*Q.length,f.STORAGE|f.INDIRECT),Te=e=>({workgroupSize:we[e],condition:{id:`${r}-round-gate-${e}`,source:`gpu`,mode:`indirect`,buffer:$.buffer,byteOffset:$.byteOffset+e*12},extraResources:[{buffer:$,usage:`indirect`}]}),Ee=Q.map((e,t)=>`roundDispatch[roundDispatchOffset + ${3*t}u] = ${e.x}u;
    roundDispatch[roundDispatchOffset + ${3*t+1}u] = ${e.y}u;
    roundDispatch[roundDispatchOffset + ${3*t+2}u] = ${e.z}u;`).join(`
    `),De=Q.map((e,t)=>`roundDispatch[roundDispatchOffset + ${3*t}u] = 0u;`).join(` `),Oe=t.parallelDraws,ke=Oe?L*de*J:p===`poisson`?L*ue:L,Ae=_(n,{id:`${r}-batch-dispatch`,operation:q,shapes:[[L*P],Oe?[ke,J]:[ke],[L*ve*Z,Z]]}),je=`${c}
const MAXIMUM_COUNT: u32 = ${ge}u;

const ZONES: u32 = ${a}u;
const LIST: u32 = ${s}u;
const USABLE: u32 = ${l}u;
const BUCKETS: u32 = ${o}u;
const CELLS: u32 = ${P}u;
const BLOCKS: u32 = ${F}u;
const CELLS_PER_BLOCK: u32 = ${te}u;
const ZONE_BLOCKS: u32 = ${I}u;
const ZONES_PER_BLOCK: u32 = ${ne}u;
const MAXIMUM_PERMUTATIONS: u32 = ${E}u;
const BATCH_REPLICATES: u32 = ${L}u;
const CENTER_WORDS: u32 = ${X}u;
const WINDOW_INFO_START: u32 = ${a*X}u;
const NO_CENTER: u32 = 0xffffffffu;
// Weight of one cell in the integer cumulative table: its baseline share of 2^31, rounded to nearest.
fn getCellWeight(cellBaseline: f32, totalBaseline: f32) -> u32 {
  if (!(totalBaseline > 0.0) || !(cellBaseline > 0.0)) {
    return 0u;
  }
  return u32(floor(cellBaseline / totalBaseline * 2147483648.0 + 0.5));
}`,Me=`${je}
fn readSeedKey() -> vec2<u32> {
  return vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
}
fn readPermutations() -> u32 {
  return clamp(parameters[parametersOffset + 2u], 1u, MAXIMUM_PERMUTATIONS);
}
fn readMaximumFraction() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 3u]);
}
fn readMaximumZones() -> u32 {
  return clamp(parameters[parametersOffset + 4u], 1u, USABLE);
}
// 0 selects the default, 50% of the study period.
fn readMaximumBuckets() -> u32 {
  let requested = parameters[parametersOffset + 5u];
  if (requested == 0u) {
    return max(1u, BUCKETS / 2u);
  }
  return clamp(requested, 1u, BUCKETS);
}
fn readWindowShape() -> u32 {
  return parameters[parametersOffset + 6u];
}
fn readRateDirection() -> u32 {
  return parameters[parametersOffset + 7u];
}`,Ne=`${ee}
fn isDirected(observed: f32, expected: f32, direction: u32) -> bool {
  if (direction == 0u) {
    return observed > expected;
  }
  if (direction == 1u) {
    return observed < expected;
  }
  return observed != expected;
}
// Poisson divides to a bounded baseline fraction before multiplying by the case total.
fn getExpectedCases(windowWeight: f32, totalCases: f32, totalWeight: f32) -> f32 {
  if (windowWeight == totalWeight) { return totalCases; }
  return ${p===`poisson`?`(windowWeight / totalWeight) * totalCases`:`windowWeight * totalCases / totalWeight`};
}`,Pe=p===`bernoulli`?`${Ne}
// Kulldorff (1997) Bernoulli LLR as the sum of o ln(o/e) over the 2x2 table of
// (cases, controls) x (inside, outside), with e = row total * column total / N.
fn getLogLikelihoodRatio(observed: f32, windowWeight: f32, totalCases: f32, totalWeight: f32, direction: u32) -> f32 {
  let outside = totalWeight - windowWeight;
  if (!(windowWeight > 0.0) || !(outside > 0.0)) {
    return 0.0;
  }
  let expectedInside = getExpectedCases(windowWeight, totalCases, totalWeight);
  if (!isDirected(observed, expectedInside, direction)) {
    return 0.0;
  }
  let totalControls = totalWeight - totalCases;
  let ratio = getObservedTerm(observed, expectedInside) +
    getObservedTerm(max(windowWeight - observed, 0.0), windowWeight * totalControls / totalWeight) +
    getObservedTerm(totalCases - observed, outside * totalCases / totalWeight) +
    getObservedTerm(max(totalControls - windowWeight + observed, 0.0), outside * totalControls / totalWeight);
  return max(ratio, 0.0);
}`:`${Ne}
// Poisson LLR c ln(c/e) + (C - c) ln((C - c)/(C - e)); the space-time permutation model passes the
// window's e = (zone totals * bucket totals / C) as the window weight of a total weight C.
fn getLogLikelihoodRatio(observed: f32, windowWeight: f32, totalCases: f32, totalWeight: f32, direction: u32) -> f32 {
  let expected = getExpectedCases(windowWeight, totalCases, totalWeight);
  if (!(expected > 0.0) || !isDirected(observed, expected, direction)) {
    return 0.0;
  }
  // A window holding the whole expectation leaves no outside cell; its LLR is never positive.
  if (!(totalCases - expected > 0.0)) {
    return 0.0;
  }
  let ratio = getObservedTerm(observed, expected) +
    getObservedTerm(max(totalCases - observed, 0.0), totalCases - expected);
  return max(ratio, 0.0);
}`,Fe=e=>p===`bernoulli`?`population[populationOffset + ${e}]`:`getCellWeight(baseline[baselineOffset + ${e}], totalBaseline)`,Ie=H?{name:`population`,view:H,type:`u32`,access:`read`}:{name:`baseline`,view:V,type:`f32`,access:`read`},Le=()=>S(n,{id:`${r}-nearest`,operation:q,positions:x,neighbors:ie,distances:ae,zones:a,listLength:s,separationWGSL:b,geographic:t.spatialContext.coordinateSpace===`longitude-latitude`,nearestZoneSearch:t.nearestZoneSearch,...l<a?{boundaryPopulation:{view:U??V,integer:p===`space-time-permutation`,exact:p!==`space-time-permutation`,buckets:p===`space-time-permutation`?1:o}}:{}});return{graph:n,id:r,props:i,zones:a,timeBuckets:o,listLength:s,usableZones:l,maximumClusters:d,model:p,prospective:v,separationWGSL:b,cases:C,parameters:w,clusterIndices:D,clusterStatistics:O,statistics:j,summary:M,zoneStatistics:N,cells:P,blocks:F,zoneBlocks:I,batchReplicates:L,batchCount:re,u32:z,neighbors:ie,distances:ae,members:oe,weights:V,baselineMaximum:se,population:H,zoneTotals:U,bucketTotals:W,zoneCumulative:G,bucketCumulative:K,bucketMarginPrefixes:ce,blockBaseline:Y,blockCases:fe,totals:pe,cumulative:me,counts:_e,evaluateGroups:ve,centerBest:ye,alive:be,partials:xe,state:Se,roundGate:$,getRoundGate:Te,armRoundGateWGSL:Ee,disarmRoundGateWGSL:De,parallelDraws:Oe,drawInvocationCount:ke,batchGate:Ae,common:je,withParameters:Me,likelihood:Pe,cellWeight:Fe,cellWeightBinding:Ie,createNearestNodes:Le,nodes:l<a?[]:Le()}}function ye(e){let{graph:t,id:n,props:r,zones:i,timeBuckets:a,model:o,cases:s,cells:u,blocks:d,u32:f,weights:p,baselineMaximum:m,population:h,zoneTotals:g,bucketTotals:_,zoneCumulative:v,bucketCumulative:b,bucketMarginPrefixes:x,blockBaseline:S,blockCases:C,totals:w,cumulative:T,common:D,cellWeight:O,cellWeightBinding:k,nodes:A}=e;if(o===`poisson`&&A.push(y(t,{id:`${n}-baseline-maximum-clear`,operation:q,view:m,type:`u32`,value:`0u`}),E(t,{id:`${n}-baseline-block-maximum`,operation:q,variant:`baseline-block-maximum`,bindings:[{name:`rawBaseline`,view:r.baseline,type:`u32`,access:`read`},{name:`cases`,view:s,type:`u32`,access:`read`},{name:`baselineMaximum`,view:m,type:`atomic<u32>`,access:`read_write`}],invocationCount:d,declarations:`${D}\n${K}`,body:`var maximum = 0u;
  var invalid = 0u;
  let first = index * CELLS_PER_BLOCK;
  for (var cell = first; cell < min(first + CELLS_PER_BLOCK, CELLS); cell++) {
    let bits = rawBaseline[rawBaselineOffset + cell];
    if (isScanBaselineValid(bits)) {
      maximum = max(maximum, bits & 0x7fffffffu);
    } else {
      invalid++;
    }
    // A positive observation at exactly zero exposure is impossible under the conditional null.
    // Test raw magnitude bits so a positive subnormal is never mistaken for zero by Metal.
    if ((bits & 0x7fffffffu) == 0u && cases[casesOffset + cell] > 0u) { invalid++; }
  }
  // Nonnegative float32 bits have the same order as uint32; at most 256 blocks contend.
  atomicMax(&baselineMaximum[baselineMaximumOffset], maximum);
  if (invalid != 0u) {
    atomicAdd(&baselineMaximum[baselineMaximumOffset + 1u], invalid);
  }`}),E(t,{id:`${n}-baseline-normalize`,operation:q,variant:`baseline-normalize`,bindings:[{name:`rawBaseline`,view:r.baseline,type:`u32`,access:`read`},{name:`baselineMaximum`,view:m,type:`u32`,access:`read`},{name:`normalizedBaseline`,view:p,type:`f32`,access:`read_write`}],invocationCount:u,declarations:`${D}\n${K}`,body:`let bits = rawBaseline[rawBaselineOffset + index];
  // An invalid cell is left out of the normaliser and the sums; the frame is reported invalid.
  normalizedBaseline[normalizedBaselineOffset + index] = select(0.0, getScaledScanBaseline(
    bits & 0x7fffffffu, baselineMaximum[baselineMaximumOffset]), isScanBaselineValid(bits));`}),E(t,{id:`${n}-baseline-scaling-loss`,operation:q,variant:`baseline-scaling-loss`,invocationCount:u,bindings:[{name:`rawBaseline`,view:r.baseline,type:`u32`,access:`read`},{name:`baselineMaximum`,view:m,type:`atomic<u32>`,access:`read_write`}],declarations:K,body:`if (hasScanBaselineScalingLoss(rawBaseline[rawBaselineOffset + index], atomicLoad(&baselineMaximum[baselineMaximumOffset]))) {
    atomicAdd(&baselineMaximum[baselineMaximumOffset + 1u], 1u);
  }`})),o===`bernoulli`&&A.push(E(t,{id:`${n}-population`,operation:q,variant:`population`,bindings:[{name:`cases`,view:s,type:`u32`,access:`read`},{name:`controls`,view:r.controls,type:`u32`,access:`read`},{name:`population`,view:h,type:`u32`,access:`read_write`},{name:`weights`,view:p,type:`f32`,access:`read_write`}],invocationCount:u,declarations:D,body:`let cellPopulation = getSaturatedScanSum(cases[casesOffset + index], controls[controlsOffset + index]);
  population[populationOffset + index] = cellPopulation;
  weights[weightsOffset + index] = f32(cellPopulation);`})),o===`space-time-permutation`&&(A.push(E(t,{id:`${n}-margins`,operation:q,variant:`margins`,bindings:[{name:`cases`,view:s,type:`u32`,access:`read`},{name:`zoneTotals`,view:g,type:`u32`,access:`read_write`}],invocationCount:i,declarations:D,body:`if (index < ZONES) {
    var zoneSum = 0u;
    for (var bucket = 0u; bucket < BUCKETS; bucket++) {
      zoneSum = getSaturatedScanSum(zoneSum, cases[casesOffset + index * BUCKETS + bucket]);
    }
    zoneTotals[zoneTotalsOffset + index] = zoneSum;
  }
`}),...W(t,{id:`${n}-bucket-margin-prefix`,operation:q,input:s,output:x,rowCount:i,laneCount:a}),E(t,{id:`${n}-bucket-margins`,operation:q,variant:`bucket-margins`,invocationCount:a,bindings:[{name:`prefixes`,view:x,type:`u32`,access:`read`},{name:`bucketTotals`,view:_,type:`u32`,access:`read_write`}],body:`bucketTotals[bucketTotalsOffset + index] = prefixes[prefixesOffset + ${(i-1)*a}u + index];`}),E(t,{id:`${n}-weights`,operation:q,variant:`weights`,bindings:[{name:`zoneTotals`,view:g,type:`u32`,access:`read`},{name:`bucketTotals`,view:_,type:`u32`,access:`read`},{name:`weights`,view:p,type:`f32`,access:`read_write`}],invocationCount:u,declarations:D,body:`let zone = index / BUCKETS;
  let bucket = index - zone * BUCKETS;
  var total = 0u;
  for (var other = 0u; other < BUCKETS; other++) {
    total = getSaturatedScanSum(total, bucketTotals[bucketTotalsOffset + other]);
  }
  weights[weightsOffset + index] = select(
    0.0,
    f32(zoneTotals[zoneTotalsOffset + zone]) * f32(bucketTotals[bucketTotalsOffset + bucket]) / f32(total),
    total > 0u
  );`})),v&&b&&A.push(...W(t,{id:`${n}-zone-cumulative`,operation:q,input:g,output:v,rowCount:i}),...W(t,{id:`${n}-bucket-cumulative`,operation:q,input:_,output:b,rowCount:a}))),A.push(E(t,{id:`${n}-block-totals`,operation:q,variant:`block-totals`,bindings:[{name:`baseline`,view:p,type:`f32`,access:`read`},{name:`cases`,view:s,type:`u32`,access:`read`},{name:`blockBaseline`,view:S,type:`f32`,access:`read_write`},{name:`blockCases`,view:C,type:`u32`,access:`read_write`}],invocationCount:d,declarations:D,body:`var baselineSum = 0.0;
  var caseSum = 0u;
  let first = index * CELLS_PER_BLOCK;
  for (var cell = first; cell < min(first + CELLS_PER_BLOCK, CELLS); cell++) {
    baselineSum += baseline[baselineOffset + cell];
    caseSum = getSaturatedScanSum(caseSum, cases[casesOffset + cell]);
  }
  blockBaseline[blockBaselineOffset + index] = baselineSum;
  blockCases[blockCasesOffset + index] = caseSum;`}),E(t,{id:`${n}-totals`,operation:q,variant:`totals`,bindings:[{name:`blockBaseline`,view:S,type:`f32`,access:`read`},{name:`blockCases`,view:C,type:`u32`,access:`read`},{name:`totals`,view:w,type:`u32`,access:`read_write`}],invocationCount:1,declarations:D,body:`var baselineSum = 0.0;
  var caseSum = 0u;
  for (var blockIndex = 0u; blockIndex < BLOCKS; blockIndex++) {
    baselineSum += blockBaseline[blockBaselineOffset + blockIndex];
    caseSum = getSaturatedScanSum(caseSum, blockCases[blockCasesOffset + blockIndex]);
  }
  totals[totalsOffset + 5u] = u32(caseSum > MAXIMUM_COUNT);
  totals[totalsOffset + 6u] = caseSum;
  totals[totalsOffset] = select(caseSum, 0u, caseSum > MAXIMUM_COUNT);
  totals[totalsOffset + 1u] = bitcast<u32>(baselineSum);
  totals[totalsOffset + 2u] = 0u;
  totals[totalsOffset + 3u] = 0u;
  totals[totalsOffset + 4u] = 0u;`})),o!==`space-time-permutation`&&A.push(...z(t,{id:n,operation:q,baseline:p,totals:w,cells:u,blocks:d})),o!==`space-time-permutation`){let e=h;e||(e=f(`cell-weights`,u),A.push(E(t,{id:`${n}-cell-weights`,operation:q,variant:`cell-weights`,bindings:[k,{name:`totals`,view:w,type:`u32`,access:`read`},{name:`cellWeights`,view:e,type:`u32`,access:`read_write`}],invocationCount:u,declarations:D,body:`let totalBaseline = bitcast<f32>(totals[totalsOffset + 1u]);
  cellWeights[cellWeightsOffset + index] = ${O(`index`)};`}))),A.push(...l(t,{id:`${n}-cumulative`,operation:q,counts:e,offsets:T,total:w,totalRow:2,rowCount:u}),E(t,{id:`${n}-cumulative-inclusive`,operation:q,variant:`cumulative-inclusive`,invocationCount:u,bindings:[{name:`cumulative`,view:T,type:`u32`,access:`read_write`},{name:`cellWeights`,view:e,type:`u32`,access:`read`}],declarations:c,body:`cumulative[cumulativeOffset + index] = getSaturatedScanSum(cumulative[cumulativeOffset + index], cellWeights[cellWeightsOffset + index]);`}),E(t,{id:`${n}-weight-total`,operation:q,variant:`weight-total`,bindings:[{name:`cumulative`,view:T,type:`u32`,access:`read`},...m?[{name:`baselineMaximum`,view:m,type:`u32`,access:`read`}]:[],{name:`totals`,view:w,type:`u32`,access:`read_write`}],invocationCount:1,declarations:D,body:`let weightTotal = cumulative[cumulativeOffset + ${u-1}u];
  totals[totalsOffset + 2u] = weightTotal;
  totals[totalsOffset + 5u] = max(totals[totalsOffset + 5u], max(u32(weightTotal > MAXIMUM_COUNT), ${m?`baselineMaximum[baselineMaximumOffset + 1u]`:`0u`}));
  if (totals[totalsOffset + 5u] != 0u) { totals[totalsOffset] = 0u; }`}))}}function be(e){let{graph:t,id:n,model:r,parameters:i,population:a,zoneTotals:o,bucketTotals:s,zoneCumulative:c,bucketCumulative:l,totals:u,cumulative:d,counts:f,parallelDraws:p,drawInvocationCount:m,batchGate:h,withParameters:g}=e,_;return _=r===`poisson`?e=>E(t,{id:`${n}-scatter-${e}`,...h.getGate(1),operation:q,variant:`scatter`,bindings:[{name:`parameters`,view:i,type:`u32`,access:`read`},{name:`totals`,view:u,type:`u32`,access:`read`},{name:`cumulative`,view:d,type:`u32`,access:`read`},{name:`counts`,view:f,type:`atomic<u32>`,access:`read_write`}],invocationCount:m,declarations:`${j}
${G}
${g}
const CASE_BLOCKS: u32 = ${ue}u;
const SCAN_STREAM: u32 = ${Y}u;`,body:`let localReplicate = index / CASE_BLOCKS;
  let replicate = totals[totalsOffset + 4u] + localReplicate;
  let blockIndex = index - localReplicate * CASE_BLOCKS;
  let totalCases = totals[totalsOffset];
  let totalWeight = totals[totalsOffset + 2u];
  if (replicate >= readPermutations() || totalWeight == 0u) {
    return;
  }
  let interval = getScanDrawInterval(totalCases, CASE_BLOCKS, blockIndex);
  let first = interval.first;
  let stop = interval.stop;
  var stream = createPhiloxStream(readSeedKey(), replicate, blockIndex, SCAN_STREAM);
  for (var draw = first; draw < stop; draw++) {
    // Multiply-high without rejection on purpose: the f32 weight total differs by an ulp between
    // devices, and a rejection test would turn that into a different stream. The bias is below one
    // part in the smallest cell weight (cells hold at least hundreds of units of 2^31).
    let drawTarget = getPhiloxMultiplyHigh(nextPhiloxUint32(&stream), totalWeight);
    var low = 0u;
    var high = CELLS;
    while (low < high) {
      let middle = low + (high - low) / 2u;
      if (cumulative[cumulativeOffset + middle] > drawTarget) {
        high = middle;
      } else {
        low = middle + 1u;
      }
    }
    atomicAdd(&counts[countsOffset + (localReplicate + 1u) * CELLS + low], 1u);
  }`}):p&&r===`bernoulli`?e=>E(t,{id:`${n}-draw-labels-parallel-${e}`,...h.getGate(1),operation:q,variant:`draw-labels-parallel`,bindings:[{name:`parameters`,view:i,type:`u32`,access:`read`},{name:`totals`,view:u,type:`u32`,access:`read`},{name:`cumulative`,view:d,type:`u32`,access:`read`},{name:`counts`,view:f,type:`atomic<u32>`,access:`read_write`}],workgroupSize:J,invocationCount:m,guardIndex:!1,declarations:`${j}
${M(Y,198)}
${G}
${g}
const DRAW_BLOCKS: u32 = ${de}u;
const DRAW_SIZE: u32 = ${J}u;`,body:`let workgroup = index / DRAW_SIZE;
  let localReplicate = workgroup / DRAW_BLOCKS;
  let block = workgroup - localReplicate * DRAW_BLOCKS;
  let replicate = totals[totalsOffset + 4u] + localReplicate;
  let totalCases = totals[totalsOffset];
  let totalPopulation = totals[totalsOffset + 2u];
  let isLive = index < INVOCATION_COUNT && replicate < readPermutations() && totalPopulation > 0u;
  if (isLive) {
    loadSwapOrNotRounds(readSeedKey(), replicate, totalPopulation, localInvocationIndex, DRAW_SIZE);
  }
  workgroupBarrier();
  if (!isLive) {
    return;
  }
  let interval = getScanDrawInterval(totalCases, DRAW_BLOCKS, block);
  // Iterate relative positions: adding a lane or incrementing an absolute draw can wrap at uint32.
  for (var position = localInvocationIndex; position < interval.stop - interval.first; position += DRAW_SIZE) {
    let draw = interval.first + position;
    let individual = getSwapOrNotPermutationIndex(draw, totalPopulation);
    var low = 0u;
    var high = CELLS;
    while (low < high) {
      let middle = low + (high - low) / 2u;
      if (cumulative[cumulativeOffset + middle] > individual) {
        high = middle;
      } else {
        low = middle + 1u;
      }
    }
    atomicAdd(&counts[countsOffset + (localReplicate + 1u) * CELLS + low], 1u);
  }`}):p?e=>E(t,{id:`${n}-draw-times-parallel-${e}`,...h.getGate(1),operation:q,variant:`draw-times-parallel`,bindings:[{name:`parameters`,view:i,type:`u32`,access:`read`},{name:`totals`,view:u,type:`u32`,access:`read`},{name:`zoneCumulative`,view:c,type:`u32`,access:`read`},{name:`bucketCumulative`,view:l,type:`u32`,access:`read`},{name:`counts`,view:f,type:`atomic<u32>`,access:`read_write`}],workgroupSize:J,invocationCount:m,guardIndex:!1,declarations:`${j}
${M(Y,198)}
${G}
${g}
const DRAW_BLOCKS: u32 = ${de}u;
const DRAW_SIZE: u32 = ${J}u;`,body:`let workgroup = index / DRAW_SIZE;
  let localReplicate = workgroup / DRAW_BLOCKS;
  let block = workgroup - localReplicate * DRAW_BLOCKS;
  let replicate = totals[totalsOffset + 4u] + localReplicate;
  let totalCases = totals[totalsOffset];
  let isLive = index < INVOCATION_COUNT && replicate < readPermutations() && totalCases > 0u;
  if (isLive) {
    loadSwapOrNotRounds(readSeedKey(), replicate, totalCases, localInvocationIndex, DRAW_SIZE);
  }
  workgroupBarrier();
  if (!isLive) {
    return;
  }
  let interval = getScanDrawInterval(totalCases, DRAW_BLOCKS, block);
  // Iterate relative positions: adding a lane or incrementing an absolute draw can wrap at uint32.
  for (var position = localInvocationIndex; position < interval.stop - interval.first; position += DRAW_SIZE) {
    let draw = interval.first + position;
    var zoneLow = 0u;
    var zoneHigh = ZONES;
    while (zoneLow < zoneHigh) {
      let middle = zoneLow + (zoneHigh - zoneLow) / 2u;
      if (zoneCumulative[zoneCumulativeOffset + middle] > draw) {
        zoneHigh = middle;
      } else {
        zoneLow = middle + 1u;
      }
    }
    let rank = getSwapOrNotPermutationIndex(draw, totalCases);
    var bucketLow = 0u;
    var bucketHigh = BUCKETS;
    while (bucketLow < bucketHigh) {
      let middle = bucketLow + (bucketHigh - bucketLow) / 2u;
      if (bucketCumulative[bucketCumulativeOffset + middle] > rank) {
        bucketHigh = middle;
      } else {
        bucketLow = middle + 1u;
      }
    }
    atomicAdd(&counts[countsOffset + (localReplicate + 1u) * CELLS + zoneLow * BUCKETS + bucketLow], 1u);
  }`}):r===`bernoulli`?e=>E(t,{id:`${n}-draw-labels-${e}`,...h.getGate(1),operation:q,variant:`draw-labels`,bindings:[{name:`parameters`,view:i,type:`u32`,access:`read`},{name:`totals`,view:u,type:`u32`,access:`read`},{name:`cumulative`,view:d,type:`u32`,access:`read`},{name:`population`,view:a,type:`u32`,access:`read`},{name:`counts`,view:f,type:`u32`,access:`read_write`}],invocationCount:m,declarations:`${j}
${g}
const SCAN_STREAM: u32 = ${Y}u;`,body:`let localReplicate = index;
  let replicate = totals[totalsOffset + 4u] + localReplicate;
  let totalCases = totals[totalsOffset];
  let totalPopulation = totals[totalsOffset + 2u];
  if (replicate >= readPermutations() || totalPopulation == 0u) {
    return;
  }
  let complement = totalCases > totalPopulation - totalCases;
  let drawCount = select(totalCases, totalPopulation - totalCases, complement);
  var stream = createPhiloxStream(readSeedKey(), replicate, 0u, SCAN_STREAM);
  let row = countsOffset + (localReplicate + 1u) * CELLS;
  var drawn = 0u;
  while (drawn < drawCount) {
    let drawTarget = nextPhiloxBelow(&stream, totalPopulation);
    var low = 0u;
    var high = CELLS;
    while (low < high) {
      let middle = low + (high - low) / 2u;
      if (cumulative[cumulativeOffset + middle] > drawTarget) {
        high = middle;
      } else {
        low = middle + 1u;
      }
    }
    let cellPopulation = population[populationOffset + low];
    let unchosen = cellPopulation - counts[row + low];
    if (nextPhiloxBelow(&stream, max(cellPopulation, 1u)) < unchosen) {
      counts[row + low] += 1u;
      drawn++;
    }
  }
  if (complement) {
    for (var cell = 0u; cell < CELLS; cell++) {
      counts[row + cell] = population[populationOffset + cell] - counts[row + cell];
    }
  }`}):e=>E(t,{id:`${n}-draw-times-${e}`,...h.getGate(1),operation:q,variant:`draw-times`,bindings:[{name:`parameters`,view:i,type:`u32`,access:`read`},{name:`totals`,view:u,type:`u32`,access:`read`},{name:`zoneTotals`,view:o,type:`u32`,access:`read`},{name:`bucketTotals`,view:s,type:`u32`,access:`read`},{name:`counts`,view:f,type:`u32`,access:`read_write`}],invocationCount:m,declarations:`${j}
${g}
const SCAN_STREAM: u32 = ${Y}u;`,body:`let localReplicate = index;
  let replicate = totals[totalsOffset + 4u] + localReplicate;
  if (replicate >= readPermutations()) {
    return;
  }
  var remaining: array<u32, BUCKETS>;
  for (var bucket = 0u; bucket < BUCKETS; bucket++) {
    remaining[bucket] = bucketTotals[bucketTotalsOffset + bucket];
  }
  var left = totals[totalsOffset];
  var stream = createPhiloxStream(readSeedKey(), replicate, 0u, SCAN_STREAM);
  let row = countsOffset + (localReplicate + 1u) * CELLS;
  for (var zone = 0u; zone < ZONES; zone++) {
    let zoneCases = zoneTotals[zoneTotalsOffset + zone];
    for (var draw = 0u; draw < zoneCases; draw++) {
      let drawTarget = nextPhiloxBelow(&stream, left);
      var accumulated = 0u;
      var chosen = BUCKETS - 1u;
      for (var bucket = 0u; bucket < BUCKETS; bucket++) {
        accumulated += remaining[bucket];
        if (drawTarget < accumulated) {
          chosen = bucket;
          break;
        }
      }
      counts[row + zone * BUCKETS + chosen] += 1u;
      remaining[chosen] -= 1u;
      left -= 1u;
    }
  }`}),_}function xe(e){let{graph:t,id:n,zones:r,usableZones:i,model:a,prospective:o,separationWGSL:s,cases:c,parameters:l,statistics:u,cells:d,batchReplicates:f,neighbors:p,distances:m,weights:h,zoneTotals:g,totals:_,counts:v,evaluateGroups:y,centerBest:x,batchGate:S,common:w,withParameters:T,likelihood:D,createNearestNodes:O,nodes:k}=e;k.push(E(t,{id:`${n}-init-counts`,operation:q,variant:`init-counts`,bindings:[{name:`cases`,view:c,type:`u32`,access:`read`},{name:`counts`,view:v,type:`u32`,access:`read_write`},{name:`statistics`,view:u,type:`u32`,access:`read_write`},{name:`centerBest`,view:x,type:`u32`,access:`read_write`}],invocationCount:Math.max(d,u.length,r*X),declarations:`${w}
const STATISTIC_WORDS: u32 = ${u.length}u;`,body:`// Clear observed records on every encoding, including invalid frames.
  if (index < ZONES * CENTER_WORDS) { centerBest[centerBestOffset + index] = 0u; }
  if (index < CELLS) {
    counts[countsOffset + index] = cases[casesOffset + index];
  }
  if (index < STATISTIC_WORDS) {
    statistics[statisticsOffset + index] = 0u;
  }`})),i<r&&k.push(...O()),k.push(E(t,{id:`${n}-window-limit`,operation:q,variant:`window-limit`,bindings:[{name:`parameters`,view:l,type:`u32`,access:`read`},{name:`neighbors`,view:p,type:`u32`,access:`read`},...i<r?[{name:`distances`,view:m,type:`u32`,access:`read`}]:[],...a===`space-time-permutation`?[{name:`zoneTotals`,view:g,type:`u32`,access:`read`}]:[{name:`baseline`,view:h,type:`f32`,access:`read`}],{name:`totals`,view:_,type:`u32`,access:`read`},{name:`centerBest`,view:x,type:`u32`,access:`read_write`}],invocationCount:r,declarations:`${T}
${F}
${a===`space-time-permutation`?``:b+C}`,body:`${a===`space-time-permutation`?`// floor(C * fraction), exactly for the packed float32 fraction and uint32 margins.
  let fractionBits = bitcast<u32>(readMaximumFraction());
  let exponent = (fractionBits >> 23u) & 255u;
  let significand = (fractionBits & 0x7fffffu) | 0x800000u;
  let product = multiplyUint32Wide(totals[totalsOffset], significand);
  let scaled = shiftRightUint64(product, 150u - exponent);
  let limit = scaled.y;`:`preparePopulationLimit(readMaximumFraction());`}
  let maximumZones = readMaximumZones();
  let requestedMaximumZones = max(1u, parameters[parametersOffset + 4u]);
  let wholePopulation = readMaximumFraction() == 1.0;
  var populated = ${a===`space-time-permutation`?`0u`:`0.0`};${a===`space-time-permutation`?``:`
  resetBoundaryPopulation();`}
  var slots = 0u;
  var exceeded = false;
  for (var slot = 0u; slot < maximumZones; slot++) {
    let zone = neighbors[neighborsOffset + index * LIST + slot];
    ${a===`space-time-permutation`?`populated += zoneTotals[zoneTotalsOffset + zone];`:`for (var bucket = 0u; bucket < BUCKETS; bucket++) {
      addBoundaryPopulationBits(bitcast<u32>(baseline[baselineOffset + zone * BUCKETS + bucket]));
    }
    populated = readBoundaryPopulation();`}
    if (!wholePopulation && ${a===`space-time-permutation`?`populated > limit`:`!isBoundaryPopulationEligible()`}) {
      exceeded = true;
      break;
    }
    slots = slot + 1u;
  }
  var truncated = 0u;
  if (!exceeded && USABLE < ZONES && slots == USABLE && maximumZones == USABLE) {
    var nextZoneCount = USABLE + 1u;
    let zone = neighbors[neighborsOffset + index * LIST + USABLE];
    ${a===`space-time-permutation`?`populated += zoneTotals[zoneTotalsOffset + zone];`:`for (var bucket = 0u; bucket < BUCKETS; bucket++) {
      addBoundaryPopulationBits(bitcast<u32>(baseline[baselineOffset + zone * BUCKETS + bucket]));
    }
    populated = readBoundaryPopulation();`}
    ${i<r?`if (readWindowShape() == 0u) {
      // Discovery includes every member of the lookahead distance tie in this population.
      populated = ${a===`space-time-permutation`?``:`bitcast<f32>`}(distances[distancesOffset + ZONES * LIST + index]);
      nextZoneCount = distances[distancesOffset + ZONES * (LIST + 1u) + index];
      ${a===`space-time-permutation`?``:`for (var word = 0u; word < 10u; word++) {
        boundaryPopulationWords[word] = distances[distancesOffset + ZONES * (LIST + 2u) + index * 10u + word];
      }`}
    }`:``}
    truncated = select(0u, 1u, (wholePopulation || ${a===`space-time-permutation`?`populated <= limit`:`isBoundaryPopulationEligible()`}) && nextZoneCount <= requestedMaximumZones);
  }
  centerBest[centerBestOffset + WINDOW_INFO_START + index * 2u] = slots;
  centerBest[centerBestOffset + WINDOW_INFO_START + index * 2u + 1u] = truncated;`}));let A=(e,r)=>E(t,{id:e?`${n}-evaluate`:`${n}-batch-evaluate-${r}`,operation:q,variant:e?`evaluate`:`batch-evaluate`,...e?{}:S.getGate(2),bindings:[{name:`parameters`,view:l,type:`u32`,access:`read`},{name:`neighbors`,view:p,type:`u32`,access:`read`},{name:`distances`,view:m,type:`f32`,access:`read`},{name:`counts`,view:v,type:`u32`,access:`read`},{name:`baseline`,view:h,type:`f32`,access:`read`},{name:`totals`,view:_,type:`u32`,access:`read`},{name:`statistics`,view:u,type:`atomic<u32>`,access:`read_write`},{name:`centerBest`,view:x,type:`u32`,access:e?`read_write`:`read`}],invocationCount:(e?1:f)*y*Z,workgroupSize:Z,guardIndex:!1,declarations:`${T}
${D}
${a===`space-time-permutation`?``:b}
${e?s:``}
const EVALUATE_GROUPS: u32 = ${y}u;
const EVALUATE_SIZE: u32 = ${Z}u;
var<workgroup> maxima: array<f32, ${Z}>;`,body:`let group = index / EVALUATE_SIZE;
  let localReplicate = group / EVALUATE_GROUPS;
  let center = (group - localReplicate * EVALUATE_GROUPS) * EVALUATE_SIZE + localInvocationIndex;
  ${e?`let slot = 0u;
  let statisticRow = 0u;
  let isLive = true;`:`let replicate = totals[totalsOffset + 4u] + localReplicate;
  let slot = localReplicate + 1u;
  let statisticRow = replicate + 1u;
  let isLive = replicate < readPermutations();`}
  var best = 0.0;
  if (isLive && center < ZONES && totals[totalsOffset + 5u] == 0u) {
  let totalCases = f32(totals[totalsOffset]);
  let totalBaseline = bitcast<f32>(totals[totalsOffset + 1u]);
  let maximumBuckets = readMaximumBuckets();
  let direction = readRateDirection();
  let nearestShape = readWindowShape() == 1u;
  let windowSlots = centerBest[centerBestOffset + WINDOW_INFO_START + center * 2u];
  let slotStart = slot * CELLS;
  var caseSums: array<u32, BUCKETS>;
  var baselineSums: ${a===`space-time-permutation`?`array<f32, BUCKETS>`:`array<array<u32, 10>, BUCKETS>`};
  var bestZones = 0u;
  var bestFirst = 0u;
  var bestLast = 0u;
  var bestCases = 0.0;
  var bestExpected = 0.0;
  for (var slotIndex = 0u; slotIndex < windowSlots; slotIndex++) {
    let zone = neighbors[neighborsOffset + center * LIST + slotIndex];
    for (var bucket = 0u; bucket < BUCKETS; bucket++) {
      caseSums[bucket] = getSaturatedScanSum(caseSums[bucket], counts[countsOffset + slotStart + zone * BUCKETS + bucket]);
      ${a===`space-time-permutation`?`baselineSums[bucket] += baseline[baselineOffset + zone * BUCKETS + bucket];`:`for (var word = 0u; word < 10u; word++) { boundaryPopulationWords[word] = baselineSums[bucket][word]; }
      addBoundaryPopulationBits(bitcast<u32>(baseline[baselineOffset + zone * BUCKETS + bucket]));
      for (var word = 0u; word < 10u; word++) { baselineSums[bucket][word] = boundaryPopulationWords[word]; }`}
    }
    // A circle never ends between two zones at the same distance.
    let separated = nearestShape || slotIndex + 1u >= ZONES ||
      distances[distancesOffset + center * LIST + slotIndex] < distances[distancesOffset + center * LIST + slotIndex + 1u];
    if (!separated) {
      continue;
    }
    for (var first = ${o?`BUCKETS - min(maximumBuckets, BUCKETS)`:`0u`}; first < BUCKETS; first++) {
      var windowCases = 0u;
      var windowBaseline = 0.0;
      ${a===`space-time-permutation`?``:`resetBoundaryPopulation();`}
      for (var last = first; last < min(first + maximumBuckets, BUCKETS); last++) {
        windowCases = getSaturatedScanSum(windowCases, caseSums[last]);
        ${a===`space-time-permutation`?`windowBaseline += baselineSums[last];`:`for (var word = 0u; word < 10u; word++) { addBoundaryPopulationWord(word, baselineSums[last][word]); }
        windowBaseline = readBoundaryPopulation();`}
        ${o?`if (last != BUCKETS - 1u) { continue; }`:``}
        let ratio = getLogLikelihoodRatio(f32(windowCases), windowBaseline, totalCases, totalBaseline, direction);
        if (ratio > best) {
          best = ratio;
          bestZones = slotIndex + 1u;
          bestFirst = first;
          bestLast = last;
          bestCases = f32(windowCases);
          bestExpected = getExpectedCases(windowBaseline, totalCases, totalBaseline);
        }
      }
    }
  }
  ${e?`  if (slot == 0u) {
    let record = centerBestOffset + center * CENTER_WORDS;
    centerBest[record] = bitcast<u32>(best);
    centerBest[record + 1u] = bestZones;
    centerBest[record + 2u] = bestFirst;
    centerBest[record + 3u] = bestLast;
    centerBest[record + 4u] = bitcast<u32>(bestCases);
    centerBest[record + 5u] = bitcast<u32>(bestExpected);
    centerBest[record + 6u] = centerBest[centerBestOffset + WINDOW_INFO_START + center * 2u + 1u];
    // Squared radius in context units: decode the key of the farthest zone.
    centerBest[record + 7u] = select(
      0u,
      bitcast<u32>(getSquaredMeters(distances[distancesOffset + center * LIST + max(bestZones, 1u) - 1u])),
      bestZones > 0u
    );
  }
`:``}
  }
  // Workgroup max of the window maxima, then one atomicMax per workgroup: LLRs are
  // non-negative, so their f32 bits order as u32, and max is order independent (deterministic).
  maxima[localInvocationIndex] = best;
  workgroupBarrier();
  for (var stride = EVALUATE_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      maxima[localInvocationIndex] = max(maxima[localInvocationIndex], maxima[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u && maxima[0] > 0.0) {
    atomicMax(&statistics[statisticsOffset + statisticRow], bitcast<u32>(maxima[0]));
  }`});return k.push(A(!0,0)),A}function Se(e,t,n){let{graph:r,id:i,parameters:a,cells:o,batchReplicates:s,batchCount:c,totals:l,counts:u,batchGate:d,common:f,withParameters:p,nodes:m}=e;for(let e=0;e<c;e++)m.push(E(r,{id:`${i}-batch-control-${e}`,operation:q,variant:`batch-control`,bindings:[{name:`parameters`,view:a,type:`u32`,access:`read`},{name:`totals`,view:l,type:`u32`,access:`read_write`},d.binding],invocationCount:1,declarations:p,body:`let base = totals[totalsOffset + 3u];
  totals[totalsOffset + 4u] = base;
  totals[totalsOffset + 3u] = base + BATCH_REPLICATES;
  if (base < readPermutations() && totals[totalsOffset + 5u] == 0u) {
    ${d.armWGSL}
  } else {
    ${d.disarmWGSL}
  }`}),E(r,{id:`${i}-batch-clear-${e}`,operation:q,variant:`batch-clear`,...d.getGate(0),bindings:[{name:`counts`,view:u,type:`u32`,access:`read_write`}],invocationCount:s*o,declarations:f,body:`counts[countsOffset + CELLS + index] = 0u;`}),t(e),n(!1,e))}function Ce(e){let{graph:t,id:n,zones:r,listLength:i,maximumClusters:a,parameters:o,clusterIndices:s,clusterStatistics:c,statistics:l,zoneStatistics:u,zoneBlocks:d,neighbors:f,members:p,totals:m,centerBest:h,alive:g,partials:_,state:v,roundGate:y,getRoundGate:b,armRoundGateWGSL:x,disarmRoundGateWGSL:S,common:C,withParameters:w,nodes:T}=e;T.push(E(t,{id:`${n}-select-init`,operation:q,variant:`select-init`,bindings:[{name:`centerBest`,view:h,type:`u32`,access:`read`},{name:`alive`,view:g,type:`u32`,access:`read_write`},{name:`members`,view:p,type:`u32`,access:`read_write`},{name:`state`,view:v,type:`u32`,access:`read_write`},{name:`clusterIndices`,view:s,type:`u32`,access:`read_write`},{name:`clusterStatistics`,view:c,type:`f32`,access:`read_write`},{name:`roundDispatch`,view:y,type:`u32`,access:`read_write`},...u?[{name:`zoneStatistics`,view:u,type:`f32`,access:`read_write`}]:[]],invocationCount:Math.max(r,a,8),declarations:`${C}
const CLUSTERS: u32 = ${a}u;`,body:`if (index < ZONES) {
    let best = bitcast<f32>(centerBest[centerBestOffset + index * CENTER_WORDS]);
    alive[aliveOffset + index] = select(0u, 1u, best > 0.0);
    members[membersOffset + index] = 0u;
    ${u?`zoneStatistics[zoneStatisticsOffset + index] = best;`:``}
  }
  if (index < 8u) {
    state[stateOffset + index] = 0u;
  }
  if (index == 0u) {
    ${x}
  }
  if (index < CLUSTERS) {
    for (var word = 0u; word < 4u; word++) {
      clusterIndices[clusterIndicesOffset + index * 4u + word] = 0u;
    }
    for (var word = 0u; word < 8u; word++) {
      clusterStatistics[clusterStatisticsOffset + index * 8u + word] = 0.0;
    }
  }`})),T.push(E(t,{id:`${n}-select-validity`,operation:q,variant:`select-validity`,invocationCount:r,bindings:[{name:`totals`,view:m,type:`u32`,access:`read`},{name:`alive`,view:g,type:`u32`,access:`read_write`},{name:`state`,view:v,type:`u32`,access:`read_write`},{name:`roundDispatch`,view:y,type:`u32`,access:`read_write`}],body:`if (totals[totalsOffset + 5u] != 0u) {
        alive[aliveOffset + index] = 0u;
        if (index == 0u) { state[stateOffset + 4u] = 1u; ${S} }
      }`}));for(let e=0;e<a;e++)T.push(E(t,{id:`${n}-round-members-${e}`,operation:q,variant:`round-members`,...b(0),bindings:[{name:`state`,view:v,type:`u32`,access:`read`},{name:`neighbors`,view:f,type:`u32`,access:`read`},{name:`members`,view:p,type:`u32`,access:`read_write`}],invocationCount:i,declarations:C,body:`if (state[stateOffset + 3u] == 0u || index >= state[stateOffset + 2u]) {
    return;
  }
  let zone = neighbors[neighborsOffset + state[stateOffset + 1u] * LIST + index];
  members[membersOffset + zone] = 1u;`}),E(t,{id:`${n}-round-mask-${e}`,operation:q,variant:`round-mask`,...b(1),bindings:[{name:`state`,view:v,type:`u32`,access:`read`},{name:`neighbors`,view:f,type:`u32`,access:`read`},{name:`centerBest`,view:h,type:`u32`,access:`read`},{name:`members`,view:p,type:`u32`,access:`read`},{name:`alive`,view:g,type:`u32`,access:`read_write`}],invocationCount:r,declarations:C,body:`if (state[stateOffset + 3u] == 0u || alive[aliveOffset + index] == 0u) {
    return;
  }
  let ownZones = centerBest[centerBestOffset + index * CENTER_WORDS + 1u];
  for (var own = 0u; own < ownZones; own++) {
    if (members[membersOffset + neighbors[neighborsOffset + index * LIST + own]] == 1u) {
      alive[aliveOffset + index] = 0u;
      return;
    }
  }`}),E(t,{id:`${n}-round-partials-${e}`,operation:q,variant:`round-partials`,...b(2),bindings:[{name:`centerBest`,view:h,type:`u32`,access:`read`},{name:`alive`,view:g,type:`u32`,access:`read`},{name:`partials`,view:_,type:`u32`,access:`read_write`}],invocationCount:d,declarations:C,body:`var best = 0.0;
  var bestCenter = NO_CENTER;
  let first = index * ZONES_PER_BLOCK;
  for (var center = first; center < min(first + ZONES_PER_BLOCK, ZONES); center++) {
    let ratio = bitcast<f32>(centerBest[centerBestOffset + center * CENTER_WORDS]);
    if (alive[aliveOffset + center] == 1u && ratio > best) {
      best = ratio;
      bestCenter = center;
    }
  }
  partials[partialsOffset + index * 2u] = bitcast<u32>(best);
  partials[partialsOffset + index * 2u + 1u] = bestCenter;`}),E(t,{id:`${n}-round-select-${e}`,operation:q,variant:`round-select`,bindings:[{name:`parameters`,view:o,type:`u32`,access:`read`},{name:`partials`,view:_,type:`u32`,access:`read`},{name:`centerBest`,view:h,type:`u32`,access:`read`},{name:`roundDispatch`,view:y,type:`u32`,access:`read_write`},{name:`statistics`,view:l,type:`f32`,access:`read`},{name:`state`,view:v,type:`u32`,access:`read_write`},{name:`clusterIndices`,view:s,type:`u32`,access:`read_write`},{name:`clusterStatistics`,view:c,type:`f32`,access:`read_write`}],invocationCount:1,declarations:w,body:`if (state[stateOffset + 4u] == 1u) {
    return;
  }
  var best = 0.0;
  var bestCenter = NO_CENTER;
  for (var blockIndex = 0u; blockIndex < ZONE_BLOCKS; blockIndex++) {
    let ratio = bitcast<f32>(partials[partialsOffset + blockIndex * 2u]);
    let center = partials[partialsOffset + blockIndex * 2u + 1u];
    if (center != NO_CENTER && ratio > best) {
      best = ratio;
      bestCenter = center;
    }
  }
  if (bestCenter == NO_CENTER) {
    state[stateOffset + 3u] = 0u;
    state[stateOffset + 4u] = 1u;
    ${S}
    return;
  }
  let count = state[stateOffset];
  let record = centerBestOffset + bestCenter * CENTER_WORDS;
  let zoneCount = centerBest[record + 1u];
  let observed = bitcast<f32>(centerBest[record + 4u]);
  let expected = bitcast<f32>(centerBest[record + 5u]);
  var exceeding = 0u;
  let permutations = readPermutations();
  for (var replicate = 1u; replicate <= permutations; replicate++) {
    if (statistics[statisticsOffset + replicate] >= best) {
      exceeding++;
    }
  }
  clusterIndices[clusterIndicesOffset + count * 4u] = bestCenter;
  clusterIndices[clusterIndicesOffset + count * 4u + 1u] = zoneCount;
  clusterIndices[clusterIndicesOffset + count * 4u + 2u] = centerBest[record + 2u];
  clusterIndices[clusterIndicesOffset + count * 4u + 3u] = centerBest[record + 3u];
  let statisticStart = clusterStatisticsOffset + count * 8u;
  clusterStatistics[statisticStart] = best;
  clusterStatistics[statisticStart + 1u] = observed;
  clusterStatistics[statisticStart + 2u] = expected;
  clusterStatistics[statisticStart + 3u] = f32(exceeding + 1u) / f32(permutations + 1u);
  // Word 7 already holds squared distance in the context unit, not a separation key.
  clusterStatistics[statisticStart + 4u] = sqrt(bitcast<f32>(centerBest[record + 7u]));
  clusterStatistics[statisticStart + 5u] = observed / expected;
  clusterStatistics[statisticStart + 6u] = f32(centerBest[record + 6u]);
  state[stateOffset] = count + 1u;
  state[stateOffset + 1u] = bestCenter;
  state[stateOffset + 2u] = zoneCount;
  state[stateOffset + 3u] = 1u;`}))}function we(e){let{graph:t,id:n,props:r,zones:i,parameters:a,clusterStatistics:o,statistics:s,summary:c,zoneStatistics:l,u32:u,totals:d,centerBest:f,state:p,withParameters:m,nodes:h}=e,g=u(`center-overflow`,i),_=u(`center-overflow-prefix`,i);h.push(E(t,{id:`${n}-center-overflow`,operation:q,variant:`center-overflow`,invocationCount:i,bindings:[{name:`centerBest`,view:f,type:`u32`,access:`read`},{name:`centerOverflow`,view:g,type:`u32`,access:`read_write`}],body:`centerOverflow[centerOverflowOffset + index] = centerBest[centerBestOffset + index * ${X}u + 6u];`}),...W(t,{id:`${n}-overflow-prefix`,operation:q,input:g,output:_,rowCount:i})),h.push(E(t,{id:`${n}-summary`,operation:q,variant:`summary`,bindings:[{name:`parameters`,view:a,type:`u32`,access:`read`},{name:`state`,view:p,type:`u32`,access:`read`},{name:`totals`,view:d,type:`u32`,access:`read`},{name:`overflowPrefixes`,view:_,type:`u32`,access:`read`},{name:`summary`,view:c,type:`u32`,access:`read_write`}],invocationCount:1,declarations:m,body:`summary[summaryOffset] = state[stateOffset];
  summary[summaryOffset + 1u] = totals[totalsOffset + 6u];
  summary[summaryOffset + 2u] = select(readPermutations(), 0u, totals[totalsOffset + 5u] != 0u);
  summary[summaryOffset + 3u] = overflowPrefixes[overflowPrefixesOffset + ZONES - 1u];`})),h.push(E(t,{id:`${n}-invalid-count-status`,operation:q,variant:`invalid-count-status`,declarations:P,invocationCount:Math.max(s.length,o.length,l?.length??0),bindings:[{name:`totals`,view:d,type:`u32`,access:`read`},{name:`statistics`,view:s,type:`f32`,access:`read_write`},{name:`clusterStatistics`,view:o,type:`f32`,access:`read_write`},...l?[{name:`zoneStatistics`,view:l,type:`f32`,access:`read_write`}]:[],...r.output.status?[{name:`invalidCount`,view:r.output.status.invalidCount,type:`u32`,access:`read_write`}]:[]],body:`let invalid = totals[totalsOffset + 5u] != 0u;
${r.output.status?`if (index == 0u) { invalidCount[invalidCountOffset] = totals[totalsOffset + 5u]; }`:``}
if (invalid) {
 let missing = getNaN();
 if (index < ${s.length}u) { statistics[statisticsOffset + index] = missing; }
 if (index < ${o.length}u) { clusterStatistics[clusterStatisticsOffset + index] = missing; }
 ${l?`if (index < ${l.length}u) { zoneStatistics[zoneStatisticsOffset + index] = missing; }`:``}
}`}))}var Q=[[17001,-91.1877,39.9881,2148,34380],[17003,-89.3289,37.1804,121,2127],[17005,-89.4368,38.8884,417,9089],[17007,-88.8232,42.3236,1540,29579],[17009,-90.7506,39.962,166,2246],[17011,-89.5285,41.4046,979,16176],[17013,-90.6634,39.1684,108,1862],[17015,-89.9338,42.0684,371,6474],[17017,-90.2464,39.9707,475,6612],[17019,-88.1992,40.1396,6274,153990],[17021,-89.2788,39.5473,871,15673],[17023,-87.7871,39.3342,391,7702],[17025,-88.4887,38.7537,504,6670],[17027,-89.4244,38.6071,1165,18641],[17029,-88.2235,39.5195,1365,30204],[17031,-87.8167,41.84,161700,3241816],[17033,-87.7595,39.0027,492,8965],[17035,-88.2401,39.2744,335,5237],[17037,-88.7699,41.8933,3109,70859],[17039,-88.9097,40.1752,491,7854],[17041,-88.2185,39.7677,740,10744],[17043,-88.0859,41.8514,28918,522353],[17045,-87.7475,39.6808,432,8112],[17047,-88.0535,38.4161,128,2878],[17049,-88.5897,39.0594,1208,17970],[17051,-89.0245,39.0004,615,9934],[17053,-88.2236,40.5966,431,7009],[17055,-88.925,37.992,1185,18707],[17057,-90.2084,40.4728,814,15566],[17059,-88.2296,37.7643,97,2218],[17061,-90.3889,39.3591,296,5710],[17063,-88.4186,41.2856,1712,30875],[17065,-88.5388,38.0816,228,3995],[17067,-91.1633,40.4041,529,8181],[17069,-88.2689,37.5182,81,1610],[17071,-90.925,40.8189,164,2598],[17073,-90.1316,41.3528,1474,24143],[17075,-87.8248,40.747,793,12960],[17077,-89.3823,37.7859,1657,36579],[17079,-88.1544,39.0106,279,4386],[17081,-88.9241,38.2998,1244,17963],[17083,-90.3539,39.0886,504,11194],[17085,-90.2107,42.3655,463,8936],[17087,-88.8817,37.4593,321,5211],[17089,-88.4287,41.9383,16767,293706],[17091,-87.862,41.1378,3383,61523],[17093,-88.4285,41.591,4615,86156],[17095,-90.2132,40.9315,1431,24271],[17097,-88.0037,42.3225,19813,398813],[17099,-88.8862,41.3438,3353,56089],[17101,-87.7288,38.7194,338,6439],[17103,-89.2995,41.7456,1012,15682],[17105,-88.5577,40.8917,1188,18561],[17107,-89.3672,40.1241,746,15261],[17109,-90.6777,40.4567,735,18094],[17111,-88.4522,42.3244,9072,170305],[17113,-88.8464,40.4898,5083,118302],[17115,-88.9635,39.8606,3527,56336],[17117,-89.9243,39.2607,1172,22482],[17119,-89.9051,38.8299,7379,152458],[17121,-88.919,38.6497,1356,19074],[17123,-89.345,41.0329,349,5391],[17125,-89.9179,40.2397,276,6313],[17127,-88.7099,37.2207,314,6971],[17129,-89.8026,40.0274,342,6261],[17131,-90.743,41.2058,419,7718],[17133,-90.1759,38.2779,675,17900],[17135,-89.4779,39.2319,730,12626],[17137,-90.2024,39.7166,981,16705],[17139,-88.6209,39.6418,539,7696],[17141,-89.3223,42.0415,1557,26765],[17143,-89.7607,40.7878,6281,103501],[17145,-89.368,38.0849,553,9031],[17147,-88.5933,40.0134,467,8450],[17149,-90.8877,39.6227,503,7126],[17151,-88.5616,37.4136,81,1417],[17153,-89.1309,37.2263,148,2413],[17155,-89.2892,41.2021,133,2611],[17157,-89.8248,38.0509,836,13452],[17159,-88.0842,38.7125,477,7893],[17161,-90.5701,41.466,4740,77406],[17163,-89.9282,38.4711,7464,146650],[17165,-88.5412,37.7532,724,11808],[17167,-89.6617,39.7572,5841,110288],[17169,-90.611,40.1572,195,2940],[17171,-90.4781,39.6429,107,2440],[17173,-88.8061,39.3911,569,9768],[17175,-89.7972,41.0927,150,2487],[17177,-89.6623,42.3514,1148,21221],[17179,-89.5141,40.5075,3688,69508],[17181,-89.2555,37.4711,438,8115],[17183,-87.7328,40.1834,2546,36938],[17185,-87.8455,38.4412,223,5589],[17187,-90.6147,40.8492,583,9030],[17189,-89.4094,38.3533,359,6781],[17191,-88.4258,38.4295,477,7768],[17193,-88.1766,38.087,323,6650],[17195,-89.9156,41.7551,1655,27333],[17197,-87.9782,41.4449,20774,406133],[17199,-88.9299,37.7304,1931,35118],[17201,-89.1607,42.3364,9658,158310],[17203,-89.2091,40.7858,1178,20326]],$=1,Te=4,Ee=[`both`,`high`,`low`],De=te({parameters:re,caption:`Illinois county birth rates, colored by the strongest scan window centered on each county.`,createInputs:({world:e})=>{let t=I(Q.map(([,e,t])=>[e,t]),e),n=Float32Array.from(Q,e=>e[4]),r=Uint32Array.from(Q,e=>e[3]),i=r.reduce((e,t)=>e+t,0)/n.reduce((e,t)=>e+t,0);return{zoneCount:Q.length,positions:t,baseline:n,birthCounts:r,overallRate:i,index:L(t),focus:{row:-1}}},build(e,t,n){let r=e.allocate(`cases`,`uint32`,t.zoneCount),i=e.upload(`baseline`,`float32`,t.baseline),a=e.allocate(`parameters`,`uint32`,8),o=e.allocate(`cluster-indices`,`uint32`,Te*4),s=e.allocate(`cluster-statistics`,`float32`,Te*8),c=e.allocate(`statistics`,`float32`,2),l=e.allocate(`summary`,`uint32`,4),u=e.allocate(`zone-statistics`,`float32`,t.zoneCount);return e.graph.add(new _e({positions:e.upload(`positions`,`float32x2`,t.positions).view,model:`poisson`,cases:r.view,baseline:i.view,maximumWindowZones:n.maximumWindowZones,maximumPermutations:$,maximumClusters:Te,parameters:a.view,output:{clusterIndices:o.view,clusterStatistics:s.view,statistics:c.view,summary:l.view,zoneStatistics:u.view}})),{outputs:{zoneStatistics:u,clusterIndices:o,clusterStatistics:s,positions:e.upload(`zone-positions`,`float32x2`,t.positions)},update:e=>{r.write(Uint32Array.from(t.birthCounts,(n,r)=>{let i=t.overallRate*t.baseline[r];return Math.max(0,Math.round(i+e.contrast*(n-i)))})),a.write(U({seed:7,permutationCount:$,maximumPopulationFraction:e.maximumPopulationFraction,maximumWindowZones:n.maximumWindowZones,rateDirection:Ee[e.rateDirection]}))}}},rebuildOn:[`maximumWindowZones`],interaction:{kind:`probe`,hint:`hover a county`,rest:[.5,.45],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=ne(t.index,e.x,e.y,t.focus.row);t.focus.row=a;let o=[],s=i(n.clusterIndices),c=i(n.clusterStatistics),l=``;if(s&&c){let e=s[V.center],n=s[V.zoneCount];if(e<t.zoneCount&&n>0){let r=t.index.within(t.positions[e*2],t.positions[e*2+1],1/0),i=0;for(let a of r.slice(0,n))i=Math.max(i,t.index.distanceTo(a,t.positions[e*2],t.positions[e*2+1])),o.push({shape:`dot`,at:[t.positions[a*2],t.positions[a*2+1]]});o.push({shape:`ring`,at:[t.positions[e*2],t.positions[e*2+1]],radius:i+.015,dashed:!0}),l=`cluster ${n} counties, LLR ${c[se.logLikelihoodRatio].toFixed(1)}`}}if(a<0)return{glyphs:o,readout:l};let u=i(n.zoneStatistics)?.[a],d=t.overallRate*t.baseline[a];return o.push({shape:`crosshair`,at:[t.positions[a*2],t.positions[a*2+1]],size:12}),{glyphs:o,readout:`FIPS ${Q[a][0]} · LLR ${u===void 0?`…`:u.toFixed(1)} · ${(t.birthCounts[a]/d).toFixed(2)}x births · max ${r.maximumPopulationFraction*100}% pop`}}},draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.positions,radius:9},{layer:`dots`,positions:e.positions,values:e.zoneStatistics,radius:13}]});export{De as default};