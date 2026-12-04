import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./common-BvC4CAOY.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-reduction-3lRYdrui.js";import{t as o}from"./gpu-scan-DYqXBYCv.js";import{s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as c,D as l,_ as u,j as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as m}from"./scaled-quotient-wgsl-UDyhQag6.js";import{p as h,r as g}from"./wgsl-common-BKrfDSni.js";import{i as _,t as v}from"./cell-dispatch-validation--MeYF3T2.js";import{i as y,o as b,s as x}from"./cell-table-BTSx-Fsu.js";import{i as S,n as C,r as ee}from"./cell-key-wgsl-ZjNTwhE5.js";var w=`GPUCellTableCompare`,T=2147483647,E=256,D=256;function O(e){let t=r(e,[`id`,`before`,`after`,`measure`,`sumScale`,`zScore`,`output`]),n=t.id??`cell-table-compare`,a=r(t.output,[`cells`,`presence`,`mask`,`before`,`after`,`delta`,`ratio`,`percentChange`,`zScore`,`status`]),o=b(t.before,{id:n,path:`before`,access:`read`});return Object.freeze({...t,before:o,after:t.after===t.before?o:b(t.after,{id:n,path:`after`,access:`read`}),output:Object.freeze({...a,status:a.status&&i(n,a.status,[`count`,`overflow`,`candidateOverflow`,`requiredCount`,`sumOverflow`])})})}var k=class{id;props;measure;sumScale;zScoreKind;stageMeasures;constructor(t){let n=O(t);this.id=n.id??`cell-table-compare`,this.props=n;let r=this.id;if(this.measure=n.measure??`count`,this.measure!==`count`&&this.measure!==`sum`)throw Error(`${r} measure must be 'count' or 'sum'`);if(this.sumScale=n.sumScale??65536,S(r,this.sumScale),this.zScoreKind=n.zScore??(this.measure===`sum`?`standardized`:`poisson`),this.zScoreKind!==`poisson`&&this.zScoreKind!==`standardized`)throw Error(`${r} zScore must be 'poisson' or 'standardized'`);if(x(r,`before`,n.before),x(r,`after`,n.after),u(r,`before.cells.length`,n.before.cells.length,1,T),u(r,`after.cells.length`,n.after.cells.length,1,T),this.measure===`sum`&&(!n.before.fixedPointSum||!n.after.fixedPointSum))throw Error(`${r} measure 'sum' needs fixedPointSum on both before and after`);let{output:i}=n;for(let t of[`count`,`overflow`])e(r,!!i.status?.[t],`output.status.${t} is required`);e(r,!!i.status.candidateOverflow,`output.status.candidateOverflow is required to report source loss`),d(i.cells,[`uint32x2`],`${r} output.cells`);let a=i.cells.length;u(r,`output.cells.length`,a,1,T),i.presence&&d(i.presence,[`uint32`],`${r} output.presence`),i.mask&&d(i.mask,[`uint32`],`${r} output.mask`);for(let e of[`before`,`after`,`delta`,`ratio`,`percentChange`,`zScore`]){let t=i[e];t&&d(t,[`float32`],`${r} output.${e}`)}for(let e of[`presence`,`mask`,`before`,`after`,`delta`,`ratio`,`percentChange`,`zScore`]){let t=i[e];if(t&&t.length!==a)throw Error(`${r} output.${e} needs output.cells.length rows`)}for(let t of[`count`,`overflow`,`candidateOverflow`,`requiredCount`,`sumOverflow`]){let n=i.status[t];n&&(d(n,[`uint32`],`${r} output.status.${t}`),e(r,n.length===1,`output.status.${t} must hold exactly one row`))}let{status:o,...s}=i,c=new Set([i.before,i.after,i.delta].flatMap(e=>e?[v(e)]:[]));this.stageMeasures=[i.ratio,i.percentChange,i.zScore].some(e=>e&&c.has(v(e))),_(r,{...s,...o},[{cells:i.cells,presence:i.presence,mask:i.mask},this.stageMeasures?{}:{before:i.before,after:i.after,delta:i.delta},{ratio:i.ratio,percentChange:i.percentChange,zScore:i.zScore},{count:o.count,overflow:o.overflow,requiredCount:o.requiredCount},{candidateOverflow:o.candidateOverflow},{sumOverflow:o.sumOverflow}]),f(r,A(i),[...y(n.before),...y(n.after)])}getCommandNodes(e){let{id:r,props:i,measure:d}=this,{before:f,after:_,output:v}=i,b={};for(let[e,t]of[[`before`,f],[`after`,_]])b[`${e}.cells`]=t.cells,b[`${e}.measure`]=d===`sum`?t.fixedPointSum:t.rowCount,b[`${e}.status.count`]=t.status.count,b[`${e}.status.overflow`]=t.status.overflow,b[`${e}.status.candidateOverflow`]=t.status.candidateOverflow,b[`${e}.status.sumOverflow`]=t.status.sumOverflow;for(let[e,t]of Object.entries(A(v)))b[`output ${e}`]=t;p(e,r,b);let x=[[`match bounds scratch`,(f.cells.length+3)*Uint32Array.BYTES_PER_ELEMENT],[`output columns scratch`,v.cells.length*Float32Array.BYTES_PER_ELEMENT]];for(let[t,n]of x)c(e.device,r,t,n,`reduce table capacities or use a device with larger bindings`),u(r,`${t} byteLength`,n,0,e.device.limits.maxBufferSize);if(v.zScore&&this.zScoreKind===`standardized`){let n=2*t(Math.ceil(v.cells.length/E),1,D)*Float32Array.BYTES_PER_ELEMENT;c(e.device,r,`statistics partials scratch`,n,`reduce output.cells.length or use a device with larger bindings`),u(r,`statistics partials scratch byteLength`,n,0,e.device.limits.maxBufferSize)}l(r,e,[...y(f),...y(_),...A(v)]);let S=v.cells.length,T=f.cells.length,O=_.cells.length,k=(t,i,a)=>n(e,`${r}-${t}`,i,a),j=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),M=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),N=[],P=k(`total`,`uint32`,1),F=k(`before-rows`,`uint32`,S),I=k(`after-rows`,`uint32`,S),L=!this.stageMeasures&&v.before||k(`before-values`,`float32`,S),R=!this.stageMeasures&&v.after||k(`after-values`,`float32`,S),z=!this.stageMeasures&&v.delta||k(`delta-values`,`float32`,S),B=k(`matched-flags`,`uint32`,T+1),V=k(`matched-prefix`,`uint32`,T+1),H=k(`after-bounds`,`uint32`,T+3),U=`const CAPACITY: u32 = ${S}u;
const CAPACITY_BEFORE: u32 = ${T}u;
const CAPACITY_AFTER: u32 = ${O}u;
const NO_ROW: u32 = 0xffffffffu;
fn getBeforeKey(row: u32) -> vec2u {
  return vec2u(beforeCells[beforeCellsOffset + 2u * row + 1u], beforeCells[beforeCellsOffset + 2u * row]);
}
fn getAfterKey(row: u32) -> vec2u {
  return vec2u(afterCells[afterCellsOffset + 2u * row + 1u], afterCells[afterCellsOffset + 2u * row]);
}
fn isKeyLess(left: vec2u, right: vec2u) -> bool {
  return left.x < right.x || (left.x == right.x && left.y < right.y);
}`,W=(e,t)=>`fn ${e}(key: vec2u, count: u32) -> u32 {
  var low = 0u;
  var high = count;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (isKeyLess(get${t}Key(middle), key)) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}`;N.push(s(e,{id:`${r}-flags`,operation:w,variant:`matches`,bindings:[j(`beforeCells`,f.cells),j(`beforeCount`,f.status.count),j(`afterCells`,_.cells),j(`afterCount`,_.status.count),M(`flags`,B),M(`bounds`,H)],invocationCount:T+1,declarations:`${U}
${W(`lowerBoundAfter`,`After`)}`,body:`let countBefore = min(beforeCount[beforeCountOffset], CAPACITY_BEFORE);
  let countAfter = min(afterCount[afterCountOffset], CAPACITY_AFTER);
  if (index == 0u) {
    bounds[boundsOffset + CAPACITY_BEFORE + 1u] = countBefore;
    bounds[boundsOffset + CAPACITY_BEFORE + 2u] = countAfter;
  }
  var isMatch = false;
  if (index < countBefore) {
    let key = getBeforeKey(index);
    let bound = lowerBoundAfter(key, countAfter);
    bounds[boundsOffset + index] = bound;
    isMatch = bound < countAfter && all(getAfterKey(bound) == key);
  }
  flags[flagsOffset + index] = select(0u, 1u, isMatch);`}),...new o({id:`${r}-scan`,input:B,output:V,mode:`exclusive`}).getCommandNodes(e)),N.push(s(e,{id:`${r}-merge`,operation:w,variant:`merge-path`,bindings:[j(`beforeCells`,f.cells),j(`afterCells`,_.cells),j(`bounds`,H),j(`prefix`,V),M(`cellsOut`,v.cells),M(`beforeRows`,F),M(`afterRows`,I),M(`total`,P)],invocationCount:T+O,declarations:`${U}
${W(`lowerBoundBefore`,`Before`)}`,body:`let countBefore = bounds[boundsOffset + CAPACITY_BEFORE + 1u];
  let countAfter = bounds[boundsOffset + CAPACITY_BEFORE + 2u];
  if (index == 0u) {
    total[totalOffset] = countBefore + countAfter - prefix[prefixOffset + CAPACITY_BEFORE];
  }
  var key = vec2u(0u);
  var position = 0u;
  var beforeRow = NO_ROW;
  var afterRow = NO_ROW;
  if (index < CAPACITY_BEFORE) {
    if (index >= countBefore) {
      return;
    }
    key = getBeforeKey(index);
    let bound = bounds[boundsOffset + index];
    position = index + bound - prefix[prefixOffset + index];
    beforeRow = index;
    if (bound < countAfter && all(getAfterKey(bound) == key)) {
      afterRow = bound;
    }
  } else {
    let row = index - CAPACITY_BEFORE;
    if (row >= countAfter) {
      return;
    }
    key = getAfterKey(row);
    let bound = lowerBoundBefore(key, countBefore);
    if (bound < countBefore && all(getBeforeKey(bound) == key)) {
      return;
    }
    position = row + bound - prefix[prefixOffset + bound];
    afterRow = row;
  }
  if (position < CAPACITY) {
    cellsOut[cellsOutOffset + 2u * position] = key.y;
    cellsOut[cellsOutOffset + 2u * position + 1u] = key.x;
    beforeRows[beforeRowsOffset + position] = beforeRow;
    afterRows[afterRowsOffset + position] = afterRow;
  }`}));let G=d===`sum`,K=G?f.fixedPointSum:f.rowCount,te=G?_.fixedPointSum:_.rowCount,q=(e,t)=>G?`vec2u(${e}Measure[${e}MeasureOffset + 2u * ${t} + 1u], ${e}Measure[${e}MeasureOffset + 2u * ${t}])`:`vec2u(0u, ${e}Measure[${e}MeasureOffset + ${t}])`,J=e=>G?`getScaledQuotient(cellI64ToF32(${e}), SUM_SCALE, 1.0, 0)`:`cellI64ToF32(${e})`;N.push(s(e,{id:`${r}-measures`,operation:w,variant:G?`sum-measures`:`count-measures`,bindings:[j(`beforeRows`,F),j(`afterRows`,I),j(`beforeMeasure`,K),j(`afterMeasure`,te),j(`total`,P),M(`beforeOut`,L,`f32`),M(`afterOut`,R,`f32`),M(`deltaOut`,z,`f32`)],invocationCount:S,declarations:`const CAPACITY: u32 = ${S}u;
const NO_ROW: u32 = 0xffffffffu;
${C}
${ee(this.sumScale)}
${m}`,body:`if (index >= min(total[totalOffset], CAPACITY)) {
    beforeOut[beforeOutOffset + index] = 0.0;
    afterOut[afterOutOffset + index] = 0.0;
    deltaOut[deltaOutOffset + index] = getNaN();
    return;
  }
  let beforeRow = beforeRows[beforeRowsOffset + index];
  let afterRow = afterRows[afterRowsOffset + index];
  var beforeValue = vec2u(0u);
  var afterValue = vec2u(0u);
  if (beforeRow != NO_ROW) {
    beforeValue = ${q(`before`,`beforeRow`)};
  }
  if (afterRow != NO_ROW) {
    afterValue = ${q(`after`,`afterRow`)};
  }
  // Compare signed inputs before subtraction: the magnitude can use all 64 unsigned bits.
  let beforeOrderedHigh = beforeValue.x ^ 0x80000000u;
  let afterOrderedHigh = afterValue.x ^ 0x80000000u;
  let isNegative = afterOrderedHigh < beforeOrderedHigh ||
    (afterOrderedHigh == beforeOrderedHigh && afterValue.y < beforeValue.y);
  let larger = select(afterValue, beforeValue, isNegative);
  let smaller = select(beforeValue, afterValue, isNegative);
  let magnitude = cellAddI64(larger, cellNegateI64(smaller));
  let magnitudeFloat = cellU64ToF32(magnitude);
  let difference = select(magnitudeFloat, -magnitudeFloat, isNegative);
  beforeOut[beforeOutOffset + index] = ${J(`beforeValue`)};
  afterOut[afterOutOffset + index] = ${J(`afterValue`)};
  deltaOut[deltaOutOffset + index] = ${G?`getScaledQuotient(difference, SUM_SCALE, 1.0, 0)`:`difference`};`}));let Y=[f.status.sumOverflow,_.status.sumOverflow].filter(e=>!!e),X=Y.map((e,t)=>`sumIn${t}[sumIn${t}Offset] != 0u`).join(` || `)||`false`,Z=Y.map((e,t)=>j(`sumIn${t}`,e));G&&Y.length&&N.push(s(e,{id:`${r}-sum-loss`,operation:w,variant:`sum-loss`,bindings:[...Z,j(`total`,P),M(`beforeOut`,L,`f32`),M(`afterOut`,R,`f32`),M(`deltaOut`,z,`f32`)],invocationCount:S,declarations:g,body:`if (index < total[totalOffset] && (${X})) {
          let missing = getNaN();
          beforeOut[beforeOutOffset + index] = missing;
          afterOut[afterOutOffset + index] = missing;
          deltaOut[deltaOutOffset + index] = missing;
        }`})),v.status.sumOverflow&&N.push(s(e,{id:`${r}-sum-status`,operation:w,variant:`sum-status`,bindings:[...Z,M(`sumOut`,v.status.sumOverflow)],invocationCount:1,body:`sumOut[sumOutOffset] = select(0u, 1u, ${X});`}));let Q=v.zScore&&this.zScoreKind===`standardized`?k(`statistics`,`float32`,3):void 0;if(Q){let n=k(`statistics-extent`,`float32`,2);N.push(...new a({id:`${r}-statistics-extent`,input:z,output:n,operation:`extent`}).getCommandNodes(e));let i=`let normalizationExponent = frexp(max(abs(extent[extentOffset]), abs(extent[extentOffset + 1u]))).exp;`,o=t(Math.ceil(S/E),1,D),c=k(`statistics-partials`,`float32`,2*o),l=e=>`workgroupBarrier();
  for (var stride = ${E/2}u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      ${e?`let left = partials[localInvocationIndex];
      let right = partials[localInvocationIndex + stride];
      partials[localInvocationIndex] = select(left + right, -1.0, min(left, right) < 0.0);`:`partials[localInvocationIndex] += partials[localInvocationIndex + stride];`}
    }
    workgroupBarrier();
  }`,u=(e,t=!1)=>`partials[localInvocationIndex] = 0.0;
  if (localInvocationIndex < GROUPS) {
    partials[localInvocationIndex] = groupPartials[groupPartialsOffset + ${e} + localInvocationIndex];
  }
  ${l(t)}`,d=`const CAPACITY: u32 = ${S}u;
const GROUPS: u32 = ${o}u;
const STRIDE: u32 = ${o*E}u;
var<workgroup> partials: array<f32, ${E}>;
${h}`;N.push(s(e,{id:`${r}-statistics-sums`,operation:w,variant:`statistics-sums`,bindings:[j(`deltas`,z,`f32`),j(`total`,P),j(`extent`,n,`f32`),M(`groupPartials`,c,`f32`)],workgroupSize:E,invocationCount:o*E,guardIndex:!1,declarations:d,body:`let rowCount = min(total[totalOffset], CAPACITY);
  ${i}
  var partialSum = 0.0;
  for (var row = index; row < rowCount; row += STRIDE) {
    let delta = deltas[deltasOffset + row];
    if (isFiniteValue(delta)) {
      partialSum += ldexp(delta, -normalizationExponent);
    }
  }
  partials[localInvocationIndex] = partialSum;
  ${l(!1)}
  if (localInvocationIndex == 0u) {
    groupPartials[groupPartialsOffset + index / ${E}u] = partials[0];
  }`}),s(e,{id:`${r}-statistics-squares`,operation:w,variant:`statistics-squares`,bindings:[j(`deltas`,z,`f32`),j(`total`,P),j(`extent`,n,`f32`),M(`groupPartials`,c,`f32`)],workgroupSize:E,invocationCount:o*E,guardIndex:!1,declarations:d,body:`let rowCount = min(total[totalOffset], CAPACITY);
  ${i}
  ${u(`0u`)}
  let mean = select(0.0, partials[0] / f32(rowCount), rowCount > 0u);
  workgroupBarrier();
  var partialSquares = 0.0;
  for (var row = index; row < rowCount; row += STRIDE) {
    let delta = deltas[deltasOffset + row];
    if (!isFiniteValue(delta)) {
      partialSquares = -1.0;
      break;
    }
    let centered = ldexp(delta, -normalizationExponent) - mean;
    partialSquares += centered * centered;
  }
  partials[localInvocationIndex] = partialSquares;
  ${l(!0)}
  if (localInvocationIndex == 0u) {
    groupPartials[groupPartialsOffset + GROUPS + index / ${E}u] = partials[0];
  }`}),s(e,{id:`${r}-statistics`,operation:w,variant:`statistics`,bindings:[j(`groupPartials`,c,`f32`),j(`total`,P),j(`extent`,n,`f32`),M(`statistics`,Q,`f32`)],workgroupSize:E,invocationCount:E,guardIndex:!1,declarations:d,body:`let rowCount = min(total[totalOffset], CAPACITY);
  ${i}
  ${u(`0u`)}
  let mean = select(0.0, partials[0] / f32(rowCount), rowCount > 0u);
  workgroupBarrier();
  ${u(`GROUPS`,!0)}
  if (localInvocationIndex == 0u) {
    let minimum = extent[extentOffset];
    let maximum = extent[extentOffset + 1u];
    // Even identical deltas can differ from their rounded mean.
    let hasVariation = minimum != maximum || !isFiniteValue(minimum);
    statistics[statisticsOffset] = mean;
    if (partials[0] < 0.0) {
      statistics[statisticsOffset + 1u] = -1.0;
    } else {
      statistics[statisticsOffset + 1u] = select(0.0, sqrt(partials[0] / f32(rowCount)), rowCount > 0u && hasVariation);
    }
    statistics[statisticsOffset + 2u] = f32(normalizationExponent);
  }`}))}if((v.ratio||v.percentChange||v.zScore)&&N.push(s(e,{id:`${r}-derived`,operation:w,variant:`derived`,bindings:[j(`beforeValues`,L,`f32`),j(`afterValues`,R,`f32`),j(`deltaValues`,z,`f32`),j(`total`,P),...v.ratio?[M(`ratioOut`,v.ratio,`f32`)]:[],...v.percentChange?[M(`percentOut`,v.percentChange,`f32`)]:[],...v.zScore?[M(`zScoreOut`,v.zScore,`f32`)]:[],...Q?[j(`statistics`,Q,`f32`)]:[]],invocationCount:S,declarations:`const CAPACITY: u32 = ${S}u;
${C}
${h}
${m}
fn getCompareQuotient(value: f32, divisor: f32) -> f32 {
  if (isFiniteValue(value) && isFiniteValue(divisor) && divisor != 0.0) {
    return getScaledQuotient(value, divisor, 1.0, 0);
  }
  return value / divisor;
}
fn getComparePercent(value: f32, divisor: f32) -> f32 {
  if (isFiniteValue(value) && isFiniteValue(divisor) && divisor != 0.0) {
    let parts = frexp(value);
    return getScaledQuotient(parts.fract * 100.0, divisor, 1.0, parts.exp);
  }
  return (100.0 * value) / divisor;
}`,body:`let isOccupied = index < min(total[totalOffset], CAPACITY);
  let nan = getNaN();
  let beforeValue = beforeValues[beforeValuesOffset + index];
  let afterValue = afterValues[afterValuesOffset + index];
  let delta = deltaValues[deltaValuesOffset + index];
  ${v.ratio?`ratioOut[ratioOutOffset + index] = select(nan, getCompareQuotient(afterValue, beforeValue), isOccupied && beforeValue != 0.0);`:``}
  ${v.percentChange?`percentOut[percentOutOffset + index] = select(nan, getComparePercent(delta, beforeValue), isOccupied && beforeValue != 0.0);`:``}
  ${v.zScore?this.zScoreKind===`poisson`?`// A count statistic: defined for before + after > 0, and 0 when both are 0. Sums can make
  // the denominator zero or negative with a non-zero delta; that has no value (never sqrt of a
  // negative number, which WGSL leaves indeterminate).
  var score: f32;
  // Two finite positive operands can overflow only if at least one is >= 2^127.
  if (beforeValue > 0.0 && afterValue > 0.0 && isFiniteValue(beforeValue) && isFiniteValue(afterValue)
    && (bitcast<u32>(max(beforeValue, afterValue)) & 0x7f800000u) == 0x7f000000u) {
    // Adjust each operand's exponent before the sum so reassociation cannot undo the scale.
    let scaledDenominator = ldexp(beforeValue, -2) + ldexp(afterValue, -2);
    score = getScaledQuotient(delta, sqrt(scaledDenominator), 1.0, -1);
  } else {
    let denominator = beforeValue + afterValue;
    let undefinedScore = select(nan, 0.0, beforeValue == 0.0 && afterValue == 0.0);
    score = select(undefinedScore, getCompareQuotient(delta, sqrt(max(denominator, 0.0))), denominator > 0.0);
  }
  zScoreOut[zScoreOutOffset + index] = select(nan, score, isOccupied);`:`let mean = statistics[statisticsOffset];
  let deviation = statistics[statisticsOffset + 1u];
  if (!isOccupied || deviation < 0.0) {
    zScoreOut[zScoreOutOffset + index] = nan;
    return;
  }
  let normalizedDelta = ldexp(delta, -i32(statistics[statisticsOffset + 2u]));
  zScoreOut[zScoreOutOffset + index] = select(0.0, getCompareQuotient(normalizedDelta - mean, deviation), deviation != 0.0);`:``}`})),G&&Y.length&&v.zScore&&N.push(s(e,{id:`${r}-sum-loss-z-score`,operation:w,variant:`sum-loss-z-score`,bindings:[...Z,j(`total`,P),M(`scoreOut`,v.zScore,`f32`)],invocationCount:S,declarations:g,body:`if (index < total[totalOffset] && (${X})) { scoreOut[scoreOutOffset + index] = getNaN(); }`})),this.stageMeasures)for(let[t,n,i]of[[`before`,L,v.before],[`after`,R,v.after],[`delta`,z,v.delta]])i&&N.push(s(e,{id:`${r}-publish-${t}`,operation:w,variant:`publish-measures`,bindings:[j(`sourceValues`,n,`f32`),M(`destinationValues`,i,`f32`)],invocationCount:S,body:`destinationValues[destinationValuesOffset + index] = sourceValues[sourceValuesOffset + index];`}));N.push(s(e,{id:`${r}-tail`,operation:w,variant:`tail`,bindings:[j(`beforeRows`,F),j(`afterRows`,I),j(`total`,P),M(`cellsOut`,v.cells),...v.presence?[M(`presenceOut`,v.presence)]:[],...v.mask?[M(`maskOut`,v.mask)]:[]],invocationCount:S,declarations:`const CAPACITY: u32 = ${S}u;
const NO_ROW: u32 = 0xffffffffu;`,body:`if (index >= min(total[totalOffset], CAPACITY)) {
    cellsOut[cellsOutOffset + 2u * index] = 0xffffffffu;
    cellsOut[cellsOutOffset + 2u * index + 1u] = 0xffffffffu;
    ${v.presence?`presenceOut[presenceOutOffset + index] = 0u;`:``}
    ${v.mask?`maskOut[maskOutOffset + index] = 0u;`:``}
    return;
  }
  ${v.mask?`maskOut[maskOutOffset + index] = 1u;`:``}
  ${v.presence?`presenceOut[presenceOutOffset + index] =
    select(0u, 1u, beforeRows[beforeRowsOffset + index] != NO_ROW) |
    select(0u, 2u, afterRows[afterRowsOffset + index] != NO_ROW);`:``}`}));let $=[f.status.overflow,f.status.candidateOverflow,_.status.overflow,_.status.candidateOverflow].filter(e=>!!e);return N.push(s(e,{id:`${r}-candidate-status`,operation:w,variant:`candidate-status`,invocationCount:1,bindings:[...$.map((e,t)=>({name:`candidateIn${t}`,view:e,type:`u32`,access:`read`})),{name:`candidateOverflowOut`,view:v.status.candidateOverflow,type:`u32`,access:`read_write`}],body:`candidateOverflowOut[candidateOverflowOutOffset] = select(0u, 1u, ${$.map((e,t)=>`candidateIn${t}[candidateIn${t}Offset] != 0u`).join(` || `)});`})),N.push(s(e,{id:`${r}-publish`,operation:w,variant:`publish`,bindings:[{name:`totalIn`,view:P,type:`u32`,access:`read`},{name:`countOut`,view:v.status.count,type:`u32`,access:`read_write`},{name:`overflowOut`,view:v.status.overflow,type:`u32`,access:`read_write`},...v.status.requiredCount?[{name:`totalOut`,view:v.status.requiredCount,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:`const CAPACITY: u32 = ${v.cells.length}u;`,body:`let required = totalIn[totalInOffset];
  countOut[countOutOffset] = min(required, CAPACITY);
  overflowOut[overflowOutOffset] = select(0u, 1u, required > CAPACITY);
  ${v.status.requiredCount?`totalOut[totalOutOffset] = required;`:``}`})),N}};function A(e){return[e.cells,e.presence,e.mask,e.before,e.after,e.delta,e.ratio,e.percentChange,e.zScore,e.status.count,e.status.overflow,e.status.candidateOverflow,e.status.sumOverflow,e.status.requiredCount]}export{k as t};