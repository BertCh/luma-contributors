import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{C as i,N as a,_ as o,j as s,v as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as u,i as d,s as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as p,t as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as h}from"./compensated-sum-wgsl-BN0GHFR_.js";import{a as g,p as _,t as v}from"./wgsl-common-BKrfDSni.js";import{a as y,n as b}from"./gpu-raster-block-codec-D7UIK6pd.js";import{l as x}from"./raster-grid-004g_EJ0.js";import{b as S}from"./spatial-context-DmS4L1rK.js";import{l as C}from"./object-detection-parameters-DjXN5atB.js";import{n as w}from"./raster-grid-metadata-DO6MhI3g.js";var T=`GPURasterBlockCompressedStatistics`,E=16777216,ee=2**127;function te(t,r){e(t,typeof r==`object`&&!!r,`grid must be raster metadata`);let i=n(r,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`]);e(t,Array.isArray(i.affine)&&i.affine.length===6&&i.affine.every(Number.isFinite),`grid.affine must contain six finite numbers`);let a=w(i),o=y(t,a.width,a.height);return e(t,a.pixelInterpretation===`area`||a.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`),{grid:a,layout:o}}function ne(t,n,r){let{frame:i}=S(`${t} spatialContext`,r);e(t,i?.precision!==`float64-split`,`spatialContext.frame.precision must support packed float32 positions`),C(t,n.coordinateReferenceSystem,i?.crs?i:void 0);let a=E;o(t,`grid.width`,n.width,1,a),o(t,`grid.height`,n.height,1,a);let s=i?.anchor===`relative-origin`||i?.precision===`float32-origin-relative`&&i.anchor!==`projection-center`,{parameterValues:c}=x(t,{grid:n,localOrigin:s?i?.origin:void 0}),[,,l,u,d,f]=c.map(Math.abs),p=l*n.width+u*n.height,m=d*n.width+f*n.height,h=f*p+u*m,g=l*m+d*p;return e(t,Math.max(p,m,h,g)<=ee,`grid.affine must bound bilinear inverse intermediates by 2^127 over the raster footprint`),c}var D=`0x7fc00000u`,O=`
// Preserve untouched binary32 payloads on a singleton or constant footprint. For like signs
// the difference is finite. Anchor at the more heavily weighted value so the correction uses
// the smaller weight and does not erase a tiny contribution by subtraction. Opposite signs
// are weighted independently, so their addition cannot overflow.
fn blendCompressedValues(
  firstBits: u32, secondBits: u32, firstWeight: f32, secondWeight: f32
) -> u32 {
  if (firstBits == secondBits || secondWeight == 0.0) { return firstBits; }
  if (firstWeight == 0.0) { return secondBits; }
  let firstValue = bitcast<f32>(firstBits);
  let secondValue = bitcast<f32>(secondBits);
  if (((firstBits ^ secondBits) & 0x80000000u) != 0u) {
    return bitcast<u32>(firstValue * firstWeight + secondValue * secondWeight);
  }
  if (firstWeight >= secondWeight) {
    return bitcast<u32>(firstValue + (secondValue - firstValue) * secondWeight);
  }
  return bitcast<u32>(secondValue + (firstValue - secondValue) * firstWeight);
}
`,k=`
${b}
override BLOCK_COLUMNS: u32;

struct CompressedCell {
  valueBits: u32,
  errorBits: u32,
  validity: u32,
}

fn readCompressedCell(column: u32, row: u32) -> CompressedCell {
  let address = getRasterBlockCodecAddress(column, row, BLOCK_COLUMNS);
  let base = compressedOffset + 4u * address.x;
  let decoded = sampleRasterBlockCodec(vec4u(
    compressed[base], compressed[base + 1u], compressed[base + 2u], compressed[base + 3u]
  ), address.y);
  return CompressedCell(decoded.valueBits, blockError[blockErrorOffset + address.x], decoded.validity);
}
`,A=`
${h}
struct CompressedSummary {
  minimumKey: u32,
  maximumKey: u32,
  sumBits: u32,
  correctionBits: u32,
  sumShift: u32,
  errorBits: u32,
  validCount: u32,
}
const SUMMARY_WORDS: u32 = 7u;

fn emptyCompressedSummary() -> CompressedSummary {
  return CompressedSummary(0u, 0u, 0u, 0u, 0u, 0u, 0u);
}

fn rescaleCompressedSum(summary: CompressedSummary, sumShift: u32) -> vec2f {
  let terms = vec2f(bitcast<f32>(summary.sumBits), bitcast<f32>(summary.correctionBits));
  if (sumShift == summary.sumShift) { return terms; }
  let difference = i32(summary.sumShift) - i32(sumShift);
  return vec2f(ldexp(terms.x, difference), ldexp(terms.y, difference));
}
`,j=`
fn mergeCompressedSummaries(first: CompressedSummary, second: CompressedSummary) -> CompressedSummary {
  if (second.validCount == 0u) { return first; }
  if (first.validCount == 0u) { return second; }
  let sumShift = max(first.sumShift, second.sumShift);
  let firstSum = rescaleCompressedSum(first, sumShift);
  let secondSum = rescaleCompressedSum(second, sumShift);
  var merged = addCompensatedValue(firstSum, secondSum.x);
  if (secondSum.y != 0.0) {
    merged = addCompensatedValue(merged, secondSum.y);
  }
  return CompressedSummary(
    min(first.minimumKey, second.minimumKey),
    max(first.maximumKey, second.maximumKey),
    bitcast<u32>(merged.x), bitcast<u32>(merged.y), sumShift,
    max(first.errorBits, second.errorBits),
    first.validCount + second.validCount
  );
}
`,M=`
${g}
fn includeCompressedCell(summary: CompressedSummary, cell: CompressedCell) -> CompressedSummary {
  if (cell.validity == 0u) { return summary; }
  let value = bitcast<f32>(cell.valueBits);
  let key = getOrderedKey(value);
  // Scale an exponent above 99 down to 99. At most 2^24 such terms sum to less than 2^124.
  let biasedExponent = (cell.valueBits >> 23u) & 255u;
  let sumShift = max(biasedExponent, 226u) - 226u;
  var sumBits = cell.valueBits;
  if (sumShift != 0u) { sumBits = bitcast<u32>(ldexp(value, -i32(sumShift))); }
  return mergeCompressedSummaries(
    summary, CompressedSummary(key, key, sumBits, 0u, sumShift, cell.errorBits, 1u)
  );
}
`,N=`
${v}
fn getMeanBits(summary: CompressedSummary) -> u32 {
  if (summary.validCount == 0u) { return ${D}; }
  let lower = decodeOrderedKey(summary.minimumKey);
  if (summary.minimumKey == summary.maximumKey) { return bitcast<u32>(lower); }
  let upper = decodeOrderedKey(summary.maximumKey);
  let estimate = getCompensated(rescaleCompressedSum(summary, summary.sumShift)) /
    f32(summary.validCount);
  let shift = i32(summary.sumShift);
  // Clip on the scaled lattice before restoring it, including at the largest finite endpoint.
  if (estimate <= ldexp(lower, -shift)) { return bitcast<u32>(lower); }
  if (estimate >= ldexp(upper, -shift)) { return bitcast<u32>(upper); }
  return bitcast<u32>(ldexp(estimate, shift));
}

fn writeStatistics(row: u32, summary: CompressedSummary) {
  let valid = summary.validCount != 0u;
  minimum[minimumOffset + row] = select(${D}, bitcast<u32>(decodeOrderedKey(summary.minimumKey)), valid);
  maximum[maximumOffset + row] = select(${D}, bitcast<u32>(decodeOrderedKey(summary.maximumKey)), valid);
  mean[meanOffset + row] = getMeanBits(summary);
  maximumError[maximumErrorOffset + row] = select(${D}, summary.errorBits, valid);
  validCount[validCountOffset + row] = summary.validCount;
  validity[validityOffset + row] = u32(valid);
}
`,P=`
${k}
${A}
${j}
${M}
${N}
override RASTER_WIDTH: u32;
override RASTER_HEIGHT: u32;
override RADIUS: u32;
`,F=`
let centerColumn = index % RASTER_WIDTH;
let centerRow = index / RASTER_WIDTH;
let firstColumn = max(0i, i32(centerColumn) - i32(RADIUS));
let firstRow = max(0i, i32(centerRow) - i32(RADIUS));
let lastColumn = min(RASTER_WIDTH - 1u, centerColumn + RADIUS);
let lastRow = min(RASTER_HEIGHT - 1u, centerRow + RADIUS);
const MAXIMUM_WINDOW_EDGE: u32 = 17u;
var summary = emptyCompressedSummary();
for (var rowOffset = 0u; rowOffset < MAXIMUM_WINDOW_EDGE; rowOffset += 1u) {
  let row = u32(firstRow) + rowOffset;
  if (row > lastRow) { break; }
  for (var columnOffset = 0u; columnOffset < MAXIMUM_WINDOW_EDGE; columnOffset += 1u) {
    let column = u32(firstColumn) + columnOffset;
    if (column > lastColumn) { break; }
    summary = includeCompressedCell(summary, readCompressedCell(column, row));
  }
}
writeStatistics(index, summary);
`,I=`
${k}
${A}
${j}
${M}
override RASTER_WIDTH: u32;
override RASTER_CELL_COUNT: u32;
const LEAF_SIZE: u32 = 16u;

fn includeMembership(summary: CompressedSummary, membership: u32) -> CompressedSummary {
  let cell = cellIndices[cellIndicesOffset + membership];
  if (cell >= RASTER_CELL_COUNT) { return summary; }
  return includeCompressedCell(summary, readCompressedCell(cell % RASTER_WIDTH, cell / RASTER_WIDTH));
}

// A range with no full leaf may straddle one leaf boundary. Its length is at most 2*(LEAF_SIZE-1).
fn summarizeMembershipEdge(begin: u32, end: u32) -> CompressedSummary {
  var summary = emptyCompressedSummary();
  for (var offset = 0u; offset < 2u * LEAF_SIZE; offset += 1u) {
    if (offset >= end - begin) { break; }
    summary = includeMembership(summary, begin + offset);
  }
  return summary;
}
`,L=`
fn loadCompressedSummary(row: u32) -> CompressedSummary {
  let base = summariesOffset + row * SUMMARY_WORDS;
  return CompressedSummary(
    summaries[base], summaries[base + 1u], summaries[base + 2u],
    summaries[base + 3u], summaries[base + 4u], summaries[base + 5u], summaries[base + 6u]
  );
}
`;function R(e){return`
fn storeCompressedSummary(row: u32, summary: CompressedSummary) {
  let base = ${e}Offset + row * SUMMARY_WORDS;
  ${e}[base] = summary.minimumKey;
  ${e}[base + 1u] = summary.maximumKey;
  ${e}[base + 2u] = summary.sumBits;
  ${e}[base + 3u] = summary.correctionBits;
  ${e}[base + 4u] = summary.sumShift;
  ${e}[base + 5u] = summary.errorBits;
  ${e}[base + 6u] = summary.validCount;
}
`}var z=`
${I}
${R(`summaries`)}
`,B=`
let begin = index * LEAF_SIZE;
storeCompressedSummary(index, summarizeMembershipEdge(begin, begin + LEAF_SIZE));
`,V=`
${A}
${j}
${L}
${R(`summaries`)}
override CHILD_OFFSET: u32;
override PARENT_OFFSET: u32;
`,H=`
let first = CHILD_OFFSET + 2u * index;
let merged = mergeCompressedSummaries(loadCompressedSummary(first), loadCompressedSummary(first + 1u));
storeCompressedSummary(PARENT_OFFSET + index, merged);
`,U=`
${I}
${L}
${R(`zoneResults`)}
override MEMBERSHIP_COUNT: u32;
override LEAF_COUNT: u32;
const MAXIMUM_LEVELS: u32 = 21u;

fn summarizeZone(begin: u32, end: u32) -> CompressedSummary {
  if (end < begin || end > MEMBERSHIP_COUNT) { return emptyCompressedSummary(); }
  var first = (begin + LEAF_SIZE - 1u) / LEAF_SIZE;
  var last = end / LEAF_SIZE;
  if (first >= last) { return summarizeMembershipEdge(begin, end); }

  // Exclude partial leaves from the tree and decode only their memberships.
  var summary = mergeCompressedSummaries(
    summarizeMembershipEdge(begin, first * LEAF_SIZE), summarizeMembershipEdge(last * LEAF_SIZE, end)
  );
  var levelOffset = 0u;
  var levelLength = LEAF_COUNT;
  // Both ends are exclusive of the already-consumed leaves. Peel incomplete pairs, then move
  // the remaining full pairs to the parent level. Odd trailing leaves need no padded sibling.
  for (var level = 0u; level < MAXIMUM_LEVELS; level += 1u) {
    if (first >= last) { break; }
    if ((first & 1u) != 0u) {
      summary = mergeCompressedSummaries(summary, loadCompressedSummary(levelOffset + first));
      first += 1u;
    }
    if ((last & 1u) != 0u) {
      last -= 1u;
      summary = mergeCompressedSummaries(summary, loadCompressedSummary(levelOffset + last));
    }
    first /= 2u;
    last /= 2u;
    levelOffset += levelLength;
    levelLength /= 2u;
  }
  return summary;
}
`,W=`
let begin = zoneOffsets[zoneOffsetsOffset + index];
let end = zoneOffsets[zoneOffsetsOffset + index + 1u];
storeCompressedSummary(index, summarizeZone(begin, end));
`,G=`
${A}
${L}
${N}
`,K=`
writeStatistics(index, loadCompressedSummary(index));
`,q=`
${k}
${O}
${_}
override RASTER_WIDTH: u32;
override RASTER_HEIGHT: u32;
override PIXEL_CENTER_SHIFT: f32;

fn blendBilinearTaps(first: CompressedCell, second: CompressedCell, fraction: f32) -> CompressedCell {
  if (first.validity == 0u || second.validity == 0u) {
    return CompressedCell(${D}, ${D}, 0u);
  }
  return CompressedCell(
    blendCompressedValues(first.valueBits, second.valueBits, 1.0 - fraction, fraction),
    max(first.errorBits, second.errorBits),
    1u
  );
}

fn readBilinearRow(column: u32, row: u32, columnFraction: f32) -> CompressedCell {
  let first = readCompressedCell(column, row);
  if (columnFraction == 0.0) { return first; }
  return blendBilinearTaps(first, readCompressedCell(column + 1u, row), columnFraction);
}

fn readBilinearPoint(position: vec2f) -> CompressedCell {
  let invalid = CompressedCell(${D}, ${D}, 0u);
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y)) { return invalid; }
  let world = position - vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let columnX = parameters[parametersOffset + 2u];
  let rowX = parameters[parametersOffset + 3u];
  let columnY = parameters[parametersOffset + 4u];
  let rowY = parameters[parametersOffset + 5u];
  let determinant = parameters[parametersOffset + 6u];
  if (determinant == 0.0 || !isFiniteValue(determinant)) { return invalid; }
  let affinePixel = vec2f(rowY * world.x - rowX * world.y, columnX * world.y - columnY * world.x) /
    determinant;
  let firstCorner = vec2f(PIXEL_CENTER_SHIFT - 0.5);
  let lastCorner = firstCorner + vec2f(f32(RASTER_WIDTH), f32(RASTER_HEIGHT));
  if (!isFiniteValue(affinePixel.x) || !isFiniteValue(affinePixel.y) ||
      any(affinePixel < firstCorner) || any(affinePixel > lastCorner)) {
    return invalid;
  }
  let lastCenter = vec2f(f32(RASTER_WIDTH - 1u), f32(RASTER_HEIGHT - 1u));
  let pixel = clamp(affinePixel - vec2f(PIXEL_CENTER_SHIFT), vec2f(0.0), lastCenter);
  let foot = floor(pixel);
  let column = u32(foot.x);
  let row = u32(foot.y);
  let fraction = pixel - foot;
  let first = readBilinearRow(column, row, fraction.x);
  if (fraction.y == 0.0) { return first; }
  return blendBilinearTaps(first, readBilinearRow(column, row + 1u, fraction.x), fraction.y);
}
`,J=`
let base = positionsOffset + 2u * index;
let result = readBilinearPoint(vec2f(positions[base], positions[base + 1u]));
values[valuesOffset + index] = select(${D}, result.valueBits, result.validity != 0u);
maximumError[maximumErrorOffset + index] = select(${D}, result.errorBits, result.validity != 0u);
validity[validityOffset + index] = result.validity;
`;function Y(e,t){let n=[],r=0;for(let t=Math.floor(e/16);t>0;t=Math.floor(t/2))n.push({offset:r,length:t}),r+=t;return{levels:n,summaryWordCount:r*7,resultWordCount:t*7}}function X(e,n){let{id:r,layout:i,zoneOffsets:a,cellIndices:o}=n,s=T,c=a.length-1,l=i.summaryWordCount>0?t(e,`${r}-summaries`,`uint32`,i.summaryWordCount):a,u=t(e,`${r}-zone-results`,`uint32`,i.resultWordCount),d=[...n.codecBindings,{name:`cellIndices`,view:o.length?o:a,type:`u32`,access:`read`}],f={name:`summaries`,view:l,type:`u32`,access:`read_write`},m={RASTER_WIDTH:n.width,RASTER_CELL_COUNT:n.cellCount,BLOCK_COLUMNS:n.blockColumns},h=[];for(let[t,n]of i.levels.entries())t===0?h.push(p(e,{id:`${r}-leaves`,operation:s,variant:`zonal-leaves`,invocationCount:n.length,bindings:[...d,f],constants:m,declarations:z,body:B})):h.push(p(e,{id:`${r}-level-${t}`,operation:s,variant:`zonal-parents`,invocationCount:n.length,bindings:[f],constants:{CHILD_OFFSET:i.levels[t-1].offset,PARENT_OFFSET:n.offset},declarations:V,body:H}));return h.push(p(e,{id:`${r}-ranges`,operation:s,variant:`zonal-ranges`,invocationCount:c,bindings:[...d,{name:`summaries`,view:l,type:`u32`,access:`read`},{name:`zoneOffsets`,view:a,type:`u32`,access:`read`},{name:`zoneResults`,view:u,type:`u32`,access:`read_write`}],constants:{...m,MEMBERSHIP_COUNT:o.length,LEAF_COUNT:i.levels[0]?.length??0},declarations:U,body:W}),p(e,{id:`${r}-outputs`,operation:s,variant:`zonal-outputs`,invocationCount:c,bindings:[{name:`summaries`,view:u,type:`u32`,access:`read`},...n.outputBindings],declarations:G,body:K})),h}var re=class{id;estimatedCommandNodeCount;plan;grid;layout;codecBindings;outputBindings;approximation;views;constructor(t){let i=n(t,[`id`,`grid`,`compressed`,`maximumError`]),s=t.mode,u=i.id??`raster-block-compressed-statistics`;this.id=u,e(u,s===`zonal`||s===`focal`||s===`bilinear`,`mode must be zonal, focal or bilinear`);let{grid:f,layout:p}=te(u,i.grid);this.grid=f,this.layout=p,Q(u,`compressed`,i.compressed,`uint32`,p.compressedWordCount),Q(u,`maximumError`,i.maximumError,`float32`,p.blockCount);let m={compressed:i.compressed,maximumError:i.maximumError};this.codecBindings=[{name:`compressed`,view:i.compressed,type:`u32`,access:`read`},{name:`blockError`,view:i.maximumError,type:`u32`,access:`read`}];let h=t.output;e(u,typeof h==`object`&&!!h,`output must be a view map`);let g=n(h,[`maximumError`,`validity`,`status`]),_;g.status!==void 0&&(e(u,g.status!==null&&typeof g.status==`object`,`output.status must be an approximation status map`),{approximation:_}=r(u,g.status,[`approximation`]),_!==void 0&&(Z(u,`output.status.approximation`,_,`uint32`),a(u,`output.status.approximation`,_,1))),this.approximation=_;let v,y,b;if(s===`bilinear`){let{positions:e,spatialContext:r,parameters:i}=n(t,[`positions`,`spatialContext`,`parameters`]),{values:c}=n(h,[`values`]),l=E;Z(u,`positions`,e,`float32x2`),o(u,`positions length`,e.length,1,l),i!==void 0&&(Z(u,`parameters`,i,`float32`),a(u,`parameters`,i,8));let d=ne(u,f,r);m.positions=e,m.parameters=i,this.plan={mode:s,positions:e,parameters:i??d,pixelCenterShift:f.pixelInterpretation===`area`?.5:0},v=e.length,y=i===void 0?2:1,b={values:c,maximumError:g.maximumError,validity:g.validity}}else{let{minimum:e,maximum:r,mean:i,validCount:a}=n(h,[`minimum`,`maximum`,`mean`,`validCount`]);if(b={minimum:e,maximum:r,mean:i,validCount:a,maximumError:g.maximumError,validity:g.validity},s===`focal`){let{radius:e}=n(t,[`radius`]);o(u,`radius`,e,0,8),this.plan={mode:s,radius:e},v=p.cellCount,y=1}else{let{zoneOffsets:e,cellIndices:r}=n(t,[`zoneOffsets`,`cellIndices`]);Z(u,`zoneOffsets`,e,`uint32`),Z(u,`cellIndices`,r,`uint32`);let i=E;o(u,`zoneOffsets length`,e.length,2,i+1),o(u,`cellIndices length`,r.length,0,i),v=e.length-1;let a=Y(r.length,v);m.zoneOffsets=e,r.length>0&&(m.cellIndices=r),this.plan={mode:s,zoneOffsets:e,cellIndices:r,zoneLayout:a},y=a.levels.length+2}}this.outputBindings=Object.entries(b).map(([e,t])=>{let n=e===`validCount`||e===`validity`?`uint32`:`float32`;return Q(u,`output.${e}`,t,n,v),{name:e,view:t,type:`u32`,access:`read_write`}});let x={...Object.fromEntries(Object.entries(b).map(([e,t])=>[`output.${e}`,t])),"output.status.approximation":_};l(u,x,m),d(u,x,{strictAlignedBindings:!0}),this.views={...m,...x},this.estimatedCommandNodeCount=y+Number(_!==void 0),c(u,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,plan:n,grid:r,layout:i,codecBindings:a,outputBindings:o,approximation:s}=this,c=T;u(e,t,this.views),n.mode===`zonal`?(n.zoneLayout.summaryWordCount>0&&$(e,t,`zonal summaries`,n.zoneLayout.summaryWordCount*4),$(e,t,`zonal results`,n.zoneLayout.resultWordCount*4)):n.mode===`bilinear`&&n.parameters instanceof Float32Array&&$(e,t,`affine parameters`,n.parameters.byteLength);let l={RASTER_WIDTH:r.width,RASTER_HEIGHT:r.height,BLOCK_COLUMNS:i.blockColumns},d;if(n.mode===`zonal`)d=X(e,{id:t,layout:n.zoneLayout,width:r.width,cellCount:i.cellCount,blockColumns:i.blockColumns,zoneOffsets:n.zoneOffsets,cellIndices:n.cellIndices,codecBindings:a,outputBindings:o});else if(n.mode===`focal`)d=[p(e,{id:t,operation:c,variant:`focal`,invocationCount:i.cellCount,bindings:[...a,...o],constants:{...l,RADIUS:n.radius},declarations:P,body:F})];else{let{parameters:r,nodes:i}=f(e,`${t}-affine`,n.parameters);d=[...i,p(e,{id:t,operation:c,variant:`bilinear`,invocationCount:n.positions.length,bindings:[...a,{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`parameters`,view:r,type:`f32`,access:`read`},...o],constants:{...l,PIXEL_CENTER_SHIFT:n.pixelCenterShift},declarations:q,body:J})]}return s!==void 0&&d.push(m(e,{id:`${t}-approximation`,operation:c,type:`u32`,value:`1u`,view:s})),d}};function Z(e,t,n,r){s(n,[r],{id:e,contributor:T},t)}function Q(e,t,n,r,i){Z(e,t,n,r),o(e,`${t} length`,n.length,i)}function $(e,t,n,r){i(e.device,t,n,r,`reduce the input sizes`),o(t,`${n} byteLength`,r,1,e.device.limits.maxBufferSize)}export{re as t};