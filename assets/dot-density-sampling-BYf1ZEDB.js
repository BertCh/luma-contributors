import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-scan-DYqXBYCv.js";import{r as i,s as a,t as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as s,F as c,O as l,_ as u,f as d,j as f,w as p,y as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as h,t as g}from"./philox-random-CF1QEW4n.js";import{i as _,n as v,t as ee}from"./gpu-polygon-triangulation-B52DfEnC.js";import{n as te}from"./sorted-segment-sums-CXGMYNg_.js";import{m as y,u as b}from"./wgsl-common-BKrfDSni.js";import{a as x,i as S}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as C}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";var w=g.dotDensityRemainder.id,T=g.dotDensityCandidate.id;function E(e,t){return Math.min(t+1,Math.floor(4294967295/Math.max(e,1)),2**31)}function D(e,t=new Uint32Array(8)){if(t.length<8)throw Error(`Dot density parameter target must hold 8 elements`);let{seed:n}=e;if(!Number.isInteger(n)||n<0||n>4294967295)throw Error(`Dot density seed must be a uint32 integer`);let r=new Float32Array(t.buffer,t.byteOffset,t.length),{origin:i,cellSize:a}=e.maskPlacement??{origin:[0,0],cellSize:[1,1]},[o,s]=i,[c,l]=a,u=e.dotsPerUnit??1;return t[0]=n,r[1]=u,r[2]=o,r[3]=s,r[4]=c,r[5]=l,t[6]=0,t[7]=0,t}var O=`4.0e9`;function ne(e,n){let{id:i,operation:o,triangleAreas:c,featureTriangleOffsets:l,featureValid:u,featureAreas:d}=n,f=c.length;x(e,i,{triangleAreas:c,featureTriangleOffsets:l,featureValid:u,featureAreas:d,cumulativeAreas:n.cumulativeAreas}),s(e.device,i,`triangle CDF scratch`,Math.max(f,1)*4,`reduce the triangle count`);let p=t(e,`${i}-quantized`,`uint32`,f),m=t(e,`${i}-segments`,`uint32`,f),h=t(e,`${i}-carries`,`uint32`,f),g=t(e,`${i}-carry-prefixes`,`uint32`,f),_=e.createDataView(n.cumulativeAreas.buffer,{format:`uint32`,byteOffset:n.cumulativeAreas.byteOffset,length:f});return[a(e,{id:`${i}-quantize`,operation:o,variant:`triangle-cdf-quantize`,bindings:[{name:`triangleAreas`,view:c,type:`f32`,access:`read`},{name:`featureTriangleOffsets`,view:l,type:`u32`,access:`read`},{name:`featureValid`,view:u,type:`u32`,access:`read`},{name:`featureAreas`,view:d,type:`f32`,access:`read`},{name:`quantizedAreas`,view:p,type:`u32`,access:`read_write`},{name:`segmentFlags`,view:m,type:`u32`,access:`read_write`}],invocationCount:f,declarations:b,body:`let featureCount = arrayLength(&featureAreas) - featureAreasOffset;
  var low = 0u;
  var high = featureCount;
  // Last feature start at or before this triangle, including repeated offsets.
  while (low < high) {
    let middle = low + (high - low + 1u) / 2u;
    if (featureTriangleOffsets[featureTriangleOffsetsOffset + middle] <= index) {
      low = middle;
    } else {
      high = middle - 1u;
    }
  }
  var quantized = 0u;
  var startsSegment = 1u;
  if (low < featureCount && index >= featureTriangleOffsets[featureTriangleOffsetsOffset]) {
    startsSegment = select(0u, 1u, index == featureTriangleOffsets[featureTriangleOffsetsOffset + low]);
    let featureArea = featureAreas[featureAreasOffset + low];
    let area = triangleAreas[triangleAreasOffset + index];
    if (featureValid[featureValidOffset + low] == 1u && isFiniteBits(featureArea) && featureArea > 0.0 && isFiniteBits(area)) {
      quantized = u32(clamp(area / featureArea, 0.0, 1.0) * ${O});
    }
  }
  quantizedAreas[quantizedAreasOffset + index] = quantized;
  segmentFlags[segmentFlagsOffset + index] = startsSegment;`}),...new r({id:`${i}-scan`,input:p,output:_,mode:`inclusive`,segmentFlags:m}).getCommandNodes(e),a(e,{id:`${i}-detect-carry`,operation:o,variant:`triangle-cdf-detect-carry`,bindings:[{name:`quantizedAreas`,view:p,type:`u32`,access:`read`},{name:`cumulativeAreas`,view:_,type:`u32`,access:`read`},{name:`carryFlags`,view:h,type:`u32`,access:`read_write`}],invocationCount:f,body:`carryFlags[carryFlagsOffset + index] = select(0u, 1u, cumulativeAreas[cumulativeAreasOffset + index] < quantizedAreas[quantizedAreasOffset + index]);`}),...new r({id:`${i}-carry-scan`,input:h,output:g,mode:`inclusive`,segmentFlags:m}).getCommandNodes(e),a(e,{id:i,operation:o,variant:`triangle-cdf-saturate`,bindings:[{name:`carryPrefixes`,view:g,type:`u32`,access:`read`},{name:`cumulativeAreas`,view:_,type:`u32`,access:`read_write`}],invocationCount:f,body:`if (carryPrefixes[carryPrefixesOffset + index] != 0u) {
    cumulativeAreas[cumulativeAreasOffset + index] = 0xffffffffu;
  }`})]}function k(t,n){let r=Object.entries(n).filter(e=>!!e[1]);for(let n=0;n<r.length;n++){let[i,a]=r[n];if(a.length===0)continue;let o=a.buffer.defaultBuffer?c(a.buffer.defaultBuffer):a.buffer;for(let s=n+1;s<r.length;s++){let[n,l]=r[s];if(l.length===0)continue;let u=l.buffer.defaultBuffer?c(l.buffer.defaultBuffer):l.buffer;e(t,o!==u||a.byteOffset+a.length*a.rowByteLength<=l.byteOffset||l.byteOffset+l.length*l.rowByteLength<=a.byteOffset,`${i} and ${n} logical byte ranges must not overlap`)}}}var A=`0xffffffffu`,j=4;function M(e){return d(e,16)}var N=256,P=Math.floor(4294967295/N);function F(t,r){e(t,!!(r&&typeof r==`object`),`output must be an output descriptor`);let i=n(r,[`positions`,`dots`,`categories`,`slotCounts`,`slotStarts`,`status`]);e(t,!!(i.dots&&typeof i.dots==`object`),`output.dots must be a compact output descriptor`);let a=n(i.dots,[`ids`,`status`]);return e(t,!!(a.status&&typeof a.status==`object`),`output.dots.status must provide count and overflow views`),Object.freeze({...i,dots:Object.freeze({...a,status:n(a.status,[`count`,`overflow`,`candidateOverflow`,`requiredCount`])}),status:i.status&&n(i.status,[`failedCount`])})}function I(t){let{id:n,output:r,mask:i}=t;f(t.positions,[`float32x2`],`${n} positions`),f(t.featureOffsets,[`uint32`],`${n} featureOffsets`),f(t.polygonOffsets,[`uint32`],`${n} polygonOffsets`),f(t.ringOffsets,[`uint32`],`${n} ringOffsets`),u(n,`polygonOffsets rows`,t.polygonOffsets.length,1),u(n,`ringOffsets rows`,t.ringOffsets.length,1),e(n,t.polygonOffsets.length>1||t.positions.length===0,`positions must be empty when polygonOffsets describes no polygons`);let a=t.featureOffsets.length-1;if(a<1)throw Error(`${n} featureOffsets must describe at least one feature`);u(n,`categoryCount`,t.categoryCount);let o=a*t.categoryCount;if(u(n,`featureCount * categoryCount`,o),t.source.kind===`values`){if(f(t.source.values,[`float32`],`${n} values`),t.source.values.length!==o)throw Error(`${n} values must have featureCount * categoryCount rows`)}else if(f(t.source.counts,[`uint32`],`${n} counts`),t.source.counts.length!==a)throw Error(`${n} counts must have one row per feature`);if(f(t.parameters,[`uint32`],`${n} parameters`),t.parameters.length<8)throw Error(`${n} parameters must contain 8 uint32 rows`);if(u(n,`maximumAttempts`,t.maximumAttempts),i?.normalizeFeatures&&l(n,`normalized feature count`,a,P),i&&(f(i.weights,[`float32`],`${n} mask.weights`),!Number.isInteger(i.width)||!Number.isInteger(i.height)||i.width<1||i.height<1||i.weights.length!==i.width*i.height))throw Error(`${n} mask.weights must have mask.width * mask.height rows`);f(r.positions,[`float32x2`],`${n} output.positions`),m(n,r.dots);let s=r.positions.length;if(e(n,E(o,s)>s||!!r.dots.status.candidateOverflow,`output.dots.status.candidateOverflow is required when the per-slot limit can hide loss below final capacity`),s<1||r.dots.ids.length!==s)throw Error(`${n} output.positions and output.dots.ids must share a positive capacity`);if(r.categories&&(f(r.categories,[`uint32`],`${n} output.categories`),r.categories.length!==s))throw Error(`${n} output.categories must have capacity rows`);let c=r.status?.failedCount;if(c&&(f(c,[`uint32`],`${n} output.status.failedCount`),c.length<1))throw Error(`${n} output.status.failedCount must contain one uint32 row`);for(let[e,t]of[[`slotCounts`,r.slotCounts],[`slotStarts`,r.slotStarts]])if(t&&(f(t,[`uint32`],`${n} output.${e}`),t.length!==o))throw Error(`${n} output.${e} must have one row per slot`);let d=L(t);return k(n,d),S(n,{ids:r.dots.ids,categories:r.categories,slotCounts:r.slotCounts,slotStarts:r.slotStarts}),S(n,{slotCounts:r.slotCounts,failedCount:r.status?.failedCount}),S(n,{positions:r.positions,failedCount:r.status?.failedCount}),S(n,{count:r.dots.status.count,overflow:r.dots.status.overflow,candidateOverflow:r.dots.status.candidateOverflow,requiredCount:r.dots.status.requiredCount}),p(n,Object.values(d),R(t)),a}function L(e){let{output:t}=e;return{"output.positions":t.positions,"output.dots.ids":t.dots.ids,"output.dots.status.count":t.dots.status.count,"output.dots.status.overflow":t.dots.status.overflow,"output.dots.status.candidateOverflow":t.dots.status.candidateOverflow,"output.dots.status.requiredCount":t.dots.status.requiredCount,"output.categories":t.categories,"output.status.failedCount":t.status?.failedCount,"output.slotCounts":t.slotCounts,"output.slotStarts":t.slotStarts}}function R(e){return[e.positions,e.featureOffsets,e.polygonOffsets,e.ringOffsets,e.source.kind===`values`?e.source.values:e.source.counts,e.parameters,...e.mask?[e.mask.weights]:[]]}function z(e,n,c){let{id:u,operation:d,output:f,mask:p,categoryCount:m}=n;x(e,u,{...Object.fromEntries(R(n).map((e,t)=>[`input ${t}`,e])),...L(n)});let g=c*m,b=f.positions.length;l(u,`output.positions rows`,b,M(e.device));let S=E(g,b),D=n.polygonOffsets.length-1,O=Math.floor(v(n.positions.length,n.ringOffsets.length-1,D)/3);_(e.device,u,n.positions.length,n.ringOffsets.length-1,D);let k=!!p?.normalizeFeatures;for(let[t,r]of[[`triangle indices`,Math.max(3*O,1)],[`triangle CDF scratch`,Math.max(O,1)],[`cumulative areas`,Math.max(O,1)+(k?c:0)],[`feature offsets`,c+1],[`slot scratch`,g],[`dot slots`,b*j],[`triangulation polygon layout`,4*D+2],[`triangulation ring layout`,2*(n.ringOffsets.length-1)+1]])s(e.device,u,t,Math.max(r,1)*4,`reduce the geometry, category count or output capacity`);let P=[],F=t(e,`${u}-triangle-indices`,`uint32`,Math.max(3*O,1)),I=t(e,`${u}-polygon-valid`,`uint32`,D),z=t(e,`${u}-polygon-triangle-offsets`,`uint32`,D+1),B=t(e,`${u}-triangle-areas`,`float32`,Math.max(O,1)),V=Math.max(O,1),H=t(e,`${u}-cumulative-areas`,`uint32`,V+(k?c:0)),U=t(e,`${u}-feature-triangle-offsets`,`uint32`,c+1),W=t(e,`${u}-feature-valid`,`uint32`,c),G=t(e,`${u}-feature-areas`,`float32`,c),K=f.slotCounts??t(e,`${u}-slot-counts`,`uint32`,g),q=f.slotStarts??t(e,`${u}-slot-offsets`,`uint32`,g),J=t(e,`${u}-clamped`,`uint32`,1),Y=t(e,`${u}-total`,`uint32`,1),X=t(e,`${u}-dot-slots`,`uint32`,b*j),Z=f.status?.failedCount??t(e,`${u}-failed`,`uint32`,1);P.push(...new ee({id:`${u}-triangulation`,positions:n.positions,featureOffsets:n.featureOffsets,polygonOffsets:n.polygonOffsets,ringOffsets:n.ringOffsets,output:{indices:F,valid:I,triangleOffsets:z}}).getCommandNodes(e)),P.push(a(e,{id:`${u}-triangle-areas`,operation:d,variant:`triangle-areas`,bindings:[{name:`polygonPositions`,view:n.positions,type:`f32`,access:`read`},{name:`triangleIndices`,view:F,type:`u32`,access:`read`},{name:`polygonTriangleOffsets`,view:z,type:`u32`,access:`read`},{name:`triangleAreas`,view:B,type:`f32`,access:`read_write`}],invocationCount:Math.max(O,1),declarations:`
${C(`readVertex`,`polygonPositions`)}`,body:`
  var area = 0.0;
  if (index < polygonTriangleOffsets[polygonTriangleOffsetsOffset + ${D}u]) {
    let base = triangleIndicesOffset + 3u * index;
    let firstIndex = triangleIndices[base];
    let secondIndex = triangleIndices[base + 1u];
    let thirdIndex = triangleIndices[base + 2u];
    if (firstIndex == secondIndex && firstIndex == thirdIndex) {
      triangleAreas[triangleAreasOffset + index] = 0.0;
      return;
    }
    let first = readVertex(firstIndex);
    // Edge vectors from one vertex keep the cross product accurate far from the origin.
    let edgeOne = readVertex(triangleIndices[base + 1u]) - first;
    let edgeTwo = readVertex(triangleIndices[base + 2u]) - first;
    area = 0.5 * abs(edgeOne.x * edgeTwo.y - edgeOne.y * edgeTwo.x);
  }
  triangleAreas[triangleAreasOffset + index] = area;`})),P.push(a(e,{id:`${u}-feature-triangles`,operation:d,variant:`feature-triangles`,bindings:[{name:`featureOffsets`,view:n.featureOffsets,type:`u32`,access:`read`},{name:`polygonTriangleOffsets`,view:z,type:`u32`,access:`read`},{name:`polygonValid`,view:I,type:`u32`,access:`read`},{name:`featureTriangleOffsets`,view:U,type:`u32`,access:`read_write`},{name:`featureValid`,view:W,type:`u32`,access:`read_write`}],invocationCount:c+1,declarations:`
const FEATURE_COUNT: u32 = ${c}u;
const POLYGON_COUNT: u32 = ${D}u;
const TRIANGLE_COUNT: u32 = ${O}u;
fn getTriangleStart(polygon: u32) -> u32 {
  return min(polygonTriangleOffsets[polygonTriangleOffsetsOffset + polygon], TRIANGLE_COUNT);
}`,body:`
  let firstPolygon = min(featureOffsets[featureOffsetsOffset + index], POLYGON_COUNT);
  featureTriangleOffsets[featureTriangleOffsetsOffset + index] = getTriangleStart(firstPolygon);
  if (index < FEATURE_COUNT) {
    let endPolygon = min(featureOffsets[featureOffsetsOffset + index + 1u], POLYGON_COUNT);
    var valid = 1u;
    for (var polygon = firstPolygon; polygon < endPolygon; polygon = polygon + 1u) {
      valid = valid & polygonValid[polygonValidOffset + polygon];
    }
    featureValid[featureValidOffset + index] = valid;
  }`})),P.push(te(e,{id:`${u}-feature-areas`,operation:d,segmentCount:c,input:B,segmentOffsets:U,output:G})),P.push(...ne(e,{id:`${u}-cumulative-areas`,operation:d,triangleAreas:B,featureTriangleOffsets:U,featureValid:W,featureAreas:G,cumulativeAreas:H})),p&&k&&P.push(a(e,{id:`${u}-feature-mask-maximum`,operation:d,variant:`feature-mask-maximum`,bindings:[{name:`polygonPositions`,view:n.positions,type:`f32`,access:`read`},{name:`featureOffsets`,view:n.featureOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:n.polygonOffsets,type:`u32`,access:`read`},{name:`ringOffsets`,view:n.ringOffsets,type:`u32`,access:`read`},{name:`parameters`,view:n.parameters,type:`u32`,access:`read`},{name:`maskWeights`,view:p.weights,type:`f32`,access:`read`},{name:`cumulativeAreas`,view:H,type:`u32`,access:`read_write`}],invocationCount:c*N,workgroupSize:N,guardIndex:!1,declarations:`${y}
${C(`readVertex`,`polygonPositions`)}
const WORKGROUP_SIZE: u32 = ${N}u;
const MASK_WIDTH: u32 = ${p.width}u;
const MASK_HEIGHT: u32 = ${p.height}u;
const POLYGON_COUNT: u32 = ${D}u;
const RING_COUNT: u32 = ${n.ringOffsets.length-1}u;
const VERTEX_COUNT: u32 = ${n.positions.length}u;
const TRIANGLE_SLOTS: u32 = ${V}u;
var<workgroup> partialMinimum: array<vec2<f32>, ${N}>;
var<workgroup> partialMaximum: array<vec2<f32>, ${N}>;
var<workgroup> partialWeight: array<f32, ${N}>;`,body:`
  let lane = localInvocationIndex;
  // Keep the feature independent of localInvocationIndex in WGSL's uniformity analysis.
  // Dividing index by WORKGROUP_SIZE is mathematically equivalent, but remains non-uniform.
  let feature = workgroupIndex;
  // A bounded multidimensional dispatch may pad whole workgroups. This guard is uniform.
  if (feature >= arrayLength(&featureOffsets) - featureOffsetsOffset - 1u) { return; }
  // Vertex range of the feature: first vertex of its first ring to the end of its last polygon.
  let firstPolygon = min(featureOffsets[featureOffsetsOffset + feature], POLYGON_COUNT);
  let endPolygon = min(featureOffsets[featureOffsetsOffset + feature + 1u], POLYGON_COUNT);
  let firstVertex = min(ringOffsets[ringOffsetsOffset + min(polygonOffsets[polygonOffsetsOffset + firstPolygon], RING_COUNT)], VERTEX_COUNT);
  let endVertex = min(ringOffsets[ringOffsetsOffset + min(polygonOffsets[polygonOffsetsOffset + endPolygon], RING_COUNT)], VERTEX_COUNT);
  var minimum = vec2<f32>(3.4e38);
  var maximum = vec2<f32>(-3.4e38);
  for (var vertex = firstVertex + lane; vertex < endVertex; vertex = vertex + WORKGROUP_SIZE) {
    let point = readVertex(vertex);
    if (!isNanBits(point.x) && !isNanBits(point.y) && abs(point.x) < 3.4e38 && abs(point.y) < 3.4e38) {
      minimum = min(minimum, point);
      maximum = max(maximum, point);
    }
  }
  partialMinimum[lane] = minimum;
  partialMaximum[lane] = maximum;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      partialMinimum[lane] = min(partialMinimum[lane], partialMinimum[lane + stride]);
      partialMaximum[lane] = max(partialMaximum[lane], partialMaximum[lane + stride]);
    }
    workgroupBarrier();
  }
  // Cell box of the feature (one cell of margin absorbs rounding of sampled points).
  let origin = vec2<f32>(bitcast<f32>(parameters[parametersOffset + 2u]), bitcast<f32>(parameters[parametersOffset + 3u]));
  let cell = vec2<f32>(bitcast<f32>(parameters[parametersOffset + 4u]), bitcast<f32>(parameters[parametersOffset + 5u]));
  let firstCorner = (partialMinimum[0] - origin) / cell;
  let oppositeCorner = (partialMaximum[0] - origin) / cell;
  let low = min(firstCorner, oppositeCorner);
  let high = max(firstCorner, oppositeCorner);
  var firstColumn = 0;
  var lastColumn = -1;
  var firstRow = 0;
  var lastRow = -1;
  if (partialMinimum[0].x <= partialMaximum[0].x && !isNanBits(low.x) && !isNanBits(low.y) &&
      !isNanBits(high.x) && !isNanBits(high.y) && high.x >= 0.0 && high.y >= 0.0 &&
      low.x < f32(MASK_WIDTH) && low.y < f32(MASK_HEIGHT)) {
    firstColumn = max(i32(floor(max(low.x, 0.0))) - 1, 0);
    lastColumn = min(i32(floor(min(high.x, f32(MASK_WIDTH)))) + 1, i32(MASK_WIDTH) - 1);
    firstRow = max(i32(floor(max(low.y, 0.0))) - 1, 0);
    lastRow = min(i32(floor(min(high.y, f32(MASK_HEIGHT)))) + 1, i32(MASK_HEIGHT) - 1);
  }
  let columnCount = u32(max(lastColumn - firstColumn + 1, 0));
  let cellCount = columnCount * u32(max(lastRow - firstRow + 1, 0));
  var best = 0.0;
  for (var item = lane; item < cellCount; item = item + WORKGROUP_SIZE) {
    let column = u32(firstColumn) + item % columnCount;
    let row = u32(firstRow) + item / columnCount;
    let weight = maskWeights[maskWeightsOffset + row * MASK_WIDTH + column];
    if (!isNanBits(weight)) {
      best = max(best, weight);
    }
  }
  partialWeight[lane] = best;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      partialWeight[lane] = max(partialWeight[lane], partialWeight[lane + stride]);
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    cumulativeAreas[cumulativeAreasOffset + TRIANGLE_SLOTS + feature] = bitcast<u32>(partialWeight[0]);
  }`})),P.push(o(e,{id:`${u}-clear-failed`,operation:d,view:Z,type:`u32`,value:`0u`,componentCount:1})),P.push(o(e,{id:`${u}-clear-clamped`,operation:d,view:J,type:`u32`,value:`0u`}));let re=n.source.kind===`values`?{name:`sourceValues`,view:n.source.values,type:`f32`,access:`read`}:{name:`sourceCounts`,view:n.source.counts,type:`u32`,access:`read`};P.push(a(e,{id:`${u}-counts`,operation:d,variant:`counts`,bindings:[re,{name:`featureAreas`,view:G,type:`f32`,access:`read`},{name:`failed`,view:Z,type:`atomic<u32>`,access:`read_write`},{name:`parameters`,view:n.parameters,type:`u32`,access:`read`},{name:`slotCounts`,view:K,type:`u32`,access:`read_write`},{name:`clampFlag`,view:J,type:`atomic<u32>`,access:`read_write`}],invocationCount:g,declarations:`${h}
${y}
const SLOT_LIMIT: u32 = ${S}u;
const CATEGORY_COUNT: u32 = ${m}u;`,body:n.source.kind===`values`?`
  let seed = parameters[parametersOffset];
  let dotsPerUnit = bitcast<f32>(parameters[parametersOffset + 1u]);
  let scaled = sourceValues[sourceValuesOffset + index] * dotsPerUnit;
  var dots = 0u;
  var clamped = false;
  if (!isNanBits(scaled) && scaled > 0.0) {
    let remainder = philoxUnitFloat(
      philox4x32(vec4<u32>(index, 0u, 0u, 0u), vec2<u32>(seed, ${w}u)).x
    );
    // Subtract only the integral part: subtracting the uniform from a large integer can
    // round down before ceil. Preserve positive infinity's existing clamp path.
    var ceiling = scaled;
    if ((bitcast<u32>(scaled) & 0x7f800000u) != 0x7f800000u) {
      let integral = floor(scaled);
      ceiling = integral + select(0.0, 1.0, remainder < scaled - integral);
    }
    if (ceiling > f32(SLOT_LIMIT)) {
      dots = SLOT_LIMIT;
      clamped = true;
    } else if (ceiling > 0.0) {
      dots = u32(ceiling);
      if (dots > SLOT_LIMIT) {
        dots = SLOT_LIMIT;
        clamped = true;
      }
    }
  }
  if (featureAreas[featureAreasOffset + index / CATEGORY_COUNT] == 0.0) {
    atomicAdd(&failed[failedOffset], dots);
    dots = 0u;
  }
  slotCounts[slotCountsOffset + index] = dots;
  if (clamped) {
    atomicStore(&clampFlag[clampFlagOffset], 1u);
  }`:`
  _ = parameters[parametersOffset];
  var dots = sourceCounts[sourceCountsOffset + index];
  if (dots > SLOT_LIMIT) {
    dots = SLOT_LIMIT;
    atomicStore(&clampFlag[clampFlagOffset], 1u);
  }
  if (featureAreas[featureAreasOffset + index / CATEGORY_COUNT] == 0.0) {
    atomicAdd(&failed[failedOffset], dots);
    dots = 0u;
  }
  slotCounts[slotCountsOffset + index] = dots;`})),P.push(...new r({id:`${u}-slot-scan`,input:K,output:q,mode:`exclusive`}).getCommandNodes(e)),P.push(a(e,{id:`${u}-total`,operation:d,variant:`total`,bindings:[{name:`slotCounts`,view:K,type:`u32`,access:`read`},{name:`slotOffsets`,view:q,type:`u32`,access:`read`},{name:`totalOut`,view:Y,type:`u32`,access:`read_write`}],invocationCount:1,body:`let last = ${g-1}u;
  totalOut[totalOutOffset] = slotOffsets[slotOffsetsOffset + last] + slotCounts[slotCountsOffset + last];`}));let Q=[{name:`slotCounts`,view:K,type:`u32`,access:`read`},{name:`slotOffsets`,view:q,type:`u32`,access:`read`},{name:`total`,view:Y,type:`u32`,access:`read`},{name:`featureTriangleOffsets`,view:U,type:`u32`,access:`read`},{name:`dotSlots`,view:X,type:`u32`,access:`read_write`},{name:`featureIds`,view:f.dots.ids,type:`u32`,access:`read_write`}];f.categories&&Q.push({name:`categories`,view:f.categories,type:`u32`,access:`read_write`}),P.push(a(e,{id:`${u}-locate`,operation:d,variant:`locate`,bindings:Q,invocationCount:b,declarations:`const SLOT_COUNT: u32 = ${g}u;
const CATEGORY_COUNT: u32 = ${m}u;`,body:`
  let count = min(total[totalOffset], ${b}u);
  let table = dotSlotsOffset + ${j}u * index;
  if (index >= count) {
    dotSlots[table] = ${A};
    dotSlots[table + 1u] = 0u;
    dotSlots[table + 2u] = 0u;
    dotSlots[table + 3u] = 0u;
    featureIds[featureIdsOffset + index] = ${A};
    ${f.categories?`categories[categoriesOffset + index] = ${A};`:``}
    return;
  }
  // First slot whose inclusive prefix exceeds the dot index; empty slots never match.
  var low = 0u;
  var high = SLOT_COUNT - 1u;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (slotOffsets[slotOffsetsOffset + middle] + slotCounts[slotCountsOffset + middle] > index) {
      high = middle;
    } else {
      low = middle + 1u;
    }
  }
  let feature = low / CATEGORY_COUNT;
  dotSlots[table] = low;
  dotSlots[table + 1u] = index - slotOffsets[slotOffsetsOffset + low];
  dotSlots[table + 2u] = featureTriangleOffsets[featureTriangleOffsetsOffset + feature];
  dotSlots[table + 3u] = featureTriangleOffsets[featureTriangleOffsetsOffset + feature + 1u];
  featureIds[featureIdsOffset + index] = feature;
  ${f.categories?`categories[categoriesOffset + index] = low % CATEGORY_COUNT;`:``}`}));let $=[{name:`polygonPositions`,view:n.positions,type:`f32`,access:`read`},{name:`triangleIndices`,view:F,type:`u32`,access:`read`},{name:`cumulativeAreas`,view:H,type:`u32`,access:`read`},{name:`dotSlots`,view:X,type:`u32`,access:`read`},{name:`parameters`,view:n.parameters,type:`u32`,access:`read`},{name:`positions`,view:f.positions,type:`f32`,access:`read_write`},{name:`failed`,view:Z,type:`atomic<u32>`,access:`read_write`}];return p&&$.push({name:`maskWeights`,view:p.weights,type:`f32`,access:`read`}),P.push(a(e,{id:`${u}-sample`,operation:d,variant:p?`sample-masked`:`sample`,bindings:$,invocationCount:b,declarations:`${h}
const CATEGORY_COUNT: u32 = ${m}u;
// Without a mask the first candidate is always kept; with one, candidates are rejected by weight.
const MAXIMUM_ATTEMPTS: u32 = ${p?n.maximumAttempts:1}u;
${C(`readVertex`,`polygonPositions`)}
// Uniform point of a triangle: r1 = sqrt(u1), P = (1 - r1) A + r1 (1 - u2) B + r1 u2 C, written
// relative to A (the same point) for accuracy far from the origin.
fn getTrianglePoint(triangle: u32, u1: f32, u2: f32) -> vec2<f32> {
  let base = triangleIndicesOffset + 3u * triangle;
  let a = readVertex(triangleIndices[base]);
  let edgeB = readVertex(triangleIndices[base + 1u]) - a;
  let edgeC = readVertex(triangleIndices[base + 2u]) - a;
  return a + sqrt(u1) * ((1.0 - u2) * edgeB + u2 * edgeC);
}
${p?`${y}
const MASK_WIDTH: u32 = ${p.width}u;
const MASK_HEIGHT: u32 = ${p.height}u;
fn getMaskWeight(point: vec2<f32>) -> f32 {
  let origin = vec2<f32>(bitcast<f32>(parameters[parametersOffset + 2u]), bitcast<f32>(parameters[parametersOffset + 3u]));
  let cell = vec2<f32>(bitcast<f32>(parameters[parametersOffset + 4u]), bitcast<f32>(parameters[parametersOffset + 5u]));
  let local = (point - origin) / cell;
  if (isNanBits(local.x) || isNanBits(local.y) || local.x < 0.0 || local.y < 0.0 ||
      local.x >= f32(MASK_WIDTH) || local.y >= f32(MASK_HEIGHT)) {
    return 0.0;
  }
  let weight = maskWeights[maskWeightsOffset + u32(local.y) * MASK_WIDTH + u32(local.x)];
  return select(weight, 0.0, isNanBits(weight));
}`:``}`,body:`
  let table = dotSlotsOffset + ${j}u * index;
  let slot = dotSlots[table];
  var nanBits = 0x7fc00000u;
  var position = vec2<f32>(bitcast<f32>(nanBits));
  if (slot != ${A}) {
    let rank = dotSlots[table + 1u];
    let firstTriangle = dotSlots[table + 2u];
    let endTriangle = dotSlots[table + 3u];
    let seed = parameters[parametersOffset];
    // Fixed-point area of the whole feature; 0 when it failed to triangulate or has no area.
    var featureArea = 0u;
    if (endTriangle > firstTriangle) {
      featureArea = cumulativeAreas[cumulativeAreasOffset + endTriangle - 1u];
    }
    ${k?`let featureMaskMaximum = bitcast<f32>(cumulativeAreas[cumulativeAreasOffset + ${V}u + slot / CATEGORY_COUNT]);`:``}
    var accepted = false;
    if (featureArea > 0u) {
      for (var attempt = 0u; attempt < MAXIMUM_ATTEMPTS; attempt = attempt + 1u) {
        let random = philox4x32(vec4<u32>(slot, rank, attempt, 0u), vec2<u32>(seed, ${T}u));
        let areaTarget = min(u32(philoxUnitFloat(random.x) * f32(featureArea)), featureArea - 1u);
        // First triangle whose cumulative area exceeds the target; zero-area triangles never match.
        var low = firstTriangle;
        var high = endTriangle - 1u;
        while (low < high) {
          let middle = (low + high) / 2u;
          if (cumulativeAreas[cumulativeAreasOffset + middle] > areaTarget) {
            high = middle;
          } else {
            low = middle + 1u;
          }
        }
        let candidate = getTrianglePoint(low, philoxUnitFloat(random.y), philoxUnitFloat(random.z));
        ${p?`accepted = philoxUnitFloat(random.w)${k?` * featureMaskMaximum`:``} < getMaskWeight(candidate);`:`accepted = true;`}
        if (accepted) {
          position = candidate;
          break;
        }
      }
    }
    if (!accepted) {
      atomicAdd(&failed[failedOffset], 1u);
    }
  }
  positions[positionsOffset + 2u * index] = position.x;
  positions[positionsOffset + 2u * index + 1u] = position.y;`})),P.push(i(e,{id:`${u}-publish`,operation:d,requiredCount:Y,output:f.dots,candidateOverflowSources:f.dots.status.candidateOverflow?[J]:[]})),P}export{D as a,k as i,F as n,E as o,I as r,z as t};