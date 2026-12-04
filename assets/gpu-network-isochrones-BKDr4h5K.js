import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,t as n}from"./construction-snapshot-DoJVhTks.js";import{s as r,t as i,u as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as o,O as s,_ as c,g as l,h as u,j as d,u as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as p}from"./network-topology-D81-sX4w.js";import{n as m,r as h,t as g}from"./gpu-isoband-rings-BS3fzvSb.js";import{n as _,t as v}from"./gpu-isobands-BhWs-osj.js";import{t as y}from"./gpu-cell-aggregation-BBVdTfhe.js";import{t as ee}from"./gpu-point-to-cell-C0ltrvVT.js";import{t as b}from"./gpu-cell-set-outline-DQ5ifB8r.js";import{b as x,r as S}from"./spatial-context-DmS4L1rK.js";import{t as C}from"./gpu-network-service-areas-zxpvuoYd.js";import{t as te}from"./gpu-network-reachability-CAm06lux.js";import{n as w,o as T,s as E}from"./network-view-utils-Byx8CXxa.js";import{a as D}from"./graph-chunk-dispatch-DLy3DHz3.js";import{u as O}from"./wgsl-common-BKrfDSni.js";function k(e,t=new Float32Array(12)){if(t.length<12)throw Error(`GPUNetworkIsochrones parameter target must hold 12 elements`);let{breakCount:n}=e,r=e.firstBand??0,i=e.lastBand??Math.max(n-1,0);for(let[e,t]of[[`breakCount`,n],[`firstBand`,r],[`lastBand`,i]])if(!Number.isSafeInteger(t)||t<0)throw Error(`GPUNetworkIsochrones ${e} must be a non-negative integer`);let[a,o,s,c]=e.extent;if(![a,o,s,c].every(Number.isFinite)||s<=a||c<=o)throw Error(`GPUNetworkIsochrones extent must be finite with maxX > minX and maxY > minY`);let l=[a,o,s,c].map(Math.fround),u=Math.fround(l[2]-l[0]),d=Math.fround(l[3]-l[1]);if(!l.every(Number.isFinite)||!(u>0)||!(d>0)||!Number.isFinite(u)||!Number.isFinite(d))throw Error(`GPUNetworkIsochrones extent [${e.extent.join(`, `)}] becomes [${l.join(`, `)}] as float32; it must stay finite with a positive float32 width and height`);let f=e.bufferRadius??0,p=e.walkCostPerUnit??0;if(!(f>=0)||!Number.isFinite(Math.fround(f)))throw Error(`GPUNetworkIsochrones bufferRadius must be a non-negative number finite as float32`);if(!(p>=0)||!Number.isFinite(Math.fround(p)))throw Error(`GPUNetworkIsochrones walkCostPerUnit must be a non-negative number finite as float32`);return t.fill(0,0,12),t[0]=n,t[1]=a,t[2]=o,t[3]=s,t[4]=c,t[5]=f,t[6]=p,t[7]=r,t[8]=i,t[9]=Math.min(e.cellCostLimit??1/0,3e38),t}var A=`GPUNetworkIsochrones`;function j(e){return e===`min`?4294967295:0}function M(e,t){return r(e,{id:t.id,operation:A,variant:`band-parameters`,bindings:[{name:`params`,view:t.parameters,type:`f32`,access:`read`},{name:`bandParams`,view:t.bandParameters,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`const WIDTH: f32 = ${t.width}.0;
const HEIGHT: f32 = ${t.height}.0;`,body:`let columnStep = (params[paramsOffset + 3u] - params[paramsOffset + 1u]) / WIDTH;
  let rowStep = (params[paramsOffset + 4u] - params[paramsOffset + 2u]) / HEIGHT;
  bandParams[bandParamsOffset] = params[paramsOffset];
  bandParams[bandParamsOffset + 1u] = params[paramsOffset + 7u];
  bandParams[bandParamsOffset + 2u] = params[paramsOffset + 8u];
  // Match the splat: combine the half-cell shift with the index before adding the origin.
  bandParams[bandParamsOffset + 3u] = params[paramsOffset + 1u];
  bandParams[bandParamsOffset + 4u] = params[paramsOffset + 2u];
  bandParams[bandParamsOffset + 5u] = columnStep;
  bandParams[bandParamsOffset + 6u] = 0.0;
  bandParams[bandParamsOffset + 7u] = 0.0;
  bandParams[bandParamsOffset + 8u] = rowStep;
  bandParams[bandParamsOffset + 9u] = 0.0;
  bandParams[bandParamsOffset + 10u] = 0.0;
  bandParams[bandParamsOffset + 11u] = 0.5;
  bandParams[bandParamsOffset + 12u] = 0.0;`})}function N(e,t){return r(e,{id:t.id,operation:A,variant:`inclusive-breaks`,bindings:[{name:`costBreaks`,view:t.costBreaks,type:`u32`,access:`read`},{name:`inclusiveBreaks`,view:t.inclusiveBreaks,type:`u32`,access:`read_write`}],invocationCount:t.costBreaks.length,body:`let bits = costBreaks[costBreaksOffset + index];
  let magnitude = bits & 0x7fffffffu;
  var nextBits = bits;
  if (magnitude == 0u) {
    // Subnormal comparisons are not portable, so zero steps to the smallest normal number.
    nextBits = 0x00800000u;
  } else if (magnitude < 0x7f800000u) {
    // Positive floats grow with their bits, negative floats shrink in magnitude toward zero.
    nextBits = select(bits + 1u, bits - 1u, (bits & 0x80000000u) != 0u);
  }
  inclusiveBreaks[inclusiveBreaksOffset + index] = nextBits;`})}var P=`var reverseWeight = -1.0;
  let reverseCost = costs[costsOffset + targetNode];
  if (targetNode != source && isochronesIsFinite(reverseCost) && reverseCost >= 0.0) {
    let edgeCount = offsets[offsetsOffset + NODE_COUNT];
    let firstReverse = min(offsets[offsetsOffset + targetNode], edgeCount);
    let lastReverse = min(offsets[offsetsOffset + targetNode + 1u], edgeCount);
    for (var reverseSlot = firstReverse; reverseSlot < lastReverse; reverseSlot++) {
      if (neighbors[neighborsOffset + reverseSlot] != source) { continue; }
      let candidateWeight = weights[weightsOffset + reverseSlot];
      if (candidateWeight >= 0.0 && isochronesIsFinite(candidateWeight)) {
        reverseWeight = max(reverseWeight, candidateWeight);
      }
    }
  }`;function F(e,t){let n=t.mode===`min`,i=!!t.assignments;return r(e,{id:t.id,operation:A,variant:`splat-${t.mode}${i?`-labelled`:``}`,bindings:[{name:`offsets`,view:t.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:t.neighbors,type:`u32`,access:`read`},{name:`weights`,view:t.weights,type:`f32`,access:`read`},{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`positions`,view:t.nodePositions,type:`f32`,access:`read`},{name:`params`,view:t.parameters,type:`f32`,access:`read`},{name:`encoded`,view:t.encoded,type:`atomic<u32>`,access:`read_write`},...t.assignments?[{name:`assignments`,view:t.assignments,type:`u32`,access:`read`}]:[]],invocationCount:t.neighbors.length,declarations:`const NODE_COUNT: u32 = ${t.nodeCount}u;
const WIDTH: i32 = ${t.width};
const HEIGHT: i32 = ${t.height};
const MAXIMUM_BUFFER_PIXELS: u32 = ${t.maximumBufferPixels}u;
const MAXIMUM_SAMPLES: u32 = ${t.maximumSamplesPerEdge}u;
const COST_CEILING: f32 = ${a(3e38)};

${O}
fn isochronesIsFinite(value: f32) -> bool {
  return isFiniteBits(value) && abs(value) < COST_CEILING;
}

fn isochronesFindSource(edge: u32) -> u32 {
  var low = 0u;
  var high = NODE_COUNT;
  while (low + 1u < high) {
    let middle = (low + high) >> 1u;
    if (offsets[offsetsOffset + middle] <= edge) {
      low = middle;
    } else {
      high = middle;
    }
  }
  return low;
}

fn isochronesGetPosition(node: u32) -> vec2f {
  return vec2f(positions[positionsOffset + 2u * node], positions[positionsOffset + 2u * node + 1u]);
}`,body:`if (index < offsets[offsetsOffset] || index >= offsets[offsetsOffset + NODE_COUNT]) { return; }
  let targetNode = neighbors[neighborsOffset + index];
  if (targetNode >= NODE_COUNT) { return; }
  let weight = weights[weightsOffset + index];
  let source = isochronesFindSource(index);
  let sourceCost = costs[costsOffset + source];
  ${i?`let facility = assignments[assignmentsOffset + source];
  if (facility >= 255u) { return; }`:``}
  if (!(weight >= 0.0) || !isochronesIsFinite(weight) || !isochronesIsFinite(sourceCost) || sourceCost < 0.0) { return; }
  let startPoint = isochronesGetPosition(source);
  let endPoint = isochronesGetPosition(targetNode);
  if (!isochronesIsFinite(startPoint.x) || !isochronesIsFinite(startPoint.y) || !isochronesIsFinite(endPoint.x) || !isochronesIsFinite(endPoint.y)) { return; }
  let minimum = vec2f(params[paramsOffset + 1u], params[paramsOffset + 2u]);
  let cellSize = vec2f(
    (params[paramsOffset + 3u] - minimum.x) / f32(WIDTH),
    (params[paramsOffset + 4u] - minimum.y) / f32(HEIGHT)
  );
  let walk = max(params[paramsOffset + 6u], 0.0);
  let radius = max(max(params[paramsOffset + 5u], 0.0), 0.5 * length(cellSize));
  let reachX = i32(min(u32(ceil(radius / cellSize.x)), MAXIMUM_BUFFER_PIXELS));
  let reachY = i32(min(u32(ceil(radius / cellSize.y)), MAXIMUM_BUFFER_PIXELS));
  // Extent culling (review B-20): an edge, or a sample, farther than the splat reach from the
  // raster extent touches no pixel.
  let maximum = vec2f(params[paramsOffset + 3u], params[paramsOffset + 4u]);
  let reach = vec2f(f32(reachX), f32(reachY)) * abs(cellSize) + vec2f(radius);
  let extentLow = min(minimum, maximum) - reach;
  let extentHigh = max(minimum, maximum) + reach;
  if (any(max(startPoint, endPoint) < extentLow) || any(min(startPoint, endPoint) > extentHigh)) {
    return;
  }
  let spacing = 0.5 * radius;
  let intervals = ceil(length(endPoint - startPoint) / spacing);
  // Bound the float before conversion/addition: an overlong edge can exceed uint32.
  var sampleCount = MAXIMUM_SAMPLES;
  if (intervals < f32(MAXIMUM_SAMPLES - 1u)) {
    sampleCount = max(u32(intervals) + 1u, 2u);
  }
  ${n?``:P}
  for (var sampleIndex = 0u; sampleIndex < sampleCount; sampleIndex++) {
    let t = f32(sampleIndex) / f32(sampleCount - 1u);
    let point = mix(startPoint, endPoint, vec2f(t));
    if (any(point < extentLow) || any(point > extentHigh)) { continue; }
    ${n?`let edgeCost = sourceCost + t * weight;`:`// The network cost of a road point is the cheaper of the two directions that reach it. The
    // reverse parameter is formed like the reverse slot's own t, so both slots of a road agree.
    var edgeCost = sourceCost + t * weight;
    if (reverseWeight >= 0.0) {
      let reverseT = f32(sampleCount - 1u - sampleIndex) / f32(sampleCount - 1u);
      edgeCost = min(edgeCost, reverseCost + reverseT * reverseWeight);
    }`}
    let centerPixel = vec2i(floor((point - minimum) / cellSize));
    for (var dy = -reachY; dy <= reachY; dy++) {
      let row = centerPixel.y + dy;
      if (row < 0 || row >= HEIGHT) { continue; }
      for (var dx = -reachX; dx <= reachX; dx++) {
        let column = centerPixel.x + dx;
        if (column < 0 || column >= WIDTH) { continue; }
        let pixelCenter = minimum + (vec2f(f32(column), f32(row)) + 0.5) * cellSize;
        let pixelDistance = length(pixelCenter - point);
        if (pixelDistance > radius) { continue; }
        let cost = abs(edgeCost + walk * pixelDistance);
        if (!isochronesIsFinite(cost)) { continue; }
        let slot = encodedOffset + u32(row * WIDTH + column);
        // Test-before-RMW: overlapping samples and edges rewrite most pixels with a no-op, and a
        // plain atomic load is far cheaper than a contended read-modify-write.
        ${i?`let encodedValue = (bitcast<u32>(cost) & 0xffffff00u) | facility;
        if (encodedValue < atomicLoad(&encoded[slot])) { atomicMin(&encoded[slot], encodedValue); }`:n?`let encodedValue = bitcast<u32>(cost);
        if (encodedValue < atomicLoad(&encoded[slot])) { atomicMin(&encoded[slot], encodedValue); }`:`let encodedValue = bitcast<u32>(cost) + 1u;
        if (encodedValue > atomicLoad(&encoded[slot])) { atomicMax(&encoded[slot], encodedValue); }`}
      }
    }
  }`})}function ne(e,t){let n=t.mode===`min`,i=!!t.pixelFacilities;return r(e,{id:t.id,operation:A,variant:`decode-${t.mode}${i?`-labelled`:``}`,bindings:[{name:`encoded`,view:t.encoded,type:`u32`,access:`read`},{name:`values`,view:t.values,type:`f32`,access:`read_write`},...t.pixelFacilities?[{name:`facilitiesOut`,view:t.pixelFacilities,type:`u32`,access:`read_write`}]:[]],invocationCount:t.pixelCount,declarations:`const UNREACHED_COST: f32 = ${a(t.unreachedCost)};`,body:`let word = encoded[encodedOffset + index];
  ${i?`values[valuesOffset + index] = select(bitcast<f32>(word & 0xffffff00u), UNREACHED_COST, word == 0xffffffffu);
  facilitiesOut[facilitiesOutOffset + index] = select(word & 0xffu, 0xffffffffu, word == 0xffffffffu);`:n?`values[valuesOffset + index] = select(bitcast<f32>(word), UNREACHED_COST, word == 0xffffffffu);`:`values[valuesOffset + index] = select(bitcast<f32>(word - 1u), UNREACHED_COST, word == 0u);`}`})}function re(e,t){return r(e,{id:t.id,operation:A,variant:`node-mask`,bindings:[{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`params`,view:t.parameters,type:`f32`,access:`read`},{name:`mask`,view:t.mask,type:`u32`,access:`read_write`}],invocationCount:t.costs.length,declarations:O,body:`let cost = costs[costsOffset + index];
  let isReached = isFiniteBits(cost) && cost >= 0.0 && abs(cost) < ${a(3e38)} && cost <= params[paramsOffset + 9u];
  mask[maskOffset + index] = select(0u, 1u, isReached);`})}function I(e,t){let n=`const NODE_COUNT: u32 = ${t.nodeCount}u;

// Row of the node's cell in the sorted table, or 0xffffffff.
fn isochronesFindCellRow(node: u32) -> u32 {
  let low = nodeCells[nodeCellsOffset + 2u * node];
  let high = nodeCells[nodeCellsOffset + 2u * node + 1u];
  if (low == 0u && high == 0u) {
    return 0xffffffffu;
  }
  var first = 0u;
  var last = tableCount[tableCountOffset];
  while (first < last) {
    let middle = (first + last) >> 1u;
    let rowLow = tableCells[tableCellsOffset + 2u * middle];
    let rowHigh = tableCells[tableCellsOffset + 2u * middle + 1u];
    if (rowHigh < high || (rowHigh == high && rowLow < low)) {
      first = middle + 1u;
    } else {
      last = middle;
    }
  }
  if (first < tableCount[tableCountOffset]
    && tableCells[tableCellsOffset + 2u * first] == low
    && tableCells[tableCellsOffset + 2u * first + 1u] == high) {
    return first;
  }
  return 0xffffffffu;
}`,a=[{name:`nodeCells`,view:t.nodeCells,type:`u32`,access:`read`},{name:`tableCells`,view:t.tableCells,type:`u32`,access:`read`},{name:`tableCount`,view:t.tableCount,type:`u32`,access:`read`},{name:`costs`,view:t.costs,type:`f32`,access:`read`}];return[i(e,{id:`${t.id}-minimum-fill`,operation:A,view:t.cellMinimumCosts,type:`u32`,value:`0xffffffffu`}),i(e,{id:`${t.id}-facility-fill`,operation:A,view:t.cellFacilities,type:`u32`,value:`0xffffffffu`}),r(e,{id:`${t.id}-minimum`,operation:A,variant:`cell-minimum-cost`,bindings:[...a,{name:`cellMinimum`,view:t.cellMinimumCosts,type:`atomic<u32>`,access:`read_write`}],invocationCount:t.nodeCount,declarations:n,body:`let row = isochronesFindCellRow(index);
  let cost = costs[costsOffset + index];
  if (row != 0xffffffffu && cost >= 0.0) {
    atomicMin(&cellMinimum[cellMinimumOffset + row], select(bitcast<u32>(cost), 0u, cost == 0.0));
  }`}),r(e,{id:`${t.id}-facility`,operation:A,variant:`cell-facility`,bindings:[...a,{name:`assignments`,view:t.assignments,type:`u32`,access:`read`},{name:`cellMinimum`,view:t.cellMinimumCosts,type:`u32`,access:`read`},{name:`cellFacility`,view:t.cellFacilities,type:`atomic<u32>`,access:`read_write`}],invocationCount:t.nodeCount,declarations:n,body:`let row = isochronesFindCellRow(index);
  let cost = costs[costsOffset + index];
  if (row != 0xffffffffu && cost >= 0.0 &&
      select(bitcast<u32>(cost), 0u, cost == 0.0) == cellMinimum[cellMinimumOffset + row]) {
    atomicMin(&cellFacility[cellFacilityOffset + row], assignments[assignmentsOffset + index]);
  }`})]}function L(e,t){let n=[{width:e,height:t,offset:0}];for(;e>1||t>1;){let r=n[n.length-1];e=Math.ceil(e/2),t=Math.ceil(t/2),n.push({width:e,height:t,offset:r.offset+(n.length===1?0:r.width*r.height)})}return n}function R(e,n){let i=L(n.width,n.height),a=i[i.length-1],o=t(e,`${n.id}-hierarchy`,`uint32`,a.offset+1),s=[];for(let t=1;t<i.length;t++){let a=i[t-1],c=i[t];s.push(r(e,{id:`${n.id}-hierarchy-${t}`,operation:A,variant:`facility-hierarchy-parent`,invocationCount:c.width*c.height,bindings:[{name:`labels`,view:o,type:`u32`,access:`read_write`},...t===1?[{name:`pixels`,view:n.pixelFacilities,type:`u32`,access:`read`}]:[]],declarations:`fn childLabel(column: u32, row: u32) -> u32 {
  if (column >= ${a.width}u || row >= ${a.height}u) { return 0xffffffffu; }
  return ${t===1?`pixels[pixelsOffset`:`labels[labelsOffset + ${a.offset}u`} + row * ${a.width}u + column];
}`,body:`let column = 2u * (index % ${c.width}u);
  let row = 2u * (index / ${c.width}u);
  labels[labelsOffset + ${c.offset}u + index] = min(
    min(childLabel(column, row), childLabel(column + 1u, row)),
    min(childLabel(column, row + 1u), childLabel(column + 1u, row + 1u)));`}))}return s.push(z(e,{...n,hierarchy:o})),s}function z(e,t){let n=L(t.width,t.height),i=n.length;return r(e,{id:t.id,operation:A,variant:`triangle-facility`,bindings:[{name:`triangles`,view:t.triangles,type:`f32`,access:`read`},{name:`triangleCount`,view:t.triangleCount,type:`u32`,access:`read`},{name:`params`,view:t.parameters,type:`f32`,access:`read`},{name:`pixels`,view:t.pixelFacilities,type:`u32`,access:`read`},...t.hierarchy?[{name:`labels`,view:t.hierarchy,type:`u32`,access:`read`}]:[],{name:`facilitiesOut`,view:t.triangleFacilities,type:`u32`,access:`read_write`},...t.visitedSamples?[{name:`visited`,view:t.visitedSamples,type:`u32`,access:`read_write`}]:[]],invocationCount:t.triangleFacilities.length,declarations:`const WIDTH: u32 = ${t.width}u;
const HEIGHT: u32 = ${t.height}u;
const LEVEL_WIDTHS = array<u32, ${i}>(${n.map(e=>`${e.width}u`).join(`, `)});
const LEVEL_HEIGHTS = array<u32, ${i}>(${n.map(e=>`${e.height}u`).join(`, `)});
const LEVEL_OFFSETS = array<u32, ${i}>(${n.map(e=>`${e.offset}u`).join(`, `)});
fn regionLabel(column: u32, row: u32, level: u32) -> u32 {
  if (level == 0u) { return pixels[pixelsOffset + row * WIDTH + column]; }
  ${t.hierarchy?`return labels[labelsOffset + LEVEL_OFFSETS[level] + row * LEVEL_WIDTHS[level] + column];`:`return 0u;`}
}`,body:`${t.visitedSamples?`visited[visitedOffset + index] = 0u;`:``}
  if (index >= triangleCount[triangleCountOffset]) {
    facilitiesOut[facilitiesOutOffset + index] = 0xffffffffu;
    return;
  }
  let base = trianglesOffset + 6u * index;
  let minimum = vec2f(params[paramsOffset + 1u], params[paramsOffset + 2u]);
  let cellSize = vec2f((params[paramsOffset + 3u] - minimum.x) / f32(WIDTH),
    (params[paramsOffset + 4u] - minimum.y) / f32(HEIGHT));
  let scale = max(abs(cellSize.x), abs(cellSize.y));
  let relativeCellSize = cellSize / scale;
  let first = (vec2f(triangles[base], triangles[base + 1u]) - minimum) / scale;
  let second = (vec2f(triangles[base + 2u], triangles[base + 3u]) - minimum) / scale;
  let third = (vec2f(triangles[base + 4u], triangles[base + 5u]) - minimum) / scale;
  let vertexSum = first + second + third;
  var stack: array<vec3u, ${3*i+1}>;
  stack[0] = vec3u(0u, 0u, ${i-1}u);
  var stackCount = 1u;
  var best = 0xffffffffu;
  var bestDistance = 0.0;
  var visits = 0u;
  while (stackCount > 0u) {
    stackCount--;
    let region = stack[stackCount];
    let label = regionLabel(region.x, region.y, region.z);
    if (label == 0xffffffffu) { continue; }
    let span = 1u << region.z;
    let lower = (vec2f(region.xy * span) + vec2f(0.5)) * relativeCellSize;
    let upper = (vec2f(min((region.xy + vec2u(1u)) * span, vec2u(WIDTH, HEIGHT))) - vec2f(0.5)) * relativeCellSize;
    // Expand the bound by 32 f32 epsilons of its operands. This can only defer pruning;
    // candidate comparisons below use no tolerance. It covers rounding/reassociation of sums.
    let guard = max(abs(vertexSum), max(abs(3.0 * lower), abs(3.0 * upper))) * 0.000003814697265625;
    let displacement = max(max(3.0 * lower - vertexSum, vertexSum - 3.0 * upper) - guard, vec2f(0.0));
    if (best != 0xffffffffu && dot(displacement, displacement) > bestDistance) { continue; }
    if (region.z == 0u) {
      visits++;
      let offset = (first - lower) + (second - lower) + (third - lower);
      let distance = dot(offset, offset);
      if (best == 0xffffffffu || distance < bestDistance || (distance == bestDistance && label < best)) {
        best = label;
        bestDistance = distance;
      }
    } else {
      let childLevel = region.z - 1u;
      let split = vec2f((region.xy * 2u + vec2u(1u)) * (span / 2u)) * relativeCellSize;
      let preferred = select(0u, 1u, vertexSum.x >= 3.0 * split.x) | select(0u, 2u, vertexSum.y >= 3.0 * split.y);
      // Push far quadrants first so the nearest child is popped first.
      for (var order = 0u; order < 4u; order++) {
        let quadrant = preferred ^ (3u - order);
        let child = region.xy * 2u + vec2u(quadrant & 1u, quadrant >> 1u);
        if (child.x < LEVEL_WIDTHS[childLevel] && child.y < LEVEL_HEIGHTS[childLevel]) {
          stack[stackCount] = vec3u(child, childLevel);
          stackCount++;
        }
      }
    }
  }
  facilitiesOut[facilitiesOutOffset + index] = best;
  ${t.visitedSamples?`visited[visitedOffset + index] = visits;`:``}`})}var B=`network-isochrones`,V=6,H=16,U=64,W=1024,G=1e30,K=Object.freeze({coordinateSpaces:Object.freeze([`planar`,`longitude-latitude`]),measure:`distance`}),q=class{id;props;nodeCount;mode;spatialContext;cellTableCapacity;constructor(t){let n=Z(t,ie);this.id=n.id??B,this.props=n;let{id:r}=this,i={id:r,contributor:`GPUNetworkIsochrones`},{raster:a,cellOutline:o}=n;if(!a&&!o)throw Error(`${r} needs raster or cellOutline`);this.spatialContext=x(r,n.spatialContext??(a?void 0:S),K);let s=this.spatialContext.coordinateSpace;if(a&&s===`longitude-latitude`)throw Error(`${r} raster needs planar positions; project to a planar frame first`);if(o&&s===`planar`&&n.spatialContext)throw Error(`${r} cellOutline needs longitude-latitude positions`);for(let[e,t]of[[`costs`,n.costs],[`costBreaks`,n.costBreaks],[`parameters`,n.parameters],[`startNodes`,n.startNodes],[`assignments`,n.assignments]])if(l(t))throw Error(`${r} ${e} must be a single packed view, not a chunked vector`);let{nodeCount:u,edgeCount:f}=p(r,n.topology,{weights:!0,nodePositions:!0});if(d(n.costs,[`float32`],`${r} costs`),d(n.costBreaks,[`float32`],`${r} costBreaks`),d(n.parameters,[`float32`],`${r} parameters`),this.nodeCount=n.costs.length,this.nodeCount<1)throw Error(`${r} costs must contain at least one node`);if(u!==this.nodeCount)throw Error(`${r} topology must contain one node per costs row`);if(f<1)throw Error(`${r} needs at least one edge`);if(n.costBreaks.length<1)throw Error(`${r} costBreaks must contain at least one row`);if(n.parameters.length<12)throw Error(`${r} parameters must hold 12 float32 rows`);if(n.startNodes)d(n.startNodes,[`uint32`],`${r} startNodes`),n.startCosts&&(d(n.startCosts,[`float32`],i,`startCosts`),e(r,n.startCosts.length===n.startNodes.length,`startCosts length must equal startNodes.length (${n.startNodes.length}); received ${n.startCosts.length}`)),n.costLimit&&(d(n.costLimit,[`float32`],i,`costLimit`),e(r,n.costLimit.length===1,`costLimit must contain exactly one row; received ${n.costLimit.length}`)),typeof n.startCount==`object`&&(d(n.startCount,[`uint32`],i,`startCount`),e(r,n.startCount.length===1,`startCount must contain exactly one row; received ${n.startCount.length}`)),typeof n.startCount==`number`&&c(r,`startCount`,n.startCount,0,n.startNodes.length);else for(let e of[`startCosts`,`startCount`,`costLimit`,`output`,`localIterations`])if(n[e]!==void 0)throw Error(`${r} ${e} needs startNodes`);for(let[t,i]of Object.entries(n.output?.status??{}))i&&(d(i,[`uint32`],`${r} output.status.${t}`),e(r,i.length===1,`output.status.${t} must contain exactly one row`));if(n.assignments&&(d(n.assignments,[`uint32`],`${r} assignments`),n.assignments.length!==this.nodeCount))throw Error(`${r} assignments length must equal the node count`);if(n.maximumLabelIterations!==void 0&&!(n.assignments&&n.startNodes))throw Error(`${r} maximumLabelIterations needs startNodes and assignments`);if(this.mode=a?.mode??`min`,this.mode!==`min`&&this.mode!==`max`)throw Error(`${r} raster.mode must be 'min' or 'max'`);if(a){for(let[e,t,n,i]of[[`raster.width`,a.width,2,2147483647],[`raster.height`,a.height,2,2147483647],[`raster.maximumBufferPixels`,a.maximumBufferPixels??V,1,H],[`raster.maximumSamplesPerEdge`,a.maximumSamplesPerEdge??U,2,W]])c(r,e,t,n,i);if(a.sourcePaths){let t=a.sourcePaths;e(r,this.mode===`min`,`raster.sourcePaths requires raster.mode 'min'`);let{nodeCount:n}=p(r,t.topology,{weights:!0,nodePositions:!0});d(t.costs,[`float32`],`${r} raster.sourcePaths.costs`),e(r,t.costs.length===n,`raster.sourcePaths.costs must contain one row per path node`),t.assignments&&(d(t.assignments,[`uint32`],`${r} raster.sourcePaths.assignments`),e(r,t.assignments.length===n,`raster.sourcePaths.assignments must contain one row per path node`)),e(r,!a.output.pixelFacilities||!!t.assignments,`raster.sourcePaths.assignments is required with pixelFacilities`)}let t=a.unreachedCost??G;if(!Number.isFinite(t)||!(t>0)||t>=3e38)throw Error(`${r} raster.unreachedCost must be a positive finite number below 3e38`);let i=a.width*a.height;if(!Number.isSafeInteger(i)||i>2147483647)throw Error(`${r} raster width * height must fit in 31 bits`);if(a.output.pixelFacilities){if(!n.assignments)throw Error(`${r} raster.output.pixelFacilities needs assignments`);if(this.mode!==`min`)throw Error(`${r} raster.output.pixelFacilities needs raster.mode 'min'`);if(n.startNodes&&n.startNodes.length>255)throw Error(`${r} raster.output.pixelFacilities supports at most 255 startNodes`);if(d(a.output.pixelFacilities,[`uint32`],`${r} raster.output.pixelFacilities`),a.output.pixelFacilities.length<i)throw Error(`${r} raster.output.pixelFacilities must hold width * height rows`)}if(a.output.triangleFacilities){if(!a.output.pixelFacilities||!a.output.triangles)throw Error(`${r} raster.output.triangleFacilities needs pixelFacilities and the triangle output`);if(d(a.output.triangleFacilities,[`uint32`],`${r} raster.output.triangleFacilities`),a.output.triangleFacilities.length!==a.output.triangleBands.length)throw Error(`${r} raster.output.triangleFacilities length must equal triangleBands length`)}if(a.rings&&c(r,`raster.rings.edgeCapacity`,a.rings.edgeCapacity),a.output.values&&(d(a.output.values,[`float32`],`${r} raster.output.values`),a.output.values.length<i))throw Error(`${r} raster.output.values must hold width * height rows`)}if(this.cellTableCapacity=o?.table?.cells.length??o?.tableCapacity??this.nodeCount,o){for(let t of[`fixedPointSum`,`sum`,`minimum`,`maximum`])e(r,!o.table?.[t],`cellOutline.table.${t} has no values input; use GPUCellAggregation with values for reductions`);if(o.family!==`h3`&&o.family!==`quadbin`)throw Error(`${r} cellOutline.family must be 'h3' or 'quadbin'`);if(o.byFacility&&!n.assignments)throw Error(`${r} cellOutline.byFacility needs assignments`);if(o.cellFacilities&&!o.byFacility)throw Error(`${r} cellOutline.cellFacilities needs cellOutline.byFacility`);if(o.byFacility&&!o.output.groups)throw Error(`${r} cellOutline.byFacility needs cellOutline.output.groups`);!o.table&&o.tableCapacity!==void 0&&c(r,`cellOutline.tableCapacity`,o.tableCapacity),c(r,`cellOutline table row capacity`,this.cellTableCapacity),e(r,!!o.table||this.cellTableCapacity>=this.nodeCount,`cellOutline.tableCapacity must be at least the node count (${this.nodeCount}) when table is omitted, because transient cell loss cannot be reported`),o.cellFacilities&&(d(o.cellFacilities,[`uint32`],`${r} cellOutline.cellFacilities`),e(r,o.cellFacilities.length===this.cellTableCapacity,`cellOutline.cellFacilities must contain exactly ${this.cellTableCapacity} table rows`))}let m=Q({topology:n.topology,raster:{sourcePaths:a?.sourcePaths},costBreaks:n.costBreaks,parameters:n.parameters,startNodes:n.startNodes,startCosts:n.startCosts,startCount:typeof n.startCount==`object`?n.startCount:void 0,costLimit:n.costLimit,...n.startNodes?{}:{costs:n.costs,assignments:n.assignments}}),h=Q({...n.startNodes?{costs:n.costs,assignments:n.assignments}:{},raster:{output:a?.output,rings:{output:a?.rings?.output}},cellOutline:{table:o?.table,cellFacilities:o?.cellFacilities,output:o?.output,rings:{output:o?.rings?.output}}}),g=Q({output:n.output}),_={};for(let[e,t]of Object.entries(g))$(r,{[e]:t},_,`output.status views must use separate buffers`),_[e]=t;$(r,g,{...m,...h},`output.status views must not share buffers with inputs or geometry outputs`),$(r,h,m,`outputs must not share buffers with inputs`),E(r,{...h,...g},[...a?[{outputs:{"raster.output.values":a.output.values,"raster.output.pixelFacilities":a.output.pixelFacilities}}]:[],...a?.output.triangleFacilities?[{outputs:{"raster.output.triangleFacilities":a.output.triangleFacilities},inputs:{"raster.output.triangles":a.output.triangles,"raster.output.status.count":a.output.status?.count,"raster.output.pixelFacilities":a.output.pixelFacilities,parameters:n.parameters}}]:[],...o?.byFacility?[{outputs:{"cellOutline.cellFacilities":o.cellFacilities},inputs:{costs:n.costs,assignments:n.assignments,"cellOutline.table.cells":o.table?.cells,"cellOutline.table.status.count":o.table?.status.count}}]:[]])}getCommandNodes(e){let{id:n,props:a,nodeCount:l,mode:u}=this,{raster:d,cellOutline:f}=a,{offsets:p,neighbors:x,weights:S,nodePositions:w}=a.topology,E=Q(a),O=Object.values(E);o(n,e,O),D(e,n,E),d?.rings&&(c(n,`raster.rings.edgeCapacity`,d.rings.edgeCapacity,1,m(e.device)),s(n,`raster.rings.output ring capacity`,d.rings.output.ringOffsets.length-1,h(e.device)));let k=d?d.width*d.height:0,A=this.cellTableCapacity;T(n,e,O,{...d?{"raster encoded":k*4,...d.output.values?{}:{"raster values":k*4},"raster bandParameters":_*4,"raster inclusiveBreaks":a.costBreaks.length*4}:{},...f?{"cellOutline reachedMask":l*4,...f.table?{}:{"cellOutline table.cells":A*8,"cellOutline table.rowCount":A*4,"cellOutline table.status.count":4,"cellOutline table.status.overflow":4,"cellOutline table.status.candidateOverflow":4},...f.family===`h3`||f.byFacility?{"cellOutline nodeCells":l*8}:{},...f.byFacility?{"cellOutline cellMinimumCosts":A*4,...f.cellFacilities?{}:{"cellOutline cellFacilities":A*4}}:{}}:{}});let P=[];if(a.startNodes&&a.assignments?P.push(...new C({id:`${n}-search`,topology:a.topology,facilities:a.startNodes,facilityCosts:a.startCosts,facilityCount:a.startCount,costLimit:a.costLimit,maximumIterations:a.maximumIterations,maximumLabelIterations:a.maximumLabelIterations,localIterations:a.localIterations,output:{assignments:a.assignments,costs:a.costs,status:a.output?.status}}).getCommandNodes(e)):a.startNodes&&P.push(...new te({id:`${n}-search`,topology:a.topology,startNodes:a.startNodes,startCosts:a.startCosts,startCount:a.startCount,costLimit:a.costLimit,maximumIterations:a.maximumIterations,localIterations:a.localIterations,output:{costs:a.costs,status:a.output?.status}}).getCommandNodes(e)),d){let{width:r,height:o}=d,s=r*o,c={width:r,height:o,affine:[1/r,0,0,0,1/o,0],pixelInterpretation:`area`},f=t(e,`${n}-encoded`,`uint32`,s),m=d.output.values??t(e,`${n}-values`,`float32`,s),h=t(e,`${n}-band-parameters`,`float32`,_),y=t(e,`${n}-inclusive-breaks`,`float32`,a.costBreaks.length);P.push(N(e,{id:`${n}-inclusive-breaks`,costBreaks:a.costBreaks,inclusiveBreaks:y}),M(e,{id:`${n}-band-parameters`,width:r,height:o,parameters:a.parameters,bandParameters:h}),i(e,{id:`${n}-encoded-fill`,operation:`GPUNetworkIsochrones`,view:f,type:`u32`,value:`${j(u)}u`}),F(e,{id:`${n}-splat`,nodeCount:l,width:r,height:o,mode:u,maximumBufferPixels:d.maximumBufferPixels??V,maximumSamplesPerEdge:d.maximumSamplesPerEdge??U,offsets:p,neighbors:x,weights:S,costs:a.costs,nodePositions:w,parameters:a.parameters,encoded:f,assignments:d.output.pixelFacilities?a.assignments:void 0}),...d.sourcePaths?[F(e,{id:`${n}-source-paths-splat`,nodeCount:d.sourcePaths.costs.length,width:r,height:o,mode:u,maximumBufferPixels:d.maximumBufferPixels??V,maximumSamplesPerEdge:d.maximumSamplesPerEdge??U,offsets:d.sourcePaths.topology.offsets,neighbors:d.sourcePaths.topology.neighbors,weights:d.sourcePaths.topology.weights,costs:d.sourcePaths.costs,nodePositions:d.sourcePaths.topology.nodePositions,parameters:a.parameters,encoded:f,assignments:d.output.pixelFacilities?d.sourcePaths.assignments:void 0})]:[],ne(e,{id:`${n}-decode`,mode:u,unreachedCost:d.unreachedCost??G,encoded:f,values:m,pixelCount:s,pixelFacilities:d.output.pixelFacilities}),...new v({id:`${n}-isobands`,grid:c,values:m,breaks:y,parameters:h,output:{bandClasses:d.output.bandClasses,triangles:d.output.triangles,triangleBands:d.output.triangleBands,edges:d.output.edges,edgeBands:d.output.edgeBands,status:d.output.status}}).getCommandNodes(e)),d.output.triangleFacilities&&P.push(...R(e,{id:`${n}-triangle-facilities`,width:r,height:o,triangles:d.output.triangles,triangleCount:d.output.status.count,parameters:a.parameters,pixelFacilities:d.output.pixelFacilities,triangleFacilities:d.output.triangleFacilities})),d.rings&&P.push(...new g({id:`${n}-rings`,grid:c,values:m,breaks:y,parameters:h,edgeCapacity:d.rings.edgeCapacity,vertexTolerance:d.rings.vertexTolerance,output:d.rings.output}).getCommandNodes(e))}if(f){let i=t(e,`${n}-reached-mask`,`uint32`,l);P.push(re(e,{id:`${n}-reached-mask`,costs:a.costs,parameters:a.parameters,mask:i}));let o=this.cellTableCapacity,s,c=f.table??{cells:t(e,`${n}-reached-cells`,`uint32x2`,o),rowCount:t(e,`${n}-reached-counts`,`uint32`,o),status:{count:t(e,`${n}-reached-count`,`uint32`,1),overflow:t(e,`${n}-reached-overflow`,`uint32`,1),candidateOverflow:t(e,`${n}-reached-candidate-overflow`,`uint32`,1)}},u=!!f.byFacility;if(f.family===`quadbin`&&!u)P.push(...new y({id:`${n}-reached-table`,family:`quadbin`,resolution:f.resolution,positions:w,mask:i,output:c}).getCommandNodes(e));else{let r=t(e,`${n}-node-cells`,`uint32x2`,l);P.push(...new ee({id:`${n}-node-cells`,family:f.family,resolution:f.resolution,positions:w,mask:i,output:{cells:r}}).getCommandNodes(e),...new y({id:`${n}-reached-table`,family:f.family,resolution:f.resolution,cells:r,output:c}).getCommandNodes(e)),u&&(s=f.cellFacilities??t(e,`${n}-cell-facilities`,`uint32`,o),P.push(...I(e,{id:`${n}-cell-facilities`,nodeCount:l,nodeCells:r,tableCells:c.cells,tableCount:c.status.count,costs:a.costs,assignments:a.assignments,cellMinimumCosts:t(e,`${n}-cell-minimum-costs`,`uint32`,o),cellFacilities:s})))}let d={count:c.status.count,overflow:t(e,`${n}-outline-source-overflow`,`uint32`,1),candidateOverflow:c.status.candidateOverflow?t(e,`${n}-outline-source-candidate-overflow`,`uint32`,1):void 0};for(let t of[`overflow`,`candidateOverflow`]){let i=c.status[t],a=d[t];i&&a&&P.push(r(e,{id:`${n}-outline-capture-${t}`,operation:`GPUNetworkIsochrones`,variant:`capture-cell-source-loss`,invocationCount:1,bindings:[{name:`source`,view:i,type:`u32`,access:`read`},{name:`destination`,view:a,type:`u32`,access:`read_write`}],body:`destination[destinationOffset] = source[sourceOffset];`}))}P.push(...new b({id:`${n}-outline`,family:f.family,source:{cells:c.cells,status:d},groups:s,output:f.output,rings:f.rings}).getCommandNodes(e))}return P}},J={offsets:!0,neighbors:!0,weights:!0,nodePositions:!0},Y={count:!0,requiredCount:!0,overflow:!0},X={ringOffsets:!0,positions:!0,ringAreas:!0,ringIsHole:!0,ringShells:!0,ringGroups:!0,segmentRings:!0,segmentVertices:!0,segmentFlags:!0,polygons:{kind:!0,positions:!0,ringOffsets:!0,polygonOffsets:!0,featureOffsets:!0,shellGroups:!0},status:{...Y,openSegmentCount:!0,touchingSegmentCount:!0,edgeCount:!0,edgeOverflow:!0,candidateOverflow:!0,complete:!0,polygonCount:!0}},ie={id:!0,topology:J,spatialContext:!0,costs:!0,startNodes:!0,assignments:!0,maximumLabelIterations:!0,startCosts:!0,startCount:!0,costLimit:!0,maximumIterations:!0,localIterations:!0,output:{status:{converged:!0,iterationLimitReached:!0}},costBreaks:!0,parameters:!0,raster:{width:!0,height:!0,mode:!0,maximumBufferPixels:!0,maximumSamplesPerEdge:!0,unreachedCost:!0,sourcePaths:{topology:J,costs:!0,assignments:!0},output:{bandClasses:!0,triangles:!0,triangleBands:!0,edges:!0,edgeBands:!0,values:!0,pixelFacilities:!0,triangleFacilities:!0,status:{...Y,vertexCount:!0,edgeCount:!0,edgeOverflow:!0,edgeRequiredCount:!0}},rings:{edgeCapacity:!0,vertexTolerance:!0,output:X}},cellOutline:{family:!0,resolution:!0,tableCapacity:!0,byFacility:!0,cellFacilities:!0,table:{cells:!0,rowCount:!0,fixedPointSum:!0,sum:!0,minimum:!0,maximum:!0,status:{...Y,candidateOverflow:!0,sumOverflow:!0}},output:{rows:!0,cells:!0,edgeIndices:!0,endpoints:!0,groups:!0,status:{...Y,candidateOverflow:!0}},rings:{vertexTolerance:!0,normalizeWinding:!0,output:X}}};function Z(e,t){if(!e||typeof e!=`object`)return e;let r=n(e,Object.keys(t));return Object.freeze(Object.fromEntries(Object.entries(r).map(([e,n])=>[e,t[e]===!0?n:Z(n,t[e])])))}function Q(e,t=``){return Object.fromEntries(Object.entries(e).flatMap(([e,n])=>{let r=t?`${t}.${e}`:e;return u(n)?[[r,n]]:l(n)?f(n).map((e,t)=>[`${r}.chunks[${t}]`,e]):!n||typeof n!=`object`?[]:Object.entries(Q(n,r))}))}function $(t,n,r,i){let a=new Map(Object.entries(r).map(([e,t])=>[w(t),e]));for(let[r,o]of Object.entries(n)){let n=a.get(w(o));e(t,n===void 0,`${i}: ${r} and ${n}`)}}export{k as n,q as t};