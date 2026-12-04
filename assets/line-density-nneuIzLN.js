import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{r}from"./spatial-interpolation-parameters-Bxa57BCx.js";import{a as i,b as a,d as o,v as s}from"./spatial-context-DmS4L1rK.js";import{i as c}from"./scan-total-B7xJNn_n.js";import{t as l}from"./gpu-scan-DYqXBYCv.js";import{O as u,_ as d,j as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as m}from"./sorted-segment-sums-CXGMYNg_.js";import{s as h,t as g,u as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as v,t as y}from"./parameter-schema-CvzbAiM5.js";import{t as b}from"./geodesic-wgsl-BfTTZBab.js";import{t as x}from"./line-segmentize-kernels-D9Xa50ky.js";import{a as S,i as C}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as w,t as T}from"./geometry-storage-validation-B30NLr5Y.js";import{n as E}from"./define-run-CmSjKmXo.js";import{B as D,I as O}from"./pointer-overlay-BrluZLp7.js";import{dm as k}from"./entry-preview-BpX85BBF.js";import{a as A,t as j}from"./geometry-BfcyBcN8.js";var M=`
// Sign of value - origin - boundary * step, from the original float32 bits. Cell indices
// are below 2^24. Ten uint32 limbs cover all finite float32 values times those indices
// in units of 2^-149 (at most 302 bits), including subnormals on flush-to-zero devices.
fn compareGridBoundary(value: f32, origin: f32, step: f32, boundary: u32) -> i32 {
  var operands = array<u32, 3>(bitcast<u32>(value), bitcast<u32>(origin) ^ 0x80000000u, bitcast<u32>(step) ^ 0x80000000u);
  var positive: array<u32, 10>;
  var negative: array<u32, 10>;
  for (var term = 0u; term < 3u; term++) {
    let bits = operands[term];
    let exponentBits = (bits >> 23u) & 255u;
    let significand = select((bits & 0x7fffffu) | 0x800000u, bits & 0x7fffffu, exponentBits == 0u);
    let multiplier = select(1u, boundary, term == 2u);
    let lowProduct = (significand & 65535u) * (multiplier & 65535u);
    let middle = (significand >> 16u) * (multiplier & 65535u) + (significand & 65535u) * (multiplier >> 16u);
    let low = lowProduct + (middle << 16u);
    let high = (significand >> 16u) * (multiplier >> 16u) + (middle >> 16u) + u32(low < lowProduct);
    let shift = select(exponentBits - 1u, 0u, exponentBits == 0u);
    let firstWord = shift / 32u;
    let bit = shift % 32u;
    var words = array<u32, 3>(low << bit, high << bit, 0u);
    if (bit > 0u) {
      words[1] |= low >> (32u - bit);
      words[2] = high >> (32u - bit);
    }
    var carry = 0u;
    for (var slot = firstWord; slot < 10u; slot++) {
      let relative = slot - firstWord;
      var addend = 0u;
      if (relative < 3u) { addend = words[relative]; }
      else if (carry == 0u) { break; }
      var previous = positive[slot];
      if ((bits >> 31u) != 0u) { previous = negative[slot]; }
      let partial = previous + addend;
      let total = partial + carry;
      carry = u32(partial < previous || total < partial);
      if ((bits >> 31u) != 0u) { negative[slot] = total; }
      else { positive[slot] = total; }
    }
  }
  for (var slot = 10u; slot > 0u; slot--) {
    if (positive[slot - 1u] != negative[slot - 1u]) {
      return select(-1, 1, positive[slot - 1u] > negative[slot - 1u]);
    }
  }
  return 0;
}

fn getStoredCoordinateCell(value: f32, origin: f32, step: f32, count: i32, approximate: f32) -> i32 {
  let candidate = clamp(i32(floor(approximate)), 0, count - 1);
  // The ordinary path needs two certificates. If rounding crossed either boundary, find
  // the exact floor by an integer binary search (at most 24 comparisons for this route).
  if (compareGridBoundary(value, origin, step, u32(candidate)) >= 0 &&
      compareGridBoundary(value, origin, step, u32(candidate + 1)) < 0) { return candidate; }
  var lower = 0;
  var upper = count;
  loop {
    if (upper - lower <= 1) { break; }
    let middle = lower + (upper - lower) / 2;
    if (compareGridBoundary(value, origin, step, u32(middle)) >= 0) { lower = middle; }
    else { upper = middle; }
  }
  return lower;
}
`;function N(e,t){let n=e.coordinateSystem===`spherical`;return`
const LINE_COUNT: u32 = ${e.lineOffsets.length-1}u;
const ROW_COUNT: u32 = ${e.positions.length}u;
const COLUMNS: i32 = ${e.columns};
const ROWS: i32 = ${e.rows};
const CAPACITY: u32 = ${e.capacity}u;
const RADIUS: f32 = ${_(e.radius)};
const INFINITE: f32 = 3.0e38;
const EMITS_PIECES: bool = ${t};
${n?b:``}
${x}
${M}

fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

fn getPieceLength(a: vec2<f32>, b: vec2<f32>, t0: f32, t1: f32) -> f32 {
  ${n?`return geodesicCentralAngle(mix(a, b, t0), mix(a, b, t1)) * RADIUS;`:`return (t1 - t0) * length(b - a);`}
}

fn walkSegment(row: u32, slot: u32) -> u32 {
  let line = findLine(row);
  if (line == NO_LINE) {
    return 0u;
  }
  if (row + 1u >= min(lineOffsets[lineOffsetsOffset + line + 1u], ROW_COUNT)) {
    return 0u;
  }
  let origin = vec2<f32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let cellSize = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
  let a = getPosition(row);
  let b = getPosition(row + 1u);
  let ua = (a - origin) / cellSize;
  let delta = (b - origin) / cellSize - ua;
  // Liang-Barsky against [0, COLUMNS] x [0, ROWS].
  var t0 = 0.0;
  var t1 = 1.0;
  var p = array<f32, 4>(-delta.x, delta.x, -delta.y, delta.y);
  var q = array<f32, 4>(ua.x, f32(COLUMNS) - ua.x, ua.y, f32(ROWS) - ua.y);
  for (var side = 0u; side < 4u; side++) {
    if (p[side] == 0.0) {
      if (q[side] < 0.0) {
        return 0u;
      }
    } else {
      let r = q[side] / p[side];
      if (p[side] < 0.0) {
        if (r > t1) {
          return 0u;
        }
        t0 = max(t0, r);
      } else {
        if (r < t0) {
          return 0u;
        }
        t1 = min(t1, r);
      }
    }
  }
  if (t1 <= t0) {
    return 0u;
  }
  let start = ua + delta * t0;
  let end = ua + delta * t1;
  var cx = clamp(i32(floor(start.x)), 0, COLUMNS - 1);
  var cy = clamp(i32(floor(start.y)), 0, ROWS - 1);
  var endX = clamp(i32(floor(end.x)), 0, COLUMNS - 1);
  var endY = clamp(i32(floor(end.y)), 0, ROWS - 1);
  // Unclipped endpoints and constant axes retain their original packed coordinates.
  // A quotient rounded just below an integer must not move a physical boundary south/west.
  if (t0 == 0.0 || bitcast<u32>(a.x) == bitcast<u32>(b.x)) {
    cx = getStoredCoordinateCell(a.x, origin.x, cellSize.x, COLUMNS, start.x);
  }
  if (t0 == 0.0 || bitcast<u32>(a.y) == bitcast<u32>(b.y)) {
    cy = getStoredCoordinateCell(a.y, origin.y, cellSize.y, ROWS, start.y);
  }
  if (t1 == 1.0 || bitcast<u32>(a.x) == bitcast<u32>(b.x)) {
    endX = getStoredCoordinateCell(b.x, origin.x, cellSize.x, COLUMNS, end.x);
  }
  if (t1 == 1.0 || bitcast<u32>(a.y) == bitcast<u32>(b.y)) {
    endY = getStoredCoordinateCell(b.y, origin.y, cellSize.y, ROWS, end.y);
  }
  var stepsX = u32(abs(endX - cx));
  var stepsY = u32(abs(endY - cy));
  let pieceCount = stepsX + stepsY + 1u;
  // The counting pass only needs the piece count; walking the cells would be wasted work.
  if (!EMITS_PIECES) {
    return pieceCount;
  }
  let stepX = select(-1, 1, delta.x > 0.0);
  let stepY = select(-1, 1, delta.y > 0.0);
  var tMaxX = INFINITE;
  var tMaxY = INFINITE;
  if (stepsX > 0u) {
    tMaxX = t0 + (select(f32(cx), f32(cx + 1), delta.x > 0.0) - start.x) / delta.x;
  }
  if (stepsY > 0u) {
    tMaxY = t0 + (select(f32(cy), f32(cy + 1), delta.y > 0.0) - start.y) / delta.y;
  }
  let tDeltaX = select(INFINITE, 1.0 / abs(delta.x), delta.x != 0.0);
  let tDeltaY = select(INFINITE, 1.0 / abs(delta.y), delta.y != 0.0);
  var tCurrent = t0;
  for (var piece = 0u; piece < pieceCount; piece++) {
    let moveX = stepsX > 0u && (stepsY == 0u || tMaxX <= tMaxY);
    var tNext = t1;
    if (piece + 1u < pieceCount) {
      tNext = clamp(select(tMaxY, tMaxX, moveX), tCurrent, t1);
    }
    ${t?`if (slot + piece < CAPACITY) {
      keys[keysOffset + slot + piece] = u32(${e.outputRowOrder===`north-first`?`(ROWS - 1 - cy)`:`cy`} * COLUMNS + ${e.outputColumnOrder===`east-first`?`(COLUMNS - 1 - cx)`:`cx`});
      contributions[contributionsOffset + slot + piece] = getPieceLength(a, b, tCurrent, tNext);
    }`:``}
    if (moveX) {
      cx += stepX;
      stepsX -= 1u;
      tMaxX += tDeltaX;
    } else {
      cy += stepY;
      stepsY -= 1u;
      tMaxY += tDeltaY;
    }
    tCurrent = tNext;
  }
  return pieceCount;
}
`}function P(e,t){return h(e,{id:t.id,operation:t.operation,variant:`count`,bindings:[{name:`positions`,view:t.constants.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:t.constants.lineOffsets,type:`u32`,access:`read`},{name:`parameters`,view:t.parameters,type:`f32`,access:`read`},{name:`counts`,view:t.counts,type:`u32`,access:`read_write`}],invocationCount:t.constants.positions.length,declarations:N(t.constants,!1),body:`counts[countsOffset + index] = walkSegment(index, 0u);`})}function F(e,t){return h(e,{id:t.id,operation:t.operation,variant:`emit`,bindings:[{name:`positions`,view:t.constants.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:t.constants.lineOffsets,type:`u32`,access:`read`},{name:`parameters`,view:t.parameters,type:`f32`,access:`read`},{name:`starts`,view:t.starts,type:`u32`,access:`read`},{name:`keys`,view:t.keys,type:`u32`,access:`read_write`},{name:`contributions`,view:t.contributions,type:`f32`,access:`read_write`}],invocationCount:t.constants.positions.length,declarations:N(t.constants,!0),body:`walkSegment(index, starts[startsOffset + index]);`})}function I(e,t){let n=[{name:`scanTotal`,view:t.total,type:`u32`,access:`read`},{name:`overflowOut`,view:t.overflow,type:`u32`,access:`read_write`}];return t.totalRecords&&n.push({name:`totalOut`,view:t.totalRecords,type:`u32`,access:`read_write`}),h(e,{id:t.id,operation:t.operation,variant:`publish`,bindings:n,invocationCount:1,body:`let total = scanTotal[scanTotalOffset];
  overflowOut[overflowOutOffset] = select(0u, 1u, total > ${t.capacity}u);
  ${t.totalRecords?`totalOut[totalOutOffset] = total;`:``}`})}function L(e,t){return h(e,{id:t.id,operation:t.operation,variant:`density`,bindings:[{name:`lengths`,view:t.lengths,type:`f32`,access:`read`},{name:`parameters`,view:t.parameters,type:`f32`,access:`read`},{name:`densities`,view:t.densities,type:`f32`,access:`read_write`}],invocationCount:t.columns*t.rows,declarations:`const COLUMNS: u32 = ${t.columns}u;
const AREA_RADIUS: f32 = ${_(t.areaRadius)};
const DEGREES_TO_RADIANS: f32 = 0.017453292519943295;`,body:`let row = ${t.outputRowOrder===`north-first`?`${t.rows-1}u - index / COLUMNS`:`index / COLUMNS`};
  let width = parameters[parametersOffset + 2u];
  let height = parameters[parametersOffset + 3u];
  ${t.coordinateSystem===`spherical`?`let south = parameters[parametersOffset + 1u] + f32(row) * height;
  // Exact area of a longitude/latitude cell on the sphere, R^2 dLon (sin(north) - sin(south)).
  // The sine difference is written as the product 2 cos(middle) sin(height / 2): the difference
  // of two float32 sines cancels for small cells (6 percent off at 0.0001 degrees).
  let area = AREA_RADIUS * AREA_RADIUS * width * DEGREES_TO_RADIANS * 2.0 *
    cos((south + 0.5 * height) * DEGREES_TO_RADIANS) * sin(0.5 * height * DEGREES_TO_RADIANS);`:`let area = width * height;`}
  densities[densitiesOffset + index] = lengths[lengthsOffset + index] / abs(area);`})}function R(e,n){let{id:r,constants:i,output:a}=n,o=i.positions.length,s=t(e,`${r}-seam-counts`,`uint32`,o),u=t(e,`${r}-seam-offsets`,`uint32`,o);return[h(e,{id:`${r}-seam-flags`,operation:`GPULineDensity`,variant:`seam-flags`,invocationCount:o,bindings:[{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:i.lineOffsets,type:`u32`,access:`read`},{name:`counts`,view:s,type:`u32`,access:`read_write`}],declarations:`const LINE_COUNT: u32 = ${i.lineOffsets.length-1}u;
const ROW_COUNT: u32 = ${o}u;
${x}
// Compare against a half turn before adding opposite-sign magnitudes. For max in [90,180],
// 180-max is exact by Sterbenz; a rounded full separation can erase a genuine seam crossing.
fn hasLongitudeJump(first: f32, second: f32) -> bool {
  let maximum = max(abs(first), abs(second));
  let minimum = min(abs(first), abs(second));
  if ((first < 0.0) != (second < 0.0)) {
    if (maximum > 180.0) { return true; }
    if (maximum < 90.0) { return false; }
    return bitcast<u32>(minimum) > bitcast<u32>(180.0 - maximum);
  }
  if (maximum <= 180.0) { return false; }
  if (maximum <= 360.0) { return bitcast<u32>(minimum) < bitcast<u32>(maximum - 180.0); }
  if (minimum < maximum * 0.5) { return true; }
  let differenceBits = bitcast<u32>(maximum - minimum);
  return differenceBits < 0x7f800000u && differenceBits > bitcast<u32>(180.0);
}`,body:`counts[countsOffset + index] = 0u;
  let line = findLine(index);
  if (line == NO_LINE) { return; }
  if (index + 1u >= min(lineOffsets[lineOffsetsOffset + line + 1u], ROW_COUNT)) { return; }
  let first = positions[positionsOffset + 2u * index];
  let second = positions[positionsOffset + 2u * (index + 1u)];
  counts[countsOffset + index] = select(0u, 1u, ${i.coordinateSystem===`spherical`} && hasLongitudeJump(first, second));`}),...new l({id:`${r}-seam-scan`,input:s,output:u,mode:`exclusive`}).getCommandNodes(e),...c(e,{id:`${r}-seam-total`,operation:`GPULineDensity`,counts:s,offsets:u,rowCount:o,total:a})]}var z=`GPULineDensity`,B=Object.freeze({...i,measure:`area`}),V=16777215,H=y({id:`line-density`,format:`float32`,wordLength:4,fields:[{name:`minimumX`,format:`float32`,wordOffset:0,defaultValue:0,dynamic:!0},{name:`minimumY`,format:`float32`,wordOffset:1,defaultValue:0,dynamic:!0},{name:`cellWidth`,format:`float32`,wordOffset:2,defaultValue:1,minimum:Number.MIN_VALUE,units:`position-units`,dynamic:!0},{name:`cellHeight`,format:`float32`,wordOffset:3,defaultValue:1,minimum:Number.MIN_VALUE,units:`position-units`,dynamic:!0}]});function U(t,n=new Float32Array(4)){if(n.length<4)throw Error(`Line density target must hold 4 elements`);if(`affine`in t){e(`line-density`,[`area`,`point`].includes(t.pixelInterpretation),`grid.pixelInterpretation must be area or point; received ${t.pixelInterpretation}`);let[i,a,o,s]=r(`line-density`,t,!1);return U({minX:Math.min(i,o),minY:Math.min(a,s),cellWidth:Math.abs(t.affine[0]),cellHeight:Math.abs(t.affine[4])},n)}let i=v(H,{minimumX:t.minX,minimumY:t.minY,cellWidth:t.cellWidth,cellHeight:t.cellHeight});for(let[n,r,a,o,s,c]of[[`minX`,t.minX,i[0],`cellWidth`,t.cellWidth,i[2]],[`minY`,t.minY,i[1],`cellHeight`,t.cellHeight,i[3]]]){let t=Math.abs(a-r);e(`line-density`,t<Math.min(s,c),`${n} received ${r}, encoded as ${a}, moves by ${t}; displacement must be less than one ${o} (${s}, encoded ${c}); subtract a common local origin from positions and grid placement`)}return n.set(i),n}function W(e){let t=n(e,[`id`,`positions`,`lineOffsets`,`spatialContext`,`columns`,`rows`,`recordCapacity`,`parameters`,`outputRowOrder`,`outputColumnOrder`,`output`]),r=n(t.output,[`lengths`,`densities`,`status`]);return Object.freeze({...t,output:Object.freeze({...r,status:n(r.status,[`overflow`,`requiredCount`,`antimeridianUncertainCount`])})})}var G=class{id;props;spatialContext;cellCount;coordinateSystem;radius;areaRadius;recordCapacity;constructor(t){let n=W(t);e(n.id??`line-density`,n.outputRowOrder===void 0||[`south-first`,`north-first`].includes(n.outputRowOrder),`outputRowOrder must be south-first or north-first; received ${n.outputRowOrder}`),e(n.id??`line-density`,n.outputColumnOrder===void 0||[`west-first`,`east-first`].includes(n.outputColumnOrder),`outputColumnOrder must be west-first or east-first; received ${n.outputColumnOrder}`),this.id=n.id??`line-density`,this.props=n,this.spatialContext=a(this.id,n.spatialContext,B);let r=this.spatialContext.coordinateSpace===`longitude-latitude`;this.coordinateSystem=r?`spherical`:`planar`,this.radius=r?s(this.spatialContext):1,this.areaRadius=r?o(this.spatialContext):1,this.recordCapacity=n.recordCapacity??Math.max(1024,4*n.positions.length);let{id:i}=this;if(d(i,`columns`,n.columns),d(i,`rows`,n.rows),this.cellCount=n.columns*n.rows,u(i,`columns x rows`,this.cellCount,V),d(i,`recordCapacity`,this.recordCapacity),f(n.positions,[`float32x2`],`${i} positions`),n.positions.length<2)throw Error(`${i} needs two positions`);if(f(n.lineOffsets,[`uint32`],`${i} lineOffsets`),n.lineOffsets.length<2)throw Error(`${i} lineOffsets needs two rows`);if(f(n.parameters,[`float32`],`${i} parameters`),n.parameters.length<4)throw Error(`${i} parameters must hold 4 float32 values`);let{lengths:c,densities:l,status:m}=n.output,{overflow:h,requiredCount:g,antimeridianUncertainCount:_}=m;if(f(c,[`float32`],`${i} output.lengths`),c.length!==this.cellCount)throw Error(`${i} output.lengths must hold ${this.cellCount} rows`);if(l&&(f(l,[`float32`],`${i} output.densities`),l.length!==this.cellCount))throw Error(`${i} output.densities must hold ${this.cellCount} rows`);for(let[e,t]of[[`overflow`,h],[`requiredCount`,g],[`antimeridianUncertainCount`,_]])if(t&&(f(t,[`uint32`],`${i} output.status.${e}`),t.length<1))throw Error(`${i} output.status.${e} must contain one uint32 row`);if(_&&_.length!==1)throw Error(`${i} output.status.antimeridianUncertainCount must contain exactly one uint32 row`);C(i,{lengths:c,densities:l,overflow:h,requiredCount:g,antimeridianUncertainCount:_},{separateDispatches:!0}),p(i,[c,l,h,g,_],[n.positions,n.lineOffsets,n.parameters])}getCommandNodes(e){let{props:n,id:r,cellCount:i,recordCapacity:a}=this,{output:o}=n;S(e,r,Object.fromEntries([n.positions,n.lineOffsets,n.parameters,o.lengths,o.densities,o.status.overflow,o.status.requiredCount,o.status.antimeridianUncertainCount].map((e,t)=>[String(t),e]))),w(e,r,{rowCountsAndScan:n.positions.length*4,...T(a),cellOffsets:(i+1)*4});let s=n.positions.length,u={positions:n.positions,lineOffsets:n.lineOffsets,columns:n.columns,rows:n.rows,coordinateSystem:this.coordinateSystem,radius:this.radius,capacity:a,outputRowOrder:n.outputRowOrder,outputColumnOrder:n.outputColumnOrder},d=t(e,`${r}-counts`,`uint32`,s),f=t(e,`${r}-starts`,`uint32`,s),p=t(e,`${r}-scan-total`,`uint32`,1),h=t(e,`${r}-keys`,`uint32`,a),_=t(e,`${r}-contributions`,`float32`,a);return[...o.status.antimeridianUncertainCount?R(e,{id:r,constants:u,output:o.status.antimeridianUncertainCount}):[],P(e,{id:`${r}-count`,operation:z,constants:u,parameters:n.parameters,counts:d}),...new l({id:`${r}-scan`,input:d,output:f,mode:`exclusive`}).getCommandNodes(e),...c(e,{id:r,operation:z,counts:d,offsets:f,rowCount:s,total:p}),g(e,{id:`${r}-fill-keys`,operation:z,view:h,type:`u32`,value:`${i}u`}),F(e,{id:`${r}-emit`,operation:z,constants:u,parameters:n.parameters,starts:f,keys:h,contributions:_}),I(e,{id:`${r}-publish`,operation:z,capacity:a,total:p,overflow:o.status.overflow,totalRecords:o.status.requiredCount}),...m(e,{id:`${r}-sum`,operation:z,segmentCount:i,segmentKeys:h,sumContributions:_,sums:o.lengths}),...o.densities?[L(e,{id:`${r}-density`,operation:z,columns:n.columns,rows:n.rows,outputRowOrder:n.outputRowOrder,coordinateSystem:this.coordinateSystem,areaRadius:this.areaRadius,parameters:n.parameters,lengths:o.lengths,densities:o.densities})]:[]]}},K=E({parameters:k,caption:`Length of lines per cell area; the lines are the input.`,createInputs:({random:e,world:t})=>{let n=j(e,t,40,14),r=n.offsets[18]-18,i=0;for(let e=0;e<r;e++)i+=Math.hypot(n.segments[e*4+2]-n.segments[e*4],n.segments[e*4+3]-n.segments[e*4+1]);return{width:t.width,lines:n,maximumDensity:8*i/t.width}},build(e,t,n){let r=n.rows,i=Math.round(t.width*r),{lines:a}=t,o=n.lineCount,s=a.offsets[o],c=e.upload(`positions`,`float32x2`,A(a.vertices.slice(0,s*2))),l=e.upload(`line-offsets`,`uint32`,a.offsets.slice(0,o+1)),u=e.allocate(`parameters`,`float32`,4);u.write(U({minX:0,minY:0,cellWidth:t.width/i,cellHeight:1/r}));let d=e.allocate(`lengths`,`float32`,i*r),f=e.allocate(`densities`,`float32`,i*r),p=e.allocate(`overflow`,`uint32`,1);return e.graph.add(new G({positions:c.view,lineOffsets:l.view,columns:i,rows:r,parameters:u.view,output:{lengths:d.view,densities:f.view,status:{overflow:p.view}}})),{outputs:{densities:f,columns:i,rows:r,segments:e.upload(`segments`,`float32x4`,a.segments),segmentCount:s-o,crossing:e.upload(`crossing`,`float32x4`,new Float32Array((s-o)*4).fill(NaN))}}},interaction:{kind:`probe`,hint:`hover a cell`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n}){let r=[0,0,t.width,1],i=O(t.lines.segments,e.x,e.y,n.segmentCount),a=D(n.columns,n.rows,r,i?.point[0]??e.x,i?.point[1]??e.y),o=t.width/n.columns,s=1/n.rows,c=[a.column*o,1-(a.row+1)*s],l=[c[0]+o,c[1]+s],u=new Float32Array(n.segmentCount*4).fill(NaN),d=0,f=0;for(let e=0;e<n.segmentCount;e++){let n=q(t.lines.segments.subarray(e*4,e*4+4),c,l);n&&(u.set(n,d*4),f+=Math.hypot(n[2]-n[0],n[3]-n[1]),d++)}return n.crossing.write(u),{focus:a.index,glyphs:[{shape:`box`,minimum:c,maximum:l}],readout:`cell ${a.column}, ${a.row} · length ${f.toFixed(3)} / area ${(o*s).toFixed(4)} = ${(f/(o*s)).toFixed(1)}`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,values:t.densities,columns:t.columns,rows:t.rows,range:[0,e.maximumDensity]},{layer:`lines`,context:!0,segments:t.segments,count:t.segmentCount},{layer:`lines`,segments:t.crossing,count:t.segmentCount,radius:2.4,color:[1,.9,.35,1]}]});function q(e,t,n){let[r,i,a,o]=e,s=0,c=1,l=[[-(a-r),r-t[0]],[a-r,n[0]-r],[-(o-i),i-t[1]],[o-i,n[1]-i]];for(let[e,t]of l){if(e===0){if(t<0)return null;continue}let n=t/e;if(e<0?s=Math.max(s,n):c=Math.min(c,n),s>c)return null}return[r+(a-r)*s,i+(o-i)*s,r+(a-r)*c,i+(o-i)*c]}export{K as default};