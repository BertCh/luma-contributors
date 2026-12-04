import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./gpu-scan-DYqXBYCv.js";import{S as r,b as i,v as a}from"./spatial-context-DmS4L1rK.js";import{C as o,O as s,_ as c,j as l,v as u,w as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as p,u as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as g}from"./validate-outline-output-passes-BsmPd4Rg.js";var _=`GPUOutlineGeometry`,v=4294967295,y=2147483647,b=2**-126,x=34028234663852886e22,S=Object.freeze({coordinateSpaces:Object.freeze([`planar`,`longitude-latitude`]),metricsByCoordinateSpace:Object.freeze({planar:Object.freeze([`native`]),"longitude-latitude":Object.freeze([`great-circle`])}),measure:`distance`});function C(e,t=new Float32Array(4)){if(t.length<4)throw Error(`Outline geometry target must hold 4 elements`);if(!Number.isFinite(e.distance)||e.distance<0)throw Error(`Outline geometry distance must be a non-negative finite number`);return r(`GPUOutlineGeometry`,e.spatialContext,e.distance),f(_,`distance`,Math.fround(e.distance),0,x),t.set([e.distance,0,0,0]),t}function w(e){return 3*(e+2)}var T=class{id;props;spatialContext;radius;joinSegments;verticesPerInput;boundaryOffsets;estimatedCommandNodeCount;constructor(t){this.id=t.id??`outline-geometry`,this.props=t,this.estimatedCommandNodeCount=t.output.layout===`compact`?11:1,u(this.id,this.estimatedCommandNodeCount),this.spatialContext=i(this.id,t.spatialContext,S),this.radius=a(this.spatialContext),f(this.id,`spatialContext sphere radius`,Math.fround(this.radius),b,x),this.joinSegments=t.joinSegments??16,this.verticesPerInput=w(this.joinSegments);let{id:n}=this;if(this.boundaryOffsets=t.geometryType===`lines`?t.lineOffsets:t.geometryType===`polygons`?t.ringOffsets:void 0,![`points`,`lines`,`polygons`].includes(t.geometryType))throw Error(`${n} geometryType must be 'points', 'lines' or 'polygons'`);if(c(n,`joinSegments`,this.joinSegments,3),l(t.positions,[`float32x2`],`${n} positions`),t.positions.length<1)throw Error(`${n} needs at least one position`);if(t.geometryType!==`points`){let e=t.geometryType===`lines`?`lineOffsets`:`ringOffsets`;if(!this.boundaryOffsets)throw Error(`${n} ${e} is required`);if(l(this.boundaryOffsets,[`uint32`],`${n} ${e}`),this.boundaryOffsets.length<2)throw Error(`${n} ${e} needs two rows`);t.geometryType===`polygons`&&(l(t.featureOffsets,[`uint32`],`${n} featureOffsets`),l(t.polygonOffsets,[`uint32`],`${n} polygonOffsets`))}if(l(t.parameters,[`float32`],`${n} parameters`),t.parameters.length<4)throw Error(`${n} parameters must hold 4 float32 values`);l(t.output.positions,[`float32x2`],`${n} output.positions`);let r=t.positions.length*this.verticesPerInput;s(n,`positions.length * verticesPerInput`,r,v);let o=t.output;if(o.layout===`compact`){e(n,o.positions.length>0&&o.positions.length%3==0,`output.positions.length must be positive and divisible by three`),l(o.vertexOffsets,[`uint32`],`${n} output.vertexOffsets`),e(n,o.vertexOffsets.length===t.positions.length+1,`output.vertexOffsets.length must equal positions.length + 1`),o.sourceRows&&(l(o.sourceRows,[`uint32`],`${n} output.sourceRows`),e(n,o.sourceRows.length===o.positions.length,`output.sourceRows.length must equal output.positions.length`));for(let[e,t]of Object.entries(o.status))t&&(l(t,[`uint32`],`${n} output.status.${e}`),c(n,`output.status.${e}.length`,t.length,1));g(n,{positions:o.positions,sourceRows:o.sourceRows,vertexOffsets:o.vertexOffsets,...o.status},[[`positions`,`sourceRows`],[`vertexOffsets`,`count`,`requiredCount`,`overflow`]])}else e(n,o.layout===void 0||o.layout===`fixed-stride`,`output.layout must be 'compact' or 'fixed-stride'`),e(n,o.positions.length===r,`output.positions must hold ${r} rows`);s(n,`output.positions.length`,o.positions.length,y),d(n,this.getOutputViews(),[t.positions,this.boundaryOffsets,t.parameters])}getCommandNodes(e){let{props:r,id:i}=this,a=r.output;if(h(e,i,{positions:r.positions,boundaryOffsets:this.boundaryOffsets,parameters:r.parameters,...Object.fromEntries(this.getOutputViews().map((e,t)=>[`output.${t}`,e]))}),a.layout!==`compact`)return[this.createGenerationNode(e)];let s=(r.positions.length+1)*4;o(e.device,i,`compact counts and scan scratch`,s,`reduce input vertex count`),c(i,`compact scratch byteLength`,s,1,e.device.limits.maxBufferSize);let l=t(e,`${i}-counts`,`uint32`,r.positions.length+1),u=t(e,`${i}-starts`,`uint32`,r.positions.length+1),d=[this.createGenerationNode(e,{counts:l}),...new n({id:`${i}-scan`,input:l,output:u}).getCommandNodes(e),this.createGenerationNode(e,{starts:u})];return d.push(p(e,{id:`${i}-publish`,operation:_,invocationCount:a.vertexOffsets.length,bindings:[{name:`starts`,view:u,type:`u32`,access:`read`},{name:`offsets`,view:a.vertexOffsets,type:`u32`,access:`read_write`},{name:`count`,view:a.status.count,type:`u32`,access:`read_write`},{name:`overflow`,view:a.status.overflow,type:`u32`,access:`read_write`},...a.status.requiredCount?[{name:`required`,view:a.status.requiredCount,type:`u32`,access:`read_write`}]:[]],body:`let requiredVertices = starts[startsOffset + ${r.positions.length}u];
offsets[offsetsOffset + index] = min(starts[startsOffset + index], ${a.positions.length}u);
if (index == 0u) {
 count[countOffset] = min(requiredVertices, ${a.positions.length}u);
 overflow[overflowOffset] = select(0u, 1u, requiredVertices > ${a.positions.length}u);
 ${a.status.requiredCount?`required[requiredOffset] = requiredVertices;`:``}
}`})),d}getOutputViews(){let{output:e}=this.props;return e.layout===`compact`?[e.positions,e.vertexOffsets,e.sourceRows,e.status.count,e.status.requiredCount,e.status.overflow]:[e.positions]}createGenerationNode(e,t={}){let{props:n,id:r,joinSegments:i}=this,a=n.output.layout===`compact`?n.output:void 0,{counts:o,starts:s}=t,c=n.geometryType!==`points`,l=[{name:`positions`,view:n.positions,type:`f32`,access:`read`}];c&&this.boundaryOffsets&&l.push({name:`lineOffsets`,view:this.boundaryOffsets,type:`u32`,access:`read`}),l.push({name:`parameters`,view:n.parameters,type:`f32`,access:`read`}),o?l.push({name:`counts`,view:o,type:`u32`,access:`read_write`}):l.push({name:`outputPositions`,view:n.output.positions,type:`f32`,access:`read_write`}),s&&l.push({name:`starts`,view:s,type:`u32`,access:`read`}),a?.sourceRows&&!o&&l.push({name:`sourceRows`,view:a.sourceRows,type:`u32`,access:`read_write`});let u=this.spatialContext.coordinateSpace===`longitude-latitude`;return p(e,{id:`${r}-${o?`count`:`generate`}`,operation:_,variant:n.geometryType,bindings:l,invocationCount:n.positions.length+ +!!o,declarations:`
const LINE_COUNT: u32 = ${this.boundaryOffsets?this.boundaryOffsets.length-1:0}u;
const ROW_COUNT: u32 = ${n.positions.length}u;
const JOIN_SEGMENTS: u32 = ${i}u;
const VERTICES_PER_INPUT: u32 = ${this.verticesPerInput}u;
const RADIUS: f32 = ${m(this.radius)};
const DEGREES_PER_RADIAN: f32 = 57.29577951308232;
const TAU: f32 = 6.283185307179586;

fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

${o?``:`fn writeVertex(slot: u32, base: u32, point: vec2<f32>, owner: u32) {
  let destination = base + slot;
  if (destination >= ${n.output.positions.length}u) { return; }
  let coordinateOffset = outputPositionsOffset + 2u * destination;
  outputPositions[coordinateOffset] = point.x;
  outputPositions[coordinateOffset + 1u] = point.y;
  ${a?.sourceRows?`sourceRows[sourceRowsOffset + destination] = owner;`:``}
}`}

// Moves p by distance d along the metric direction (east, north).
fn offsetPoint(p: vec2<f32>, direction: vec2<f32>, d: f32) -> vec2<f32> {
  ${u?`let latitudeScale = d / RADIUS * DEGREES_PER_RADIAN;
  let longitudeScale = latitudeScale / max(cos(radians(p.y)), 1e-6);
  return p + vec2<f32>(direction.x * longitudeScale, direction.y * latitudeScale);`:`return p + direction * d;`}
}

// Unit metric direction of the segment a to b, or zero for a zero-length segment.
fn getDirection(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  ${u?`let middleLatitude = radians(0.5 * (a.y + b.y));
  let metric = vec2<f32>((b.x - a.x) * cos(middleLatitude), b.y - a.y);`:`let metric = b - a;`}
  let metricLength = length(metric);
  if (metricLength <= 0.0) {
    return vec2<f32>(0.0);
  }
  return metric / metricLength;
}
${c?E:``}`,body:`${o?`if (index == ROW_COUNT) { counts[countsOffset + index] = 0u; return; }`:``}
  let distance = max(parameters[parametersOffset], 0.0);
  let center = getPosition(index);
  var nextRow = ROW_COUNT;
  ${c?D(n.geometryType):``}
  var direction = vec2<f32>(0.0);
  if (nextRow < ROW_COUNT) { direction = getDirection(center, getPosition(nextRow)); }
  let hasQuad = dot(direction, direction) > 0.0;
  ${o?`counts[countsOffset + index] = select(0u, 3u * JOIN_SEGMENTS + select(0u, 6u, hasQuad), distance > 0.0);`:`
  ${a?`if (!(distance > 0.0)) { return; }`:``}
  let base = ${s?`starts[startsOffset + index]`:`index * VERTICES_PER_INPUT`};
  var rimA = offsetPoint(center, vec2<f32>(1.0, 0.0), distance);
  for (var corner = 0u; corner < JOIN_SEGMENTS; corner++) {
    let angle = TAU * f32(corner + 1u) / f32(JOIN_SEGMENTS);
    let rimB = offsetPoint(center, vec2<f32>(cos(angle), sin(angle)), distance);
    writeVertex(3u * corner, base, center, index);
    writeVertex(3u * corner + 1u, base, rimA, index);
    writeVertex(3u * corner + 2u, base, rimB, index);
    rimA = rimB;
  }
  var quad = array<vec2<f32>, 6>(center, center, center, center, center, center);
  if (hasQuad) {
    let next = getPosition(nextRow);
    let normal = vec2<f32>(-direction.y, direction.x);
    let aLeft = offsetPoint(center, normal, distance);
    let aRight = offsetPoint(center, -normal, distance);
    let bRight = offsetPoint(next, -normal, distance);
    let bLeft = offsetPoint(next, normal, distance);
    quad = array<vec2<f32>, 6>(aLeft, aRight, bRight, aLeft, bRight, bLeft);
  }
  ${a?`if (!hasQuad) { return; }`:``}
  for (var vertex = 0u; vertex < 6u; vertex++) {
    writeVertex(3u * JOIN_SEGMENTS + vertex, base, quad[vertex], index);
  }`}`})}},E=`
const NO_LINE: u32 = 0xffffffffu;

fn findLine(row: u32) -> u32 {
  var low = 0u;
  var high = LINE_COUNT + 1u;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (lineOffsets[lineOffsetsOffset + middle] <= row) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low == 0u || low > LINE_COUNT) {
    return NO_LINE;
  }
  return low - 1u;
}
`;function D(e){return`let line = findLine(index);
  if (line != NO_LINE) {
    let lineStart = lineOffsets[lineOffsetsOffset + line];
    let lineEnd = min(lineOffsets[lineOffsetsOffset + line + 1u], ROW_COUNT);
    if (index + 1u < lineEnd) {
      nextRow = index + 1u;
    }${e===`polygons`?` else if (lineEnd - lineStart >= 2u) {
      nextRow = lineStart;
    }`:``}
  }`}export{w as i,T as n,C as r,E as t};