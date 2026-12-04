import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t}from"./line-feature-provenance-KIOyDmdZ.js";import{d as n,n as r,v as i}from"./construction-snapshot-DoJVhTks.js";import{a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as o,i as s,o as c,s as l,t as u}from"./gpu-polygon-overlay-Dh4wPg8j.js";import{t as d}from"./gpu-scan-DYqXBYCv.js";import{s as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{u as p}from"./wgsl-common-BKrfDSni.js";import{n as m}from"./exact-orientation-wgsl-Dp1z44NC.js";import{A as h,C as g,D as _,O as v,_ as y,j as b,w as x,x as S}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as C}from"./gpu-geometry-orientation-Bc5wwa8D.js";import{r as w,t as T}from"./gpu-offset-curve-DD33not9.js";import{n as E}from"./gpu-snap-rounded-noding-D7UFzj9W.js";import{b as D,s as O}from"./spatial-context-DmS4L1rK.js";var k=`
${m}
const MAXIMUM_CONVEX_INSET_RING_VERTICES: u32 = 1024u;
// In extent-relative units. A slight relaxation leaves near-tangent cases to winding repair.
const INSET_TOLERANCE: f32 = 0.000003814697265625;
// A true inset lies within the original extent. Its coordinate along any unit tangent
// is at most sqrt(2) relative to the first vertex. Leave space for rounded planes.
const INSET_TANGENT_LIMIT: f32 = 4.0;

fn nextInsetRow(row: u32, begin: u32, end: u32) -> u32 {
  return select(row + 1u, begin, row + 1u == end);
}

// Plane convention: dot(plane.xy, point) >= plane.z, in extent-relative coordinates.
fn getInsetPlane(startPoint: vec2f, endPoint: vec2f, origin: vec2f,
    extentScale: f32, radius: f32, winding: i32) -> vec3f {
  let edge = endPoint - startPoint;
  let edgeScale = max(abs(edge.x), abs(edge.y));
  if (!(edgeScale > 0.0) || !isFiniteBits(edgeScale)) { return vec3f(0.0); }
  let direction = normalize(edge / edgeScale);
  let inward = f32(winding) * vec2f(-direction.y, direction.x);
  return vec3f(inward, dot(inward, (startPoint - origin) / extentScale) + radius);
}

fn hasFeasibleInsetLine(plane: vec3f, begin: u32, end: u32, origin: vec2f,
    extentScale: f32, radius: f32, winding: i32, planeRow: u32) -> bool {
  let anchor = plane.xy * (plane.z / dot(plane.xy, plane.xy));
  let tangent = vec2f(-plane.y, plane.x);
  var lower = -INSET_TANGENT_LIMIT;
  var upper = INSET_TANGENT_LIMIT;
  // Along anchor + tangent * t, every other plane gives a lower or upper bound on t.
  for (var row = begin; row < end; row++) {
    if (row == planeRow) { continue; }
    let other = getInsetPlane(readNormalized(row), readNormalized(nextInsetRow(row, begin, end)),
      origin, extentScale, radius, winding);
    let slope = dot(other.xy, tangent);
    let remaining = other.z - dot(other.xy, anchor) - INSET_TOLERANCE;
    if (abs(slope) <= INSET_TOLERANCE) {
      if (remaining > INSET_TANGENT_LIMIT * abs(slope)) { return false; }
      continue;
    }
    let crossing = remaining / slope;
    if (slope > 0.0) { lower = max(lower, crossing); }
    else { upper = min(upper, crossing); }
    if (lower > upper) { return false; }
  }
  return true;
}

fn hasEmptyConvexInset(begin: u32, end: u32, origin: vec2f, extent: vec2f,
    distance: f32, isShell: bool) -> bool {
  let vertexCount = end - begin;
  let extentScale = max(extent.x, extent.y);
  if (vertexCount > MAXIMUM_CONVEX_INSET_RING_VERTICES ||
      !(extentScale > 0.0) || !isFiniteBits(extentScale)) { return false; }
  let radius = abs(distance) / extentScale;
  if (!isFiniteBits(radius)) { return false; }
  if (vertexCount == 3u) {
    // The inradius is twice the area divided by the perimeter.
    let first = (readNormalized(begin + 1u) - origin) / extentScale;
    let second = (readNormalized(begin + 2u) - origin) / extentScale;
    let perimeter = length(first) + length(second) + length(second - first);
    let twiceArea = abs(first.x * second.y - first.y * second.x);
    return radius >= twiceArea / perimeter;
  }
  let relaxedRadius = radius - INSET_TOLERANCE;
  if (!(relaxedRadius > 0.0)) { return false; }
  let winding = select(-1, 1, isShell);
  for (var row = begin; row < end; row++) {
    let next = nextInsetRow(row, begin, end);
    let startPoint = readNormalized(row);
    let endPoint = readNormalized(next);
    let turn = orientSign(startPoint, endPoint, readNormalized(nextInsetRow(next, begin, end)));
    if (turn == 2 || turn * winding < 0 ||
        all(getInsetPlane(startPoint, endPoint, origin, extentScale, relaxedRadius, winding).xy == vec2f(0.0))) {
      return false;
    }
  }
  // A nonempty bounded intersection must touch at least one of its supporting lines.
  for (var row = begin; row < end; row++) {
    let plane = getInsetPlane(readNormalized(row), readNormalized(nextInsetRow(row, begin, end)),
      origin, extentScale, relaxedRadius, winding);
    if (hasFeasibleInsetLine(plane, begin, end, origin, extentScale, relaxedRadius, winding, row)) {
      return false;
    }
  }
  return true;
}
`,A=Object.freeze({...O,measure:`distance`}),j=`GPUBufferSurface`,M=2**-126,N=2**127;function P(e){return E(e,0)}var F=class{id;props;spatialContext;joinStyle;capStyle;quadSegments;rowsPerVertex;get collapseErodedTriangles(){return!1}get collapseErodedConvexRings(){return this.collapseErodedTriangles}constructor(n){let a=r(n,[`id`,`spatialContext`,`geometry`,`parameters`,`joinStyle`,`capStyle`,`quadSegments`,`vertexTolerance`,`capacity`,`output`,`spatialSort`,`leafCapacity`]);this.id=a.id??`buffer-surface`,this.spatialContext=D(this.id,a.spatialContext,A);let o=r(a.output,[`geometry`,`boundary`,`status`,`featureSources`]),c=r(o.boundary,[`endpoints`,`operandIds`,`sourceFeatureIds`,`sourceFeatureRows`,`status`]),u={...o,boundary:c},d=l(this.id,u),f=Object.freeze({...a,geometry:a.geometry.kind===`lines`?t(this.id,a.geometry):r(a.geometry,[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`sourceIds`]),capacity:r(a.capacity,[`intersections`,`nodedSegments`]),output:Object.freeze({geometry:r(u.geometry,[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`]),boundary:Object.freeze({...c,status:d.boundaryStatus}),status:d.status,featureSources:u.featureSources&&r(u.featureSources,[`sourceRows`,`operandIds`,`mixed`])})});this.props=f,S(this.id,`vertexTolerance`,f.vertexTolerance,0,N),S(this.id,`vertexTolerance converted to float32`,Math.fround(f.vertexTolerance),M,N);let{id:p}=this;if(s(this.id,f.output),f.output.boundary.sourceFeatureRows&&(b(f.output.boundary.sourceFeatureRows,[`uint32`],`${p} output.boundary.sourceFeatureRows`),y(p,`output.boundary.sourceFeatureRows.length`,f.output.boundary.sourceFeatureRows.length,f.output.boundary.sourceFeatureIds.length,f.output.boundary.sourceFeatureIds.length),x(p,[f.output.boundary.sourceFeatureIds],[f.output.boundary.sourceFeatureRows])),f.geometry.sourceIds){b(f.geometry.sourceIds,[`uint32`],`${p} geometry.sourceIds`);let t=f.geometry.kind===`lines`?(f.geometry.featureOffsets??f.geometry.lineOffsets).length-1:f.geometry.featureOffsets.length-1;e(p,f.geometry.sourceIds.length===t,`geometry.sourceIds length must equal logical feature count`),x(p,[f.output.boundary.sourceFeatureIds,f.output.boundary.sourceFeatureRows],[f.geometry.sourceIds])}this.joinStyle=f.joinStyle??`round`,this.capStyle=f.capStyle??`round`,this.quadSegments=f.quadSegments??8,this.rowsPerVertex=w(this.joinStyle,this.quadSegments,`buffer`);let{geometry:m}=f;if(b(m.positions,[`float32x2`],`${p} geometry.positions`),m.positions.length<1)throw Error(`${p} geometry.positions must not be empty`);if(m.kind===`lines`){if(i(m.lineOffsets,`${p} geometry.lineOffsets`),m.lineOffsets.length<2)throw Error(`${p} lineOffsets must contain at least two entries`)}else for(let[e,t]of[[`featureOffsets`,m.featureOffsets],[`polygonOffsets`,m.polygonOffsets],[`ringOffsets`,m.ringOffsets]])if(i(t,`${p} geometry.${e}`),t.length<2)throw Error(`${p} geometry.${e} must contain at least two entries`);if(b(f.parameters,[`float32`],`${p} parameters`),f.parameters.length<4)throw Error(`${p} parameters must contain four float32 values`);if(![`round`,`mitre`,`bevel`].includes(this.joinStyle))throw Error(`${p} joinStyle must be round, mitre or bevel`);if(![`round`,`flat`,`square`].includes(this.capStyle))throw Error(`${p} capStyle must be round, flat or square`);y(p,`quadSegments`,this.quadSegments,1,256),this.props.leafCapacity!==void 0&&h(p,`leafCapacity`,this.props.leafCapacity)}getCommandNodes(e){let{geometry:t}=this.props;_(this.id,e,[t.positions,t.kind===`lines`?t.lineOffsets:t.featureOffsets,t.kind===`lines`?t.featureOffsets:void 0,t.kind===`lines`?void 0:t.polygonOffsets,t.kind===`lines`?void 0:t.ringOffsets,this.props.parameters,t.sourceIds,this.props.output.boundary.sourceFeatureRows]);let n=this.capStyle===`round`?2*this.quadSegments-1:this.capStyle===`square`?2:0,{props:r,id:i}=this;a(e,i,Object.fromEntries([t.positions,r.parameters,...t.kind===`lines`?[t.lineOffsets,t.featureOffsets]:[t.featureOffsets,t.polygonOffsets,t.ringOffsets],...c(r.output),t.sourceIds,r.output.boundary.sourceFeatureRows].map((e,t)=>[`binding.${t}`,e])));let s=(t.kind===`lines`?t.lineOffsets:t.ringOffsets).length-1,l=t.kind===`lines`?s:s*3,u=t.kind===`lines`?2*this.rowsPerVertex*t.positions.length+2*n*s:(1+2*this.rowsPerVertex)*t.positions.length;for(let[n,r]of Object.entries({inputCompaction:t.positions.length*8,rowFlagsAndScan:t.positions.length*4,boundaryOffsets:(l+1)*4,sidePositions:this.rowsPerVertex*t.positions.length*8,rawPositions:u*8})){let t=Math.max(4,r);g(e.device,i,n,t,`split the input or reduce quadSegments`),y(i,`${n} byteLength`,t,4,e.device.limits.maxBufferSize)}return o(e,i,{expandedVertexCount:u+l,inputRingCount:l,intersections:r.capacity.intersections,nodedSegments:r.capacity.nodedSegments,boundaryCapacity:r.output.boundary.endpoints.length,outputRingCapacity:r.output.geometry.ringOffsets.length-1,outputVertexCapacity:r.output.geometry.positions.length,leafCapacity:r.leafCapacity}),v(this.id,`boundary rows`,t.kind===`lines`?2*this.rowsPerVertex*t.positions.length+(2*n+1)*(t.lineOffsets.length-1):(1+2*this.rowsPerVertex)*t.positions.length+3*(t.ringOffsets.length-1),P(e.device)-this.props.capacity.intersections),t.kind===`lines`?this._getLineNodes(e,t):this._getPolygonNodes(e,t)}_getPolygonNodes(e,t){let{id:r,props:i,rowsPerVertex:a}=this,o=this.collapseErodedConvexRings,s=this._getCompactionNodes(e,`ring`,t.positions,t.ringOffsets,!0),c=t.ringOffsets.length-1,l=t.polygonOffsets.length-1,u=t.positions.length,d=(1+2*a)*u,p=(t,i,a)=>n(e,`${r}-${t}`,i,a),m=p(`normalized`,`float32x2`,u),h=p(`orientation-parameters`,`float32`,4),g=p(`stroke-left-parameters`,`float32`,4),_=p(`stroke-right-parameters`,`float32`,4),v=p(`stroke-left`,`float32x2`,u*a),y=p(`stroke-right`,`float32x2`,u*a),b=p(`raw-positions`,`float32x2`,d),x=p(`raw-ring-offsets`,`uint32`,3*c+1),S=p(`raw-polygon-offsets`,`uint32`,l+1),w=`const RING_COUNT: u32 = ${c}u;
const POLYGON_COUNT: u32 = ${l}u;
const ROWS_PER_VERTEX: u32 = ${a}u;

fn findPolygonOfRing(ring: u32) -> u32 {
  var low = 0u;
  var high = POLYGON_COUNT;
  while (low + 1u < high) {
    let middle = (low + high) / 2u;
    if (polygonOffsets[polygonOffsetsOffset + middle] <= ring) { low = middle; } else { high = middle; }
  }
  return low;
}`,E=n=>new T({id:`${r}-stroke-${n}-offset`,spatialContext:this.spatialContext,positions:m,featureOffsets:t.featureOffsets,polygonOffsets:t.polygonOffsets,ringOffsets:s.offsets,geometryType:`polygons`,joinStyle:this.joinStyle,quadSegments:this.quadSegments,insideTurns:`buffer`,parameters:n===`left`?g:_,output:{positions:n===`left`?v:y}}).getCommandNodes(e),D=[...s.nodes,f(e,{id:`${r}-polygon-parameters`,operation:j,variant:`polygon-parameters`,bindings:[{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`orientation`,view:h,type:`f32`,access:`read_write`},{name:`left`,view:g,type:`f32`,access:`read_write`},{name:`right`,view:_,type:`f32`,access:`read_write`}],invocationCount:4,body:`orientation[orientationOffset + index] = 0.0;
  let distance = abs(parameters[parametersOffset]);
  let value = parameters[parametersOffset + index];
  left[leftOffset + index] = select(value, distance, index == 0u);
  right[rightOffset + index] = select(value, -distance, index == 0u);`}),...new C({id:`${r}-orient`,spatialContext:this.spatialContext,positions:s.positions,ringOffsets:s.offsets,polygonOffsets:t.polygonOffsets,featureOffsets:t.featureOffsets,mode:`orient-polygons`,parameters:h,output:{positions:m}}).getCommandNodes(e),...E(`left`),...E(`right`),f(e,{id:`${r}-stroke-collapse`,operation:j,variant:`stroke-collapse`,bindings:[{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`ringOffsets`,view:s.offsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:t.polygonOffsets,type:`u32`,access:`read`},{name:`normalized`,view:m,type:`f32`,access:`read`},{name:`leftPositions`,view:v,type:`f32`,access:`read_write`},{name:`rightPositions`,view:y,type:`f32`,access:`read_write`}],invocationCount:Math.max(c,1),declarations:`${w}
fn readNormalized(row: u32) -> vec2f {
  return vec2f(normalized[normalizedOffset + 2u * row], normalized[normalizedOffset + 2u * row + 1u]);
}${o?k:``}`,body:`if (index >= RING_COUNT) { return; }
  let begin = ringOffsets[ringOffsetsOffset + index];
  let end = ringOffsets[ringOffsetsOffset + index + 1u];
  if (end < begin + 3u) { return; }
  let origin = readNormalized(begin);
  var low = vec2f(0.0);
  var high = vec2f(0.0);
  for (var row = begin; row < end; row++) {
    let current = readNormalized(row) - origin;
    low = min(low, current);
    high = max(high, current);
  }
  let extent = high - low;
  ${o?`let distance = parameters[parametersOffset];
  let envelopeCollapses = min(extent.x, extent.y) < 2.0 * abs(distance);`:`if (min(extent.x, extent.y) >= 2.0 * abs(parameters[parametersOffset])) { return; }`}
  // The interior side is left of a counter-clockwise ring and right of a clockwise one. The
  // rings were wound by the exact GPUGeometryOrientation above (shells counter-clockwise, holes
  // clockwise), so the winding is the ring's role. A second, f32 shoelace sum read a sliver whose
  // sum rounds to zero as clockwise and collapsed its outer offset ring.
  var isShell = true;
  if (index >= polygonOffsets[polygonOffsetsOffset] &&
      index < polygonOffsets[polygonOffsetsOffset + POLYGON_COUNT]) {
    isShell = polygonOffsets[polygonOffsetsOffset + findPolygonOfRing(index)] == index;
  }
  ${o?`if (!envelopeCollapses) {
    let shrinks = (isShell && distance < 0.0) || (!isShell && distance > 0.0);
    if (!shrinks || !hasEmptyConvexInset(begin, end, origin, extent, distance, isShell)) { return; }
  }`:``}
  let rowBegin = begin * ROWS_PER_VERTEX;
  let rowEnd = end * ROWS_PER_VERTEX;
  if (isShell) {
    let point = vec2f(leftPositions[leftPositionsOffset + 2u * rowBegin], leftPositions[leftPositionsOffset + 2u * rowBegin + 1u]);
    for (var row = rowBegin; row < rowEnd; row++) {
      leftPositions[leftPositionsOffset + 2u * row] = point.x;
      leftPositions[leftPositionsOffset + 2u * row + 1u] = point.y;
    }
  } else {
    let point = vec2f(rightPositions[rightPositionsOffset + 2u * rowBegin], rightPositions[rightPositionsOffset + 2u * rowBegin + 1u]);
    for (var row = rowBegin; row < rowEnd; row++) {
      rightPositions[rightPositionsOffset + 2u * row] = point.x;
      rightPositions[rightPositionsOffset + 2u * row + 1u] = point.y;
    }
  }`}),f(e,{id:`${r}-raw-layout`,operation:j,variant:`raw-layout`,bindings:[{name:`ringOffsets`,view:s.offsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:t.polygonOffsets,type:`u32`,access:`read`},{name:`rawRingOffsets`,view:x,type:`u32`,access:`read_write`},{name:`rawPolygonOffsets`,view:S,type:`u32`,access:`read_write`}],invocationCount:Math.max(3*c,l)+1,declarations:w,body:`if (index <= POLYGON_COUNT) {
    rawPolygonOffsets[rawPolygonOffsetsOffset + index] = 3u * polygonOffsets[polygonOffsetsOffset + index];
  }
  if (index > 3u * RING_COUNT) { return; }
  var start = 0u;
  // Empty capacity slots follow the last owned ring and share its terminal vertex offset.
  let liveRingCount = polygonOffsets[polygonOffsetsOffset + POLYGON_COUNT];
  if (index >= 3u * liveRingCount) {
    start = (1u + 2u * ROWS_PER_VERTEX) * ringOffsets[ringOffsetsOffset + liveRingCount];
  } else {
    let polygon = findPolygonOfRing(index / 3u);
    let firstRing = polygonOffsets[polygonOffsetsOffset + polygon];
    let lastRing = polygonOffsets[polygonOffsetsOffset + polygon + 1u];
    let firstVertex = ringOffsets[ringOffsetsOffset + firstRing];
    let lastVertex = ringOffsets[ringOffsetsOffset + lastRing];
    let local = index - 3u * firstRing;
    let polygonStart = (1u + 2u * ROWS_PER_VERTEX) * firstVertex;
    if (local < lastRing - firstRing) {
      start = polygonStart + ringOffsets[ringOffsetsOffset + firstRing + local] - firstVertex;
    } else {
      let band = local - (lastRing - firstRing);
      let ring = firstRing + band / 2u;
      let ringBegin = ringOffsets[ringOffsetsOffset + ring];
      let ringLength = ringOffsets[ringOffsetsOffset + ring + 1u] - ringBegin;
      start = polygonStart + (lastVertex - firstVertex) +
        2u * ROWS_PER_VERTEX * (ringBegin - firstVertex) + (band % 2u) * ROWS_PER_VERTEX * ringLength;
    }
  }
  rawRingOffsets[rawRingOffsetsOffset + index] = start;`}),f(e,{id:`${r}-raw-pieces`,operation:j,variant:`raw-pieces`,bindings:[{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`ringOffsets`,view:s.offsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:t.polygonOffsets,type:`u32`,access:`read`},{name:`rawRingOffsets`,view:x,type:`u32`,access:`read`},{name:`normalized`,view:m,type:`f32`,access:`read`},{name:`leftPositions`,view:v,type:`f32`,access:`read`},{name:`rightPositions`,view:y,type:`f32`,access:`read`},{name:`output`,view:b,type:`f32`,access:`read_write`}],invocationCount:d,declarations:w,body:`var value = vec2f(0.0);
  if (index < rawRingOffsets[rawRingOffsetsOffset + 3u * RING_COUNT]) {
    var rawRing = 0u;
    var high = 3u * RING_COUNT;
    while (rawRing + 1u < high) {
      let middle = (rawRing + high) / 2u;
      if (rawRingOffsets[rawRingOffsetsOffset + middle] <= index) { rawRing = middle; } else { high = middle; }
    }
    let polygon = findPolygonOfRing(rawRing / 3u);
    let firstRing = polygonOffsets[polygonOffsetsOffset + polygon];
    let ringsInPolygon = polygonOffsets[polygonOffsetsOffset + polygon + 1u] - firstRing;
    let local = rawRing - 3u * firstRing;
    let row = index - rawRingOffsets[rawRingOffsetsOffset + rawRing];
    if (local < ringsInPolygon) {
      // Reversed normalized ring: winding -1 inside the polygon.
      let ring = firstRing + local;
      let source = ringOffsets[ringOffsetsOffset + ring + 1u] - 1u - row;
      value = vec2f(normalized[normalizedOffset + 2u * source], normalized[normalizedOffset + 2u * source + 1u]);
    } else {
      // Stroke rings: the +|d| offset forward and the -|d| offset backward (stroke winding -1 for
      // a positive distance); a negative distance reads both the other way (+1).
      let band = local - ringsInPolygon;
      let ring = firstRing + band / 2u;
      let rowBegin = ringOffsets[ringOffsetsOffset + ring] * ROWS_PER_VERTEX;
      let rowCount = (ringOffsets[ringOffsetsOffset + ring + 1u] - ringOffsets[ringOffsetsOffset + ring]) * ROWS_PER_VERTEX;
      let isLeft = (band % 2u) == 0u;
      let forward = isLeft == (parameters[parametersOffset] >= 0.0);
      let source = rowBegin + select(rowCount - 1u - row, row, forward);
      if (isLeft) {
        value = vec2f(leftPositions[leftPositionsOffset + 2u * source], leftPositions[leftPositionsOffset + 2u * source + 1u]);
      } else {
        value = vec2f(rightPositions[rightPositionsOffset + 2u * source], rightPositions[rightPositionsOffset + 2u * source + 1u]);
      }
    }
  }
  output[outputOffset + 2u * index] = value.x;
  output[outputOffset + 2u * index + 1u] = value.y;`})];return D.push(...this._getDissolveNodes(e,{kind:`polygons`,positions:b,featureOffsets:t.featureOffsets,polygonOffsets:S,ringOffsets:x,sourceIds:t.sourceIds},`negative`,s.invalidInput)),D}_getLineNodes(e,t){let{id:r,props:i}=this,a=this._getCompactionNodes(e,`line`,t.positions,t.lineOffsets,!1),o=t.lineOffsets.length-1,s=t.positions.length*this.rowsPerVertex,c=this.capStyle===`round`?2*this.quadSegments-1:this.capStyle===`square`?2:0,l=s*2+o*c*2,u=n(e,`${r}-positive`,`float32`,4),m=n(e,`${r}-negative`,`float32`,4),h=n(e,`${r}-left`,`float32x2`,s),g=n(e,`${r}-right`,`float32x2`,s),_=n(e,`${r}-raw-positions`,`float32x2`,l),v=n(e,`${r}-raw-offsets`,`uint32`,o+1),y=n(e,`${r}-raw-counts`,`uint32`,o+1),b=n(e,`${r}-identity-offsets`,`uint32`,o+1),x=[...a.nodes,f(e,{id:`${r}-line-parameters`,operation:j,variant:`line-parameters`,bindings:[{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`positive`,view:u,type:`f32`,access:`read_write`},{name:`negative`,view:m,type:`f32`,access:`read_write`}],invocationCount:4,body:`let distance = max(parameters[parametersOffset], 0.0);
  let value = parameters[parametersOffset + index];
  positive[positiveOffset + index] = select(value, distance, index == 0u);
  negative[negativeOffset + index] = select(value, -distance, index == 0u);`}),...new T({id:`${r}-left-offset`,spatialContext:this.spatialContext,positions:a.positions,lineOffsets:a.offsets,geometryType:`lines`,joinStyle:this.joinStyle,quadSegments:this.quadSegments,insideTurns:`buffer`,parameters:u,output:{positions:h}}).getCommandNodes(e),...new T({id:`${r}-right-offset`,spatialContext:this.spatialContext,positions:a.positions,lineOffsets:a.offsets,geometryType:`lines`,joinStyle:this.joinStyle,quadSegments:this.quadSegments,insideTurns:`buffer`,parameters:m,output:{positions:g}}).getCommandNodes(e),f(e,{id:`${r}-line-topology`,operation:j,variant:`line-topology`,bindings:[{name:`lineOffsets`,view:a.offsets,type:`u32`,access:`read`},...this.capStyle===`flat`?[]:[{name:`originalOffsets`,view:t.lineOffsets,type:`u32`,access:`read`},{name:`positions`,view:a.positions,type:`f32`,access:`read`},{name:`parameters`,view:u,type:`f32`,access:`read`}],{name:`rawCounts`,view:y,type:`u32`,access:`read_write`},{name:`identityOffsets`,view:b,type:`u32`,access:`read_write`}],invocationCount:o+1,declarations:`const ROWS_PER_VERTEX: u32 = ${this.rowsPerVertex}u;
const CAP_ROWS: u32 = ${c}u;
const LINE_COUNT: u32 = ${o}u;
${p}`,body:`var count = 0u;
  if (index < LINE_COUNT) {
    let vertices = lineOffsets[lineOffsetsOffset + index + 1u] - lineOffsets[lineOffsetsOffset + index];
    if (vertices >= 2u) { count = 2u * ROWS_PER_VERTEX * vertices + 2u * CAP_ROWS; }
    ${this.capStyle===`flat`?`// Flat caps have no area when a stored line collapses to a point.`:`else if (vertices == 1u && parameters[parametersOffset] > 0.0 && originalOffsets[originalOffsetsOffset + index + 1u] - originalOffsets[originalOffsetsOffset + index] >= 2u) {
      let row = lineOffsets[lineOffsetsOffset + index];
      if (isFiniteBits(positions[positionsOffset + 2u * row]) && isFiniteBits(positions[positionsOffset + 2u * row + 1u])) { count = ${this.capStyle===`square`?4:4*this.quadSegments}u; }
    }`}
  }
  rawCounts[rawCountsOffset + index] = count;
  identityOffsets[identityOffsetsOffset + index] = index;`}),...new d({id:`${r}-raw-offset-scan`,input:y,output:v}).getCommandNodes(e),f(e,{id:`${r}-line-boundaries`,operation:j,variant:`line-${this.capStyle}`,bindings:[{name:`positions`,view:a.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:a.offsets,type:`u32`,access:`read`},{name:`ringOffsets`,view:v,type:`u32`,access:`read`},{name:`parameters`,view:u,type:`f32`,access:`read`},{name:`leftPositions`,view:h,type:`f32`,access:`read`},{name:`rightPositions`,view:g,type:`f32`,access:`read`},{name:`output`,view:_,type:`f32`,access:`read_write`}],invocationCount:l,declarations:`const LINE_COUNT: u32 = ${o}u;
const ROWS_PER_VERTEX: u32 = ${this.rowsPerVertex}u;
const CAP_ROWS: u32 = ${c}u;
const PI: f32 = 3.141592653589793;

fn point(view: ptr<storage, array<f32>, read>, base: u32, row: u32) -> vec2f {
  return vec2f((*view)[base + 2u * row], (*view)[base + 2u * row + 1u]);
}

fn unitDirection(a: vec2f, b: vec2f) -> vec2f {
  let delta = b - a;
  return delta / max(length(delta), 1e-20);
}`,body:`if (index >= ringOffsets[ringOffsetsOffset + LINE_COUNT]) {
    output[outputOffset + index * 2u] = 0.0;
    output[outputOffset + index * 2u + 1u] = 0.0;
    return;
  }
  var line = 0u;
  var high = LINE_COUNT;
  while (line + 1u < high) {
    let middle = (line + high) / 2u;
    if (ringOffsets[ringOffsetsOffset + middle] <= index) { line = middle; } else { high = middle; }
  }
  let firstVertex = lineOffsets[lineOffsetsOffset + line];
  let lastVertex = lineOffsets[lineOffsetsOffset + line + 1u];
  let vertexCount = lastVertex - firstVertex;
  let sideCount = vertexCount * ROWS_PER_VERTEX;
  let local = index - ringOffsets[ringOffsetsOffset + line];
  if (vertexCount < 2u) {
    let center = point(&positions, positionsOffset, firstVertex);
    let radius = parameters[parametersOffset];
    ${this.capStyle===`square`?`let corner = vec2f(select(-1.0, 1.0, local >= 2u), select(-1.0, 1.0, local == 1u || local == 2u));
    let capPoint = center + radius * corner;`:this.capStyle===`round`?`let angle = -2.0 * PI * f32(local) / ${4*this.quadSegments}.0;
    let capPoint = center + radius * vec2f(cos(angle), sin(angle));`:`let capPoint = center;`}
    output[outputOffset + index * 2u] = capPoint.x;
    output[outputOffset + index * 2u + 1u] = capPoint.y;
    return;
  }
  var value = vec2f(0.0);
  if (local < sideCount) {
    value = point(&leftPositions, leftPositionsOffset, firstVertex * ROWS_PER_VERTEX + local);
  } else if (local < sideCount + CAP_ROWS) {
    let cap = local - sideCount;
    let center = point(&positions, positionsOffset, lastVertex - 1u);
    let direction = unitDirection(point(&positions, positionsOffset, lastVertex - 2u), center);
    let normal = vec2f(-direction.y, direction.x);
    ${this._getCapWGSL(`end`,`cap`,`center`,`direction`,`normal`)}
  } else if (local < 2u * sideCount + CAP_ROWS) {
    let rightRow = local - sideCount - CAP_ROWS;
    value = point(&rightPositions, rightPositionsOffset, (lastVertex * ROWS_PER_VERTEX - 1u) - rightRow);
  } else {
    let cap = local - 2u * sideCount - CAP_ROWS;
    let center = point(&positions, positionsOffset, firstVertex);
    let direction = unitDirection(center, point(&positions, positionsOffset, firstVertex + 1u));
    let normal = vec2f(-direction.y, direction.x);
    ${this._getCapWGSL(`start`,`cap`,`center`,`direction`,`normal`)}
  }
  output[outputOffset + index * 2u] = value.x;
  output[outputOffset + index * 2u + 1u] = value.y;`})];return x.push(...this._getDissolveNodes(e,{kind:`polygons`,positions:_,featureOffsets:t.featureOffsets??b,polygonOffsets:b,ringOffsets:v,sourceIds:t.sourceIds},`negative`,a.invalidInput)),x}_getCompactionNodes(e,t,r,i,a){let{id:o}=this,s=`${o}-${t}-compact`,c=n(e,`${s}-keep`,`uint32`,r.length),l=n(e,`${s}-invalid-input`,`uint32`,1),u=n(e,`${s}-kept`,`uint32`,r.length),m=n(e,`${s}-positions`,`float32x2`,r.length),h=n(e,`${s}-offsets`,`uint32`,i.length),g=i.length-1;return{nodes:[f(e,{id:`${s}-invalid-clear`,operation:j,invocationCount:1,bindings:[{name:`invalidInput`,view:l,type:`u32`,access:`read_write`}],body:`invalidInput[invalidInputOffset] = 0u;`}),f(e,{id:`${s}-flags`,operation:j,variant:`${t}-compact-flags`,bindings:[{name:`positions`,view:r,type:`f32`,access:`read`},{name:`offsets`,view:i,type:`u32`,access:`read`},{name:`keep`,view:c,type:`u32`,access:`read_write`},{name:`invalidInput`,view:l,type:`atomic<u32>`,access:`read_write`}],invocationCount:r.length,declarations:`const LINE_COUNT: u32 = ${g}u;
const DROP_CLOSING: bool = ${a};
${p}

fn isSame(first: u32, second: u32) -> bool {
  return positions[positionsOffset + 2u * first] == positions[positionsOffset + 2u * second] &&
    positions[positionsOffset + 2u * first + 1u] == positions[positionsOffset + 2u * second + 1u];
}`,body:`var line = 0u;
  var high = LINE_COUNT;
  while (line + 1u < high) {
    let middle = (line + high) / 2u;
    if (offsets[offsetsOffset + middle] <= index) { line = middle; } else { high = middle; }
  }
  let begin = offsets[offsetsOffset + line];
  let end = offsets[offsetsOffset + line + 1u];
  var flag = index >= begin && index < end;
  if (flag && (!isFiniteBits(positions[positionsOffset + 2u * index]) || !isFiniteBits(positions[positionsOffset + 2u * index + 1u]))) {
    atomicOr(&invalidInput[invalidInputOffset], 1u);
  }
  if (flag && index > begin && isSame(index - 1u, index)) { flag = false; }
  if (flag && DROP_CLOSING && index + 1u == end && index > begin && isSame(begin, index)) { flag = false; }
  keep[keepOffset + index] = select(0u, 1u, flag);`}),...new d({id:`${s}-scan`,input:c,output:u,mode:`inclusive`}).getCommandNodes(e),f(e,{id:`${s}-offsets`,operation:j,variant:`${t}-compact-offsets`,bindings:[{name:`offsets`,view:i,type:`u32`,access:`read`},{name:`kept`,view:u,type:`u32`,access:`read`},{name:`output`,view:h,type:`u32`,access:`read_write`}],invocationCount:i.length,body:`let begin = offsets[offsetsOffset + index];
  var compactBegin = 0u;
  if (begin != 0u) {
    compactBegin = kept[keptOffset + begin - 1u];
  }
  output[outputOffset + index] = compactBegin;`}),f(e,{id:`${s}-scatter`,operation:j,variant:`${t}-compact-scatter`,bindings:[{name:`positions`,view:r,type:`f32`,access:`read`},{name:`keep`,view:c,type:`u32`,access:`read`},{name:`kept`,view:u,type:`u32`,access:`read`},{name:`output`,view:m,type:`f32`,access:`read_write`}],invocationCount:r.length,body:`if (keep[keepOffset + index] == 0u) { return; }
  let row = kept[keptOffset + index] - 1u;
  output[outputOffset + 2u * row] = positions[positionsOffset + 2u * index];
  output[outputOffset + 2u * row + 1u] = positions[positionsOffset + 2u * index + 1u];`})],positions:m,offsets:h,invalidInput:l}}_getCapWGSL(e,t,n,r,i){if(this.capStyle===`round`){let r=e===`end`?i:`-${i}`;return`let angle = -PI * f32(${t} + 1u) / f32(CAP_ROWS + 1u);
    let c = cos(angle); let s = sin(angle);
    let radial = vec2f(c * (${r}).x - s * (${r}).y, s * (${r}).x + c * (${r}).y);
    value = ${n} + radial * parameters[parametersOffset];`}return this.capStyle===`square`?`value = ${n} + (${e===`end`?r:`-${r}`} + ${e===`end`?`select(${i}, -${i}, ${t} == 1u)`:`select(-${i}, ${i}, ${t} == 1u)`}) * parameters[parametersOffset];`:`value = ${n};`}_getDissolveNodes(e,t,i,a){let{props:o,id:s}=this,c=o.output.boundary,l=!!(o.geometry.sourceIds||c.sourceFeatureRows),d=c.sourceFeatureRows??(l?n(e,`${s}-boundary-source-rows`,`uint32`,c.sourceFeatureIds.length):c.sourceFeatureIds),p=r(c,[`endpoints`,`operandIds`,`sourceFeatureIds`,`status`]),m=[...new u({id:`${s}-repair`,spatialContext:this.spatialContext,left:l?{...t,sourceIds:void 0}:t,operation:`dissolve`,fillRule:i,capacity:o.capacity,vertexTolerance:o.vertexTolerance,output:l?{...o.output,boundary:{...p,sourceFeatureIds:d}}:o.output,spatialSort:o.spatialSort,leafCapacity:o.leafCapacity}).getCommandNodes(e)];return l&&m.push(f(e,{id:`${s}-boundary-identities`,operation:j,invocationCount:c.sourceFeatureIds.length,bindings:[{name:`rows`,view:d,type:`u32`,access:`read`},{name:`count`,view:c.status.count,type:`u32`,access:`read`},{name:`output`,view:c.sourceFeatureIds,type:`u32`,access:`read_write`},...o.geometry.sourceIds?[{name:`identities`,view:o.geometry.sourceIds,type:`u32`,access:`read`}]:[]],body:`output[outputOffset+index]=0xffffffffu;if(index>=count[countOffset]){return;}let row=rows[rowsOffset+index];output[outputOffset+index]=${o.geometry.sourceIds?`identities[identitiesOffset+row]`:`row`};`})),m.push(f(e,{id:`${s}-input-status`,operation:j,invocationCount:1,bindings:[{name:`invalidInput`,view:a,type:`u32`,access:`read`},{name:`candidateOverflow`,view:o.output.status.candidateOverflow,type:`u32`,access:`read_write`},{name:`boundaryCandidateOverflow`,view:c.status.candidateOverflow,type:`u32`,access:`read_write`}],body:`let invalid = invalidInput[invalidInputOffset];
  candidateOverflow[candidateOverflowOffset] = candidateOverflow[candidateOverflowOffset] | invalid;
  boundaryCandidateOverflow[boundaryCandidateOverflowOffset] = boundaryCandidateOverflow[boundaryCandidateOverflowOffset] | invalid;`})),m}};export{F as t};