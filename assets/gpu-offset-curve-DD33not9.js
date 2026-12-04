import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,s as n}from"./spatial-context-DmS4L1rK.js";import{d as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-scan-DYqXBYCv.js";import{C as a,O as o,_ as s,j as c,v as l,w as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as p}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as m}from"./exact-geometry-wgsl-CRlROAfp.js";import{t as h}from"./validate-outline-output-passes-BsmPd4Rg.js";import{t as g}from"./gpu-outline-geometry-DuEYQ2-s.js";import{a as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as v,n as y,r as b}from"./line-geometry-output-BS32bX2j.js";var x=Object.freeze({...n,measure:`distance`}),S=`GPUOffsetCurve`,C=2147483647,w=4294967295,T=34028234663852886e22;function E(e,t=new Float32Array(4)){if(t.length<4)throw Error(`Offset curve target must hold 4 elements`);let n=e.mitreLimit??5;if(!Number.isFinite(e.distance))throw Error(`Offset curve distance must be a finite number`);if(!Number.isFinite(n)||n<1)throw Error(`Offset curve mitreLimit must be a finite number of at least 1`);return d(S,`distance`,Math.fround(e.distance),-34028234663852886e22,T),d(S,`mitreLimit`,Math.fround(n),1,T),t.set([e.distance,n,0,0]),t}function D(e,t,n=`intersection`){let r=n===`buffer`?3:2;return Math.max(e===`round`?2*t+1:2,r)}var O=class{id;props;spatialContext;geometryType;boundaryOffsets;joinStyle;quadSegments;rowsPerVertex;insideTurns;estimatedCommandNodeCount;constructor(n){this.id=n.id??`offset-curve`,this.props=n,this.estimatedCommandNodeCount=n.output.layout===`compact`?11:1,l(this.id,this.estimatedCommandNodeCount),this.spatialContext=t(this.id,n.spatialContext,x),this.geometryType=n.geometryType??`lines`,this.boundaryOffsets=n.geometryType===`polygons`?n.ringOffsets:n.lineOffsets,this.joinStyle=n.joinStyle??`round`,this.quadSegments=n.quadSegments??8,this.insideTurns=n.insideTurns??`intersection`,this.rowsPerVertex=D(this.joinStyle,this.quadSegments,this.insideTurns);let{id:r}=this;if(this.insideTurns!==`intersection`&&this.insideTurns!==`buffer`)throw Error(`${r} insideTurns must be 'intersection' or 'buffer'`);if(this.geometryType!==`lines`&&this.geometryType!==`polygons`)throw Error(`${r} geometryType must be 'lines' or 'polygons'`);if(![`round`,`mitre`,`bevel`].includes(this.joinStyle))throw Error(`${r} joinStyle must be 'round', 'mitre' or 'bevel'`);if(s(r,`quadSegments`,this.quadSegments,1,256),c(n.positions,[`float32x2`],`${r} positions`),n.positions.length<1)throw Error(`${r} needs at least one position`);let i=n.geometryType===`polygons`?`ringOffsets`:`lineOffsets`;if(c(this.boundaryOffsets,[`uint32`],`${r} ${i}`),this.boundaryOffsets.length<2)throw Error(`${r} ${i} needs two rows`);if(n.geometryType===`polygons`&&(c(n.featureOffsets,[`uint32`],`${r} featureOffsets`),c(n.polygonOffsets,[`uint32`],`${r} polygonOffsets`)),c(n.parameters,[`float32`],`${r} parameters`),n.parameters.length<4)throw Error(`${r} parameters must hold 4 float32 values`);let a=n.positions.length*this.rowsPerVertex;o(r,`positions.length * rowsPerVertex`,a,w),s(r,`${i}.length`,this.boundaryOffsets.length,2),n.output.layout===`compact`?(v(r,n.output,this.boundaryOffsets.length-1),e(r,!(`measures`in n.output&&n.output.measures),`output.measures is unsupported for offset corners`)):(e(r,n.output.layout===void 0||n.output.layout===`fixed-stride`,`output.layout must be 'fixed-stride' or 'compact'`),c(n.output.positions,[`float32x2`],`${r} output.positions`),e(r,n.output.positions.length===a,`output.positions must hold ${a} rows`),n.output.counts&&(c(n.output.counts,[`uint32`],`${r} output.counts`),e(r,n.output.counts.length===n.positions.length,`output.counts must hold ${n.positions.length} rows`))),o(r,`output.positions.length`,n.output.positions.length,C);let d=this.getOutputViews(),f=n.output;f.layout===`compact`?h(r,{positions:f.positions,sourceRows:f.sourceRows,lineOffsets:f.lineOffsets,sourceLineIndices:f.sourceLineIndices,...f.status},[[`positions`,`sourceRows`],[`lineOffsets`,`overflow`,`vertexCount`,`requiredVertexCount`,`sourceLineIndices`],[`count`,`requiredCount`]]):h(r,{positions:f.positions,counts:f.counts},[[`positions`,`counts`]]),u(r,d,[n.positions,this.boundaryOffsets,n.parameters])}getOutputViews(){let{output:e}=this.props;return e.layout===`compact`?b(e):[e.positions,e.counts]}getCommandNodes(e){let{props:t,id:n}=this,o=t.output,c=o.layout===`compact`?o:void 0,l=o.layout===`compact`?void 0:o.counts;if(_(e,n,{positions:t.positions,boundaryOffsets:this.boundaryOffsets,parameters:t.parameters,...Object.fromEntries(this.getOutputViews().map((e,t)=>[`output.${t}`,e]))}),c){let r=(t.positions.length+1)*Uint32Array.BYTES_PER_ELEMENT;a(e.device,n,`compact count scratch`,r,`reduce the input vertex count`),s(n,`compact count scratch byteLength`,r,0,e.device.limits.maxBufferSize)}let u=c?r(e,`${n}-internal-counts`,`uint32`,t.positions.length+1):void 0,d=c?r(e,`${n}-starts`,`uint32`,t.positions.length+1):void 0,p=[];return u&&d&&(p.push(this.createGenerationNode(e,{counts:u,countOnly:!0})),p.push(...new i({id:`${n}-scan`,input:u,output:d}).getCommandNodes(e))),p.push(this.createGenerationNode(e,{counts:l,starts:d,compactOutput:c})),c&&d&&(p.push(f(e,{id:`${n}-publish`,operation:S,variant:`compact-publish`,invocationCount:this.boundaryOffsets.length,bindings:[{name:`starts`,view:d,type:`u32`,access:`read`},{name:`boundaries`,view:this.boundaryOffsets,type:`u32`,access:`read`},{name:`offsets`,view:c.lineOffsets,type:`u32`,access:`read_write`},{name:`overflow`,view:c.status.overflow,type:`u32`,access:`read_write`},...[[`vertexCount`,c.status.vertexCount],[`requiredVertexCount`,c.status.requiredVertexCount],[`sourceLineIndices`,c.sourceLineIndices]].flatMap(([e,t])=>t?[{name:e,view:t,type:`u32`,access:`read_write`}]:[])],declarations:`const ROW_COUNT: u32 = ${t.positions.length}u;
const LINE_COUNT: u32 = ${this.boundaryOffsets.length-1}u;
const CAPACITY: u32 = ${c.positions.length}u;`,body:`let row = min(boundaries[boundariesOffset + index], ROW_COUNT);
offsets[offsetsOffset + index] = min(starts[startsOffset + row], CAPACITY);
${c.sourceLineIndices?`if (index < LINE_COUNT) { sourceLineIndices[sourceLineIndicesOffset + index] = index; }`:``}
if (index == 0u) {
  let required = starts[startsOffset + ROW_COUNT];
  overflow[overflowOffset] = select(0u, 1u, required > CAPACITY);
  ${c.status.vertexCount?`vertexCount[vertexCountOffset] = min(required, CAPACITY);`:``}
  ${c.status.requiredVertexCount?`requiredVertexCount[requiredVertexCountOffset] = required;`:``}
}`})),p.push(y(e,{id:n,operation:S,output:c,lineCapacity:this.boundaryOffsets.length-1}))),p}createGenerationNode(e,t){let{props:n,id:r}=this,{counts:i,countOnly:a,starts:o,compactOutput:s}=t,c=[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:this.boundaryOffsets,type:`u32`,access:`read`},{name:`parameters`,view:n.parameters,type:`f32`,access:`read`}];return a||c.push({name:`outputPositions`,view:n.output.positions,type:`f32`,access:`read_write`}),i&&c.push({name:`outputCounts`,view:i,type:`u32`,access:`read_write`}),o&&c.push({name:`starts`,view:o,type:`u32`,access:`read`}),s?.sourceRows&&c.push({name:`sourceRows`,view:s.sourceRows,type:`u32`,access:`read_write`}),f(e,{id:`${r}-${a?`count`:`generate`}`,operation:S,variant:`${this.geometryType}-${this.joinStyle}-${this.insideTurns}`,bindings:c,invocationCount:n.positions.length+ +!!a,declarations:`
const LINE_COUNT: u32 = ${this.boundaryOffsets.length-1}u;
const ROW_COUNT: u32 = ${n.positions.length}u;
const ROWS_PER_VERTEX: u32 = ${this.rowsPerVertex}u;
const QUAD_SEGMENTS: f32 = ${this.quadSegments}.0;
const IS_RING: bool = ${this.geometryType===`polygons`};
const HALF_PI: f32 = 1.5707963267948966;

fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

fn getLeftNormal(direction: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(-direction.y, direction.x);
}

fn rotateVector(v: vec2<f32>, angle: f32) -> vec2<f32> {
  let c = cos(angle);
  let s = sin(angle);
  return vec2<f32>(c * v.x - s * v.y, s * v.x + c * v.y);
}
${g}
${p}
${m}`,body:`${a?`if (index == ROW_COUNT) { outputCounts[outputCountsOffset + index] = 0u; return; }`:``}
  let offsetDistance = parameters[parametersOffset];
  let mitreLimit = max(parameters[parametersOffset + 1u], 1.0);
  let magnitude = abs(offsetDistance);
  let center = getPosition(index);
  var points = array<vec2<f32>, ${this.rowsPerVertex}>();
  var count = 1u;
  points[0] = center;

  var hasIncoming = false;
  var hasOutgoing = false;
  var incoming = vec2<f32>(0.0);
  var outgoing = vec2<f32>(0.0);
  var incomingLength = 0.0;
  var outgoingLength = 0.0;
  var previousPoint = center;
  var nextPoint = center;
  let line = findLine(index);
  if (line != NO_LINE) {
    let lineStart = lineOffsets[lineOffsetsOffset + line];
    let lineEnd = min(lineOffsets[lineOffsetsOffset + line + 1u], ROW_COUNT);
    let lineLength = lineEnd - lineStart;
    var previousRow = ROW_COUNT;
    var nextRow = ROW_COUNT;
    if (index > lineStart) {
      previousRow = index - 1u;
    } else if (IS_RING && lineLength >= 3u) {
      previousRow = lineEnd - 1u;
    }
    if (index + 1u < lineEnd) {
      nextRow = index + 1u;
    } else if (IS_RING && lineLength >= 3u) {
      nextRow = lineStart;
    }
    if (previousRow < ROW_COUNT) {
      previousPoint = getPosition(previousRow);
      let delta = center - previousPoint;
      let deltaLength = length(delta);
      if (deltaLength > 0.0) {
        incoming = delta / deltaLength;
        incomingLength = deltaLength;
        hasIncoming = true;
      }
    }
    if (nextRow < ROW_COUNT) {
      nextPoint = getPosition(nextRow);
      let delta = nextPoint - center;
      let deltaLength = length(delta);
      if (deltaLength > 0.0) {
        outgoing = delta / deltaLength;
        outgoingLength = deltaLength;
        hasOutgoing = true;
      }
    }
  }

  if (hasIncoming && !hasOutgoing) {
    points[0] = center + getLeftNormal(incoming) * offsetDistance;
  } else if (!hasIncoming && hasOutgoing) {
    points[0] = center + getLeftNormal(outgoing) * offsetDistance;
  } else if (hasIncoming && hasOutgoing) {
    let normalIn = getLeftNormal(incoming);
    let normalOut = getLeftNormal(outgoing);
    let a = normalIn * offsetDistance;
    let b = normalOut * offsetDistance;
    // Which side is the inside of the turn is an exact orientation sign of the three vertices.
    // The f32 cross product of the two unit directions loses that sign where the edges nearly
    // reverse (the tip of a sliver thinner than one f32 step): the join then went to the wrong
    // side and a buffer lost its end cap there. The f32 sign is kept only for input the exact
    // predicate cannot certify (code 2: non-finite coordinates).
    let exactTurn = exactOrientSigns(
      1u,
      array<vec2f, 4>(previousPoint, vec2f(0.0), vec2f(0.0), vec2f(0.0)),
      array<vec2f, 4>(center, vec2f(0.0), vec2f(0.0), vec2f(0.0)),
      array<vec2f, 4>(nextPoint, vec2f(0.0), vec2f(0.0), vec2f(0.0))
    );
    let turn = select(f32(exactTurn.signs.x), sign(incoming.x * outgoing.y - incoming.y * outgoing.x), exactTurn.uncertain);
    let cosTurn = clamp(dot(incoming, outgoing), -1.0, 1.0);
    if (turn * offsetDistance > 0.0 && 1.0 + cosTurn > 1e-6) {
      // Inside of the turn: intersection of the two offset segments.
      ${k(this.insideTurns)}${this.insideTurns===`buffer`?`
    } else if (turn * offsetDistance > 0.0) {
      // A full reversal on the inside: route through the vertex.
      points[0] = center + a;
      points[1] = center;
      points[2] = center + b;
      count = 3u;`:``}
    } else if (length(a - b) < magnitude * 1e-3) {
      points[0] = center + a;
    } else {
      ${A(this.joinStyle)}
    }
  }

  ${a?``:`let base = ${o?`starts[startsOffset + index]`:`index * ROWS_PER_VERTEX`};
  for (var slot = 0u; slot < ${o?`count`:`ROWS_PER_VERTEX`}; slot++) {
    ${o?`if (base + slot >= ${n.output.positions.length}u) { break; }`:``}
    let point = points[min(slot, count - 1u)];
    let destination = base + slot;
    let coordinateOffset = outputPositionsOffset + 2u * destination;
    outputPositions[coordinateOffset] = point.x;
    outputPositions[coordinateOffset + 1u] = point.y;
    ${s?.sourceRows?`sourceRows[sourceRowsOffset + destination] = index;`:``}
  }`}
  ${i?`outputCounts[outputCountsOffset + index] = count;`:``}`})}};function k(e){return e===`intersection`?`points[0] = center + (a + b) / (1.0 + cosTurn);`:`let inset = magnitude * sqrt(max(1.0 - cosTurn, 0.0) / (1.0 + cosTurn));
      if (inset > incomingLength || inset > outgoingLength) {
        points[0] = center + a;
        points[1] = center;
        points[2] = center + b;
        count = 3u;
      } else {
        points[0] = center + (a + b) / (1.0 + cosTurn);
      }`}function A(e){return e===`bevel`?`points[0] = center + a;
      points[1] = center + b;
      count = 2u;`:e===`round`?`let turnAngle = acos(cosTurn);
      let steps = u32(floor(turnAngle * QUAD_SEGMENTS / HALF_PI + 0.5));
      let direction = select(1.0, -1.0, offsetDistance > 0.0);
      points[0] = center + a;
      if (steps >= 1u) {
        for (var arcStep = 1u; arcStep < steps; arcStep++) {
          points[arcStep] = center + rotateVector(a, direction * turnAngle * f32(arcStep) / f32(steps));
        }
        points[steps] = center + b;
        count = steps + 1u;
      } else {
        points[1] = center + b;
        count = 2u;
      }`:`let cosHalf = sqrt(max(0.5 * (1.0 + cosTurn), 0.0));
      if (cosHalf > 0.0 && 1.0 / cosHalf <= mitreLimit) {
        points[0] = center + (a + b) / (1.0 + cosTurn);
      } else {
        // Clipped mitre: the offset lines cut by the line perpendicular to the bisector at mitreLimit * distance.
        var bisector = a + b;
        if (length(bisector) < 1e-6 * magnitude) {
          bisector = incoming * magnitude;
        }
        let tipDirection = normalize(bisector);
        let clipMiddle = center + tipDirection * (mitreLimit * magnitude);
        let halfLength = magnitude * (1.0 - mitreLimit * cosHalf) / sqrt(max(1.0 - cosHalf * cosHalf, 1e-12));
        let perpendicular = getLeftNormal(tipDirection) * select(-1.0, 1.0, dot(a, getLeftNormal(tipDirection)) >= 0.0);
        points[0] = clipMiddle + perpendicular * halfLength;
        points[1] = clipMiddle - perpendicular * halfLength;
        count = 2u;
      }`}export{E as n,D as r,O as t};