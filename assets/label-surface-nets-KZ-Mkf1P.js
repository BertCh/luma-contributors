import{d as e,o as t,s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as r}from"./spatial-context-DmS4L1rK.js";import{d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{a as o,i as s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as c,D as l,N as u,O as d,_ as f,j as p,o as m,v as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as _}from"./gpu-reduction-3lRYdrui.js";import{t as v}from"./gpu-scan-DYqXBYCv.js";import{t as y}from"./binary-search-wgsl-KqEjkes6.js";import{r as b}from"./analysis-validation-error-CvcPbFHS.js";import{n as x}from"./define-run-CmSjKmXo.js";import{M as S,N as C}from"./pointer-overlay-BrluZLp7.js";import{Hl as w}from"./entry-preview-BpX85BBF.js";var T=`
override LABEL_COLUMNS: u32;
override LABEL_ROWS: u32;
const LABEL_AXIS_COUNT = 3u;
const LABEL_CORNER_COUNT = 8u;
const LABEL_AXIS_STEPS = array<vec3u, 3>(vec3u(1, 0, 0), vec3u(0, 1, 0), vec3u(0, 0, 1));

fn getLabelCellLocation(row: u32) -> vec3u {
  let columns = LABEL_COLUMNS - 1u;
  let rows = LABEL_ROWS - 1u;
  return vec3u(row % columns, (row / columns) % rows, row / (columns * rows));
}

fn getLabelCellRow(cell: vec3u) -> u32 {
  return cell.x + (LABEL_COLUMNS - 1u) * (cell.y + (LABEL_ROWS - 1u) * cell.z);
}
`;function E(e=!1){return`
const LABEL_MISSING_SAMPLE = 0xffffffffu;

fn getLabelSample(sampleLocation: vec3u) -> u32 {
  let row = sampleLocation.x + LABEL_COLUMNS * (sampleLocation.y + LABEL_ROWS * sampleLocation.z);
  ${e?`if (validity[validityOffset + row] == 0u) { return LABEL_MISSING_SAMPLE; }`:``}
  return labels[labelsOffset + row];
}
`}var D=`
vertexFlags[vertexFlagsOffset + index] = 0u;
stencils[stencilsOffset + index] = 0u;
let cell = getLabelCellLocation(index);
let corners = array<u32, 8>(
  getLabelSample(cell),
  getLabelSample(cell + vec3u(1, 0, 0)),
  getLabelSample(cell + vec3u(0, 1, 0)),
  getLabelSample(cell + vec3u(1, 1, 0)),
  getLabelSample(cell + vec3u(0, 0, 1)),
  getLabelSample(cell + vec3u(1, 0, 1)),
  getLabelSample(cell + vec3u(0, 1, 1)),
  getLabelSample(cell + vec3u(1, 1, 1))
);
var hasDifferentLabels = false;
// contract-allow: single-invocation A cell has exactly eight sample corners.
for (var corner = 0u; corner < LABEL_CORNER_COUNT; corner++) {
  if (corners[corner] == LABEL_MISSING_SAMPLE) { return; }
  hasDifferentLabels = hasDifferentLabels || corners[corner] != corners[0];
}
if (!hasDifferentLabels) { return; }

var twiceMidpointSum = vec3u(0u);
var crossingCount = 0u;
var faces = 0u;
// contract-allow: single-invocation A cell has exactly three edge axes.
for (var axis = 0u; axis < LABEL_AXIS_COUNT; axis++) {
  let axisBit = 1u << axis;
  let firstPerpendicular = (axis + 1u) % LABEL_AXIS_COUNT;
  let secondPerpendicular = (axis + 2u) % LABEL_AXIS_COUNT;
  // contract-allow: single-invocation This loop visits at most eight corners of the cell.
  for (var corner = 0u; corner < LABEL_CORNER_COUNT; corner++) {
    if ((corner & axisBit) != 0u || corners[corner] == corners[corner | axisBit]) { continue; }
    let cornerLocation = vec3u(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
    twiceMidpointSum += 2u * cornerLocation + LABEL_AXIS_STEPS[axis];
    crossingCount++;
    // An edge belongs to one side of each perpendicular axis.
    faces |= 1u << (2u * firstPerpendicular + cornerLocation[firstPerpendicular]);
    faces |= 1u << (2u * secondPerpendicular + cornerLocation[secondPerpendicular]);
  }
}
let position = vec3f(cell) + vec3f(twiceMidpointSum) / f32(2u * crossingCount);
let word = positionStateOffset + 3u * index;
positionState[word] = position.x;
positionState[word + 1u] = position.y;
positionState[word + 2u] = position.z;
vertexFlags[vertexFlagsOffset + index] = 1u;
stencils[stencilsOffset + index] = faces;
`,O=`
fn getLabelQuadOtherCells(cell: vec3u, axis: u32) -> vec3u {
  // Cyclic axis order makes the first step crossed with the second point along the edge.
  let first = LABEL_AXIS_STEPS[(axis + 1u) % LABEL_AXIS_COUNT];
  let second = LABEL_AXIS_STEPS[(axis + 2u) % LABEL_AXIS_COUNT];
  return vec3u(
    getLabelCellRow(cell - first),
    getLabelCellRow(cell - first - second),
    getLabelCellRow(cell - second)
  );
}
`,k=`
var axes = 0u;
if (vertexFlags[vertexFlagsOffset + index] != 0u) {
  let cell = getLabelCellLocation(index);
  let firstLabel = getLabelSample(cell);
  // contract-allow: single-invocation A cell owns at most one quad per axis.
  for (var axis = 0u; axis < LABEL_AXIS_COUNT; axis++) {
    let firstPerpendicular = (axis + 1u) % LABEL_AXIS_COUNT;
    let secondPerpendicular = (axis + 2u) % LABEL_AXIS_COUNT;
    if (cell[firstPerpendicular] == 0u || cell[secondPerpendicular] == 0u ||
        firstLabel == getLabelSample(cell + LABEL_AXIS_STEPS[axis])) { continue; }
    let cells = getLabelQuadOtherCells(cell, axis);
    if (vertexFlags[vertexFlagsOffset + cells.x] != 0u &&
        vertexFlags[vertexFlagsOffset + cells.y] != 0u &&
        vertexFlags[vertexFlagsOffset + cells.z] != 0u) {
      axes |= 1u << axis;
    }
  }
}
quadAxes[quadAxesOffset + index] = axes;
triangleCounts[triangleCountsOffset + index] = 2u * countOneBits(axes);
`,A=`
let stencil = stencils[stencilsOffset + index];
if (stencil == 0u) { return; }
let cell = getLabelCellLocation(index);
let cellShape = vec3u(LABEL_COLUMNS - 1u, LABEL_ROWS - 1u, LABEL_LAYERS - 1u);
let position = loadLabelPosition(index);
var displacement = vec3f(0.0);
var neighborCount = 0u;
// contract-allow: single-invocation A cell has at most six face neighbors.
for (var face = 0u; face < 2u * LABEL_AXIS_COUNT; face++) {
  if ((stencil & (1u << face)) == 0u) { continue; }
  let axis = face / 2u;
  let positive = (face & 1u) != 0u;
  if ((!positive && cell[axis] == 0u) || (positive && cell[axis] + 1u >= cellShape[axis])) {
    continue;
  }
  let step = LABEL_AXIS_STEPS[axis];
  let neighbor = select(cell - step, cell + step, positive);
  let neighborRow = getLabelCellRow(neighbor);
  if (stencils[stencilsOffset + neighborRow] != 0u) {
    displacement += loadLabelPosition(neighborRow) - position;
    neighborCount++;
  }
}
let cellLower = vec3f(cell);
let next = clamp(
  position + displacement / f32(2u * max(neighborCount, 1u)), cellLower, cellLower + vec3f(1.0)
);
let word = proposedPositionsOffset + 3u * index;
proposedPositions[word] = next.x;
proposedPositions[word + 1u] = next.y;
proposedPositions[word + 2u] = next.z;
`,j=`
fn loadLabelProposal(row: u32) -> vec3f {
  let word = proposedPositionsOffset + 3u * row;
  return vec3f(proposedPositions[word], proposedPositions[word + 1u], proposedPositions[word + 2u]);
}

fn hasNonnegativeAxisWinding(first: vec2f, second: vec2f) -> bool {
  return first.x * second.y >= first.y * second.x;
}

fn labelTriangleAllowsMove(row: u32, triangle: vec3u, axis: u32, proposal: vec3f) -> bool {
  // Rotate the triangle cyclically so the moving vertex is at the origin of both edges.
  var others = triangle.yz;
  if (triangle.y == row) {
    others = triangle.zx;
  } else if (triangle.z == row) {
    others = triangle.xy;
  } else if (triangle.x != row) {
    return true;
  }
  let firstAxis = (axis + 1u) % LABEL_AXIS_COUNT;
  let secondAxis = (axis + 2u) % LABEL_AXIS_COUNT;
  let first = loadLabelPosition(others.x) - proposal;
  let second = loadLabelPosition(others.y) - proposal;
  let proposedFirst = loadLabelProposal(others.x) - proposal;
  let proposedSecond = loadLabelProposal(others.y) - proposal;
  let firstEdge = vec2f(first[firstAxis], first[secondAxis]);
  let secondEdge = vec2f(second[firstAxis], second[secondAxis]);
  let proposedFirstEdge = vec2f(proposedFirst[firstAxis], proposedFirst[secondAxis]);
  let proposedSecondEdge = vec2f(proposedSecond[firstAxis], proposedSecond[secondAxis]);
  // Either neighbor may independently reject its move, including because of another quad.
  return hasNonnegativeAxisWinding(firstEdge, secondEdge) &&
    hasNonnegativeAxisWinding(proposedFirstEdge, secondEdge) &&
    hasNonnegativeAxisWinding(firstEdge, proposedSecondEdge) &&
    hasNonnegativeAxisWinding(proposedFirstEdge, proposedSecondEdge);
}

fn labelMovePreservesWinding(row: u32, proposal: vec3f) -> bool {
  let cell = getLabelCellLocation(row);
  let cellShape = vec3u(LABEL_COLUMNS - 1u, LABEL_ROWS - 1u, LABEL_LAYERS - 1u);
  // contract-allow: single-invocation There are three possible incident edge axes per cell.
  for (var axis = 0u; axis < LABEL_AXIS_COUNT; axis++) {
    let first = LABEL_AXIS_STEPS[(axis + 1u) % LABEL_AXIS_COUNT];
    let second = LABEL_AXIS_STEPS[(axis + 2u) % LABEL_AXIS_COUNT];
    // contract-allow: single-invocation Each cell has four edges along a given axis.
    for (var corner = 0u; corner < 4u; corner++) {
      let ownerCell = cell + (corner & 1u) * first + (corner >> 1u) * second;
      if (any(ownerCell >= cellShape)) { continue; }
      let owner = getLabelCellRow(ownerCell);
      if ((quadAxes[quadAxesOffset + owner] & (1u << axis)) == 0u) { continue; }
      let cells = getLabelQuadOtherCells(ownerCell, axis);
      // Emission reverses both triangles for decreasing labels. Testing the positive-axis
      // order here is equivalent and lets this pass use only the cached quad axes.
      if (!labelTriangleAllowsMove(row, vec3u(owner, cells.xy), axis, proposal) ||
          !labelTriangleAllowsMove(row, vec3u(owner, cells.yz), axis, proposal)) {
        return false;
      }
    }
  }
  return true;
}
`,M=`
changed[changedOffset + index] = 0u;
if (stencils[stencilsOffset + index] == 0u) { return; }
let position = loadLabelPosition(index);
var next = loadLabelProposal(index);
if (any(next != position) && !labelMovePreservesWinding(index, next)) {
  next = position;
}
let word = nextPositionsOffset + 3u * index;
nextPositions[word] = next.x;
nextPositions[word + 1u] = next.y;
nextPositions[word + 2u] = next.z;
changed[changedOffset + index] = select(0u, 1u, any(next != position));
`,N=`
fn loadLabelPosition(row: u32) -> vec3f {
  let word = positionStateOffset + 3u * row;
  return vec3f(positionState[word], positionState[word + 1u], positionState[word + 2u]);
}
`,P=`
let axes = quadAxes[quadAxesOffset + index];
if (axes == 0u) { return; }
let ownerVertex = vertexPrefix[vertexPrefixOffset + index] - 1u;
if (ownerVertex >= VERTEX_CAPACITY) { return; }
var row = trianglePrefix[trianglePrefixOffset + index] - 2u * countOneBits(axes);
if (row >= TRIANGLE_CAPACITY) { return; }
let cell = getLabelCellLocation(index);
let firstLabel = getLabelSample(cell);
// contract-allow: single-invocation A cell owns at most one quad per axis.
for (var axis = 0u; axis < LABEL_AXIS_COUNT; axis++) {
  if ((axes & (1u << axis)) == 0u) { continue; }
  let cells = getLabelQuadOtherCells(cell, axis);
  let vertices = vec3u(
    vertexPrefix[vertexPrefixOffset + cells.x],
    vertexPrefix[vertexPrefixOffset + cells.y],
    vertexPrefix[vertexPrefixOffset + cells.z]
  ) - vec3u(1u);
  let secondLabel = getLabelSample(cell + LABEL_AXIS_STEPS[axis]);
  let forward = firstLabel < secondLabel;
  let first = select(vertices.z, vertices.x, forward);
  let last = select(vertices.x, vertices.z, forward);
  let lowLabel = min(firstLabel, secondLabel);
  let highLabel = max(firstLabel, secondLabel);
  writeLabelTriangle(row, vec3u(ownerVertex, first, vertices.y), lowLabel, highLabel, index);
  row++;
  if (row >= TRIANGLE_CAPACITY) { return; }
  writeLabelTriangle(row, vec3u(ownerVertex, vertices.y, last), lowLabel, highLabel, index);
  row++;
  if (row >= TRIANGLE_CAPACITY) { return; }
}
`,F=`
override VERTEX_CAPACITY: u32;
override TRIANGLE_CAPACITY: u32;

fn writeLabelTriangle(row: u32, indices: vec3u, lowLabel: u32, highLabel: u32, cellRow: u32) {
  let triangleWord = trianglesOffset + 3u * row;
  triangles[triangleWord] = indices.x;
  triangles[triangleWord + 1u] = indices.y;
  triangles[triangleWord + 2u] = indices.z;
  let pairWord = labelPairsOffset + 2u * row;
  labelPairs[pairWord] = lowLabel;
  labelPairs[pairWord + 1u] = highLabel;
  sourceCellRows[sourceCellRowsOffset + row] = cellRow;
}
`,I=`GPULabelSurfaceNets`,L=256;function R(e){let t=[];do t.push([e,L]),e=Math.ceil(e/L);while(e>1);return t.push([1]),t}function z(t,r){let{id:a,dimensions:o,cellCount:s,labels:c,validity:l,maximumIterations:u,output:d}=r,{status:f}=d,p=[],m=(e,r)=>p.push(n(t,{id:`${a}-${e}`,operation:I,...r})),h=e=>i(t,`${a}-${e}`,`uint32`,s),[g,_]=o,b={LABEL_COLUMNS:g,LABEL_ROWS:_},x=e(`labels`,c),S=E(),C=h(`vertex-flags`),w=h(`vertex-prefix`),A=h(`triangle-counts`),j=h(`triangle-prefix`),M=h(`quad-axes`),L=h(`stencils`),R=i(t,`${a}-initial-positions`,`float32x3`,s);m(`classify`,{invocationCount:s,bindings:[x,...l?[e(`validity`,l)]:[],e(`vertexFlags`,C,`read_write`),e(`stencils`,L,`read_write`),e(`positionState`,R,`read_write`)],constants:b,declarations:T+E(!!l),body:D}),m(`count-quads`,{invocationCount:s,bindings:[x,e(`vertexFlags`,C),e(`quadAxes`,M,`read_write`),e(`triangleCounts`,A,`read_write`)],constants:b,declarations:T+S+O,body:k}),p.push(...new v({id:`${a}-scan-vertices`,input:C,output:w,mode:`inclusive`}).getCommandNodes(t),...new v({id:`${a}-scan-triangles`,input:A,output:j,mode:`inclusive`}).getCommandNodes(t));let z=R,V;if(u>0){let e=B(t,r,R,L,w,M);p.push(...e.nodes),z=e.positions,V=e.control}let H=d.positions.length,U=d.triangles.length;return H>0&&m(`emit-vertices`,{invocationCount:s,bindings:[e(`vertexFlags`,C),e(`vertexPrefix`,w),e(`positionState`,z),e(`positions`,d.positions,`read_write`)],constants:{VERTEX_CAPACITY:H},declarations:`override VERTEX_CAPACITY: u32;
${N}`,body:`
if (vertexFlags[vertexFlagsOffset + index] == 0u) { return; }
let row = vertexPrefix[vertexPrefixOffset + index] - 1u;
if (row >= VERTEX_CAPACITY) { return; }
let position = loadLabelPosition(index);
let word = positionsOffset + 3u * row;
positions[word] = position.x;
positions[word + 1u] = position.y;
positions[word + 2u] = position.z;
`}),H>0&&U>0&&m(`emit-triangles`,{invocationCount:s,bindings:[x,e(`quadAxes`,M),e(`vertexPrefix`,w),e(`trianglePrefix`,j),e(`triangles`,d.triangles,`read_write`),e(`labelPairs`,d.labelPairs,`read_write`),e(`sourceCellRows`,d.sourceCellRows,`read_write`)],constants:{...b,VERTEX_CAPACITY:H,TRIANGLE_CAPACITY:U},declarations:T+S+O+F,body:P}),m(`vertex-status`,{invocationCount:1,bindings:[e(`vertexPrefix`,w),e(`vertexCount`,f.vertexCount,`read_write`),e(`requiredVertexCount`,f.requiredVertexCount,`read_write`)],constants:{CELL_COUNT:s,VERTEX_CAPACITY:H},declarations:`override CELL_COUNT: u32;
override VERTEX_CAPACITY: u32;`,body:`
let total = vertexPrefix[vertexPrefixOffset + CELL_COUNT - 1u];
requiredVertexCount[requiredVertexCountOffset] = total;
vertexCount[vertexCountOffset] = min(total, VERTEX_CAPACITY);
`}),m(`triangle-status`,{invocationCount:1,bindings:[e(`vertexPrefix`,w),e(`trianglePrefix`,j),e(`count`,f.count,`read_write`),e(`requiredCount`,f.requiredCount,`read_write`),e(`overflow`,f.overflow,`read_write`),e(`complete`,f.complete,`read_write`)],constants:{CELL_COUNT:s,VERTEX_CAPACITY:H,TRIANGLE_CAPACITY:U},declarations:`
override CELL_COUNT: u32;
override VERTEX_CAPACITY: u32;
override TRIANGLE_CAPACITY: u32;
${y(`vertexPrefix`)}
`,body:`
let total = trianglePrefix[trianglePrefixOffset + CELL_COUNT - 1u];
let vertexOverflow = vertexPrefix[vertexPrefixOffset + CELL_COUNT - 1u] > VERTEX_CAPACITY;
var addressable = total;
if (vertexOverflow) {
  // A quad's owner is its highest-numbered vertex. The first missing vertex and every
  // later vertex own only unaddressable quads, so only the preceding prefix is live.
  let cutoff = upperBoundVertexPrefix(0u, CELL_COUNT, VERTEX_CAPACITY);
  addressable = 0u;
  if (cutoff > 0u) { addressable = trianglePrefix[trianglePrefixOffset + cutoff - 1u]; }
}
let kept = min(addressable, TRIANGLE_CAPACITY);
let drops = vertexOverflow || kept < total;
count[countOffset] = kept;
requiredCount[requiredCountOffset] = total;
overflow[overflowOffset] = select(0u, 1u, drops);
complete[completeOffset] = select(0u, 1u, !drops);
`}),p.push(ee(t,a,f,V)),p}function B(r,{id:a,cellCount:o,dimensions:s,maximumIterations:c},l,u,d,f){let p=[],[m,h,g]=s,v=i(r,`${a}-other-positions`,`float32x3`,o),y=i(r,`${a}-proposed-positions`,`float32x3`,o),x=i(r,`${a}-changed`,`uint32`,o),S=i(r,`${a}-any-changed`,`uint32`,1),C=i(r,`${a}-smoothing-control`,`uint32`,2),w=R(o),E=t(r,{id:`${a}-smoothing-dispatch`,operation:I,shapes:[[o],...w]}),D=e(`control`,C,`read_write`),k={LABEL_COLUMNS:m,LABEL_ROWS:h,LABEL_LAYERS:g},P=T+N+`override LABEL_LAYERS: u32;
`;p.push(n(r,{id:`${a}-initialize-smoothing`,operation:I,invocationCount:1,bindings:[e(`vertexPrefix`,d),D,E.binding],constants:{CELL_COUNT:o},declarations:`override CELL_COUNT: u32;`,body:`
let empty = vertexPrefix[vertexPrefixOffset + CELL_COUNT - 1u] == 0u;
control[controlOffset] = 0u;
control[controlOffset + 1u] = select(0u, 1u, empty);
${E.armWGSL}
if (empty) { ${E.disarmWGSL} }
`}));let F=l,L=v;for(let t=0;t<c;t++){let i=`${a}-smooth-${t}`,s=[e(`stencils`,u),e(`positionState`,F)];p.push(n(r,{id:`${i}-propose`,operation:I,invocationCount:o,bindings:[...s,e(`proposedPositions`,y,`read_write`)],constants:k,declarations:P,body:A,...E.getGate(0)}),n(r,{id:i,operation:I,invocationCount:o,bindings:[...s,e(`quadAxes`,f),e(`proposedPositions`,y),e(`nextPositions`,L,`read_write`),e(`changed`,x,`read_write`)],constants:k,declarations:P+O+j,body:M,...E.getGate(0)}));let c=new _({id:`${i}-check-change`,input:x,output:S,operation:`max`}).getCommandNodes(r);b(a,c.length===w.length,`GPUReduction must match its documented 256-row hierarchy and scalar finalizer`);for(let[e,t]of c.entries()){b(a,t.type===`compute`,`GPUReduction must declare compute nodes`);let{condition:n,extraResources:r}=E.getGate(e+1);p.push({...t,condition:n,resources:[...t.resources??[],...r]})}p.push(n(r,{id:`${i}-update-dispatch`,operation:I,invocationCount:1,bindings:[D,e(`anyChanged`,S),E.binding],body:`
if (control[controlOffset + 1u] != 0u) { return; }
control[controlOffset] += 1u;
if (anyChanged[anyChangedOffset] == 0u) {
  control[controlOffset + 1u] = 1u;
  ${E.disarmWGSL}
}
`})),[F,L]=[L,F]}return{nodes:p,positions:F,control:C}}function ee(t,r,i,a){return n(t,{id:`${r}-smoothing-status`,operation:I,invocationCount:1,bindings:[...a?[e(`control`,a)]:[],e(`iterationCount`,i.iterationCount,`read_write`),e(`converged`,i.converged,`read_write`),e(`iterationLimitReached`,i.iterationLimitReached,`read_write`)],body:a?`
let stopped = control[controlOffset + 1u];
iterationCount[iterationCountOffset] = control[controlOffset];
converged[convergedOffset] = stopped;
iterationLimitReached[iterationLimitReachedOffset] = 1u - stopped;
`:`
iterationCount[iterationCountOffset] = 0u;
converged[convergedOffset] = 0u;
iterationLimitReached[iterationLimitReachedOffset] = 0u;
`})}var V=`gpu-label-surface-nets`,H=1024,U=2**21,W=m(12);function te(e,t){b(e,t!=null,`grid must be given`);let{nx:n,ny:r,nz:i}=t,a=[n,r,i];for(let[t,a]of[[`nx`,n],[`ny`,r],[`nz`,i]])f(e,`grid.${t}`,a,2,H,`GPU_LABEL_SURFACE_NETS_MAXIMUM_AXIS_SAMPLES`);let o=n*r*i;return d(e,`grid.nx * grid.ny * grid.nz`,o,U,`GPU_LABEL_SURFACE_NETS_MAXIMUM_SAMPLES`),{dimensions:a,sampleCount:o,cellCount:(n-1)*(r-1)*(i-1)}}var G=[`vertexCount`,`requiredVertexCount`],K=[`count`,`requiredCount`,`overflow`,`complete`],q=[`iterationCount`,`converged`,`iterationLimitReached`],J=[...G,...K,...q],ne={approximation:!0,candidateOverflow:!0,invalidCount:!0,requiredRingCount:!0,ringCount:!0,uncertainCount:!0,unresolvedCount:!0},re=class{id;spatialContext;estimatedCommandNodeCount;dimensions;cellCount;inputs;maximumIterations;output;ownershipViews;bindingViews;constructor(e){let{id:t=V,grid:n,labels:i,validity:o,maximumIterations:c=0,spatialContext:l,output:d}=a(e,[`id`,`grid`,`labels`,`validity`,`maximumIterations`,`spatialContext`,`output`]);this.id=t,this.spatialContext=r(t,l,{coordinateSpaces:[`planar`],metrics:[`native`]});let{dimensions:m,sampleCount:_,cellCount:v}=te(t,n);this.dimensions=m,this.cellCount=v,f(t,`maximumIterations`,c,0,32,`GPU_LABEL_SURFACE_NETS_MAXIMUM_SMOOTHING_ITERATIONS`),this.maximumIterations=c,p(i,[`uint32`],`${t} labels`,t),u(t,`labels`,i,_),o!==void 0&&(p(o,[`uint32`],`${t} validity`,t),u(t,`validity`,o,_)),this.inputs={labels:i,validity:o},b(t,d!=null,`output must be given`);let{positions:y,triangles:x,labelPairs:S,sourceCellRows:C,status:w}=a(d,[`positions`,`triangles`,`labelPairs`,`sourceCellRows`,`status`]);p(y,[`float32x3`],`${t} output.positions`,t),p(x,[`uint32x3`],`${t} output.triangles`,t),p(S,[`uint32x2`],`${t} output.labelPairs`,t),p(C,[`uint32`],`${t} output.sourceCellRows`,t),f(t,`output.positions.length`,y.length,0,W,`LABEL_SURFACE_NETS_MAXIMUM_MESH_ROWS`),f(t,`output.triangles.length`,x.length,0,W,`LABEL_SURFACE_NETS_MAXIMUM_MESH_ROWS`),u(t,`output.labelPairs`,S,x.length),u(t,`output.sourceCellRows`,C,x.length),b(t,typeof w==`object`&&!!w,`output.status must provide all nine status views in an object`);let T=new Set([...Object.getOwnPropertyNames(w),...Object.keys(ne).filter(e=>e in w)]);for(let e of T)b(t,J.some(t=>t===e),`output.status.${e} must be one of ${J.join(`, `)}`);let E=a(w,J);for(let e of J){let n=E[e];p(n,[`uint32`],`${t} output.status.${e}`,t),u(t,`output.status.${e}`,n,1)}this.output={positions:y,triangles:x,labelPairs:S,sourceCellRows:C,status:E};let D={"output.positions":y},O={"output.triangles":x,"output.labelPairs":S,"output.sourceCellRows":C},k=e=>Object.fromEntries(e.map(e=>[`output.status.${e}`,E[e]])),A=k(G),j=k(K),M=k(q),N=y.length>0&&x.length>0,P={...D,...O,...A,...j,...M};g(t,P,this.inputs),s(t,P,{separateDispatches:!0});for(let e of[A,j,M])s(t,e);N&&s(t,O),this.ownershipViews=[...Object.values(this.inputs),...Object.values(P)],this.bindingViews={...this.inputs,...A,...j,...M,...y.length>0?D:{},...N?O:{}},this.estimatedCommandNodeCount=18+(c>0?1+c*(3+R(v).length):0),h(t,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,dimensions:n,cellCount:r,inputs:i,maximumIterations:a,output:s}=this;l(t,e,this.ownershipViews),o(e,t,this.bindingViews);let u=r*3*Float32Array.BYTES_PER_ELEMENT;return d(t,`grid position scratch byteLength`,u,e.device.limits.maxBufferSize,`device maxBufferSize`),c(e.device,t,`grid position scratch`,u,`reduce grid.nx, grid.ny or grid.nz`),z(e,{id:t,dimensions:n,cellCount:r,...i,maximumIterations:a,output:s})}},Y={nx:9,ny:7,nz:9},X=Y.nx*Y.ny,ie=.9,Z=[.08,.88];function Q(e,t,n,r){return[e/2+(n-.5)*(Y.nx-1)*t,.5+(.5-r)*(Y.nz-1)*t]}function $(e,t){return Math.min(Math.floor(e/Y.nx),t-1)*Y.nx+e%Y.nx}var ae=x({parameters:w,caption:`Smooth the shared mesh, trim z layers, or move the missing-sample window.`,rebuildOn:[`maximumIterations`,`grid.nz`],buildCache:5,createInputs({world:e}){let t=Uint32Array.from({length:X*Y.nz},(e,t)=>{let n=t%Y.nx,r=Math.floor(t/Y.nx)%Y.ny,i=Math.floor(t/X);return(n-4)**2+(r-3)**2+(i-4)**2<=8?n<4?7:13:0}),n=Math.min(e.width/9,e.height/9),r=new Float32Array(2*Y.nx*Y.nz);for(let t=0;t<Y.nx*Y.nz;t++)r[2*t]=e.width/2+n*(t%Y.nx-4),r[2*t+1]=.5+n*(Math.floor(t/Y.nx)-4);let i=C(r);return{labels:t,centers:r,pickIndex:i,cutCell:i.nearest(...Q(e.width,n,...Z)),world:e,scale:n}},build(e,t,r){let i={...Y,nz:r[`grid.nz`]},a=X*i.nz,o=(i.nx-1)*(i.ny-1)*(i.nz-1),s=6*o,c=e.allocate(`positions`,`float32x3`,o),l=e.allocate(`triangles`,`uint32x3`,s),u=e.allocate(`validity`,`uint32`,a),d=t=>e.allocate(t,`uint32`,1),f=d(`count`),p=d(`vertex-count`);e.graph.add(new re({grid:i,labels:e.upload(`labels`,`uint32`,t.labels.subarray(0,a)).view,validity:u.view,maximumIterations:r.maximumIterations,output:{positions:c.view,triangles:l.view,labelPairs:e.allocate(`label-pairs`,`uint32x2`,s).view,sourceCellRows:e.allocate(`source-cell-rows`,`uint32`,s).view,status:{count:f.view,vertexCount:p.view,requiredCount:d(`required-count`).view,requiredVertexCount:d(`required-vertex-count`).view,complete:d(`complete`).view,overflow:d(`overflow`).view,iterationCount:d(`iteration-count`).view,converged:d(`converged`).view,iterationLimitReached:d(`iteration-limit-reached`).view}}}));let m=e.allocate(`projected`,`float32x2`,o),{world:h,scale:g}=t;e.graph.add({getCommandNodes:e=>[n(e,{id:`project-label-surface`,operation:`LabelSurfaceDisplay`,invocationCount:o,bindings:[{name:`positions`,view:c.view,type:`f32`,access:`read`},{name:`vertexCount`,view:p.view,type:`u32`,access:`read`},{name:`projected`,view:m.view,type:`f32`,access:`read_write`}],body:`
if (index >= vertexCount[vertexCountOffset]) { return; }
let source = positionsOffset + 3u * index;
let depth = positions[source + 1u] - 3.0;
let horizontal = positions[source] - 4.0 + 0.42 * depth;
let vertical = positions[source + 2u] - 4.0 + 0.28 * depth;
let projectedRow = projectedOffset + 2u * index;
projected[projectedRow] = ${(h.width/2).toFixed(8)} + ${g.toFixed(8)} * horizontal;
projected[projectedRow + 1u] = 0.5 + ${g.toFixed(8)} * vertical;`})]});let _=new Uint32Array(a);return{outputs:{projected:m,triangles:l,count:f},update(){t.cutCell=$(t.cutCell,i.nz);let e=t.cutCell%i.nx,n=Math.floor(t.cutCell/i.nx);for(let t=0;t<a;t++)_[t]=Number(t%i.nx!==e||Math.floor(t/X)!==n);u.write(_)}}},interaction:{kind:`window`,hint:`move missing samples`,rest:Z,resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let{centers:a,scale:o,cutCell:s,world:c}=t,l=r[`grid.nz`],u=Y.nx*l;t.pickIndex.count!==u&&(t.pickIndex=C(a,u));let[d,f]=Q(c.width,o,e.unitX,e.unitY),p=S(t.pickIndex,d,f,$(s,l));t.cutCell=p;let m=i(n.count)?.[0];return{rerun:p!==s,glyphs:[{shape:`ring`,at:[a[2*p],a[2*p+1]],radius:o*ie}],readout:m===void 0?`validity: missing column`:`validity: ${m} triangles`}}},draw:({outputs:e})=>[{layer:`triangles`,positions:e.projected,triangles:e.triangles,count:e.count}]});export{ae as default};