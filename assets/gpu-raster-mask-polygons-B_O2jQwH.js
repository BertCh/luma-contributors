import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{i}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as a,N as o,O as s,_ as c,j as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,n as p}from"./raster-grid-metadata-DO6MhI3g.js";import{r as m}from"./raster-storage-preflight-7PdhsIKy.js";import{n as h,r as g,t as _}from"./contour-placement-B36hL2nA.js";import{t as v}from"./gpu-scan-DYqXBYCv.js";import{t as y}from"./gpu-sort-DJW-ayr2.js";import{t as b}from"./binary-search-wgsl-KqEjkes6.js";import{m as x,s as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{l as C}from"./raster-band-utils-CSuUYOxG.js";var w=[`count`,`requiredCount`,`ringCount`,`requiredRingCount`,`vertexCount`,`requiredVertexCount`,`overflow`,`complete`],T=`const MISSING: u32 = 0xffffffffu;`,E=`
override GRID_WIDTH: u32;
${T}

// Directed cell sides start at the upper-left corner and turn left in the (column,row) plane.
const SIDE_START = array<vec2<i32>, 4>(
  vec2<i32>(0, 0), vec2<i32>(1, 0), vec2<i32>(1, 1), vec2<i32>(0, 1)
);
const SIDE_OUTWARD = array<vec2<i32>, 4>(
  vec2<i32>(0, -1), vec2<i32>(1, 0), vec2<i32>(0, 1), vec2<i32>(-1, 0)
);
fn getCellPosition(cell: u32) -> vec2<i32> {
  return vec2<i32>(i32(cell % GRID_WIDTH), i32(cell / GRID_WIDTH));
}
fn getEdgeEnd(edge: u32) -> vec2<i32> {
  return getCellPosition(edge / 4u) + SIDE_START[(edge + 1u) % 4u];
}
`,ee=`
${h(0)}
fn placeVertex(vertex: vec2<i32>) -> vec2<f32> {
  return getWorldPosition(
    f32(vertex.x - getContourColumnAnchor()) - 0.5,
    f32(vertex.y - getContourRowAnchor()) - 0.5
  );
}
`,te=`
fn getEdgeWorldEnd(edge: u32) -> vec2<f32> {
  let vertex = getEdgeEnd(edge);
  let word = worldVerticesOffset + 2u * (u32(vertex.y) * (GRID_WIDTH + 1u) + u32(vertex.x));
  return vec2<f32>(worldVertices[word], worldVertices[word + 1u]);
}
`,ne=`
${E}
override GRID_HEIGHT: u32;
override CORNER_CONNECTED: u32;

fn getClass(position: vec2<i32>) -> u32 {
  if (any(position < vec2<i32>(0)) ||
      position.x >= i32(GRID_WIDTH) || position.y >= i32(GRID_HEIGHT)) {
    return MISSING;
  }
  return classes[classesOffset + u32(position.y) * GRID_WIDTH + u32(position.x)];
}
`;function re(e){return`
  let side = index % 4u;
  let owner = index / 4u;
  let cell = getCellPosition(owner);
  let ownClass = classes[classesOffset + owner];
  let across = getClass(cell + SIDE_OUTWARD[side]);
  var nextEdge = MISSING;
  var keepEnd = 0u;
  var verticalEdge = MISSING;
  if (ownClass != MISSING && ownClass != across) {
    let vertex = getEdgeEnd(index);
    let firstTurn = select(1u, 3u, CORNER_CONNECTED != 0u);
    let turns = array<u32, 3>(firstTurn, 0u, 4u - firstTurn);
    for (var choice = 0u; choice < 3u; choice++) {
      let nextSide = (side + turns[choice]) % 4u;
      let nextCell = vertex - SIDE_START[nextSide];
      let nextAcross = getClass(nextCell + SIDE_OUTWARD[nextSide]);
      if (getClass(nextCell) == ownClass && nextAcross != ownClass) {
        let candidate = 4u * (u32(nextCell.y) * GRID_WIDTH + u32(nextCell.x)) + nextSide;
        ${e?`if (owners[ownersOffset + candidate] != owners[ownersOffset + index]) { continue; }`:``}
        nextEdge = candidate;
        // Retain a collinear coverage junction where the class across the segment changes.
        keepEnd = u32(nextSide != side || nextAcross != across);
        break;
      }
    }
    verticalEdge = select(MISSING, index, side % 2u == 1u);
  }
  edges[edgesOffset + 2u * index] = nextEdge;
  edges[edgesOffset + 2u * index + 1u] = keepEnd;
  state[stateOffset + 4u * index] = nextEdge;
  state[stateOffset + 4u * index + 1u] = select(MISSING, index, keepEnd != 0u);
  state[stateOffset + 4u * index + 2u] = verticalEdge;
`}var ie=`
${E}
${te}

fn earlierVertex(first: u32, second: u32) -> u32 {
  if (first == MISSING) { return second; }
  if (second == MISSING || first == second) { return first; }
  let firstPosition = getEdgeWorldEnd(first);
  let secondPosition = getEdgeWorldEnd(second);
  if (all(firstPosition == secondPosition)) { return min(first, second); }
  if (firstPosition.x < secondPosition.x ||
      (firstPosition.x == secondPosition.x && firstPosition.y < secondPosition.y)) {
    return first;
  }
  return second;
}

fn getCrossingKey(edge: u32) -> u32 {
  if (edge == MISSING) { return MISSING; }
  // Vertical edges are compared at their row midpoint, then by their grid column.
  let cell = edge / 4u;
  let eastSide = u32(edge % 4u == 1u);
  return cell + cell / GRID_WIDTH + eastSide;
}
`,ae=`
  let row = priorOffset + 4u * index;
  let jump = prior[row];
  var bestVertex = prior[row + 1u];
  var bestCrossing = prior[row + 2u];
  var nextJump = MISSING;
  if (jump != MISSING) {
    let other = priorOffset + 4u * jump;
    nextJump = prior[other];
    bestVertex = earlierVertex(bestVertex, prior[other + 1u]);
    let crossing = prior[other + 2u];
    if (getCrossingKey(crossing) < getCrossingKey(bestCrossing)) { bestCrossing = crossing; }
  }
  let destination = stateOffset + 4u * index;
  state[destination] = nextJump;
  state[destination + 1u] = bestVertex;
  state[destination + 2u] = bestCrossing;
`,oe=`
  let nextEdge = edges[edgesOffset + 2u * index];
  let side = index % 4u;
  let column = (index / 4u) % GRID_WIDTH;
  var areaIntegral = 0u;
  if (side == 1u) { areaIntegral = column + 1u; }
  if (side == 3u) { areaIntegral = 0u - column; }
  let leader = cycle[cycleOffset + 4u * index + 1u];
  let destination = stateOffset + 4u * index;
  state[destination] = select(nextEdge, MISSING, nextEdge == leader);
  state[destination + 1u] = edges[edgesOffset + 2u * index + 1u];
  state[destination + 2u] = select(0u, areaIntegral, nextEdge != MISSING);
`,se=`
  let row = priorOffset + 4u * index;
  let jump = prior[row];
  var keptCount = prior[row + 1u];
  var areaIntegral = prior[row + 2u];
  var nextJump = MISSING;
  if (jump != MISSING) {
    let other = priorOffset + 4u * jump;
    nextJump = prior[other];
    keptCount += prior[other + 1u];
    areaIntegral += prior[other + 2u];
  }
  let destination = stateOffset + 4u * index;
  state[destination] = nextJump;
  state[destination + 1u] = keptCount;
  state[destination + 2u] = areaIntegral;
`,ce=`
  var nextRing = MISSING;
  if (cycle[cycleOffset + 4u * index + 1u] == index) {
    nextRing = index;
    if (bitcast<i32>(ranks[ranksOffset + 4u * index + 2u]) < 0) {
      let crossingCell = cycle[cycleOffset + 4u * index + 2u] / 4u;
      let firstCell = crossingCell + 1u - runLengths[runLengthsOffset + crossingCell];
      let entryEdge = 4u * firstCell + 3u;
      nextRing = cycle[cycleOffset + 4u * entryEdge + 1u];
    }
  }
  state[stateOffset + index] = nextRing;
`,D=11,O=D+1,k=2**-126,A=8*2**-24;function j(t,n,r=new Float32Array(O)){let i=`getGPURasterMaskPolygonsParameterValues`;C(i,r,O);let{noDataValue:a=4294967295}=t;c(i,`noDataValue`,a,0);let{area:o,packedDeterminant:s}=M(i,n,f(i,n)),l=new Float32Array(O);g(i,l,0,n,t.localOrigin);let[u,d,p,m,h,_]=l,v=Math.max(l[6]+.5,n.width-l[6]+.5),y=Math.max(l[7]+.5,n.height-l[7]+.5),b=Math.abs(u)+Math.abs(p)*v+Math.abs(m)*y,x=Math.abs(d)+Math.abs(h)*v+Math.abs(_)*y,S=b*A+8*k,w=x*A+8*k,T=(Math.abs(_)*S+Math.abs(m)*w)/Math.abs(s),E=(Math.abs(h)*S+Math.abs(p)*w)/Math.abs(s);e(i,Number.isFinite(Math.fround(b*(1+A)))&&Number.isFinite(Math.fround(x*(1+A)))&&Math.max(T,E)<1/16,`grid.affine relative to localOrigin must be finite and resolve cell edges within 1/16 cell in float32`),l[10]=o,r.set(l);let ee=new Uint32Array(r.buffer,r.byteOffset,r.length);return ee[D]=a,r}function M(t,n,r){let{determinant:i,packedDeterminant:a}=_(t,n),[o,s,,c,l]=n.affine;e(t,[o,s,c,l].every(e=>e===0||Math.abs(Math.fround(e))>=k),`grid.affine nonzero axis coefficients must be normal float32 values after packing`),e(t,n.pixelInterpretation===`area`||n.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`);let u=Math.fround(Math.abs(i));return e(t,u>=k&&Number.isFinite(Math.fround(u*r)),`grid.affine must produce a normal float32 cell area and a finite total float32 raster area`),{area:u,packedDeterminant:a}}var N=`GPURasterMaskPolygons`,le=256;function P(e,n){let{id:r,grid:i,input:a,parameters:o,output:s,cellCount:c,connectivity:l,doublingRounds:u}=n,d=c*4,f=2*c,p=`${r}-sort-rings`,{layout:m}=x(e,{id:p,operation:p,bindings:[],invocationCount:d,workgroupSize:le}),g=m.x*m.y*m.z,_=[],C=(n,i,a)=>t(e,`${r}-${n}`,i,a),O=(t,n)=>{_.push(S(e,{id:`${r}-${t}`,operation:N,variant:t,...n}))},k=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),A=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),j=C(`classes`,`uint32`,c),M=C(`run-starts`,`uint32`,c),P=C(`run-units`,`uint32`,c),F=C(`run-lengths`,`uint32`,c);O(`classify`,{bindings:[k(`values`,a.storage.values),...a.validity?[k(`validity`,a.validity)]:[],k(`params`,o),A(`classes`,j)],invocationCount:c,declarations:T,body:`
  let value = values[valuesOffset + index];
  let noDataValue = params[paramsOffset + ${D}u];
  classes[classesOffset + index] = select(value, MISSING, value == MISSING || value == noDataValue
    ${a.validity?` || validity[validityOffset + index] == 0u`:``});`}),O(`mark-runs`,{bindings:[k(`classes`,j),A(`runStarts`,M),A(`runUnits`,P)],invocationCount:c,declarations:`override GRID_WIDTH: u32;`,constants:{GRID_WIDTH:i.width},body:`
  var starts = true;
  if (index % GRID_WIDTH != 0u) {
    starts = classes[classesOffset + index] != classes[classesOffset + index - 1u];
  }
  runStarts[runStartsOffset + index] = u32(starts);
  runUnits[runUnitsOffset + index] = 1u;`}),_.push(...new v({id:`${r}-run-lengths`,input:P,output:F,segmentFlags:M,mode:`inclusive`}).getCommandNodes(e));let I=(i.width+1)*(i.height+1),L=C(`world-vertices`,`float32x2`,I);O(`project-vertices`,{bindings:[k(`params`,o,`f32`),A(`worldVertices`,L,`f32`)],invocationCount:I,declarations:`override VERTEX_STRIDE: u32;
${ee}`,constants:{VERTEX_STRIDE:i.width+1},body:`
  let vertex = vec2<i32>(i32(index % VERTEX_STRIDE), i32(index / VERTEX_STRIDE));
  let position = placeVertex(vertex);
  worldVertices[worldVerticesOffset + 2u * index] = position.x;
  worldVertices[worldVerticesOffset + 2u * index + 1u] = position.y;`});let R=C(`edges`,`uint32x2`,d),z=C(`cycle-first`,`uint32x4`,d),ue=C(`cycle-second`,`uint32x4`,d);function B(e,t,n,r,i,a=[],o){for(let s=0;s<u;s++)O(`${e}-${s}`,{bindings:[k(`prior`,t),A(`state`,n),...a],invocationCount:d,declarations:r,constants:o,body:i}),[t,n]=[n,t];return t}let V=C(`rank-first`,`uint32x4`,d),de=C(`rank-second`,`uint32x4`,d);function H(e,t){O(`trace-edges${e}`,{bindings:[k(`classes`,j),...t?[k(`owners`,t)]:[],A(`edges`,R),A(`state`,z)],invocationCount:d,declarations:ne,constants:{GRID_WIDTH:i.width,GRID_HEIGHT:i.height,CORNER_CONNECTED:Number(l===8||t!==void 0)},body:re(t!==void 0)});let n=B(`identify-cycle${e}`,z,ue,ie,ae,[k(`worldVertices`,L,`f32`)],{GRID_WIDTH:i.width});return O(`break-cycles${e}`,{bindings:[k(`edges`,R),k(`cycle`,n),A(`state`,V)],invocationCount:d,declarations:`${T}\noverride GRID_WIDTH: u32;`,constants:{GRID_WIDTH:i.width},body:oe}),{cycle:n,ranks:B(`rank-cycle${e}`,V,de,T,se)}}let{cycle:U,ranks:W}=H(``),fe=C(`parent-first`,`uint32`,d),pe=C(`parent-second`,`uint32`,d);O(`assign-ring-parents`,{bindings:[k(`cycle`,U),k(`ranks`,W),k(`runLengths`,F),A(`state`,fe)],invocationCount:d,declarations:T,body:ce});let me=B(`resolve-ring-parent`,fe,pe,T,`
  let parent = prior[priorOffset + index];
  var ancestor = MISSING;
  if (parent != MISSING) { ancestor = prior[priorOffset + parent]; }
  state[stateOffset + index] = ancestor;`),G;l===4&&(G=C(`edge-owners`,`uint32`,d),O(`assign-edge-owners`,{bindings:[k(`cycle`,U),k(`shell`,me),A(`owners`,G)],invocationCount:d,declarations:T,body:`
  let leader = cycle[cycleOffset + 4u * index + 1u];
  var owner = MISSING;
  if (leader != MISSING) {
    let root = shell[shellOffset + leader];
    owner = cycle[cycleOffset + 4u * root + 2u] / 4u;
  }
  owners[ownersOffset + index] = owner;`}),{cycle:U,ranks:W}=H(`-split`,G));let he=C(`ring-keys`,`uint32`,d),ge=C(`ring-ids`,`uint32`,d),K=C(`sorted-keys`,`uint32`,d),q=C(`sorted-rings`,`uint32`,d);O(`key-rings`,{bindings:[k(`cycle`,U),k(`ranks`,W),...G?[k(`owners`,G)]:[k(`shell`,me)],A(`keys`,he),A(`ringIds`,ge)],invocationCount:d,declarations:`override INVALID_KEY: u32;`,constants:{INVALID_KEY:f},body:`
  var key = INVALID_KEY;
  if (cycle[cycleOffset + 4u * index + 1u] == index) {
    ${G?`let sourceCell = owners[ownersOffset + index];`:`let root = shell[shellOffset + index];
    let sourceCell = cycle[cycleOffset + 4u * root + 2u] / 4u;`}
    let hole = bitcast<i32>(ranks[ranksOffset + 4u * index + 2u]) < 0;
    key = 2u * sourceCell + u32(hole);
  }
  keys[keysOffset + index] = key;
  ringIds[ringIdsOffset + index] = index;`}),_.push(...new y({id:p,keys:he,values:ge,outputKeys:K,outputValues:q,algorithm:`radix`,keyBits:Math.ceil(Math.log2(f+1))}).getCommandNodes(e).map(e=>{let t=/-radix-digit-\d+-(histogram|scatter)$/.exec(e.id)?.[1];return!t||e.workload?e:{...e,workload:{operation:N,variant:`sort-rings-${t}`,commandCount:1,maximumWorkgroupCount:g,maximumInvocationCount:g*le}}}));let J=C(`polygon-flags`,`uint32`,d+1),_e=C(`vertex-counts`,`uint32`,d+1),ve=C(`ring-areas`,`uint32`,d+1),ye=C(`area-prefix`,`uint32`,d+1),be=C(`polygon-prefix`,`uint32`,d+1),Y=C(`vertex-prefix`,`uint32`,d+1),X=`override EDGE_COUNT: u32;
override INVALID_KEY: u32;`,xe={EDGE_COUNT:d,INVALID_KEY:f};O(`measure-rings`,{bindings:[k(`sortedKeys`,K),k(`sortedRings`,q),k(`ranks`,W),A(`polygonFlags`,J),A(`vertexCounts`,_e),A(`ringAreas`,ve)],invocationCount:d+1,declarations:X,constants:xe,body:`
  var polygon = 0u;
  var vertices = 0u;
  var areaIntegral = 0u;
  if (index < EDGE_COUNT && sortedKeys[sortedKeysOffset + index] < INVALID_KEY) {
    polygon = 1u - (sortedKeys[sortedKeysOffset + index] % 2u);
    let leader = sortedRings[sortedRingsOffset + index];
    vertices = ranks[ranksOffset + 4u * leader + 1u] + 1u;
    areaIntegral = ranks[ranksOffset + 4u * leader + 2u];
  }
  polygonFlags[polygonFlagsOffset + index] = polygon;
  vertexCounts[vertexCountsOffset + index] = vertices;
  ringAreas[ringAreasOffset + index] = areaIntegral;`});for(let[t,n,i]of[[`polygons`,J,be],[`vertices`,_e,Y],[`area`,ve,ye]])_.push(...new v({id:`${r}-scan-${t}`,input:n,output:i}).getCommandNodes(e));let Z=C(`ring-starts`,`uint32`,c+1),Se=C(`vertex-starts`,`uint32`,c+1),Ce=C(`required-polygons`,`uint32`,1);O(`polygon-extents`,{bindings:[k(`sortedKeys`,K),k(`polygonFlags`,J),k(`polygonPrefix`,be),k(`vertexPrefix`,Y),A(`ringStarts`,Z),A(`vertexStarts`,Se),A(`requiredPolygons`,Ce)],invocationCount:d+1,declarations:X,constants:xe,body:`
  var terminal = index == EDGE_COUNT || sortedKeys[sortedKeysOffset + index] == INVALID_KEY;
  if (terminal && index != 0u) {
    terminal = sortedKeys[sortedKeysOffset + index - 1u] != INVALID_KEY;
  }
  if (terminal || polygonFlags[polygonFlagsOffset + index] != 0u) {
    let polygon = polygonPrefix[polygonPrefixOffset + index];
    ringStarts[ringStartsOffset + polygon] = index;
    vertexStarts[vertexStartsOffset + polygon] = vertexPrefix[vertexPrefixOffset + index];
    if (terminal) { requiredPolygons[requiredPolygonsOffset] = polygon; }
  }`});let Q=C(`counts`,`uint32`,w.length),$=s.polygonOffsets.length-1;O(`apply-capacities`,{bindings:[k(`requiredPolygons`,Ce),k(`ringStarts`,Z),k(`vertexStarts`,Se),A(`counts`,Q)],invocationCount:1,declarations:`
override POLYGON_CAPACITY: u32;
override RING_CAPACITY: u32;
override VERTEX_CAPACITY: u32;
${b(`ringStarts`)}
${b(`vertexStarts`)}`,constants:{POLYGON_CAPACITY:$,RING_CAPACITY:s.ringOffsets.length-1,VERTEX_CAPACITY:s.positions.length},body:`
  let requiredCount = requiredPolygons[requiredPolygonsOffset];
  let end = min(requiredCount, POLYGON_CAPACITY) + 1u;
  let ringBound = upperBoundRingStarts(0u, end, RING_CAPACITY) - 1u;
  let vertexBound = upperBoundVertexStarts(0u, end, VERTEX_CAPACITY) - 1u;
  let count = min(ringBound, vertexBound);
  counts[countsOffset] = count;
  counts[countsOffset + 1u] = requiredCount;
  counts[countsOffset + 2u] = ringStarts[ringStartsOffset + count];
  counts[countsOffset + 3u] = ringStarts[ringStartsOffset + requiredCount];
  counts[countsOffset + 4u] = vertexStarts[vertexStartsOffset + count];
  counts[countsOffset + 5u] = vertexStarts[vertexStartsOffset + requiredCount];
  counts[countsOffset + 6u] = u32(count < requiredCount);
  counts[countsOffset + 7u] = u32(count == requiredCount);`});let we=C(`ring-placement`,`uint32`,d);O(`publish-ring-offsets`,{bindings:[k(`sortedRings`,q),k(`vertexPrefix`,Y),k(`counts`,Q),A(`ringPlacement`,we),A(`ringOffsets`,s.ringOffsets)],invocationCount:d+1,body:`
  let vertexBase = vertexPrefix[vertexPrefixOffset + index];
  if (index < counts[countsOffset + 3u]) {
    ringPlacement[ringPlacementOffset + sortedRings[sortedRingsOffset + index]] = vertexBase;
  }
  if (index <= counts[countsOffset + 2u]) {
    ringOffsets[ringOffsetsOffset + index] = vertexBase;
  }`}),O(`publish-polygon-offsets`,{bindings:[k(`ringStarts`,Z),k(`counts`,Q),A(`polygonOffsets`,s.polygonOffsets)],invocationCount:Math.min($,c)+1,body:`
  if (index <= counts[countsOffset]) {
    polygonOffsets[polygonOffsetsOffset + index] = ringStarts[ringStartsOffset + index];
  }`}),$>0&&(O(`publish-polygon-columns`,{bindings:[k(`ringStarts`,Z),k(`sortedKeys`,K),k(`counts`,Q),k(`classes`,j),k(`areaPrefix`,ye),k(`params`,o,`f32`),A(`classValues`,s.polygonClassValue),A(`areas`,s.polygonArea,`f32`)],invocationCount:Math.min($,c),body:`
  if (index < counts[countsOffset]) {
    let firstRing = ringStarts[ringStartsOffset + index];
    let sourceCell = sortedKeys[sortedKeysOffset + firstRing] / 2u;
    classValues[classValuesOffset + index] = classes[classesOffset + sourceCell];
    let lastRing = ringStarts[ringStartsOffset + index + 1u];
    // Subtract modulo uint32 to include negative hole integrals. The result is the exact cell count.
    let cellCount = areaPrefix[areaPrefixOffset + lastRing] - areaPrefix[areaPrefixOffset + firstRing];
    areas[areasOffset + index] = f32(cellCount) *
      params[paramsOffset + 10u];
  }`}),O(`publish-provenance`,{bindings:[k(`ringStarts`,Z),k(`sortedKeys`,K),k(`counts`,Q),A(`sourceRows`,s.sourceFeatureRows)],invocationCount:Math.min($,c),body:`
  if (index < counts[countsOffset]) {
    let firstRing = ringStarts[ringStartsOffset + index];
    sourceRows[sourceRowsOffset + index] = sortedKeys[sortedKeysOffset + firstRing] / 2u;
  }`})),s.positions.length>0&&O(`publish-positions`,{bindings:[k(`edges`,R),k(`cycle`,U),k(`ranks`,W),k(`ringPlacement`,we),k(`counts`,Q),k(`params`,o,`f32`),k(`worldVertices`,L,`f32`),A(`positions`,s.positions,`f32`)],invocationCount:d,declarations:E+te+h(0),constants:{GRID_WIDTH:i.width},body:`
  if (edges[edgesOffset + 2u * index + 1u] == 0u) { return; }
  let leader = cycle[cycleOffset + 4u * index + 1u];
  let start = ringPlacement[ringPlacementOffset + leader];
  if (start >= counts[countsOffset + 4u]) { return; }
  let ringSize = ranks[ranksOffset + 4u * leader + 1u];
  let rank = ringSize - ranks[ranksOffset + 4u * index + 1u];
  let ordered = select(rank, ringSize - rank, isContourReflected() && rank != 0u);
  let position = getEdgeWorldEnd(index);
  let destination = positionsOffset + 2u * (start + ordered);
  positions[destination] = position.x;
  positions[destination + 1u] = position.y;
  if (index == leader) {
    let closure = positionsOffset + 2u * (start + ringSize);
    positions[closure] = position.x;
    positions[closure + 1u] = position.y;
  }`});for(let[e,t]of w.entries())O(`publish-status-${t}`,{bindings:[k(`counts`,Q),A(`status`,s.status[t])],invocationCount:1,declarations:`override WORD: u32;`,constants:{WORD:e},body:`status[statusOffset] = counts[countsOffset + WORD];`});return _}var F=262144,I=5*F,L=256,R=32,z=class{id;grid;connectivity;estimatedCommandNodeCount;input;output;parameters;cellCount;doublingRounds;constructor(t){let{id:i=`raster-mask-polygons`,grid:a,input:o,output:c,parameters:l,connectivity:d=4,cellSizeMode:m=`uniform`}=n(t,[`id`,`grid`,`input`,`output`,`parameters`,`connectivity`,`cellSizeMode`]);this.id=i,e(i,a&&typeof a==`object`,`grid must be a raster metadata object`);let h=n(a,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(i,Array.isArray(h.affine)&&h.affine.length===6,`grid.affine must be six finite values`),this.grid=p(h),this.connectivity=d,this.parameters=l,e(i,o&&typeof o==`object`,`input must be a packed uint32 buffer band`);let g=n(o,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);e(i,g.storage&&typeof g.storage==`object`,`input.storage must be a packed uint32 buffer descriptor`),this.input={...g,storage:n(g.storage,[`kind`,`values`])},e(i,c&&typeof c==`object`,`output must be a caller-owned polygon port`);let _=n(c,[`positions`,`ringOffsets`,`polygonOffsets`,`polygonClassValue`,`polygonArea`,`sourceFeatureRows`,`status`]);e(i,_.status&&typeof _.status==`object`,`output.status must provide the eight named uint32 scalar views`),this.output={..._,status:r(i,_.status,w)},this.cellCount=f(i,this.grid),s(i,`grid cell count`,this.cellCount,F),M(i,this.grid,this.cellCount),e(i,d===4||d===8,`connectivity must be 4 or 8`),e(i,m===`uniform`,`cellSizeMode must be uniform (affine CRS area)`),this.validateViews(),this.doublingRounds=Math.ceil(Math.log2(4*this.cellCount)),this.estimatedCommandNodeCount=R+(d===4?5:3)*this.doublingRounds+64+L,u(i,this.estimatedCommandNodeCount)}getCommandNodes(t){let n=[...Object.values(this.inputViews),...Object.values(this.outputViews)];a(this.id,t,n);let r=this.output.positions.length>0||this.output.polygonOffsets.length>1?8:7,{maxStorageBuffersPerShaderStage:i}=t.device.limits;e(this.id,r<=i,`selected output path needs ${r} storage buffers per shader stage (maxStorageBuffersPerShaderStage ${i})`);let o=4*this.cellCount;return m(t,this.id,n.filter(e=>e&&e.length>0),{"ring trace state":16*o,"polygon extent":4*(this.cellCount+1),"prefix scan input":4*(o+1),"projected lattice vertices":8*(this.grid.width+1)*(this.grid.height+1)}),P(t,{id:this.id,grid:this.grid,input:this.input,parameters:this.parameters,output:this.output,connectivity:this.connectivity,cellCount:this.cellCount,doublingRounds:this.doublingRounds})}get inputViews(){return{"input.storage.values":this.input.storage.values,"input.validity":this.input.validity,parameters:this.parameters}}get outputViews(){let{status:e,...t}=this.output;return{...Object.fromEntries(Object.entries(t).map(([e,t])=>[`output.${e}`,t])),...Object.fromEntries(w.map(t=>[`output.status.${t}`,e[t]]))}}validateViews(){let{id:t,input:n,output:r,parameters:a,cellCount:u}=this;e(t,typeof n.id==`string`&&n.id.length>0,`input.id must be a nonempty string`),e(t,n.format===`uint32`&&n.storage.kind===`buffer`,`input must be a packed uint32 buffer band`),e(t,(n.scale??1)===1&&(n.offset??0)===0,`input.scale must be 1 and input.offset must be 0 for raw classes`),e(t,n.noDataValue===void 0,`input.noDataValue must be supplied through getGPURasterMaskPolygonsParameterValues`),l(n.storage.values,[`uint32`],`${t} input.storage.values`),o(t,`input.storage.values`,n.storage.values,u),n.validity!==void 0&&(l(n.validity,[`uint32`],`${t} input.validity`),o(t,`input.validity`,n.validity,u)),l(a,[`float32`],`${t} parameters`),o(t,`parameters`,a,O);let{positions:f,polygonOffsets:p,ringOffsets:m,polygonClassValue:h,polygonArea:g,sourceFeatureRows:_,status:v}=r;l(f,[`float32x2`],`${t} output.positions`),s(t,`output.positions length`,f.length,I);for(let[e,n]of[[`ringOffsets`,m],[`polygonOffsets`,p]])l(n,[`uint32`],`${t} output.${e}`),c(t,`output.${e} length`,n.length,1,262145);let y=p.length-1;for(let[n,r,i]of[[`polygonClassValue`,h,`uint32`],[`polygonArea`,g,`float32`],[`sourceFeatureRows`,_,`uint32`]])l(r,[i],`${t} output.${n}`),e(t,r.length>=y,`output.${n} must have at least ${y} rows (polygon capacity)`);for(let n of w){let r=v[n];l(r,[`uint32`],`${t} output.status.${n}`),e(t,r.length===1,`output.status.${n} must contain one uint32 row`)}d(t,this.outputViews,this.inputViews),i(t,this.outputViews,{separateDispatches:!0}),y>0&&i(t,{"output.polygonClassValue":h,"output.polygonArea":g},{strictAlignedBindings:!0})}};export{j as a,D as i,F as n,w as o,O as r,z as t};