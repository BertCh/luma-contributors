import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{i}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as a,N as o,O as s,_ as c,i as l,j as u,v as d,w as f,x as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as m}from"./raster-grid-metadata-DO6MhI3g.js";import{r as h}from"./raster-storage-preflight-7PdhsIKy.js";import{l as g,s as _}from"./raster-grid-004g_EJ0.js";import{t as v}from"./crs-identifier-Dtoa_xyB.js";import{t as y}from"./wkt-crs-BF9NujhX.js";import{b,f as x}from"./spatial-context-DmS4L1rK.js";import{t as S}from"./gpu-raster-connected-components-B1uxVTd-.js";import{o as C,s as w,t as T}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as E}from"./gpu-raster-skeleton-DfmuDWie.js";import{t as D}from"./gpu-scan-DYqXBYCv.js";var O=2**-126,k=2**126,A=8*2**-24,j=1/4;function M(e){return N(`raster-skeleton-network`,e)}function N(t,{grid:n,cellSizeMode:r=`uniform`,spatialContext:i,localOrigin:a,minimumSpurLength:o=0}){let s=g(t,{grid:n,cellSizeMode:r,localOrigin:a}),c=I(t,n,r,i);p(t,`minimumSpurLength`,o,0);let l=new Float32Array(10);l.set(s.parameterValues),l[8]=o,l[9]=c;let[u,d,f,m,h,_]=l,v=n.pixelInterpretation===`area`?.5:0,y=n.width-1+v,b=n.height-1+v,x=Math.abs(u)+Math.abs(f)*y+Math.abs(m)*b,S=Math.abs(d)+Math.abs(h)*y+Math.abs(_)*b;if(p(t,`grid.affine maximum absolute x relative to localOrigin`,x),p(t,`grid.affine maximum absolute y relative to localOrigin`,S),r===`geographic`){let r=c+n.affine[4]*v,i=c+n.affine[4]*b;e(t,Math.max(Math.abs(r),Math.abs(i))<=90,`grid.affine must place geographic cell centres within latitude [-90, 90]`)}r!==`uniform`&&p(t,`grid.affine absolute northing bound`,Math.abs(c)+Math.abs(_)*b);let C=r===`geographic`?112e3:r===`web-mercator`?2:1;p(t,`grid.affine upper bound on edge lengths`,(Math.hypot(f,h)+Math.hypot(m,_))*s.cellCount*C);let w=C*Math.max((n.width>1?Math.abs(f):0)+(n.height>1?Math.abs(m):0),(n.width>1?Math.abs(h):0)+(n.height>1?Math.abs(_):0));e(t,w<=k,`grid.affine maximum ground step component must be at most 2^126 for float32 division`);let T=x*A+8*O,E=S*A+8*O,D=Math.abs(f*_-m*h),M=(Math.abs(_)*T+Math.abs(m)*E)/D,N=(Math.abs(h)*T+Math.abs(f)*E)/D;return e(t,[0,1,3,4].every(e=>n.affine[e]===0||Math.abs(Math.fround(n.affine[e]))>=O)&&Number.isFinite(Math.fround(x+T))&&Number.isFinite(Math.fround(S+E))&&Math.max(M,N)<j,`grid.affine relative to localOrigin must resolve cell centres within 1/4 cell in float32`),l}function P(e){try{for(let t of y(e).root.values){if(t.type!==`node`||![`ID`,`AUTHORITY`].includes(t.keyword.toUpperCase()))continue;let[e,n]=t.values;if(e?.type===`string`&&(n?.type===`string`||n?.type===`number`))return`${e.value}:${n.value}`}}catch{return}}function F(e){let t=e.id;if(!t||typeof t!=`object`)return;let{authority:n,code:r}=t;return typeof n==`string`&&(typeof r==`string`||typeof r==`number`)?`${n}:${r}`:void 0}function I(t,n,r,i){let a=r===`geographic`,o=b(t,i??(a?{coordinateSpace:`longitude-latitude`,metric:`ellipsoidal`,units:`meters`}:void 0),a?{coordinateSpaces:[`longitude-latitude`],metrics:[`ellipsoidal`],units:[`meters`],edgeModels:[`linear`]}:{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`});if(e(t,!o.ellipsoid,`spatialContext.ellipsoid must be omitted; raster ground scaling uses WGS84`),r===`uniform`)return 0;let s=a?[`EPSG:4326`,`OGC:CRS84`]:[`EPSG:3857`],c=n.coordinateReferenceSystem,l={"grid.coordinateReferenceSystem.authority":c?.authority,"grid.coordinateReferenceSystem.wellKnownText":c?.wellKnownText===void 0?void 0:P(c.wellKnownText)??``,"grid.coordinateReferenceSystem.projectionJson":c?.projectionJson===void 0?void 0:F(c.projectionJson)??``,"spatialContext.frame.crs":o.frame?.crs};for(let[n,i]of Object.entries(l))e(t,i===void 0||s.includes(v(i)),`${n} must identify ${s.join(` or `)} for cellSizeMode ${r}`);e(t,o.datum===void 0||x(o.datum)===`EPSG:4326`,`spatialContext.datum must identify WGS84 for cellSizeMode ${r}`);let u=o.frame;e(t,!u||u.kind===`crs`&&u.crs!==void 0&&u.anchor!==`projection-center`&&(u.unit===void 0||u.unit.metersPerUnit===1)&&(u.axisOrder===void 0||/^enu?$/i.test(u.axisOrder)),`spatialContext.frame must identify an east/north EPSG:3857 metre frame with an optional relative storage origin`);let d=u?.anchor===`relative-origin`||u?.precision===`float32-origin-relative`;return n.affine[5]+(d?u?.origin?.[1]??0:0)}var L=`GPURasterSkeletonNetwork`,R=`
const MISSING: u32 = 0xffffffffu;
const TERMINAL: u32 = 0x80000000u;
const SIDE_COUNT: u32 = 8u;
const RECORD_WORDS: u32 = 3u;
const COLUMN_STEPS = array<i32, 8>(0, 1, 1, 1, 0, -1, -1, -1);
const ROW_STEPS = array<i32, 8>(-1, -1, 0, 1, 1, 1, 0, -1);

fn opposite(side: u32) -> u32 { return (side + 4u) % SIDE_COUNT; }
fn arc(cell: u32, side: u32) -> u32 { return cell * SIDE_COUNT + side; }
fn arcCell(directedArc: u32) -> u32 { return directedArc / SIDE_COUNT; }
fn isTerminal(pointer: u32) -> bool { return (pointer & TERMINAL) != 0u; }
fn terminalArc(pointer: u32) -> u32 { return pointer & ~TERMINAL; }
fn hasSide(neighbours: u32, side: u32) -> bool { return (neighbours & (1u << side)) != 0u; }
`,z=`
fn neighbour(cell: u32, side: u32) -> u32 {
  let column = i32(cell % WIDTH) + COLUMN_STEPS[side];
  let row = i32(cell / WIDTH) + ROW_STEPS[side];
  if (column < 0 || row < 0 || column >= i32(WIDTH) || row >= i32(HEIGHT)) {
    return MISSING;
  }
  return u32(row) * WIDTH + u32(column);
}
`,ee=`
fn cellCentre(cell: u32) -> vec2<f32> {
  let column = f32(cell % WIDTH) + PIXEL_SHIFT;
  let row = f32(cell / WIDTH) + PIXEL_SHIFT;
  let origin = vec2<f32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let columnAxis = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 4u]);
  let rowAxis = vec2<f32>(parameters[parametersOffset + 3u], parameters[parametersOffset + 5u]);
  return origin + column * columnAxis + row * rowAxis;
}
`;function B(e){return`
fn stepLength(cell: u32, side: u32) -> f32 {
  let columnStep = f32(COLUMN_STEPS[side]);
  let rowStep = f32(ROW_STEPS[side]);
  let columnAxis = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 4u]);
  let rowAxis = vec2<f32>(parameters[parametersOffset + 3u], parameters[parametersOffset + 5u]);
  let delta = columnStep * columnAxis + rowStep * rowAxis;
  ${e===`uniform`?`let groundDelta = delta;`:`
  let middleRow = f32(cell / WIDTH) + PIXEL_SHIFT + 0.5 * rowStep;
  let edge = parameters[parametersOffset + 9u] + middleRow * rowAxis.y;
  ${_(e)}
  ${e===`geographic`?`var longitudeScale = groundScale.x;
  // Form co-latitude in degrees before converting to radians to keep the polar zero exact.
  if (abs(edge) >= 89.0) {
    let coLatitude = max(0.0, 90.0 - abs(edge));
    longitudeScale = select(0.0, primeVertical * sin(radians(coLatitude)), coLatitude > 0.0);
  }
  let groundDelta = delta * vec2<f32>(longitudeScale, groundScale.y);`:`let groundDelta = delta * groundScale;`}`}
  let magnitude = max(abs(groundDelta.x), abs(groundDelta.y));
  if (magnitude == 0.0) { return 0.0; }
  return magnitude * length(groundDelta / magnitude);
}
`}var V=`
// A degree-two cell has two path summaries, ordered by its outgoing sides.
fn getPathSlot(cell: u32, side: u32, neighbours: u32) -> u32 {
  return cell * 2u + u32(side != firstTrailingBit(neighbours));
}
fn getStep(cell: u32, side: u32) -> vec3<u32> {
  let nextCell = neighbour(cell, side);
  let back = opposite(side);
  let distance = bitcast<u32>(stepLength(cell, side));
  if (nodeCells[nodeCellsOffset + nextCell] != MISSING) {
    return vec3<u32>(TERMINAL | arc(nextCell, back), 1u, distance);
  }
  let neighbours = adjacency[adjacencyOffset + nextCell];
  let onward = firstTrailingBit(neighbours & ~(1u << back));
  return vec3<u32>(getPathSlot(nextCell, onward, neighbours), 1u, distance);
}
`,H=`
fn loadPath(slot: u32) -> vec3<u32> {
  let base = pathsOffset + slot * RECORD_WORDS;
  return vec3<u32>(paths[base], paths[base + 1u], paths[base + 2u]);
}
fn appendPath(first: vec3<u32>, second: vec3<u32>) -> vec3<u32> {
  return vec3<u32>(second.x, first.y + second.y, bitcast<u32>(
    bitcast<f32>(first.z) + bitcast<f32>(second.z)
  ));
}
`,U=`
fn storePath(slot: u32, data: vec3<u32>) {
  let base = nextPathsOffset + slot * RECORD_WORDS;
  nextPaths[base] = data.x;
  nextPaths[base + 1u] = data.y;
  nextPaths[base + 2u] = data.z;
}
`,W=`
fn edgeRepresentatives(startArc: u32, endArc: u32) -> vec2<u32> {
  return vec2<u32>(
    nodeCells[nodeCellsOffset + arcCell(startArc)],
    nodeCells[nodeCellsOffset + arcCell(endArc)]
  );
}
`,G=`
fn isShortSpur(startArc: u32, endArc: u32, distance: f32) -> bool {
  if (!(distance < parameters[parametersOffset + 8u])) {
    return false;
  }
  let representatives = edgeRepresentatives(startArc, endArc);
  let startDegree = degrees[degreesOffset + representatives.x];
  let endDegree = degrees[degreesOffset + representatives.y];
  // A standalone segment is a component. A self-edge contributes two incidences.
  return (startDegree == 1u && endDegree > 1u) || (endDegree == 1u && startDegree > 1u);
}
`,K=8;function te(e,t){return{declarations:`override WIDTH: u32;\noverride HEIGHT: u32;${t?`
override PIXEL_SHIFT: f32;`:``}`,constants:{WIDTH:e.width,HEIGHT:e.height,...t?{PIXEL_SHIFT:e.pixelInterpretation===`area`?.5:0}:{}}}}function q(e,n,{grid:r,input:i,parameters:a,uint32Parameters:o,cellSizeMode:s},c){let u=L,d=r.width*r.height,f=(r,i=d)=>t(e,`${n}-${r}`,`uint32`,i),p=f(`thinning-converged`,1),m=f(`binary-mask`),h=f(`skeleton`),g=f(`adjacency`),_=f(`junction-mask`),v=f(`chain-mask`),y=f(`junction-labels`),b=f(`chain-labels`),x=f(`junctions-converged`,1),C=f(`chains-converged`,1),D=f(`junction-validity`),O=f(`chain-validity`),k=f(`chain-touches-node`),A=f(`node-cells`),j=f(`initially-incident`),M=f(`paths-first`,d*2*3),N=f(`paths-second`,d*2*3),P=f(`edge-candidates`,d*8*3),F=te(r,!1),I=te(r,s!==void 0&&s!==`uniform`),ee=`${F.declarations}
  ${R}
  ${z}`,G=`${I.declarations}
  ${R}
  ${z}
  ${B(s??`uniform`)}
  ${V}`,q={name:`parameters`,view:a,type:`f32`,access:`read`},J=[{name:`adjacency`,view:g,type:`u32`,access:`read`},{name:`nodeCells`,view:A,type:`u32`,access:`read`}],Y=[{name:`source`,view:i.storage.values,type:`u32`,access:`read`},{name:`masked`,view:m,type:`u32`,access:`read_write`}];i.validity&&Y.push({name:`validity`,view:i.validity,type:`u32`,access:`read`}),o&&Y.push({name:`uint32Parameters`,view:o,type:`u32`,access:`read`});let X=[w(e,{id:`${n}-mask`,operation:u,invocationCount:d,bindings:Y,body:`let value = source[sourceOffset + index];
  masked[maskedOffset + index] = u32(value != 0u
    ${i.validity?`&& validity[validityOffset + index] != 0u`:``}
    ${o?`&& value != uint32Parameters[uint32ParametersOffset]`:``});`}),...new E({id:`${n}-thinning`,grid:r,input:m,maximumIterations:c,output:{skeleton:h,status:{converged:p}}}).getCommandNodes(e),w(e,{id:`${n}-classify`,operation:u,invocationCount:d,declarations:ee,constants:F.constants,bindings:[{name:`skeleton`,view:h,type:`u32`,access:`read`},{name:`adjacency`,view:g,type:`u32`,access:`read_write`},{name:`junctionMask`,view:_,type:`u32`,access:`read_write`},{name:`chainMask`,view:v,type:`u32`,access:`read_write`}],body:`var neighbours = 0u;
  if (skeleton[skeletonOffset + index] != 0u) {
    for (var side = 0u; side < 8u; side++) {
      let nextCell = neighbour(index, side);
      if (nextCell != MISSING && skeleton[skeletonOffset + nextCell] != 0u) {
        neighbours |= 1u << side;
      }
    }
  }
  let degree = countOneBits(neighbours);
  adjacency[adjacencyOffset + index] = neighbours;
  junctionMask[junctionMaskOffset + index] = u32(degree >= 3u);
  chainMask[chainMaskOffset + index] = u32(degree == 2u);`})],Z=Math.ceil(r.width/K)*Math.ceil(r.height/K);for(let[t,i,a,o,s]of[[`junctions`,_,y,D,x],[`chains`,v,b,O,C]]){let c=`${n}-${t}`,d=l(e,()=>{new S({id:c,width:r.width,height:r.height,connectivity:8,input:{id:t,format:`uint32`,storage:{kind:`buffer`,values:i}},output:a,outputValidity:o,converged:s,maximumIterations:64}).addToGraph(e)});for(let e of d){let t=e.id.startsWith(`${c}-convergence-`)?1:Z;X.push({...e,workload:{operation:u,commandCount:1,maximumWorkgroupCount:t,maximumInvocationCount:t*K**2,...e.workload}})}}X.push(T(e,{id:`${n}-clear-chain-markers`,operation:u,view:k,type:`u32`,value:`0u`}),w(e,{id:`${n}-mark-open-chains`,operation:u,invocationCount:d,declarations:ee,constants:F.constants,bindings:[{name:`adjacency`,view:g,type:`u32`,access:`read`},{name:`chainLabels`,view:b,type:`u32`,access:`read`},{name:`touchesNode`,view:k,type:`atomic<u32>`,access:`read_write`}],body:`let label = chainLabels[chainLabelsOffset + index];
  if (label == 0u) { return; }
  let neighbours = adjacency[adjacencyOffset + index];
  for (var side = 0u; side < 8u; side++) {
    if (!hasSide(neighbours, side)) { continue; }
    let nextCell = neighbour(index, side);
    if (countOneBits(adjacency[adjacencyOffset + nextCell]) != 2u) {
      atomicOr(&touchesNode[touchesNodeOffset + label - 1u], 1u);
    }
  }`}),w(e,{id:`${n}-representatives`,operation:u,invocationCount:d,declarations:R,bindings:[{name:`skeleton`,view:h,type:`u32`,access:`read`},{name:`adjacency`,view:g,type:`u32`,access:`read`},{name:`junctionLabels`,view:y,type:`u32`,access:`read`},{name:`chainLabels`,view:b,type:`u32`,access:`read`},{name:`touchesNode`,view:k,type:`u32`,access:`read`},{name:`junctionsConverged`,view:x,type:`u32`,access:`read`},{name:`chainsConverged`,view:C,type:`u32`,access:`read`},{name:`nodeCells`,view:A,type:`u32`,access:`read_write`}],body:`var representative = MISSING;
  if (junctionsConverged[junctionsConvergedOffset] != 0u &&
      chainsConverged[chainsConvergedOffset] != 0u && skeleton[skeletonOffset + index] != 0u) {
    let degree = countOneBits(adjacency[adjacencyOffset + index]);
    if (degree <= 1u) {
      representative = index;
    } else if (degree >= 3u) {
      representative = junctionLabels[junctionLabelsOffset + index] - 1u;
    } else if (chainLabels[chainLabelsOffset + index] == index + 1u &&
               touchesNode[touchesNodeOffset + index] == 0u) {
      representative = index;
    }
  }
  nodeCells[nodeCellsOffset + index] = representative;`}),w(e,{id:`${n}-initialize-paths`,operation:u,invocationCount:d*2,declarations:`${G}\n${U}`,constants:I.constants,bindings:[...J,q,{name:`junctionsConverged`,view:x,type:`u32`,access:`read`},{name:`chainsConverged`,view:C,type:`u32`,access:`read`},{name:`nextPaths`,view:M,type:`u32`,access:`read_write`}],body:`let cell = index / 2u;
  let neighbours = adjacency[adjacencyOffset + cell];
  if (junctionsConverged[junctionsConvergedOffset] == 0u || chainsConverged[chainsConvergedOffset] == 0u ||
      countOneBits(neighbours) != 2u || nodeCells[nodeCellsOffset + cell] != MISSING) {
    storePath(index, vec3<u32>(MISSING, 0u, 0u));
    return;
  }
  let firstSide = firstTrailingBit(neighbours);
  let secondSide = firstTrailingBit(neighbours & ~(1u << firstSide));
  storePath(index, getStep(cell, select(firstSide, secondSide, index % 2u != 0u)));`}));let Q=M,$=N;for(let t=0;t<Math.ceil(Math.log2(d));t++)X.push(w(e,{id:`${n}-jump-${t}`,operation:u,invocationCount:d*2,declarations:`${R}\n${H}\n${U}`,bindings:[{name:`paths`,view:Q,type:`u32`,access:`read`},{name:`nextPaths`,view:$,type:`u32`,access:`read_write`}],body:`let first = loadPath(index);
  if (isTerminal(first.x)) {
    storePath(index, first);
  } else {
    storePath(index, appendPath(first, loadPath(first.x)));
  }`})),[Q,$]=[$,Q];return X.push(T(e,{id:`${n}-clear-initial-incidence`,operation:u,view:j,type:`u32`,value:`0u`}),w(e,{id:`${n}-trace-edges`,operation:u,invocationCount:d*8,declarations:`${G}\n${H}\n${W}`,constants:I.constants,bindings:[...J,q,{name:`paths`,view:Q,type:`u32`,access:`read`},{name:`edges`,view:P,type:`u32`,access:`read_write`},{name:`initiallyIncident`,view:j,type:`atomic<u32>`,access:`read_write`}],body:`let base = edgesOffset + index * RECORD_WORDS;
  edges[base] = MISSING;
  edges[base + 1u] = 0u;
  edges[base + 2u] = 0u;
  let cell = arcCell(index);
  let side = index % SIDE_COUNT;
  let representative = nodeCells[nodeCellsOffset + cell];
  if (representative == MISSING || !hasSide(adjacency[adjacencyOffset + cell], side)) { return; }
  let nextCell = neighbour(cell, side);
  if (nodeCells[nodeCellsOffset + nextCell] == representative) { return; }
  var traced = getStep(cell, side);
  if (!isTerminal(traced.x)) {
    traced = appendPath(traced, loadPath(traced.x));
  }
  let endArc = terminalArc(traced.x);
  if (traced.x != MISSING && isTerminal(traced.x) && index < endArc) {
    edges[base] = endArc;
    edges[base + 1u] = traced.y;
    edges[base + 2u] = traced.z;
    let representatives = edgeRepresentatives(index, endArc);
    atomicOr(&initiallyIncident[initiallyIncidentOffset + representatives.x], 1u);
    atomicOr(&initiallyIncident[initiallyIncidentOffset + representatives.y], 1u);
  }`})),{nodes:X,initiallyIncident:j,nodeCells:A,paths:Q,edges:P,thinningConverged:p,junctionsConverged:x,chainsConverged:C}}function J(e,n,r,{nodeCells:i,edges:a},o){let s=L,c=i.length,l=c*8,u=t(e,`${n}-degrees`,`uint32`,c),d=t(e,`${n}-prune-state`,`uint32`,3),f=o>0?C(e,{id:`${n}-prune-dispatch`,operation:s,shapes:[[c],[l]]}):void 0,p={name:`parameters`,view:r,type:`f32`,access:`read`},m={name:`nodeCells`,view:i,type:`u32`,access:`read`},h={name:`degrees`,view:u},g={name:`edges`,view:a,type:`u32`},_={name:`pruneState`,view:d,access:`read_write`},v=`${R}\n${W}`,y=[w(e,{id:`${n}-prune-reset`,operation:s,invocationCount:1,bindings:[{..._,type:`u32`},...f?[p,f.binding]:[]],body:`pruneState[pruneStateOffset] = 0u;
  pruneState[pruneStateOffset + 1u] = 0u;
  pruneState[pruneStateOffset + 2u] = 0u;
  ${f?`if (parameters[parametersOffset + 8u] > 0.0) {
    ${f.armWGSL}
  } else {
    ${f.disarmWGSL}
  }`:``}`})];function b(t,r){y.push(w(e,{id:`${n}-${t}-clear-degrees`,operation:s,invocationCount:c,...r?f?.getGate(0):{},bindings:[{...h,type:`u32`,access:`read_write`}],body:`degrees[degreesOffset + index] = 0u;`}),w(e,{id:`${n}-${t}-count-degrees`,operation:s,invocationCount:l,declarations:v,...r?f?.getGate(1):{},bindings:[m,{...g,access:`read`},{...h,type:`atomic<u32>`,access:`read_write`}],body:`let endArc = edges[edgesOffset + index * RECORD_WORDS];
  if (endArc == MISSING) { return; }
  let representatives = edgeRepresentatives(index, endArc);
  atomicAdd(&degrees[degreesOffset + representatives.x], 1u);
  atomicAdd(&degrees[degreesOffset + representatives.y], 1u);`}))}function x(t,r){y.push(w(e,{id:`${n}-${t}-spurs`,operation:s,invocationCount:l,...r?{}:f?.getGate(1),declarations:`${v}\n${G}`,bindings:[m,p,{...g,access:r?`read`:`read_write`},{...h,type:`u32`,access:`read`},{..._,type:`atomic<u32>`}],body:`let base = edgesOffset + index * RECORD_WORDS;
  let endArc = edges[base];
  if (endArc == MISSING || !isShortSpur(index, endArc, bitcast<f32>(edges[base + 2u]))) { return; }
  ${r?``:`edges[base] = MISSING;`}
  atomicOr(&pruneState[pruneStateOffset + ${r?`2u`:`0u`}], 1u);`}))}if(f)for(let t=0;t<o;t++){let r=`prune-${t}`;b(r,!0),x(r,!1),y.push(w(e,{id:`${n}-${r}-gate`,operation:s,invocationCount:1,bindings:[{..._,type:`u32`},f.binding],body:`if (dispatch[dispatchOffset] == 0u) { return; }
  pruneState[pruneStateOffset + 1u] += 1u;
  if (pruneState[pruneStateOffset] != 0u) {
    pruneState[pruneStateOffset] = 0u;
  } else {
    ${f.disarmWGSL}
  }`}))}return b(`final`,!1),x(`verify-prune`,!0),{nodes:y,degrees:u,pruneState:d}}function Y(e,n,{grid:r,parameters:i,output:a,cellSizeMode:o=`uniform`},s,{degrees:c,pruneState:l}){let u=L,{initiallyIncident:d,nodeCells:f,edges:p,paths:m}=s,h=f.length,g=h*8,_=a.nodes.positions.length,v=a.edges.endpoints.length,y=a.edges.vertices.length,b=(r,i)=>t(e,`${n}-${r}`,`uint32`,i),x=b(`node-flags`,h+1),S=b(`node-offsets`,h+1),C=b(`edge-flags`,g+1),T=b(`edge-offsets`,g+1),E=b(`vertex-sizes`,g+1),O=b(`vertex-offsets`,g+1),k=b(`first-unpublished-arc`,1),A=b(`topology-converged`,1),j=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),M=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),N=`override CELL_COUNT: u32;`,P=`override ARC_COUNT: u32;`,F=`override NODE_CAPACITY: u32;`,I=`${R}\n${W}`,z=`${R}
override WIDTH: u32;
override PIXEL_SHIFT: f32;
${ee}`,B={WIDTH:r.width,PIXEL_SHIFT:r.pixelInterpretation===`area`?.5:0},{status:V}=a.nodes,{status:U}=a.edges,{status:G}=a;return[w(e,{id:`${n}-count-nodes`,operation:u,invocationCount:h+1,declarations:N,constants:{CELL_COUNT:h},bindings:[j(`initiallyIncident`,d),j(`nodeCells`,f),j(`degrees`,c),M(`nodeFlags`,x)],body:`nodeFlags[nodeFlagsOffset + index] = 0u;
  if (index == CELL_COUNT) { return; }
  if (nodeCells[nodeCellsOffset + index] == index &&
      (degrees[degreesOffset + index] != 0u || initiallyIncident[initiallyIncidentOffset + index] == 0u)) {
    nodeFlags[nodeFlagsOffset + index] = 1u;
  }`}),w(e,{id:`${n}-count-edges`,operation:u,invocationCount:g+1,declarations:`${P}\n${R}`,constants:{ARC_COUNT:g},bindings:[j(`edges`,p),M(`edgeFlags`,C),M(`vertexSizes`,E)],body:`var live = 0u;
  var size = 0u;
  if (index < ARC_COUNT) {
    let base = edgesOffset + index * RECORD_WORDS;
    if (edges[base] != MISSING) {
      live = 1u;
      size = edges[base + 1u] + 1u;
    }
  }
  edgeFlags[edgeFlagsOffset + index] = live;
  vertexSizes[vertexSizesOffset + index] = size;`}),...new D({id:`${n}-scan-nodes`,input:x,output:S}).getCommandNodes(e),...new D({id:`${n}-scan-edges`,input:C,output:T}).getCommandNodes(e),...new D({id:`${n}-scan-vertices`,input:E,output:O}).getCommandNodes(e),w(e,{id:`${n}-reset-publication`,operation:u,invocationCount:1,declarations:P,constants:{ARC_COUNT:g},bindings:[M(`boundary`,k)],body:`boundary[boundaryOffset] = ARC_COUNT;`}),w(e,{id:`${n}-find-publication-boundary`,operation:u,invocationCount:g,declarations:`${I}\n${F}
override EDGE_CAPACITY: u32;
override VERTEX_CAPACITY: u32;`,constants:{NODE_CAPACITY:_,EDGE_CAPACITY:v,VERTEX_CAPACITY:y},bindings:[j(`edges`,p),j(`nodeCells`,f),j(`nodeOffsets`,S),j(`edgeOffsets`,T),j(`vertexOffsets`,O),M(`boundary`,k,`atomic<u32>`)],body:`let base = edgesOffset + index * RECORD_WORDS;
  let endArc = edges[base];
  if (endArc == MISSING) { return; }
  let nodes = edgeRepresentatives(index, endArc);
  if (nodeOffsets[nodeOffsetsOffset + nodes.x] >= NODE_CAPACITY ||
      nodeOffsets[nodeOffsetsOffset + nodes.y] >= NODE_CAPACITY ||
      edgeOffsets[edgeOffsetsOffset + index] >= EDGE_CAPACITY ||
      vertexOffsets[vertexOffsetsOffset + index + 1u] > VERTEX_CAPACITY) {
    atomicMin(&boundary[boundaryOffset], index);
  }`}),w(e,{id:`${n}-publish-nodes`,operation:u,invocationCount:h,declarations:`${z}\n${F}`,constants:{...B,NODE_CAPACITY:_},bindings:[j(`nodeFlags`,x),j(`nodeOffsets`,S),j(`parameters`,i,`f32`),M(`positions`,a.nodes.positions,`f32`)],body:`let row = nodeOffsets[nodeOffsetsOffset + index];
  if (nodeFlags[nodeFlagsOffset + index] == 0u || row >= NODE_CAPACITY) { return; }
  let point = cellCentre(index);
  positions[positionsOffset + 2u * row] = point.x;
  positions[positionsOffset + 2u * row + 1u] = point.y;`}),w(e,{id:`${n}-publish-edges`,operation:u,invocationCount:g,declarations:I,bindings:[j(`edges`,p),j(`nodeCells`,f),j(`nodeOffsets`,S),j(`edgeOffsets`,T),j(`boundary`,k),M(`endpoints`,a.edges.endpoints),M(`lengths`,a.edges.lengths,`f32`),M(`sourceFeatureRows`,a.edges.sourceFeatureRows)],body:`if (index >= boundary[boundaryOffset]) { return; }
  let base = edgesOffset + index * RECORD_WORDS;
  let endArc = edges[base];
  if (endArc == MISSING) { return; }
  let row = edgeOffsets[edgeOffsetsOffset + index];
  let nodes = edgeRepresentatives(index, endArc);
  endpoints[endpointsOffset + 2u * row] = nodeOffsets[nodeOffsetsOffset + nodes.x];
  endpoints[endpointsOffset + 2u * row + 1u] = nodeOffsets[nodeOffsetsOffset + nodes.y];
  lengths[lengthsOffset + row] = bitcast<f32>(edges[base + 2u]);
  sourceFeatureRows[sourceFeatureRowsOffset + row] = arcCell(index);`}),w(e,{id:`${n}-publish-polyline-ends`,operation:u,invocationCount:g+1,declarations:`${z}
fn writeVertex(row: u32, cell: u32) {
  let point = cellCentre(cell);
  vertices[verticesOffset + 2u * row] = point.x;
  vertices[verticesOffset + 2u * row + 1u] = point.y;
}`,constants:B,bindings:[j(`edges`,p),j(`edgeOffsets`,T),j(`vertexOffsets`,O),j(`boundary`,k),j(`parameters`,i,`f32`),M(`polylineOffsets`,a.edges.polylineOffsets),M(`vertices`,a.edges.vertices,`f32`),M(`endAttachmentCells`,a.edges.endAttachmentCells)],body:`let stop = boundary[boundaryOffset];
  if (index > stop) { return; }
  let first = vertexOffsets[vertexOffsetsOffset + index];
  let row = edgeOffsets[edgeOffsetsOffset + index];
  if (index == stop) {
    polylineOffsets[polylineOffsetsOffset + row] = first;
    return;
  }
  let base = edgesOffset + index * RECORD_WORDS;
  let endArc = edges[base];
  if (endArc == MISSING) { return; }
  polylineOffsets[polylineOffsetsOffset + row] = first;
  writeVertex(first, arcCell(index));
  let endCell = arcCell(endArc);
  writeVertex(first + edges[base + 1u], endCell);
  endAttachmentCells[endAttachmentCellsOffset + row] = endCell;`}),w(e,{id:`${n}-publish-polyline-interiors`,operation:u,invocationCount:h,declarations:`${z}\n${H}`,constants:B,bindings:[j(`paths`,m),j(`edges`,p),j(`boundary`,k),j(`vertexOffsets`,O),j(`parameters`,i,`f32`),M(`vertices`,a.edges.vertices,`f32`)],body:`let first = loadPath(index * 2u);
  let second = loadPath(index * 2u + 1u);
  if (first.x == MISSING || second.x == MISSING || !isTerminal(first.x) || !isTerminal(second.x)) { return; }
  let startArc = terminalArc(min(first.x, second.x));
  let endArc = terminalArc(max(first.x, second.x));
  if (startArc >= boundary[boundaryOffset] || edges[edgesOffset + startArc * RECORD_WORDS] != endArc) { return; }
  let stepsFromStart = select(second.y, first.y, first.x < second.x);
  let row = vertexOffsets[vertexOffsetsOffset + startArc] + stepsFromStart;
  let point = cellCentre(index);
  vertices[verticesOffset + 2u * row] = point.x;
  vertices[verticesOffset + 2u * row + 1u] = point.y;`}),w(e,{id:`${n}-publish-node-status`,operation:u,invocationCount:1,declarations:`${N}\n${F}`,constants:{CELL_COUNT:h,NODE_CAPACITY:_},bindings:[j(`nodeOffsets`,S),M(`count`,V.count),M(`requiredCount`,V.requiredCount),M(`overflow`,V.overflow)],body:`let total = nodeOffsets[nodeOffsetsOffset + CELL_COUNT];
  count[countOffset] = min(total, NODE_CAPACITY);
  requiredCount[requiredCountOffset] = total;
  overflow[overflowOffset] = u32(total > NODE_CAPACITY);`}),w(e,{id:`${n}-publish-edge-status`,operation:u,invocationCount:1,declarations:P,constants:{ARC_COUNT:g},bindings:[j(`edgeOffsets`,T),j(`vertexOffsets`,O),j(`boundary`,k),M(`count`,U.count),M(`requiredCount`,U.requiredCount),M(`overflow`,U.overflow),M(`vertexCount`,U.vertexCount),M(`requiredVertexCount`,U.requiredVertexCount)],body:`let stop = boundary[boundaryOffset];
  count[countOffset] = edgeOffsets[edgeOffsetsOffset + stop];
  requiredCount[requiredCountOffset] = edgeOffsets[edgeOffsetsOffset + ARC_COUNT];
  overflow[overflowOffset] = u32(stop < ARC_COUNT);
  vertexCount[vertexCountOffset] = vertexOffsets[vertexOffsetsOffset + stop];
  requiredVertexCount[requiredVertexCountOffset] = vertexOffsets[vertexOffsetsOffset + ARC_COUNT];`}),w(e,{id:`${n}-topology-status`,operation:u,invocationCount:1,bindings:[j(`thinningConverged`,s.thinningConverged),j(`junctionsConverged`,s.junctionsConverged),j(`chainsConverged`,s.chainsConverged),M(`topologyConverged`,A),M(`approximation`,G.approximation)],body:`topologyConverged[topologyConvergedOffset] = thinningConverged[thinningConvergedOffset]
    & junctionsConverged[junctionsConvergedOffset] & chainsConverged[chainsConvergedOffset];
  approximation[approximationOffset] = ${o===`uniform`?`0u`:`1u`};`}),w(e,{id:`${n}-publish-network-status`,operation:u,invocationCount:1,declarations:`${N}\n${P}\n${F}`,constants:{CELL_COUNT:h,ARC_COUNT:g,NODE_CAPACITY:_},bindings:[j(`topologyConverged`,A),j(`pruneState`,l),j(`boundary`,k),j(`nodeOffsets`,S),M(`complete`,G.complete),M(`converged`,G.converged),M(`iterationLimitReached`,G.iterationLimitReached),M(`iterationCount`,G.iterationCount)],body:`let stable = topologyConverged[topologyConvergedOffset] != 0u && pruneState[pruneStateOffset + 2u] == 0u;
  converged[convergedOffset] = u32(stable);
  iterationLimitReached[iterationLimitReachedOffset] = u32(!stable);
  iterationCount[iterationCountOffset] = pruneState[pruneStateOffset + 1u];
  complete[completeOffset] = u32(stable && boundary[boundaryOffset] == ARC_COUNT &&
    nodeOffsets[nodeOffsetsOffset + CELL_COUNT] <= NODE_CAPACITY);`})]}var X=262144,Z=1024,Q=64,$=8,ne=[`count`,`requiredCount`,`overflow`],re=[...ne,`vertexCount`,`requiredVertexCount`],ie=[`complete`,`approximation`,`converged`,`iterationCount`,`iterationLimitReached`];function ae(e){return{"output.nodes.positions":e.nodes.positions,"output.nodes.status.count":e.nodes.status.count,"output.nodes.status.requiredCount":e.nodes.status.requiredCount,"output.nodes.status.overflow":e.nodes.status.overflow,"output.edges.endpoints":e.edges.endpoints,"output.edges.polylineOffsets":e.edges.polylineOffsets,"output.edges.vertices":e.edges.vertices,"output.edges.lengths":e.edges.lengths,"output.edges.sourceFeatureRows":e.edges.sourceFeatureRows,"output.edges.endAttachmentCells":e.edges.endAttachmentCells,"output.edges.status.count":e.edges.status.count,"output.edges.status.requiredCount":e.edges.status.requiredCount,"output.edges.status.overflow":e.edges.status.overflow,"output.edges.status.vertexCount":e.edges.status.vertexCount,"output.edges.status.requiredVertexCount":e.edges.status.requiredVertexCount,"output.status.complete":e.status.complete,"output.status.approximation":e.status.approximation,"output.status.converged":e.status.converged,"output.status.iterationCount":e.status.iterationCount,"output.status.iterationLimitReached":e.status.iterationLimitReached}}var oe=[[`output.edges.endpoints`,`output.edges.lengths`,`output.edges.sourceFeatureRows`],[`output.edges.polylineOffsets`,`output.edges.vertices`,`output.edges.endAttachmentCells`],[`output.nodes.status.count`,`output.nodes.status.requiredCount`,`output.nodes.status.overflow`],[`output.edges.status.count`,`output.edges.status.requiredCount`,`output.edges.status.overflow`,`output.edges.status.vertexCount`,`output.edges.status.requiredVertexCount`],[`output.status.complete`,`output.status.converged`,`output.status.iterationCount`,`output.status.iterationLimitReached`]],se=class{id;estimatedCommandNodeCount;props;cellCount;maximumIterations;maximumThinningIterations;constructor(t){let a=n(t,[`id`,`grid`,`input`,`parameters`,`uint32Parameters`,`cellSizeMode`,`spatialContext`,`localOrigin`,`maximumIterations`,`maximumThinningIterations`,`output`]),l=a.id??`raster-skeleton-network`;this.id=l,e(l,a.grid!=null,`grid must be a raster metadata object`);let p=n(a.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`]);e(l,Array.isArray(p.affine),`grid.affine must contain six finite values`);let h=m(p);e(l,a.input!=null,`input must be a buffer-backed uint32 raster band`);let g=a.cellSizeMode??`uniform`,_=n(a.input,[`id`,`format`,`storage`,`noDataValue`,`validity`,`scale`,`offset`]);e(l,_.format===`uint32`&&_.storage?.kind===`buffer`,`input must be a buffer-backed uint32 raster band`),e(l,(_.scale??1)===1&&(_.offset??0)===0,`input.scale and input.offset must be 1 and 0 for a binary raster band`),_.noDataValue!==void 0&&(c(l,`input.noDataValue`,_.noDataValue,0),e(l,a.uint32Parameters!==void 0,`uint32Parameters must contain the per-frame sentinel when input.noDataValue is declared`));let v={..._,storage:n(_.storage,[`kind`,`values`])};e(l,a.output!=null,`output must contain nodes, edges and status`);let y=n(a.output,[`nodes`,`edges`,`status`]);e(l,y.nodes!=null,`output.nodes must contain positions and status`),e(l,y.edges!=null,`output.edges must contain endpoints, polylineOffsets, vertices, lengths, sourceFeatureRows, endAttachmentCells and status`);let b=n(y.nodes,[`positions`,`status`]),x=n(y.edges,[`endpoints`,`polylineOffsets`,`vertices`,`lengths`,`sourceFeatureRows`,`endAttachmentCells`,`status`]);for(let[t,n]of[[`output.nodes.status`,b.status],[`output.edges.status`,x.status],[`output.status`,y.status]])e(l,typeof n==`object`&&!!n,`${t} must be a status record`);let S={nodes:{...b,status:r(l,b.status,ne,`output.nodes.status`)},edges:{...x,status:r(l,x.status,re,`output.edges.status`)},status:r(l,y.status,ie)},{parameters:C,uint32Parameters:w}=a,T=ae(S),E={"input.storage.values":v.storage.values,"input.validity":v.validity,parameters:C,uint32Parameters:w},D={"output.nodes.positions":`float32x2`,"output.edges.endpoints":`uint32x2`,"output.edges.vertices":`float32x2`,"output.edges.lengths":`float32`,parameters:`float32`};for(let[e,t]of Object.entries({...E,...T}))(e!==`input.validity`&&e!==`uint32Parameters`||t!==void 0)&&u(t,[D[e]??`uint32`],{id:l,contributor:`GPURasterSkeletonNetwork`},e);c(l,`grid.width`,h.width,1,X),c(l,`grid.height`,h.height,1,X);let O=h.width*h.height;s(l,`grid cells`,O,X),N(l,{grid:h,cellSizeMode:g,spatialContext:a.spatialContext,localOrigin:a.localOrigin}),o(l,`input.storage.values`,v.storage.values,O),v.validity&&o(l,`input.validity`,v.validity,O),o(l,`parameters`,C,10),w&&o(l,`uint32Parameters`,w,1),o(l,`output.edges.lengths`,x.lengths,x.endpoints.length),o(l,`output.edges.sourceFeatureRows`,x.sourceFeatureRows,x.endpoints.length),o(l,`output.edges.endAttachmentCells`,x.endAttachmentCells,x.endpoints.length),o(l,`output.edges.polylineOffsets`,x.polylineOffsets,x.endpoints.length+1);for(let[e,t]of Object.entries(T))e.includes(`.status.`)&&o(l,e,t,1);f(l,T,E),i(l,T,{separateDispatches:!0});for(let e of oe)i(l,Object.fromEntries(e.map(e=>[e,T[e]])),{strictAlignedBindings:!0});this.maximumIterations=a.maximumIterations??$,this.maximumThinningIterations=a.maximumThinningIterations??Q,c(l,`maximumIterations`,this.maximumIterations,0,64),c(l,`maximumThinningIterations`,this.maximumThinningIterations,1,Z),this.cellCount=O,this.estimatedCommandNodeCount=604+3*(this.maximumThinningIterations+1)+Math.ceil(Math.log2(O))+4*this.maximumIterations,d(l,this.estimatedCommandNodeCount),this.props={grid:h,cellSizeMode:g,parameters:C,uint32Parameters:w,input:v,output:S}}getCommandNodes(t){let{id:n,props:r,cellCount:i}=this,o=[r.input.storage.values,r.input.validity,r.parameters,r.uint32Parameters,...Object.values(ae(r.output))];a(n,t,o),e(n,t.device.type===`webgpu`,`graph.device must be WebGPU`),e(n,t.device.limits.maxStorageBuffersPerShaderStage>=8,`graph.device maxStorageBuffersPerShaderStage must be at least 8`),h(t,n,o,{"directed edge candidates":i*8*3*4,"degree-two path summaries":i*2*3*4,"edge scan":(i*8+1)*4,"cell planes":(i+1)*4,"dispatch and status":64});let s=q(t,n,r,this.maximumThinningIterations),c=J(t,n,r.parameters,s,this.maximumIterations);return[...s.nodes,...c.nodes,...Y(t,n,r,s,c)]}};export{B as a,R as i,X as n,M as o,Z as r,N as s,se as t};