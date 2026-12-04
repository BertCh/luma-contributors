import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{l as t}from"./raster-grid-004g_EJ0.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{D as i,I as a,M as o,N as s,_ as c,j as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as f}from"./raster-band-utils-CSuUYOxG.js";import{b as p}from"./spatial-context-DmS4L1rK.js";import{r as m}from"./raster-storage-preflight-7PdhsIKy.js";import{t as h}from"./gpu-bvh-Wy3tTKzy.js";import{n as g,t as _}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as v}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as b}from"./polygon-rasterization-parameters-CjfCVhIk.js";import{t as x}from"./signed-distance-field-affine-wgsl-BYCbfdYG.js";import{n as S}from"./define-run-CmSjKmXo.js";import{I as C,c as w,d as T}from"./pointer-overlay-BrluZLp7.js";import{oc as E}from"./entry-preview-BpX85BBF.js";import{r as D,t as O}from"./bands-B1XJ904f.js";var k=2**22,A=2**16,j=2**60,M=2**-126;function N(t,n,r=new Float32Array(8)){let i=`signed-distance-field`;f(i,r,8);let{parameterValues:a}=P(i,n,t),o=t.maximumDistance??1/0,s=typeof o==`number`?Math.fround(o):NaN;return e(i,o===1/0||o===0||s>=M&&Number.isFinite(s),`maximumDistance must be zero, a positive normal float32, or Infinity`),a[7]=s,r.set(a),r}function P(n,r,i){e(n,(i.cellSizeMode??`uniform`)===`uniform`,`cellSizeMode must be uniform`);let a=t(n,{grid:r,cellSizeMode:`uniform`,localOrigin:i.localOrigin});c(n,`grid cells`,a.cellCount,1,k);let[o,s,l,u,d,f]=a.parameterValues;e(n,a.parameterValues.subarray(0,6).every(e=>e===0||Math.abs(e)>=M),`grid.affine relative to localOrigin must use normal float32 coefficients or zero`);let p=r.pixelInterpretation===`area`?.5:0;for(let t of[p,r.width-1+p])for(let i of[p,r.height-1+p])e(n,Math.abs(F(o,t*l,i*u))<=j&&Math.abs(F(s,t*d,i*f))<=j,`grid sample coordinates relative to localOrigin must be within ±${j}`);return a}function F(e,t,n){let[r,i,a]=[e,t,n].sort((e,t)=>Math.abs(t)-Math.abs(e));return r+i+a}function I(t,n){let i=`output.status supports only complete`;return e(t,typeof n==`object`&&!!n,i),o(t,n,[`complete`],()=>i),r(n,[`complete`])}var L=`GPUSignedDistanceField`,R=`
const COORDINATE_LIMIT: f32 = ${j}.0;
const UNBOUNDED_DISTANCE: f32 = 4.0 * COORDINATE_LIMIT;
fn isSupportedCoordinate(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude == 0u ||
    (magnitude >= 0x00800000u && magnitude <= bitcast<u32>(COORDINATE_LIMIT));
}
fn isSupportedPosition(words: vec2u) -> bool {
  return isSupportedCoordinate(words.x) && isSupportedCoordinate(words.y);
}`,z=`
fn getVertexBits(vertex: u32) -> vec2u {
  let offset = positionsOffset + vertex * 2u;
  return vec2u(positions[offset], positions[offset + 1u]);
}
fn getVertex(vertex: u32) -> vec2f {
  return bitcast<vec2f>(getVertexBits(vertex));
}`,B=`
const INPUT_INVALID: u32 = 0u;
const SAMPLE_UNRESOLVED: u32 = 1u;
`,V=`
${R}
${g}
${_}
${v}
${z}
${x}
override LEAF_CAPACITY: u32;
override VERTEX_COUNT: u32;
const ROOT: u32 = 1u;
const MAXIMUM_TREE_DEPTH: u32 = ${1+Math.log2(A)}u;
struct EdgeBounds {
  minimum: vec2f,
  maximum: vec2f,
}
struct Sample {
  distance: f32,
  valid: bool,
}
struct Parity {
  inside: bool,
  valid: bool,
}

fn getEdgeBounds(node: u32) -> EdgeBounds {
  let offset = 2u * (node - 1u);
  return EdgeBounds(
    vec2f(nodeMinima[nodeMinimaOffset + offset], nodeMinima[nodeMinimaOffset + offset + 1u]),
    vec2f(nodeMaxima[nodeMaximaOffset + offset], nodeMaxima[nodeMaximaOffset + offset + 1u])
  );
}

fn getNextVertex(vertex: u32) -> u32 {
  return edgeLinks[edgeLinksOffset + 2u * vertex];
}
fn getRingStart(vertex: u32) -> u32 {
  return edgeLinks[edgeLinksOffset + 2u * vertex + 1u];
}

// Infinity-norm distance to the box is a lower bound on Euclidean distance to an edge.
fn getDistanceLowerBound(point: vec2f, bounds: EdgeBounds) -> f32 {
  if (any(bounds.minimum > bounds.maximum)) { return 2.0 * UNBOUNDED_DISTANCE; }
  let gap = max(bounds.minimum - point, point - bounds.maximum);
  return max(gap.x, gap.y);
}

fn getSegmentDistance(point: vec2f, start: vec2f, end: vec2f) -> f32 {
  let direction = getPlanarDistanceVector(end, start);
  let fromStart = getPlanarDistanceVector(point, start);
  if (dotPlanarDistanceVectors(fromStart, direction).significand <= 0.0) {
    return convertPlanarDistanceValue(getPlanarDistanceVectorLength(fromStart));
  }
  let fromEnd = getPlanarDistanceVector(point, end);
  if (dotPlanarDistanceVectors(fromEnd, direction).significand >= 0.0) {
    return convertPlanarDistanceValue(getPlanarDistanceVectorLength(fromEnd));
  }

  let first = multiplyPlanarDistanceValues(fromStart.x, direction.y);
  let second = multiplyPlanarDistanceValues(fromStart.y, direction.x);
  var cross = addPlanarDistanceValues(first, negatePlanarDistanceValue(second));
  // The error is on the scale of the products before subtraction. Recover the exact
  // determinant when like-signed terms lose at least three exponent steps to cancellation.
  let cancellation = first.significand != 0.0 && second.significand != 0.0 &&
    (first.significand > 0.0) == (second.significand > 0.0) &&
    cross.exponent < max(first.exponent, second.exponent) - 2;
  if (cancellation || cross.significand == 0.0) {
    let determinant = orientExactDeterminant(start, end, point);
    if (!isFiniteBits(determinant)) { return 0.0; }
    cross = getPlanarDistanceValue(determinant, 0);
  }
  let directionLength = getPlanarDistanceVectorLength(direction);
  let distance = getPlanarDistanceValue(abs(cross.significand) / directionLength.significand,
    cross.exponent - directionLength.exponent);
  return convertPlanarDistanceValue(distance);
}

fn getDistanceMagnitude(point: vec2f, maximumDistance: f32) -> Sample {
  var nearest = maximumDistance;
  var upperBound = nearest;
  var uncertified = false;
  // At most one deferred sibling per level, plus the active node.
  var stack: array<u32, MAXIMUM_TREE_DEPTH>;
  stack[0] = ROOT;
  var pending = 1u;
  let nodeCount = 2u * LEAF_CAPACITY - 1u;
  for (var visited = 0u; visited < nodeCount && pending > 0u; visited++) {
    pending--;
    let node = stack[pending];
    let bounds = getEdgeBounds(node);
    if (getDistanceLowerBound(point, bounds) > upperBound) { continue; }
    if (node < LEAF_CAPACITY) {
      let left = 2u * node;
      let right = left + 1u;
      let leftFirst = getDistanceLowerBound(point, getEdgeBounds(left)) <=
        getDistanceLowerBound(point, getEdgeBounds(right));
      stack[pending] = select(left, right, leftFirst);
      stack[pending + 1u] = select(right, left, leftFirst);
      pending += 2u;
      continue;
    }
    let vertex = node - LEAF_CAPACITY;
    let start = getVertex(vertex);
    let end = getVertex(getNextVertex(vertex));
    if (all(point >= bounds.minimum) && all(point <= bounds.maximum) &&
        orientSign(start, end, point) == 0) {
      return Sample(0.0, true);
    }
    let distance = getSegmentDistance(point, start, end);
    if (distance == 0.0) {
      // The certified boundary case returned above.
      uncertified = true;
    } else if (distance < nearest) {
      nearest = distance;
      let scale = max(max(abs(point), abs(start)), abs(end));
      let slack = max(scale.x, scale.y) * 0.000003814697265625;
      upperBound = min(upperBound, nearest + slack);
    }
  }
  return Sample(nearest, pending == 0u && !uncertified);
}

// The public GPUBVH stores a complete binary tree with contiguous, source-order leaves.
fn skipSubtree(node: u32) -> u32 {
  let sibling = (node >> countTrailingZeros(~node)) + 1u;
  return select(sibling, 0u, sibling == ROOT);
}

fn getRightSubtreeParity(node: u32, ordinate: f32) -> bool {
  let levelWidth = 1u << (31u - countLeadingZeros(node));
  let leafSpan = LEAF_CAPACITY / levelWidth;
  let first = (node - levelWidth) * leafSpan;
  let last = min(first + leafSpan, VERTEX_COUNT) - 1u;
  let firstRingStart = getRingStart(first);
  let lastRingStart = getRingStart(last);
  let afterLast = getNextVertex(last);
  if (first == firstRingStart && afterLast == lastRingStart) { return false; }
  // To the right of the point, the ray crosses an edge iff its endpoints straddle the row.
  // Interior vertices cancel in pairs, so only the two partial chains can toggle parity.
  var parity = (getVertex(first).y > ordinate) != (getVertex(afterLast).y > ordinate);
  if (firstRingStart != lastRingStart) {
    parity = parity != ((getVertex(firstRingStart).y > ordinate) !=
      (getVertex(lastRingStart).y > ordinate));
  }
  return parity;
}

fn getParity(point: vec2f) -> Parity {
  var inside = false;
  var node = ROOT;
  let nodeCount = 2u * LEAF_CAPACITY - 1u;
  for (var visited = 0u; visited < nodeCount && node != 0u; visited++) {
    let bounds = getEdgeBounds(node);
    let afterSubtree = skipSubtree(node);
    let mayCross = point.y >= bounds.minimum.y && point.y < bounds.maximum.y &&
      point.x <= bounds.maximum.x && bounds.minimum.x <= bounds.maximum.x;
    if (mayCross) {
      if (point.x < bounds.minimum.x) {
        inside = inside != getRightSubtreeParity(node, point.y);
      } else if (node < LEAF_CAPACITY) {
        node *= 2u;
        continue;
      } else {
        let vertex = node - LEAF_CAPACITY;
        let start = getVertex(vertex);
        let end = getVertex(getNextVertex(vertex));
        let orientation = orientSign(start, end, point);
        if (orientation == 2) { return Parity(false, false); }
        if ((end.y > start.y && orientation > 0) || (end.y < start.y && orientation < 0)) {
          inside = !inside;
        }
      }
    }
    node = afterSubtree;
  }
  return Parity(inside, node == 0u);
}

fn getSignedDistance(point: vec2f, maximumDistance: f32) -> Sample {
  let magnitude = getDistanceMagnitude(point, maximumDistance);
  if (!magnitude.valid || magnitude.distance == 0.0) { return magnitude; }
  let parity = getParity(point);
  return Sample(select(magnitude.distance, -magnitude.distance, parity.inside), parity.valid);
}`;function H(e,t){let{id:r,width:i,height:a,cellCount:o,pixelShift:s,leafCapacity:c,positions:l,ringOffsets:u,parameters:d,output:f}=t,p=l.length,m=u.length-1,_={WIDTH:i,PIXEL_SHIFT:s},v=n(e,`${r}-frame-state`,`uint32`,2),S=t=>y(e,{...t,operation:L}),C={name:`parameters`,view:d,type:`u32`,access:`read`},w={name:`ringOffsets`,view:u,type:`u32`,access:`read`},T={name:`positions`,view:l,type:`u32`,access:`read`},E={name:`frameState`,view:v,type:`atomic<u32>`,access:`read_write`},D=[{name:`distances`,view:f.distances,type:`f32`,access:`read_write`},{name:`validity`,view:f.validity,type:`u32`,access:`read_write`}],O=`var missingBits = 0x7fc00000u;
  distances[distancesOffset + index] = bitcast<f32>(missingBits);
  validity[validityOffset + index] = 0u;`,k=[S({id:`${r}-init`,variant:`initialize`,bindings:[C,w,{name:`frameState`,view:v,type:`u32`,access:`read_write`}],invocationCount:1,constants:{..._,HEIGHT:a},declarations:`override HEIGHT: u32;
${B}
${R}
${g}
${x}`,body:`let band = parameters[parametersOffset + 7u];
  let gridValid = hasInvertiblePackedAxes() &&
    isSupportedPosition(getSamplePositionBits(0u, 0u)) &&
    isSupportedPosition(getSamplePositionBits(WIDTH - 1u, 0u)) &&
    isSupportedPosition(getSamplePositionBits(0u, HEIGHT - 1u)) &&
    isSupportedPosition(getSamplePositionBits(WIDTH - 1u, HEIGHT - 1u));
  // Validate raw words before a floating-point operation can flush a subnormal.
  let bandValid = (band & 0x7fffffffu) == 0u || (band >= 0x00800000u && band <= 0x7f800000u);
  let offsetsValid = ringOffsets[ringOffsetsOffset] == 0u &&
    ringOffsets[ringOffsetsOffset + ${m}u] == ${p}u;
  frameState[frameStateOffset + INPUT_INVALID] = select(1u, 0u, gridValid && bandValid && offsetsValid);
  frameState[frameStateOffset + SAMPLE_UNRESOLVED] = 0u;`})];if(p===0)k.push(S({id:`${r}-empty`,variant:`empty`,bindings:D,invocationCount:o,body:O}));else{let t=n(e,`${r}-edge-links`,`uint32x2`,p),i=n(e,`${r}-edge-minima`,`float32x2`,p),a=n(e,`${r}-edge-maxima`,`float32x2`,p);k.push(S({id:`${r}-edge-bounds`,variant:`edge-bounds`,bindings:[T,w,E,{name:`edgeLinks`,view:t,type:`u32`,access:`read_write`},{name:`minima`,view:i,type:`f32`,access:`read_write`},{name:`maxima`,view:a,type:`f32`,access:`read_write`}],invocationCount:p,declarations:`${B}
${R}
${z}
${b(`getRing`,`ringOffsets`,m)}`,body:`// Check each offset pair once, independently of the vertex-to-ring search.
  if (index < ${m}u) {
    let first = ringOffsets[ringOffsetsOffset + index];
    let limit = ringOffsets[ringOffsetsOffset + index + 1u];
    if (first > limit || limit > ${p}u || limit - first < 3u) {
      atomicStore(&frameState[frameStateOffset + INPUT_INVALID], 1u);
    }
  }
  var next = index;
  var ringStart = index;
  let ring = getRing(index);
  if (ring != 0xffffffffu) {
    let first = ringOffsets[ringOffsetsOffset + ring];
    let limit = ringOffsets[ringOffsetsOffset + ring + 1u];
    if (first <= index && index < limit && limit <= ${p}u) {
      next = select(index + 1u, first, index + 1u == limit);
      ringStart = first;
    }
  }
  let startBits = getVertexBits(index);
  let endBits = getVertexBits(next);
  var minimum = vec2f(COORDINATE_LIMIT);
  var maximum = -minimum;
  if (isSupportedPosition(startBits) && isSupportedPosition(endBits)) {
    let start = bitcast<vec2f>(startBits);
    let end = bitcast<vec2f>(endBits);
    minimum = min(start, end);
    maximum = max(start, end);
  } else {
    atomicStore(&frameState[frameStateOffset + INPUT_INVALID], 1u);
  }
  let element = index * 2u;
  minima[minimaOffset + element] = minimum.x;
  minima[minimaOffset + element + 1u] = minimum.y;
  maxima[maximaOffset + element] = maximum.x;
  maxima[maximaOffset + element + 1u] = maximum.y;
  edgeLinks[edgeLinksOffset + element] = next;
  edgeLinks[edgeLinksOffset + element + 1u] = ringStart;`}));let s=2*c-1,l=new h({id:`${r}-bvh`,minima:i,maxima:a,leafCapacity:c,nodeMinima:n(e,`${r}-node-minima`,`float32x2`,s),nodeMaxima:n(e,`${r}-node-maxima`,`float32x2`,s),nodeChildren:n(e,`${r}-node-children`,`uint32x2`,s),leafIds:n(e,`${r}-leaf-ids`,`uint32`,c),count:n(e,`${r}-bvh-count`,`uint32`,1),overflow:n(e,`${r}-bvh-overflow`,`uint32`,1)});k.push(...l.getCommandNodes(e)),k.push(S({id:`${r}-sample`,variant:`sample`,bindings:[C,T,E,{name:`edgeLinks`,view:t,type:`u32`,access:`read`},{name:`nodeMinima`,view:l.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:l.nodeMaxima,type:`f32`,access:`read`},...D],invocationCount:o,constants:{..._,LEAF_CAPACITY:c,VERTEX_COUNT:p},declarations:`${B}\n${V}`,body:`if (atomicLoad(&frameState[frameStateOffset + INPUT_INVALID]) != 0u) {
    ${O}
    return;
  }
  let pointWords = getSamplePositionBits(index % WIDTH, index / WIDTH);
  let band = parameters[parametersOffset + 7u];
  var sample = Sample(0.0, false);
  if (isSupportedPosition(pointWords)) {
    if ((band & 0x7fffffffu) == 0u) {
      sample = Sample(0.0, true);
    } else {
      // Translate +Infinity and cap the band before converting to float.
      let maximumDistance = bitcast<f32>(min(band, bitcast<u32>(UNBOUNDED_DISTANCE)));
      sample = getSignedDistance(bitcast<vec2f>(pointWords), maximumDistance);
    }
  }
  if (!sample.valid) {
    atomicStore(&frameState[frameStateOffset + SAMPLE_UNRESOLVED], 1u);
    ${O}
    return;
  }
  distances[distancesOffset + index] = select(sample.distance, 0.0, sample.distance == 0.0);
  validity[validityOffset + index] = 1u;`}))}return k.push(S({id:`${r}-publish`,variant:`publish`,bindings:[{name:`frameState`,view:v,type:`u32`,access:`read`},{name:`complete`,view:f.status.complete,type:`u32`,access:`read_write`}],declarations:B,invocationCount:1,body:`let valid = frameState[frameStateOffset + INPUT_INVALID] == 0u &&
    frameState[frameStateOffset + SAMPLE_UNRESOLVED] == 0u;
  complete[completeOffset] = select(0u, 1u, valid);`})),k}var U=class{id;cellCount;estimatedCommandNodeCount;leafCapacity;width;height;pixelShift;inputs;output;constructor(t){let n=r(t,[`id`,`grid`,`cellSizeMode`,`localOrigin`,`spatialContext`,`parameters`,`positions`,`ringOffsets`,`output`]),i=n.id??`signed-distance-field`;this.id=i,p(`${i} spatialContext`,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],units:[`native`,`meters`],measure:`distance`});let o=r(n.grid,[`width`,`height`,`affine`,`pixelInterpretation`]);this.cellCount=P(i,o,n).cellCount,this.width=o.width,this.height=o.height,this.pixelShift=o.pixelInterpretation===`area`?.5:0;let f=r(n,[`parameters`,`positions`,`ringOffsets`]),m=r(n.output,[`distances`,`validity`,`status`]),h=I(i,m.status);this.inputs=f,this.output=Object.freeze({...m,status:h});let{parameters:g,positions:_,ringOffsets:v}=f;l(g,[`float32`],i+` parameters`,i),e(i,g.length>=8,`parameters must contain at least 8 float32 rows`),l(_,[`float32x2`],i+` positions`,i),c(i,`positions.length`,_.length,0,A),e(i,_.length!==1&&_.length!==2,`positions.length must be zero or at least three`),l(v,[`uint32`],i+` ringOffsets`,i);let y=v.length-1;c(i,`ringOffsets ring count`,y,_.length===0?0:1,Math.floor(_.length/3));for(let[e,t,n,r]of[[`output.distances`,m.distances,`float32`,this.cellCount],[`output.validity`,m.validity,`uint32`,this.cellCount],[`output.status.complete`,h.complete,`uint32`,1]])l(t,[n],i+` `+e,i),s(i,e,t,r);let b={"output.distances":m.distances,"output.validity":m.validity,"output.status.complete":h.complete};d(i,b,f),e(i,new Set(Object.values(b).map(a)).size===3,`output.distances, output.validity and output.status.complete must use distinct buffers`);let x=Math.ceil(Math.log2(Math.max(1,_.length)));this.leafCapacity=2**x,this.estimatedCommandNodeCount=_.length?5+x:3,u(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,cellCount:n,leafCapacity:r,width:a,height:o,pixelShift:s,inputs:c,output:l}=this,u=[c.parameters,c.ringOffsets,c.positions,l.distances,l.validity,l.status.complete];return i(t,e,u),m(e,t,u.filter(e=>e.length>0),c.positions.length>0?{"edge links":c.positions.length*8,"edge bounds":c.positions.length*8,"BVH leaves":r*4,"BVH node planes":(2*r-1)*8,"frame state":8}:{"frame state":8}),H(e,{id:t,width:a,height:o,pixelShift:s,cellCount:n,leafCapacity:r,...c,output:l})}},[W]=E,G=S({parameters:E,rebuildOn:[`grid.width`],caption:`Negative inside the fill, positive outside and zero at an edge.`,createInputs:({world:e})=>{let t=[[[.12,.23],[.53,.23],[.61,.43],[.49,.77],[.21,.77],[.12,.57]],[[.26,.39],[.43,.39],[.44,.6],[.27,.6]],[[.7,.29],[.91,.35],[.75,.68]]].map(t=>t.map(([t,n])=>[t*e.width,n])),n=Float32Array.from(t.flat(2)),r=Float32Array.from(t.flatMap(e=>e.flatMap((t,n)=>[...t,...e[(n+1)%e.length]]))),i=0;return{world:e,positions:n,ringOffsets:Uint32Array.of(0,...t.map(e=>i+=e.length)),segments:r}},build(e,t,n){let{grid:r,columns:i,rows:a,cellCount:o}=D(t.world,n[`grid.width`]),s=e.allocate(`parameters`,`float32`,8),c=e.allocate(`distances`,`float32`,o),l=e.upload(`outline`,`float32x4`,t.segments);return e.graph.add(new U({grid:r,positions:e.upload(`positions`,`float32x2`,t.positions).view,ringOffsets:e.upload(`ring-offsets`,`uint32`,t.ringOffsets).view,parameters:s.view,output:{distances:c.view,validity:e.allocate(`validity`,`uint32`,o).view,status:{complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{distances:c,outline:l,columns:i,rows:a},update:({maximumDistance:e})=>s.write(N({maximumDistance:e},r))}},interaction:{kind:`reach`,hint:`set distance clamp`,rest:[.34,.08],resolve:(e,{inputs:t})=>{let n=C(t.segments,e.x,e.y);if(!n)return{};let r=T(W,n.distance);return{values:{maximumDistance:r},glyphs:[{shape:`line`,from:n.point,to:[e.x,e.y]}],readout:`maximumDistance ${w(r)}`}}},draw:({outputs:e,theme:t})=>[O(e,e.distances,{ramp:`diverging`,range:[-W.max,W.max]}),{layer:`lines`,context:!0,segments:e.outline,color:[...t.ink,.7]}]});export{G as default};