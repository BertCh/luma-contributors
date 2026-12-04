import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{a,i as o,s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as c,N as l,P as u,_ as d,j as f,v as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as g,n as _}from"./raster-grid-metadata-DO6MhI3g.js";import{i as v,n as y,r as b,t as x}from"./registration-pyramid-nodes-Cm2FQ-kI.js";import{d as S,s as C,t as w,u as T}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as ee,i as E,l as te,s as ne}from"./iteration-gate-nodes-BSiTEyn-.js";import{i as D}from"./raster-band-utils-CSuUYOxG.js";import{n as O}from"./dense-solve-wgsl-TACaV1qx.js";import{t as k}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{t as A}from"./raster-band-CkYV6eRc.js";import{t as j}from"./gpu-raster-grid-Czdi1kaA.js";import{n as M}from"./define-run-CmSjKmXo.js";import{M as N,N as P,V as re}from"./pointer-overlay-BrluZLp7.js";import{dl as ie}from"./entry-preview-BpX85BBF.js";import{t as F}from"./bands-B1XJ904f.js";var I=`GPURasterDenseDisplacement`,L=16384,ae=4194304,R=.01,oe=2**127;function se({tolerance:e=R,affine:t=[1,0,0,0,1,0]}={}){return h(I,`tolerance`,e,0,1),new Float32Array([e,...z(I,`affine`,t)])}function z(e,n,r){let[i,a,,o,s]=r;for(let t of[0,1,3,4])h(e,`${n}[${t}]`,r[t]);let c=[Math.fround(i),Math.fround(a),Math.fround(o),Math.fround(s)];return t(e,i*s-a*o!==0&&c[0]*c[3]-c[1]*c[2]!==0,`${n} must be invertible before and after float32 packing`),c}function B(e,t){let n=Math.fround(e.scale??1);return e.format!==`float32`&&t.format!==`float32`&&n!==0&&n===Math.fround(t.scale??1)}function ce(e,t,n){let r=[{width:e,height:t,cellCount:e*t}];for(;r.length<n&&Math.min(e,t)>32;)e=Math.ceil(e/2),t=Math.ceil(t/2),r.push({width:e,height:t,cellCount:e*t});return r}function le(e,t){let n=(2*e+1)/4,r=t?Math.round(4*n):e,i=Array.from({length:2*r+1},(e,i)=>t?Math.exp(-.5*((i-r)/n)**2):1),a=i.reduce((e,t)=>e+t,0);return`const WINDOW_RADIUS: i32 = ${r};
const WINDOW_WEIGHTS = array<f32, ${i.length}>(${i.map(e=>T(e/a)).join(`, `)});`}var ue=`
override WIDTH: u32;
override HEIGHT: u32;

fn cellPosition(index: u32) -> vec2<i32> {
  return vec2<i32>(i32(index % WIDTH), i32(index / WIDTH));
}

fn cellIndex(position: vec2<i32>) -> u32 {
  return u32(position.y) * WIDTH + u32(position.x);
}

fn boundDisplacement(value: vec2<f32>) -> vec2<f32> {
  let maximum = vec2<f32>(f32(HEIGHT - 1u), f32(WIDTH - 1u));
  return clamp(value, -maximum, maximum);
}

fn clampCell(position: vec2<i32>) -> vec2<i32> {
  return clamp(position, vec2<i32>(0), vec2<i32>(i32(WIDTH) - 1, i32(HEIGHT) - 1));
}
`,V=y,de=`
override COARSE_WIDTH: u32;
override COARSE_HEIGHT: u32;

fn coarseFlow(position: vec2<u32>) -> vec2<f32> {
  let address = coarseOffset + 2u * (position.y * COARSE_WIDTH + position.x);
  return vec2<f32>(coarse[address], coarse[address + 1u]);
}
`,fe=`
  let position = vec2<u32>(cellPosition(index));
  let fineSpan = vec2<u32>(WIDTH - 1u, HEIGHT - 1u);
  let coarseSpan = vec2<u32>(COARSE_WIDTH - 1u, COARSE_HEIGHT - 1u);
  // Endpoint-aligned nearest index. Integer rounding gives exact half-up ties on both axes.
  let nearest = (2u * position * coarseSpan + fineSpan) / (2u * fineSpan);
  let scale = vec2<f32>(f32(HEIGHT) / f32(COARSE_HEIGHT), f32(WIDTH) / f32(COARSE_WIDTH));
  let result = boundDisplacement(scale * coarseFlow(nearest));
  flow[flowOffset + 2u * index] = result.x;
  flow[flowOffset + 2u * index + 1u] = result.y;
`,pe=`
  let position = cellPosition(index);
  var values: array<vec2<f32>, 9>;
  // Insertion sort each component independently over the fixed 3x3 neighborhood.
  var count = 0u;
  for (var rowDelta = -1; rowDelta <= 1; rowDelta++) {
    for (var columnDelta = -1; columnDelta <= 1; columnDelta++) {
      let address = flowOffset + 2u * cellIndex(clampCell(position + vec2<i32>(columnDelta, rowDelta)));
      let value = vec2<f32>(flow[address], flow[address + 1u]);
      var cursor = count;
      var remaining = value;
      for (var order = 0u; order < 9u; order++) {
        if (cursor == 0u) { break; }
        let previous = values[cursor - 1u];
        values[cursor] = max(remaining, previous);
        remaining = min(remaining, previous);
        cursor -= 1u;
      }
      values[0] = remaining;
      count += 1u;
    }
  }
  filtered[filteredOffset + 2u * index] = values[4].x;
  filtered[filteredOffset + 2u * index + 1u] = values[4].y;
`,me=`
fn denseImageValue(index: u32, movingBand: bool) -> f32 {
  _ = movingBand;
  return moving[movingOffset + index];
}
${v}
`,he=`
  let flowAddress = flowOffset + 2u * index;
  let displacement = vec2<f32>(flow[flowAddress + 1u], flow[flowAddress]);
  warped[warpedOffset + index] = sampleDenseImage(vec2<f32>(cellPosition(index)) + displacement, vec2<u32>(WIDTH, HEIGHT), true);
`,ge=`
const MOMENT_WORDS: u32 = 7u;

struct LocalMoments {
  normal: vec3<f32>,
  rightHandSide: vec2<f32>,
  support: f32,
  exponent: i32,
}

fn emptyMoments() -> LocalMoments {
  return LocalMoments(vec3<f32>(0.0), vec2<f32>(0.0), 0.0, 0);
}
`,_e=`
fn writeMoments(index: u32, moments: LocalMoments) {
  let address = destinationOffset + MOMENT_WORDS * index;
  destination[address] = moments.normal.x;
  destination[address + 1u] = moments.normal.y;
  destination[address + 2u] = moments.normal.z;
  destination[address + 3u] = moments.rightHandSide.x;
  destination[address + 4u] = moments.rightHandSide.y;
  destination[address + 5u] = moments.support;
  destination[address + 6u] = f32(moments.exponent);
}
`,H=`
const LINEARIZATION_WORDS: u32 = 5u;

struct LocalLinearization {
  gradient: vec2<f32>,
  error: f32,
  support: f32,
  exponent: i32,
}
`,U=`
${H}
fn readLinearization(index: u32) -> LocalLinearization {
  let address = linearizationOffset + LINEARIZATION_WORDS * index;
  return LocalLinearization(vec2<f32>(linearization[address], linearization[address + 1u]),
    linearization[address + 2u], linearization[address + 3u], i32(linearization[address + 4u]));
}
`,ve=`
${H}
fn writeLinearization(index: u32, value: LocalLinearization) {
  let address = linearizationOffset + LINEARIZATION_WORDS * index;
  linearization[address] = value.gradient.x;
  linearization[address + 1u] = value.gradient.y;
  linearization[address + 2u] = value.error;
  linearization[address + 3u] = value.support;
  linearization[address + 4u] = f32(value.exponent);
}
override INCLUDE_RESIDUAL: u32;

fn readGradientCell(position: vec2<i32>) -> f32 {
  return warped[warpedOffset + cellIndex(position)];
}

${b}

fn linearize(index: u32) -> LocalLinearization {
  let position = cellPosition(index);
  let referenceValue = reference[referenceOffset + index];
  let movingCenter = warped[warpedOffset + index];
  let stencil = getRegistrationGradientStencil(position, vec2<i32>(i32(WIDTH), i32(HEIGHT)));
  if (!(isFiniteValue(referenceValue) && isFiniteValue(movingCenter) &&
      isRegistrationGradientValid(stencil))) {
    return LocalLinearization(vec2<f32>(0.0), 0.0, 0.0, 0);
  }
  // Scale operands before subtracting or multiplying. Keeping their magnitudes within 2^32
  // leaves headroom for the flow-weighted error and for accumulating normal products.
  let absolute = abs(stencil.neighbors);
  var magnitude = max(max(absolute.x, absolute.y), max(absolute.z, absolute.w));
  if (INCLUDE_RESIDUAL != 0u) {
    magnitude = max(magnitude, max(abs(referenceValue), abs(movingCenter)));
  }
  var exponent = 0;
  var scale = 1.0;
  if (magnitude >= 4294967296.0) {
    exponent = frexp(magnitude).exp - 32;
    scale = ldexp(1.0, -exponent);
  }
  let gradient = getRegistrationGradient(stencil, scale).yx;
  // A flat cell carries valid support without imposing a scale on its neighbors.
  if (gradient.x == 0.0 && gradient.y == 0.0) {
    return LocalLinearization(vec2<f32>(0.0), 0.0, 1.0, 0);
  }
  var error = 0.0;
  if (INCLUDE_RESIDUAL != 0u) {
    let flowAddress = flowOffset + 2u * index;
    let displacement = vec2<f32>(flow[flowAddress], flow[flowAddress + 1u]);
    error = dot(gradient, displacement) + (referenceValue * scale - movingCenter * scale);
  }
  return LocalLinearization(gradient, error, 1.0, exponent);
}
`,ye=`
${U}
fn readMoments(index: u32) -> LocalMoments {
  let value = readLinearization(index);
  let gradient = value.gradient;
  return LocalMoments(vec3<f32>(gradient.x * gradient.x, gradient.x * gradient.y,
    gradient.y * gradient.y), gradient * value.error, value.support, value.exponent);
}
`,W=`
fn readMoments(index: u32) -> LocalMoments {
  let address = sourceOffset + MOMENT_WORDS * index;
  return LocalMoments(vec3<f32>(source[address], source[address + 1u], source[address + 2u]),
    vec2<f32>(source[address + 3u], source[address + 4u]), source[address + 5u],
    i32(source[address + 6u]));
}
`,G=`
${ge}
override HORIZONTAL: u32;

fn mirrorCoordinate(coordinate: i32, side: i32) -> i32 {
  let period = 2 * (side - 1);
  let wrappedCoordinate = ((coordinate % period) + period) % period;
  return min(wrappedCoordinate, period - wrappedCoordinate);
}

fn rescaleMoments(moments: LocalMoments, shift: i32) -> LocalMoments {
  let normalShift = vec3<i32>(shift);
  let residualShift = vec2<i32>(shift);
  return LocalMoments(ldexp(ldexp(moments.normal, normalShift), normalShift),
    ldexp(ldexp(moments.rightHandSide, residualShift), residualShift),
    moments.support, moments.exponent);
}

fn integrate(index: u32) -> LocalMoments {
  let position = cellPosition(index);
  var accumulated = emptyMoments();
  // WINDOW_RADIUS is at most 31, independent of the raster size.
  for (var delta = -WINDOW_RADIUS; delta <= WINDOW_RADIUS; delta++) {
    var neighbor = position;
    if (HORIZONTAL != 0u) {
      neighbor.x = mirrorCoordinate(position.x + delta, i32(WIDTH));
    } else {
      neighbor.y = mirrorCoordinate(position.y + delta, i32(HEIGHT));
    }
    var moments = readMoments(cellIndex(neighbor));
    let weight = WINDOW_WEIGHTS[u32(delta + WINDOW_RADIUS)];
    // Re-express both sums in the larger intensity scale before applying the window weight.
    let exponent = max(accumulated.exponent, moments.exponent);
    let previousShift = accumulated.exponent - exponent;
    let nextShift = moments.exponent - exponent;
    if (previousShift != 0) {
      accumulated = rescaleMoments(accumulated, previousShift);
    }
    if (nextShift != 0) {
      moments = rescaleMoments(moments, nextShift);
    }
    accumulated.normal += weight * moments.normal;
    accumulated.rightHandSide += weight * moments.rightHandSide;
    accumulated.exponent = exponent;
    accumulated.support += weight * moments.support;
  }
  return accumulated;
}
`,be=`
${O(2)}

// Subtract the fitted dominant gradient before forming any products. For nearly parallel
// columns this keeps the small independent component instead of subtracting two large moments.
fn solveNearParallel(index: u32, moments: LocalMoments, threshold: f32) -> vec2<f32> {
  let rowDominates = moments.normal.x >= moments.normal.z;
  let slope = moments.normal.y / max(moments.normal.x, moments.normal.z);
  let position = cellPosition(index);
  var normal = vec3<f32>(0.0);
  var rightHandSide = vec2<f32>(0.0);
  for (var rowDelta = -WINDOW_RADIUS; rowDelta <= WINDOW_RADIUS; rowDelta++) {
    let row = mirrorCoordinate(position.y + rowDelta, i32(HEIGHT));
    let rowWeight = WINDOW_WEIGHTS[u32(rowDelta + WINDOW_RADIUS)];
    for (var columnDelta = -WINDOW_RADIUS; columnDelta <= WINDOW_RADIUS; columnDelta++) {
      let column = mirrorCoordinate(position.x + columnDelta, i32(WIDTH));
      let value = readLinearization(cellIndex(vec2<i32>(column, row)));
      let ordered = select(value.gradient.yx, value.gradient, rowDominates);
      let shift = value.exponent - moments.exponent;
      let first = ldexp(ordered.x, shift);
      let second = ldexp(fma(-slope, ordered.x, ordered.y), shift);
      let error = ldexp(value.error, shift);
      let weight = rowWeight * WINDOW_WEIGHTS[u32(columnDelta + WINDOW_RADIUS)];
      normal += weight * vec3<f32>(first * first, first * second, second * second);
      rightHandSide += weight * vec2<f32>(first * error, second * error);
    }
  }
  return solveNormalSystem(normal / moments.support, rightHandSide / moments.support,
    threshold, slope, rowDominates);
}

fn solveNormalSystem(normal: vec3<f32>, rightHandSide: vec2<f32>, threshold: f32,
    slope: f32, rowDominates: bool) -> vec2<f32> {
  if (!(normal.x > 0.0 && normal.z > 0.0)) { return vec2<f32>(0.0); }
  let rowLength = sqrt(normal.x);
  let columnLength = sqrt(normal.z);
  let correlation = (normal.y / rowLength) / columnLength;
  let independent = 1.0 - correlation * correlation;
  if (!(independent > 0.0 && rowLength * columnLength * sqrt(independent) >= threshold)) {
    return vec2<f32>(0.0);
  }
  var matrix = array<f32, 4>(normal.x, normal.y, normal.y, normal.z);
  var solution = array<f32, 2>(rightHandSide.x, rightHandSide.y);
  var factorization = factorDenseCholesky_2(&matrix, 2u, true, 0.0);
  if (factorization.status != 0u || !solveDenseCholesky_2(&matrix, &factorization, &solution)) {
    return vec2<f32>(0.0);
  }
  let flow = vec2<f32>(solution[0] - slope * solution[1], solution[1]);
  return select(flow.yx, flow, rowDominates);
}

fn solveDisplacement(index: u32, moments: LocalMoments) -> vec2<f32> {
  if (!(moments.support > 0.0)) { return vec2<f32>(0.0); }
  let normal = moments.normal / moments.support;
  if (!(normal.x > 0.0 && normal.z > 0.0)) {
    return vec2<f32>(0.0);
  }
  // Test dependence in the equilibrated system. A small axis variance on its own is recoverable.
  let rowLength = sqrt(normal.x);
  let columnLength = sqrt(normal.z);
  let correlation = (normal.y / rowLength) / columnLength;
  let independent = 1.0 - correlation * correlation;
  let threshold = ldexp(ldexp(1e-7, -moments.exponent), -moments.exponent);
  if (!(independent > 1e-6)) {
    return solveNearParallel(index, moments, threshold);
  }
  return solveNormalSystem(normal, moments.rightHandSide / moments.support, threshold, 0.0, true);
}
`,xe=`
  let address = flowOffset + 2u * index;
  let previous = vec2<f32>(flow[address], flow[address + 1u]);
  let next = boundDisplacement(solveDisplacement(index, integrate(index)));
  flow[address] = next.x;
  flow[address + 1u] = next.y;
  let suppliedTolerance = parameters[parametersOffset];
  var tolerance = DEFAULT_TOLERANCE;
  if (isFiniteValue(suppliedTolerance)) {
    tolerance = clamp(suppliedTolerance, 0.0, MAXIMUM_TOLERANCE);
  }
  // The shared raster iteration gate consumes this exact parallel any-change flag.
  if (any(abs(next - previous) > vec2<f32>(tolerance)) && atomicLoad(&status[statusOffset]) == 0u) {
    atomicOr(&status[statusOffset], 1u);
  }
`,Se=`
  let flowAddress = flowOffset + 2u * index;
  let pixels = vec2<f32>(flow[flowAddress], flow[flowAddress + 1u]);
  let columnAxis = vec2<f32>(parameters[parametersOffset + 1u], parameters[parametersOffset + 3u]);
  let rowAxis = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 4u]);
  let world = pixels.y * columnAxis + pixels.x * rowAxis;
  let valid = summary[summaryOffset + 2u] == 0u &&
    isFiniteValue(reference[referenceOffset + index]) &&
    isFiniteValue(warped[warpedOffset + index]) &&
    isFiniteValue(world.x) && isFiniteValue(world.y);
  let missingVector = vec2<f32>(missingValue());
  let outputPixels = select(missingVector, pixels, valid);
  let outputWorld = select(missingVector, world, valid);
  pixelDisplacement[pixelDisplacementOffset + index * 2u] = outputPixels.x;
  pixelDisplacement[pixelDisplacementOffset + index * 2u + 1u] = outputPixels.y;
  worldDisplacement[worldDisplacementOffset + index * 2u] = outputWorld.x;
  worldDisplacement[worldDisplacementOffset + index * 2u + 1u] = outputWorld.y;
  validity[validityOffset + index] = u32(valid);
`,Ce=`
${k}

fn displacementConfidence(moments: LocalMoments) -> f32 {
  if (!(moments.support > 0.0)) { return 0.0; }
  let normal = moments.normal / moments.support;
  if (!(isFiniteValue(normal.x) && isFiniteValue(normal.y) && isFiniteValue(normal.z))) {
    return 0.0;
  }
  let eigenvalue = max(0.0, getSmallestSymmetricEigen2(normal.x, normal.y, normal.z).value);
  // A two-stage reconstruction also handles intensity exponents above half the f32 range.
  let maximumConfidence = 3.402823466e38;
  let limit = ldexp(ldexp(maximumConfidence, -moments.exponent), -moments.exponent);
  if (eigenvalue > limit) { return maximumConfidence; }
  return ldexp(ldexp(eigenvalue, moments.exponent), moments.exponent);
}
`;function we(e,t){let{id:r,grid:i,levels:a,maximumIterations:o,output:c}=t,l=I,u=[],d=a[0],f=n(e,`${r}-summary`,`uint32`,3);u.push(w(e,{id:`${r}-reset-summary`,operation:l,view:f,type:`u32`,value:`0u`}));let p=Te(e,t),{reference:m,moving:h}=p;u.push(...p.nodes),a.length>1&&u.push(C(e,{id:`${r}-check-pyramid-range`,operation:l,invocationCount:d.cellCount,bindings:[S(`reference`,m.storage.values),S(`moving`,h.storage.values),S(`summary`,f,`atomic`)],declarations:V+`
override MAXIMUM_INTENSITY: f32;`,constants:{MAXIMUM_INTENSITY:oe},body:`let referenceValue = reference[referenceOffset + index];
        let movingValue = moving[movingOffset + index];
        if (((isFiniteValue(referenceValue) && abs(referenceValue) > MAXIMUM_INTENSITY) ||
          (isFiniteValue(movingValue) && abs(movingValue) > MAXIMUM_INTENSITY)) &&
          atomicLoad(&summary[summaryOffset + 2u]) == 0u) {
          atomicOr(&summary[summaryOffset + 2u], 1u);
        }`}));let g=[{...d,reference:m,moving:h}];for(let[t,n]of a.slice(1).entries()){let i=x(e,`${r}-level-${t+1}`,l,g[t],n);g.push(i.level),u.push(...i.nodes)}let{parameters:_,nodes:v}=s(e,`${r}-parameters`,t.parameters??se({affine:i.affine}));u.push(...v);let y=n(e,`${r}-warped`,`float32`,d.cellCount),b=d.cellCount*7,T=n(e,`${r}-linearization`,`float32`,d.cellCount*5),D=n(e,`${r}-horizontal`,`float32`,b),O=t.prefilter&&o>0?n(e,`${r}-median`,`float32x2`,d.cellCount):void 0,k=le(t.radius,t.gaussian),A;for(let[t,i]of[...g].reverse().entries()){let a=`${r}-solve-${t}`,s=n(e,`${a}-flow`,`float32x2`,i.cellCount);A?u.push(N(i,{id:`${a}-upsample`,bindings:[S(`coarse`,A.flow),S(`flow`,s,`read_write`)],declarations:de,constants:{COARSE_WIDTH:A.level.width,COARSE_HEIGHT:A.level.height},body:fe})):u.push(w(e,{id:`${a}-zero`,operation:l,view:s,type:`f32`,value:`0.0`}));let c=ee(e,a,l,i.cellCount);u.push(ne(e,{id:`${a}-reset`,operation:l,state:c}));for(let t=0;t<o;t++){let n=`${a}-warp-${t}`;O&&u.push(N(i,{id:`${n}-median`,bindings:[S(`flow`,s),S(`filtered`,O,`read_write`)],body:pe},c)),u.push(...P(i,n,O??s,c)),u.push(N(i,{id:`${n}-solve`,bindings:[S(`source`,D),S(`linearization`,T),S(`flow`,s,`read_write`),S(`parameters`,_),S(`status`,c.status,`atomic`)],declarations:V+k+G+W+U+be+`
override DEFAULT_TOLERANCE: f32;
override MAXIMUM_TOLERANCE: f32;`,constants:{HORIZONTAL:0,DEFAULT_TOLERANCE:R,MAXIMUM_TOLERANCE:1},body:xe},c)),u.push(E(e,{id:`${n}-advance`,operation:l,state:c,maximumIterations:o}))}u.push(C(e,{id:`${a}-accumulate-status`,operation:l,invocationCount:1,bindings:[S(`status`,c.status),S(`summary`,f,`read_write`)],body:`summary[summaryOffset] += status[statusOffset + 2u];
        summary[summaryOffset + 1u] |= 1u - status[statusOffset + 3u];`})),A={flow:s,level:i}}let{level:j,flow:M}=A;return u.push(...P(j,`${r}-diagnostics`,M)),u.push(C(e,{id:`${r}-publish-flow`,operation:l,invocationCount:j.cellCount,bindings:[S(`reference`,j.reference.storage.values),S(`warped`,y),S(`flow`,M),S(`parameters`,_),S(`summary`,f),S(`pixelDisplacement`,c.pixelDisplacement,`read_write`),S(`worldDisplacement`,c.worldDisplacement,`read_write`),S(`validity`,c.validity,`read_write`)],declarations:V,body:Se})),u.push(N(j,{id:`${r}-publish-confidence`,bindings:[S(`source`,D),S(`validity`,c.validity),S(`confidence`,c.confidence,`read_write`)],declarations:V+k+G+W+Ce,constants:{HORIZONTAL:0},body:`var value = 0.0;
      if (validity[validityOffset + index] != 0u) { value = displacementConfidence(integrate(index)); }
      confidence[confidenceOffset + index] = value;`})),u.push(C(e,{id:`${r}-publish-status`,operation:l,invocationCount:1,bindings:[S(`summary`,f),S(`iterationCount`,c.status.iterationCount,`read_write`),S(`iterationLimitReached`,c.status.iterationLimitReached,`read_write`),S(`converged`,c.status.converged,`read_write`)],body:`let exhausted = summary[summaryOffset + 1u];
      iterationCount[iterationCountOffset] = summary[summaryOffset];
      iterationLimitReached[iterationLimitReachedOffset] = exhausted;
      converged[convergedOffset] = 1u - (exhausted | summary[summaryOffset + 2u]);`})),u;function N(t,n,r){return C(e,{...n,operation:l,invocationCount:t.cellCount,workgroupSize:256,declarations:ue+(n.declarations??``),constants:{WIDTH:t.width,HEIGHT:t.height,...n.constants},...r&&te(r,n.id)})}function P(e,t,n,r){return[N(e,{id:`${t}-sample-moving`,bindings:[S(`moving`,e.moving.storage.values),S(`flow`,n),S(`warped`,y,`read_write`)],declarations:V+me,body:he},r),N(e,{id:`${t}-products`,bindings:[S(`reference`,e.reference.storage.values),S(`warped`,y),S(`flow`,n),S(`linearization`,T,`read_write`)],declarations:V+ve,constants:{INCLUDE_RESIDUAL:+!!r},body:`writeLinearization(index, linearize(index));`},r),N(e,{id:`${t}-horizontal`,bindings:[S(`linearization`,T),S(`destination`,D,`read_write`)],declarations:k+G+ye+_e,constants:{HORIZONTAL:1},body:`writeMoments(index, integrate(index));`},r)]}}function Te(e,{id:t,grid:r,reference:i,moving:a}){let o=[],s=B(i,a),c=i.offset??0,l=a.offset??0,u=!s&&Math.sign(c)===Math.sign(l)?Math.abs(c)<=Math.abs(l)?c:l:0,d=K(i,c-u),f=K(a,l-u),p;s&&(p=n(e,`${t}-integer-origin`,`uint32`,1),o.push(w(e,{id:`${t}-reset-integer-origin`,operation:I,view:p,type:`u32`,value:`0xffffffffu`}),C(e,{id:`${t}-find-integer-origin`,operation:I,invocationCount:r.width*r.height,bindings:[S(`encoded`,i.storage.values),...i.validity?[S(`encodedValidity`,i.validity)]:[],S(`anchorIndex`,p,`atomic`)],body:`let raw = ${q(i,`encoded[encodedOffset + index]`)};
      if (${J(i,d.shift)} &&
          index < atomicLoad(&anchorIndex[anchorIndexOffset])) {
        atomicMin(&anchorIndex[anchorIndexOffset], index);
      }`})));let m=f.residual-d.residual,h=s&&Number.isFinite(Math.fround(m))?d.residual:0;return{reference:g(`reference`,i,d),moving:g(`moving`,a,f),nodes:o};function g(a,s,c){let l=`${t}-${a}`;if(s.format===`float32`){let t=D(e,l,{...s,offset:(s.offset??0)-u},r,!0);return o.push(...t.nodes),t.band}let{shift:f,scale:m,origin:g,residual:_}=c,v=n(e,`${l}-calibrated-values`,`float32`,r.width*r.height),y=p?`var parts = splitIntegerDelta(raw, origin);
      let sampleIndex = anchorIndex[anchorIndexOffset];
      if (sampleIndex != 0xffffffffu) {
        let sample = ${q(i,a===`reference`?`encoded[encodedOffset + sampleIndex]`:`anchor[anchorOffset + sampleIndex]`)};
        let anchorParts = splitIntegerDelta(sample, ${d.origin}u);
        // Retain the calibration-origin path while integer deltas fit exactly in float32.
        if (abs(anchorParts.x) >= 128.0) { parts -= anchorParts; }
      }
      let delta = parts.x * 65536.0 + parts.y;`:`let magnitude = f32(max(origin, raw) - min(origin, raw));
      let delta = select(magnitude, -magnitude, raw < origin);`;return o.push(C(e,{id:`${l}-calibrate-integers`,operation:I,invocationCount:v.length,bindings:[S(`encoded`,s.storage.values),...s.validity?[S(`encodedValidity`,s.validity)]:[],...p?[S(`anchorIndex`,p)]:[],...p&&a===`moving`?[S(`anchor`,i.storage.values)]:[],S(`values`,v,`read_write`)],declarations:V+(p?Ee:``),body:`let raw = ${q(s,`encoded[encodedOffset + index]`)};
      let origin = ${g}u;
      ${y}
      let calibrated = delta * ${T(m)} + ${T(_-h)};
      let valid = isFiniteValue(calibrated) && ${J(s,f)};
      values[valuesOffset + index] = select(missingValue(), calibrated, valid);`})),{id:l,format:`float32`,storage:{kind:`buffer`,values:v}}}}function K(e,t){let n=e.format===`sint32`?2147483648:0,r=Math.fround(e.scale??1),i=r===0?0:Math.round(-t/r),a=Math.max(-n,Math.min(4294967295-n,i));return{shift:n,scale:r,origin:a+n,residual:r*a+t}}function q(e,t){return e.format===`sint32`?`bitcast<u32>(${t}) ^ 0x80000000u`:t}function J(e,t){let n=e.validity?`encodedValidity[encodedValidityOffset + index] != 0u`:`true`;return e.noDataValue===void 0?n:`${n} && raw != ${e.noDataValue+t}u`}var Ee=`
// Keep the low bits of each integer difference until after subtracting the shared origin.
fn splitIntegerDelta(raw: u32, origin: u32) -> vec2<f32> {
  let magnitude = max(origin, raw) - min(origin, raw);
  let words = vec2<f32>(f32(magnitude >> 16u), f32(magnitude & 0xffffu));
  return select(words, -words, raw < origin);
}
`,De=[`iterationCount`,`iterationLimitReached`,`converged`],Oe=class{id;estimatedCommandNodeCount;configuration;constructor(e){let n=r(e,[`id`,`grid`,`reference`,`moving`,`radius`,`gaussian`,`prefilter`,`maximumIterations`,`maximumPyramidLevels`,`parameters`,`output`]),a=n.id??`GPURasterDenseDisplacement`;t(a,!!n.grid&&typeof n.grid==`object`,`grid.affine must be six finite values`);let s=r(n.grid,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);t(a,Array.isArray(s.affine)&&s.affine.length===6,`grid.affine must be six finite values`);let c=_(s),l=Ae(a,`reference`,n.reference),f=Ae(a,`moving`,n.moving);t(a,!!n.output&&typeof n.output==`object`,`output.status must contain the iteration words`);let h=r(n.output,[`pixelDisplacement`,`worldDisplacement`,`confidence`,`validity`,`status`]);t(a,!!h.status&&typeof h.status==`object`,`output.status must contain the iteration words`);let g={...h,status:i(a,h.status,De)},v=n.radius??7,y=n.gaussian??!1,b=n.prefilter??!1,x=n.maximumIterations??10,S=n.maximumPyramidLevels??10,C=ke(a,c);d(a,`radius`,v,1,15),t(a,typeof y==`boolean`,`gaussian must be a boolean`),t(a,typeof b==`boolean`,`prefilter must be a boolean`),d(a,`maximumIterations`,x,0,64),d(a,`maximumPyramidLevels`,S,1,10),je(a,`reference`,l,C),je(a,`moving`,f,C),n.parameters!==void 0&&Y(a,`parameters`,n.parameters,`float32`,5),Y(a,`output.pixelDisplacement`,g.pixelDisplacement,`float32x2`,C),Y(a,`output.worldDisplacement`,g.worldDisplacement,`float32x2`,C),Y(a,`output.confidence`,g.confidence,`float32`,C),Y(a,`output.validity`,g.validity,`uint32`,C);for(let e of De)Y(a,`output.status.${e}`,g.status[e],`uint32`,1);let w=ce(c.width,c.height,x?S:1),T={id:a,grid:c,reference:l,moving:f,parameters:n.parameters,output:g,radius:v,gaussian:y,prefilter:b,maximumIterations:x,levels:w},{inputs:ee,outputs:E}=Me(T);m(a,E,ee),o(a,E),u(a,{"output.confidence":g.confidence},{"output.validity":g.validity}),this.estimatedCommandNodeCount=9+2*Number(B(l,f))+Number(w.length>1)+Number(n.parameters===void 0)+5*(w.length-1)+w.length*(3+(5+Number(b))*x),p(a,this.estimatedCommandNodeCount),this.id=a,this.configuration=T}getCommandNodes(e){let{id:n,configuration:r}=this,{inputs:i,outputs:o}=Me(r);a(e,n,{...i,...o});let s=e.device.limits,l=r.levels[0].cellCount*7*4;c(e.device,n,`grid moment scratch`,l,`reduce grid.width or grid.height`),d(n,`grid moment scratch bytes (maxBufferSize)`,l,1,s.maxBufferSize),t(n,s.maxComputeWorkgroupSizeX>=256&&s.maxComputeInvocationsPerWorkgroup>=256&&s.maxComputeWorkgroupSizeY>=8,`grid kernels require 256 invocations per workgroup, size X of at least 256 and raster size Y of at least 8`),t(n,s.maxStorageBuffersPerShaderStage>=8,`output publication needs a device with at least 8 storage buffers per shader stage`);let u=8+(r.levels.length>1?6:0);return t(n,s.maxComputeWorkgroupStorageSize>=u*8*8,`grid gaussian pyramid needs at least ${u*8*8} bytes of device workgroup storage`),t(n,Math.ceil(Math.max(r.grid.width,r.grid.height)/8)<=s.maxComputeWorkgroupsPerDimension,`grid.width and grid.height exceed the device raster dispatch limit`),we(e,r)}};function ke(t,n){d(t,`grid.width`,n.width,2,L),d(t,`grid.height`,n.height,2,L);let r=g(t,n);return d(t,`grid cell count`,r,4,ae),e(t,`grid.pixelInterpretation`,n.pixelInterpretation,[`area`,`point`]),z(t,`grid.affine`,n.affine),r}function Ae(n,i,a){t(n,!!a,`${i} must be a packed raster buffer band`);let o=r(a,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]),s=o.storage?.kind;t(n,s===`buffer`,`${i}.storage.kind must be buffer`);let{values:c}=r(o.storage,[`values`]),l={id:o.id,validity:o.validity,noDataValue:o.noDataValue,scale:o.scale,offset:o.offset};switch(e(n,`${i}.format`,o.format,[`float32`,`uint32`,`sint32`]),o.format){case`float32`:return f(c,[`float32`],`${n} ${i}.storage.values`),{...l,format:`float32`,storage:{kind:s,values:c}};case`uint32`:return f(c,[`uint32`],`${n} ${i}.storage.values`),{...l,format:`uint32`,storage:{kind:s,values:c}};case`sint32`:return f(c,[`sint32`],`${n} ${i}.storage.values`),{...l,format:`sint32`,storage:{kind:s,values:c}}}}function je(e,n,r,i){t(e,typeof r.id==`string`&&r.id.length>0,`${n}.id must be a nonempty string`),l(e,`${n}.storage.values`,r.storage.values,i),r.validity!==void 0&&Y(e,`${n}.validity`,r.validity,`uint32`,i),h(e,`${n}.scale`,r.scale??1),h(e,`${n}.offset`,r.offset??0),r.noDataValue!==void 0&&(r.format===`float32`?Number.isNaN(r.noDataValue)||h(e,`${n}.noDataValue`,r.noDataValue):r.format===`uint32`?d(e,`${n}.noDataValue`,r.noDataValue,0,4294967295):d(e,`${n}.noDataValue`,r.noDataValue,-2147483648,2147483647))}function Y(e,t,n,r,i){f(n,[r],`${e} ${t}`),l(e,t,n,i)}function Me({reference:e,moving:t,parameters:n,output:r}){return{inputs:{"reference.storage.values":e.storage.values,"reference.validity":e.validity,"moving.storage.values":t.storage.values,"moving.validity":t.validity,parameters:n},outputs:{"output.pixelDisplacement":r.pixelDisplacement,"output.worldDisplacement":r.worldDisplacement,"output.confidence":r.confidence,"output.validity":r.validity,"output.status.iterationCount":r.status.iterationCount,"output.status.iterationLimitReached":r.status.iterationLimitReached,"output.status.converged":r.status.converged}}}var X=79,Z=67,Q=5293;function $(e,t){return .5+Math.min(1,Math.max(0,(t-18)/8))*(.14*Math.sin(.24*t+.14*e)+.11*Math.cos(.31*e-.19*t)+.1*Math.sin(.33*t+.08*e+.35)+.08*Math.cos(.36*e+.28*t-.6))}var Ne=M({parameters:ie,rebuildOn:[`radius`,`maximumIterations`],caption:`Arrows show estimated motion in a synthetic pair. Color shows confidence.`,createInputs({world:e}){let t=j({width:X,height:Z,origin:[0,e.height],cellSize:[e.width/X,e.height/Z]}),n=[0,0,e.width,e.height],r=new Float32Array(Q),i=new Float32Array(Q),a=new Float32Array(2*Q),o=Math.cos(.055),s=Math.sin(.055);for(let e=0;e<Q;e++){let t=Math.floor(e/X),c=e%X;r[e]=$(t,c);let l=t-33-4.25,u=c-39+6.5;i[e]=$(33+o*l-s*u,39+o*u+s*l),a.set(re(X,Z,n,c,t),2*e)}return{grid:t,reference:r,moving:i,centers:a,index:P(a),probeCell:-1}},build(e,t,n){let r=e.upload(`reference`,`float32`,t.reference),i=e.upload(`moving`,`float32`,t.moving),a=e.allocate(`pixel-displacement`,`float32x2`,Q),o=e.allocate(`world-displacement`,`float32x2`,Q),s=e.allocate(`confidence`,`float32`,Q),c=e.allocate(`validity`,`uint32`,Q),l=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new Oe({grid:t.grid,reference:A(r.view,t.grid,{id:`reference`}),moving:A(i.view,t.grid,{id:`moving`}),radius:n.radius,maximumIterations:n.maximumIterations,output:{pixelDisplacement:a.view,worldDisplacement:o.view,confidence:s.view,validity:c.view,status:{iterationCount:l(`iteration-count`),converged:l(`converged`),iterationLimitReached:l(`iteration-limit-reached`)}}})),{outputs:{reference:r,pixelDisplacement:a,worldDisplacement:o,confidence:s}}},async afterRun({inputs:e,outputs:t,upload:n}){let r=await t.worldDisplacement.buffer.readAsync(),i=new Float32Array(r.buffer,r.byteOffset,2*Q),a=[];for(let t=6;t<62;t+=11)for(let n=8;n<72;n+=10){let r=2*(t*X+n),[o,s]=e.centers.subarray(r,r+2),[c,l]=i.subarray(r,r+2),u=Math.hypot(c,l);if(!Number.isFinite(u)||u<.005)continue;let d=o+c,f=s+l,p=Math.min(.3,.02/u),m=d-p*c,h=f-p*l,g=.6*p*l,_=.6*p*c;a.push(o,s,d,f,d,f,m-g,h+_,d,f,m+g,h-_)}return a.length?n(`displacement-arrows`,`float32x4`,Float32Array.from(a)):null},interaction:{kind:`probe`,hint:`probe a vector`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,peek:r}){let i=N(t.index,e.x,e.y,t.probeCell);t.probeCell=i;let a=2*i,o=[t.centers[a],t.centers[a+1]],s=r(n.pixelDisplacement),c=r(n.worldDisplacement),l=r(n.confidence)?.[i],u=[{shape:`crosshair`,at:o}];if(!s||!c||l===void 0)return{glyphs:u,readout:`Estimating displacement`};let d=s[a],f=s[a+1];if(!Number.isFinite(d))return{glyphs:u,readout:`No valid displacement`};let p=c[a],m=c[a+1];return Math.hypot(p,m)>=.005&&u.push({shape:`arrow`,from:o,to:[o[0]+p,o[1]+m]}),{glyphs:u,readout:`row ${d.toFixed(1)}, col ${f.toFixed(1)} px · confidence ${l.toExponential(1)}`}}},draw({outputs:e,extra:t}){let n={columns:X,rows:Z};return[F(n,e.reference,{context:!0,ramp:`grey`,range:[.1,.9]}),F(n,e.confidence,{alpha:.8,range:[0,5e-4],smoothing:!0}),...t?[{layer:`lines`,segments:t,color:[1,.9,.58,1]}]:[]]}});export{Ne as default};