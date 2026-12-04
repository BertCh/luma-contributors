import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,y as n}from"./spatial-context-DmS4L1rK.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{a,i as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as s,N as c,O as l,P as u,_ as d,j as f,v as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as g,n as _,r as v,t as y}from"./splat-scene-BBLMb_cA.js";import{i as b,r as x,t as S}from"./sorted-segment-sums-CXGMYNg_.js";import{p as C}from"./wgsl-common-BKrfDSni.js";import{d as w,o as T,s as E,u as D}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as O}from"./symmetric-eigen-wgsl-BFMWUdez.js";var k=`
fn morphBlockShare(count: u32, total: u32) -> f32 {
  return f32(count) / f32(max(1u, total));
}

// The block/scene caps keep these cross-products in uint32. Subtract integer numerators
// first so nearly equal scene shares do not lose their difference in float32.
fn morphUnmatchedShare(count: u32, total: u32, otherCount: u32, otherTotal: u32) -> f32 {
  let denominator = max(1u, total);
  let otherDenominator = max(1u, otherTotal);
  let numerator = count * otherDenominator;
  let otherNumerator = otherCount * denominator;
  return f32(max(numerator, otherNumerator) - otherNumerator) / f32(denominator * otherDenominator);
}
`,A=`gpu-splat-transport-morph`,j=Math.fround(1e-6),M=1e6,N=1e6,P=1024,F=Math.fround(1e-20),I=(2-2**-23)*2**127,L=Math.fround(1e-6);function R(e={}){let{t=.5,epsilon:n=1,tolerance:r=1e-5}=e;return h(A,`t`,t,0,1),h(A,`epsilon`,n,F,I),h(A,`tolerance`,r,L,1),new Float32Array([t,n,r])}var z={sourceCount:0,destinationCount:1,invalidCount:2,unresolvedCount:3,canSolve:4,iterationCount:5,converged:6,error:7},B=`
const ROW_WORDS: u32 = 16u;
const PAIR_WORDS: u32 = 8u;
const ROW_ELIGIBILITY: u32 = 3u;
const ROW_SCALE: u32 = 4u;
const ROW_OPACITY: u32 = 7u;
const ROW_ROTATION: u32 = 8u;
const ROW_COLOR: u32 = 12u;
const PAIR_SCALES: u32 = 1u;
const PAIR_ROTATION: u32 = 4u;
// Distinct from every supported -cost/epsilon. Kept finite for WebGPU relaxed math.
const NO_PAIR: f32 = -1.0e20;
fn morphMissing() -> f32 {
  var word = 0x7fc00000u;
  return bitcast<f32>(word);
}
`,V=`
fn morphParametersValid() -> bool {
  let fraction = parameters[parametersOffset];
  let epsilon = parameters[parametersOffset + 1u];
  let tolerance = parameters[parametersOffset + 2u];
  return isFiniteValue(fraction) && isFiniteValue(epsilon) && isFiniteValue(tolerance) &&
    fraction >= 0.0 && fraction <= 1.0 &&
    epsilon >= ${D(F)} &&
    epsilon <= ${D(I)} &&
    tolerance >= ${D(L)} && tolerance <= 1.0;
}
`,H=`
${g}
fn morphRowValid(position: vec3f, scale: vec3f, rotation: vec4f, opacity: f32, color: vec4f) -> bool {
  return isSplatRowValid(position, scale, rotation, opacity) &&
    all(abs(position) <= vec3f(${D(N)})) &&
    all(scale >= vec3f(${D(j)})) &&
    all(scale <= vec3f(${D(M)})) &&
    max(scale.x, max(scale.y, scale.z)) <=
      min(scale.x, min(scale.y, scale.z)) * ${D(64)} &&
    isSplatFinite(color.x) && isSplatFinite(color.y) &&
    isSplatFinite(color.z) && isSplatFinite(color.w) &&
    all(color >= vec4f(0.0)) && all(color <= vec4f(1.0));
}
`,U=`
${S}
fn morphSum(partialSum: f32, localInvocationIndex: u32) -> f32 {
  ${b(`sum`)}
  let sum = partialSums[0];
  workgroupBarrier(); // All readers finish before another reduction reuses the array.
  return sum;
}
fn morphMax(partialSum: f32, localInvocationIndex: u32) -> f32 {
  ${b(`max`)}
  let maximum = partialSums[0];
  workgroupBarrier();
  return maximum;
}
`,ee=`
fn getMorphMass(logKernel: f32, sourceDual: f32, destinationDual: f32) -> f32 {
  if (logKernel == NO_PAIR) { return 0.0; }
  let logMass = (logKernel + destinationDual) + sourceDual;
  // Explicit normal-float32 cutoff keeps the output independent of subnormal flushing.
  if (logMass < -87.33654) { return 0.0; }
  return exp(logMass);
}
`,te=`
fn getMorphMarginalError(mass: f32, population: u32, lane: u32) -> f32 {
  // Three base-2^16 limbs retain 48 fractional bits of each published probability.
  // Each tree sum is exact: at most 128 terms and at most 17 bits per term (mass < 2).
  let scaled = ldexp(mass, 16);
  let coarse = floor(scaled);
  let scaledRemainder = ldexp(scaled - coarse, 16);
  let middle = floor(scaledRemainder);
  let fine = floor(ldexp(scaledRemainder - middle, 16));
  let fineTotal = u32(morphSum(fine, lane)) * population;
  let middleTotal = u32(morphSum(middle, lane)) * population + (fineTotal >> 16u);
  let coarseTotal = u32(morphSum(coarse, lane)) * population + (middleTotal >> 16u);
  if (population == 0u) { return 0.0; }

  // Subtract one from population * sum: the exact uniform target is 1/population.
  // Form the unsigned magnitude before converting back to float32 to avoid cancellation.
  var whole = i32(coarseTotal) - 65536;
  var remainder = ((middleTotal & 0xffffu) << 16u) | (fineTotal & 0xffffu);
  if (whole < 0) {
    whole = -whole;
    if (remainder != 0u) {
      whole -= 1;
      remainder = 0u - remainder;
    }
  }
  return (ldexp(f32(whole), -16) + ldexp(f32(remainder), -48)) / f32(population);
}
`,ne=`
${C}
${g}
${O(3)}

struct MorphPolar {
  factor: mat3x3f,
  valid: bool,
}

fn morphSquaredNorm(matrix: mat3x3f) -> f32 {
  return dot(matrix[0], matrix[0]) + dot(matrix[1], matrix[1]) + dot(matrix[2], matrix[2]);
}

fn morphCovarianceFactor(axes: mat3x3f, scale: vec3f) -> mat3x3f {
  return mat3x3f(axes[0] * scale.x, axes[1] * scale.y, axes[2] * scale.z);
}

fn getMorphPolar(crossFactor: mat3x3f) -> MorphPolar {
  let identity = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  var orthogonal = crossFactor;
  // Scaled Newton polar iteration; singular values update by
  // s -> (gamma*s + 1/(gamma*s))/2, preserving the singular vector bases.
  for (var iteration = 0u; iteration < 12u; iteration++) {
    let residual = morphSquaredNorm(transpose(orthogonal) * orthogonal - identity);
    if (iteration > 0u && residual <= 4.0e-14) { break; }
    let first = cross(orthogonal[1], orthogonal[2]);
    let second = cross(orthogonal[2], orthogonal[0]);
    let third = cross(orthogonal[0], orthogonal[1]);
    let determinantValue = dot(orthogonal[0], first);
    if (!(determinantValue > 0.0) || !isFiniteValue(determinantValue)) {
      return MorphPolar(identity, false);
    }
    let inverseTranspose = mat3x3f(first, second, third) * (1.0 / determinantValue);
    let gamma = sqrt(sqrt(morphSquaredNorm(inverseTranspose) / morphSquaredNorm(orthogonal)));
    orthogonal = orthogonal * (0.5 * gamma) + inverseTranspose * (0.5 / gamma);
  }
  let gramError = identity - transpose(orthogonal) * orthogonal;
  let residual = morphSquaredNorm(gramError);
  if (!isFiniteValue(residual) || residual > 4.0e-12) {
    return MorphPolar(identity, false);
  }
  // In the quadratic convergence region, apply the near-identity polar correction before
  // multiplying by the unnormalized scale. An early exit alone can leave a costly scale bias.
  orthogonal = orthogonal + (orthogonal * gramError) * 0.5;
  let refinedResidual = morphSquaredNorm(transpose(orthogonal) * orthogonal - identity);
  return MorphPolar(orthogonal, isFiniteValue(refinedResidual) && refinedResidual <= 9.0e-13);
}

// The symmetric eigenvectors describe an unoriented basis. Reconstruct a right-handed basis
// from its first two axes and choose the largest quaternion component for stable conversion.
fn morphRotation(first: vec3f, second: vec3f) -> vec4f {
  let third = cross(first, second);
  let diagonal = vec3f(first.x, second.y, third.z);
  let trace = diagonal.x + diagonal.y + diagonal.z;
  let scalar = vec3f(second.z - third.y, third.x - first.z, first.y - second.x);
  let components = vec4f(1.0 + trace, vec3f(1.0 - trace) + 2.0 * diagonal);
  let largest = max(max(components.x, components.y), max(components.z, components.w));
  var rotation = vec4f(components.x, scalar);
  if (largest == components.y && largest != components.x) {
    rotation = vec4f(scalar.x, components.y, first.y + second.x, first.z + third.x);
  } else if (largest == components.z && largest != components.x) {
    rotation = vec4f(scalar.y, first.y + second.x, components.z, second.z + third.y);
  } else if (largest == components.w && largest != components.x) {
    rotation = vec4f(scalar.z, first.z + third.x, second.z + third.y, components.w);
  }
  let normalized = getSplatUnitQuaternion(rotation);
  return select(normalized, -normalized, normalized.x < 0.0);
}

struct MorphPair {
  logKernel: f32,
  scale: vec3f,
  rotation: vec4f,
}

fn getMorphPair(
  displacement: vec3f,
  sourceScale: vec3f,
  sourceRotation: vec4f,
  destinationScale: vec3f,
  destinationRotation: vec4f,
  fraction: f32,
  epsilon: f32
) -> MorphPair {
  let missing = MorphPair(NO_PAIR, vec3f(0.0), vec4f(1.0, 0.0, 0.0, 0.0));
  let sourceAxes = getSplatRotationMatrix(sourceRotation);
  let destinationAxes = getSplatRotationMatrix(destinationRotation);
  let centreCost = dot(displacement, displacement);
  if (all(sourceAxes[0] == destinationAxes[0]) &&
      all(sourceAxes[1] == destinationAxes[1]) &&
      all(sourceAxes[2] == destinationAxes[2])) {
    // The common axes cancel exactly. Keep small differences in the original scale words.
    let scaleDifference = destinationScale - sourceScale;
    let scaledCost = (centreCost + dot(scaleDifference, scaleDifference)) / epsilon;
    if (!isFiniteValue(scaledCost) ||
        scaledCost > ${D(P)}) { return missing; }
    // Form the interpolation from the nearer endpoint to preserve thin scales near t = 1.
    let scale = select(
      sourceScale + fraction * scaleDifference,
      destinationScale - (1.0 - fraction) * scaleDifference,
      fraction > 0.5
    );
    let rotation = getSplatUnitQuaternion(select(sourceRotation, destinationRotation, fraction == 1.0));
    return MorphPair(-scaledCost, scale, rotation);
  }
  let sourceMaximum = max(sourceScale.x, max(sourceScale.y, sourceScale.z));
  let destinationMaximum = max(destinationScale.x, max(destinationScale.y, destinationScale.z));
  let sourceFactor = morphCovarianceFactor(sourceAxes, sourceScale);
  let destinationFactor = morphCovarianceFactor(destinationAxes, destinationScale);
  // Q = polar(H^T F). Positive scalar rescaling leaves Q unchanged. F^T H Q is SPD,
  // so ||F-HQ||_F^2 is the Bures term and blending the aligned factors gives the W2 geodesic.
  let polar = getMorphPolar(
    transpose(destinationFactor * (1.0 / destinationMaximum)) *
    (sourceFactor * (1.0 / sourceMaximum))
  );
  if (!polar.valid) { return missing; }
  let aligned = destinationFactor * polar.factor;
  let scaledCost = (centreCost + morphSquaredNorm(sourceFactor - aligned)) / epsilon;
  if (!isFiniteValue(scaledCost) || scaledCost > ${D(P)}) {
    return missing;
  }
  if (fraction == 0.0) {
    return MorphPair(-scaledCost, sourceScale, getSplatUnitQuaternion(sourceRotation));
  }
  if (fraction == 1.0) {
    return MorphPair(-scaledCost, destinationScale, getSplatUnitQuaternion(destinationRotation));
  }
  let normalization = max(sourceMaximum, destinationMaximum);
  let blended = sourceFactor * ((1.0 - fraction) / normalization) + aligned * (fraction / normalization);
  let covariance = blended * transpose(blended);
  // Shared solver uses row-major arrays and reads the lower triangle.
  var triangle = array<f32, 9>(
    covariance[0][0], 0.0, 0.0,
    covariance[0][1], covariance[1][1], 0.0,
    covariance[0][2], covariance[1][2], covariance[2][2]
  );
  var vectors: array<f32, 9>;
  let eigen = getSymmetricEigen_3(&triangle, &vectors, 3u, 12u, 1.0e-7);
  let values = vec3f(eigen.values[0], eigen.values[1], eigen.values[2]);
  if (eigen.status != 0u || !all(values > vec3f(0.0))) { return missing; }
  let first = vec3f(vectors[0], vectors[3], vectors[6]);
  let second = vec3f(vectors[1], vectors[4], vectors[7]);
  return MorphPair(-scaledCost, sqrt(values) * normalization, morphRotation(first, second));
}
`,W=8,G=e=>`stateOffset + ${z[e]}u`;function K(e,t,n,r,i=!1,a=!1){let o=n*r,c=n+r,[,u]=x(n),f=e.device.limits;l(t,`storage bindings`,o>0?W:a?7:6,f.maxStorageBuffersPerShaderStage),l(t,`workgroupSize (X)`,u,f.maxComputeWorkgroupSizeX),l(t,`workgroupSize (invocations)`,u,f.maxComputeInvocationsPerWorkgroup),l(t,`workgroup storage byteLength`,u*Float32Array.BYTES_PER_ELEMENT,f.maxComputeWorkgroupStorageSize);let p=Math.ceil(n/8)*Math.ceil(r/8);d(t,`maxComputeWorkgroupsPerDimension`,f.maxComputeWorkgroupsPerDimension),l(t,`dispatch workgroups`,o===0?1:Math.max(c,i?p:0),f.maxComputeWorkgroupsPerDimension**3);let m=o===0?[[`one-sided rows`,c*16]]:[[`sourceRows`,n*16],[`destinationRows`,r*16],[`pairs`,o*8],[`potentials`,c],[`state`,8],[`dispatch`,12]];for(let[n,r]of m){let i=r*Uint32Array.BYTES_PER_ELEMENT;s(e.device,t,n,i,`requires storage for the exhaustive splat transport tables`),l(t,`${n} buffer byteLength`,i,f.maxBufferSize,`maxBufferSize`)}}function q(e,t,n,r,i){let a=w,o=r.colors,s=o.format===`unorm8x4`?{name:`colors`,view:o,type:`u32`,access:`read`}:a(`colors`,o);return E(e,{id:`${t}-prepare-${n}`,operation:t,invocationCount:r.positions.length,bindings:[a(`positions`,r.positions),a(`scales`,r.scales),a(`rotations`,r.rotations),a(`opacities`,r.opacities),s,...r.mask?[a(`mask`,r.mask)]:[],a(`prepared`,i,`read_write`)],declarations:B+H,body:`
      let rowBase = preparedOffset + index * ROW_WORDS;
      prepared[rowBase + ROW_ELIGIBILITY] = 0.0;
      ${r.mask?`if (mask[maskOffset + index] == 0u) { return; }`:``}
      let positionBase = positionsOffset + 3u * index;
      let scaleBase = scalesOffset + 3u * index;
      let rotationBase = rotationsOffset + 4u * index;
      let position = vec3f(positions[positionBase], positions[positionBase + 1u], positions[positionBase + 2u]);
      let scale = vec3f(scales[scaleBase], scales[scaleBase + 1u], scales[scaleBase + 2u]);
      let rotation = vec4f(rotations[rotationBase], rotations[rotationBase + 1u],
        rotations[rotationBase + 2u], rotations[rotationBase + 3u]);
      let opacity = opacities[opacitiesOffset + index];
      ${o.format===`unorm8x4`?`let color = unpack4x8unorm(colors[colorsOffset + index]);`:`let colorBase = colorsOffset + 4u * index;
             let color = vec4f(colors[colorBase], colors[colorBase + 1u], colors[colorBase + 2u], colors[colorBase + 3u]);`}
      if (!morphRowValid(position, scale, rotation, opacity, color)) {
        prepared[rowBase + ROW_ELIGIBILITY] = -1.0;
        return;
      }
      prepared[rowBase + ROW_ELIGIBILITY] = 1.0;
      prepared[rowBase + ROW_OPACITY] = opacity;
      for (var axis = 0u; axis < 3u; axis++) {
        prepared[rowBase + axis] = position[axis];
        prepared[rowBase + ROW_SCALE + axis] = scale[axis];
      }
      for (var component = 0u; component < 4u; component++) {
        prepared[rowBase + ROW_ROTATION + component] = rotation[component];
        prepared[rowBase + ROW_COLOR + component] = color[component];
      }
    `})}function J(e,t,n,i,a,o,s,c){let l=n.positions.length,u=i.positions.length,d=l*u,f=l+u,[p,m]=x(l),[h]=x(u),[g]=x(f),_=Math.ceil(u/8),v=Math.ceil(l/8),y=c?.tiled??!1,b=(n,i)=>r(e,`${t}-${n}`,`float32`,i),S=b(`source-rows`,l*16),D=b(`destination-rows`,u*16),O=b(`pairs`,d*8),A=b(`potentials`,f),j=c?.state??r(e,`${t}-state`,`uint32`,8),M=T(e,{id:`${t}-round-dispatch`,operation:t,shapes:[[p,m],[h,m],[g,m],[d]]}),N=`override SOURCE_COUNT: u32; override DESTINATION_COUNT: u32;`,P={SOURCE_COUNT:l,DESTINATION_COUNT:u},F={guardIndex:!1,workgroupSize:m},I=`if (workgroupIndex >= INVOCATION_COUNT / ${m}u) { return; }`,L=w,R=L(`parameters`,a),z=[L(`sourceRows`,S),L(`destinationRows`,D)],H=L(`state`,j),W=L(`state`,j,`read_write`),K=L(`state`,j,`atomic`),J=L(`pairs`,O),Y=L(`transportMass`,s.transportMass),X=(n,r)=>E(e,{id:`${t}-${n}`,operation:t,...r}),Z=[q(e,t,`source`,n,S),q(e,t,`destination`,i,D),X(`initialize`,{...F,invocationCount:m,bindings:[...z,W,L(`potentials`,A,`read_write`)],declarations:N+B+U,constants:P,body:`
        var sourceFlag = 0.0;
        var destinationFlag = 0.0;
        if (index < SOURCE_COUNT) {
          sourceFlag = sourceRows[sourceRowsOffset + index * ROW_WORDS + ROW_ELIGIBILITY];
          potentials[potentialsOffset + index] = 0.0;
        }
        if (index < DESTINATION_COUNT) {
          destinationFlag = destinationRows[destinationRowsOffset + index * ROW_WORDS + ROW_ELIGIBILITY];
          potentials[potentialsOffset + SOURCE_COUNT + index] = 0.0;
        }
        let validSource = morphSum(max(0.0, sourceFlag), localInvocationIndex);
        let validDestination = morphSum(max(0.0, destinationFlag), localInvocationIndex);
        let invalid = morphSum(max(0.0, -sourceFlag) + max(0.0, -destinationFlag), localInvocationIndex);
        if (localInvocationIndex == 0u) {
          state[${G(`sourceCount`)}] = u32(validSource);
          state[${G(`destinationCount`)}] = u32(validDestination);
          state[${G(`invalidCount`)}] = u32(invalid);
          state[${G(`unresolvedCount`)}] = 0u;
          state[${G(`canSolve`)}] = 0u;
          state[${G(`iterationCount`)}] = 0u;
          state[${G(`converged`)}] = 0u;
          state[${G(`error`)}] = bitcast<u32>(morphMissing());
        }
      `}),X(`prepare-pairs`,{invocationCount:y?v*_*64:d,workgroupSize:y?64:void 0,bindings:[...z,R,L(`pairs`,O,`read_write`),K],declarations:(y?N+`override TILE_COLUMNS: u32;`:`override DESTINATION_COUNT: u32;`)+B+ne+V,constants:y?{...P,TILE_COLUMNS:_}:{DESTINATION_COUNT:u},body:`
        ${y?`
          let sourceIndex = (workgroupIndex / TILE_COLUMNS) * 8u +
            localInvocationIndex / 8u;
          let destinationIndex = (workgroupIndex % TILE_COLUMNS) * 8u +
            localInvocationIndex % 8u;
          if (sourceIndex >= SOURCE_COUNT || destinationIndex >= DESTINATION_COUNT) { return; }
          let sourceBase = sourceRowsOffset + ROW_WORDS * sourceIndex;
          let destinationBase = destinationRowsOffset + ROW_WORDS * destinationIndex;
          let pairBase = pairsOffset + (sourceIndex * DESTINATION_COUNT + destinationIndex) * PAIR_WORDS;
        `:`
          let sourceBase = sourceRowsOffset + ROW_WORDS * (index / DESTINATION_COUNT);
          let destinationBase = destinationRowsOffset + ROW_WORDS * (index % DESTINATION_COUNT);
          let pairBase = pairsOffset + index * PAIR_WORDS;
        `}
        pairs[pairBase] = NO_PAIR;
        if (sourceRows[sourceBase + ROW_ELIGIBILITY] <= 0.0 ||
            destinationRows[destinationBase + ROW_ELIGIBILITY] <= 0.0 ||
            !morphParametersValid()) { return; }
        let sourcePosition = vec3f(sourceRows[sourceBase], sourceRows[sourceBase + 1u],
          sourceRows[sourceBase + 2u]);
        let destinationPosition = vec3f(destinationRows[destinationBase], destinationRows[destinationBase + 1u],
          destinationRows[destinationBase + 2u]);
        let sourceScaleBase = sourceBase + ROW_SCALE;
        let destinationScaleBase = destinationBase + ROW_SCALE;
        let sourceRotationBase = sourceBase + ROW_ROTATION;
        let destinationRotationBase = destinationBase + ROW_ROTATION;
        let pair = getMorphPair(
          destinationPosition - sourcePosition,
          vec3f(sourceRows[sourceScaleBase], sourceRows[sourceScaleBase + 1u], sourceRows[sourceScaleBase + 2u]),
          vec4f(sourceRows[sourceRotationBase], sourceRows[sourceRotationBase + 1u],
            sourceRows[sourceRotationBase + 2u], sourceRows[sourceRotationBase + 3u]),
          vec3f(destinationRows[destinationScaleBase], destinationRows[destinationScaleBase + 1u],
            destinationRows[destinationScaleBase + 2u]),
          vec4f(destinationRows[destinationRotationBase], destinationRows[destinationRotationBase + 1u],
            destinationRows[destinationRotationBase + 2u], destinationRows[destinationRotationBase + 3u]),
          parameters[parametersOffset], parameters[parametersOffset + 1u]
        );
        if (pair.logKernel == NO_PAIR) {
          atomicAdd(&state[${G(`unresolvedCount`)}], 1u);
          return;
        }
        pairs[pairBase] = pair.logKernel;
        for (var axis = 0u; axis < 3u; axis++) {
          pairs[pairBase + PAIR_SCALES + axis] = pair.scale[axis];
        }
        for (var component = 0u; component < 4u; component++) {
          pairs[pairBase + PAIR_ROTATION + component] = pair.rotation[component];
        }
      `}),X(`center-log-kernel`,{...F,invocationCount:p,bindings:[L(`pairs`,O,`read_write`)],declarations:`override DESTINATION_COUNT: u32;`+B+U,constants:{DESTINATION_COUNT:u},body:`
        ${I}
        let lane = localInvocationIndex;
        let pairBase = pairsOffset + PAIR_WORDS * (workgroupIndex * DESTINATION_COUNT + lane);
        var logKernel = NO_PAIR;
        if (lane < DESTINATION_COUNT) { logKernel = pairs[pairBase]; }
        let rowMaximum = morphMax(logKernel, lane);
        if (logKernel != NO_PAIR) {
          // A constant per row is absorbed by its dual and leaves the balanced plan unchanged.
          pairs[pairBase] = logKernel - rowMaximum;
        }
      `}),X(`arm-sinkhorn`,{invocationCount:1,bindings:[W,R,M.binding],declarations:C+V,body:`
        if (morphParametersValid() && state[${G(`sourceCount`)}] != 0u &&
            state[${G(`destinationCount`)}] != 0u && state[${G(`unresolvedCount`)}] == 0u) {
          state[${G(`canSolve`)}] = 1u;
          ${M.armWGSL}
        } else {
          ${M.disarmWGSL}
        }
      `})],Q=(e,t)=>{let n=e===`source`,r=n?`row * DESTINATION_COUNT + lane`:`lane * DESTINATION_COUNT + row`,i=n?`SOURCE_COUNT + lane`:`lane`,a=n?`row`:`SOURCE_COUNT + row`,o=G(n?`sourceCount`:`destinationCount`);return X(`update-${e}-${t}`,{...F,...M.getGate(+!n),invocationCount:n?p:h,bindings:[J,L(`potentials`,A,`read_write`),H],declarations:N+B+U,constants:P,body:`
        ${I}
        let row = workgroupIndex;
        let lane = localInvocationIndex;
        var logTerm = NO_PAIR;
        if (lane < ${n?`DESTINATION_COUNT`:`SOURCE_COUNT`}) {
          let logKernel = pairs[pairsOffset + PAIR_WORDS * (${r})];
          if (logKernel != NO_PAIR) {
            logTerm = logKernel + potentials[potentialsOffset + ${i}];
          }
        }
        let maximum = morphMax(logTerm, lane);
        let normalizer = morphSum(select(0.0, exp(logTerm - maximum), logTerm != NO_PAIR), lane);
        if (lane == 0u && normalizer > 0.0) {
          potentials[potentialsOffset + ${a}] =
            -(maximum + log(normalizer)) - log(f32(state[${o}]));
        }
      `})},$=e=>{let t=e===void 0;return X(t?`publish-initial-plan`:`publish-plan-${e}`,{...t?{}:M.getGate(3),invocationCount:d,bindings:[J,...t?[]:[L(`potentials`,A)],W,L(`transportMass`,s.transportMass,`read_write`)],declarations:t?B:N+B+ee,constants:t?void 0:P,body:`
        let logKernel = pairs[pairsOffset + index * PAIR_WORDS];
        let canSolve = state[${G(`canSolve`)}] != 0u;
        if (index == 0u && canSolve) { state[${G(`error`)}] = 0u; }
        var mass = 0.0;
        if (canSolve && logKernel != NO_PAIR) {
          ${t?`mass = 1.0 / f32(state[${G(`sourceCount`)}] * state[${G(`destinationCount`)}]);`:`mass = getMorphMass(logKernel, potentials[potentialsOffset + index / DESTINATION_COUNT],
                  potentials[potentialsOffset + SOURCE_COUNT + index % DESTINATION_COUNT]);`}
        }
        transportMass[transportMassOffset + index] = mass;
      `})},re=e=>X(e===void 0?`measure-published-marginals`:`measure-marginals-${e}`,{...F,...e===void 0?{}:M.getGate(2),invocationCount:g,bindings:[...z,Y,K],declarations:N+B+U+te,constants:P,body:`
        ${I}
        let marginalRow = workgroupIndex;
        let lane = localInvocationIndex;
        let canSolve = atomicLoad(&state[${G(`canSolve`)}]) != 0u;
        var pairMass = 0.0;
        var population = 0u;
        if (canSolve) {
          if (marginalRow < SOURCE_COUNT) {
            if (sourceRows[sourceRowsOffset + marginalRow * ROW_WORDS + ROW_ELIGIBILITY] > 0.0) {
              population = atomicLoad(&state[${G(`sourceCount`)}]);
              if (lane < DESTINATION_COUNT) {
                pairMass = transportMass[transportMassOffset + marginalRow * DESTINATION_COUNT + lane];
              }
            }
          } else {
            let destinationRow = marginalRow - SOURCE_COUNT;
            if (destinationRows[destinationRowsOffset + destinationRow * ROW_WORDS + ROW_ELIGIBILITY] > 0.0) {
              population = atomicLoad(&state[${G(`destinationCount`)}]);
              if (lane < SOURCE_COUNT) {
                pairMass = transportMass[transportMassOffset + lane * DESTINATION_COUNT + destinationRow];
              }
            }
          }
        }
        let error = getMorphMarginalError(pairMass, population, lane);
        if (lane == 0u && canSolve) {
          // Nonnegative float32 words have unsigned order.
          atomicMax(&state[${G(`error`)}], bitcast<u32>(error));
        }
      `});Z.push($(),re());for(let e=0;e<o;e++)Z.push(Q(`source`,e),Q(`destination`,e),$(e),re(e),X(`check-convergence-${e}`,{invocationCount:1,bindings:[W,R,M.binding],body:`
          // This node owns the indirect arguments; it cannot itself bind them for dispatch.
          if (state[${G(`canSolve`)}] != 0u && state[${G(`converged`)}] == 0u) {
            state[${G(`iterationCount`)}] += 1u;
            let maximum = bitcast<f32>(state[${G(`error`)}]);
            if (maximum <= parameters[parametersOffset + 2u]) {
              state[${G(`converged`)}] = 1u;
              ${M.disarmWGSL}
            }
          }
        `}));let ie=y?L(`globalPopulation`,c.globalPopulation):H,ae=y?`globalPopulation[globalPopulationOffset + 0u]`:`state[${G(`sourceCount`)}]`,oe=y?`globalPopulation[globalPopulationOffset + 1u]`:`state[${G(`destinationCount`)}]`;return{nodes:Z,publication:[...y?[X(`weight-block-mass`,{invocationCount:d,bindings:[H,ie,L(`transportMass`,s.transportMass,`read_write`)],declarations:k,body:`
          let weight = min(
            morphBlockShare(state[${G(`sourceCount`)}], ${ae}),
            morphBlockShare(state[${G(`destinationCount`)}], ${oe})
          );
          let massIndex = transportMassOffset + index;
          let weightedMass = transportMass[massIndex] * weight;
          // Multiplying a normal local probability by the block share can make it subnormal.
          transportMass[massIndex] = select(0.0, weightedMass, bitcast<u32>(weightedMass) >= 0x00800000u);
        `})]:[],X(`publish-shape`,{invocationCount:d,bindings:[J,Y,L(`scales`,s.scales,`read_write`),L(`rotations`,s.rotations,`read_write`),L(`validity`,s.validity,`read_write`),L(`sourceIndices`,s.sourceRows,`read_write`),L(`destinationIndices`,s.destinationRows,`read_write`)],declarations:`override DESTINATION_COUNT: u32;`+B+(y?`override SOURCE_ROW_BASE: u32; override DESTINATION_ROW_BASE: u32;`:``),constants:y?{DESTINATION_COUNT:u,SOURCE_ROW_BASE:c.sourceRowBase,DESTINATION_ROW_BASE:c.destinationRowBase}:{DESTINATION_COUNT:u},body:`
        let pairBase = pairsOffset + index * PAIR_WORDS;
        var scale = vec3f(0.0);
        var rotation = vec4f(1.0, 0.0, 0.0, 0.0);
        let valid = transportMass[transportMassOffset + index] > 0.0;
        if (valid) {
          let scaleBase = pairBase + PAIR_SCALES;
          let rotationBase = pairBase + PAIR_ROTATION;
          scale = vec3f(pairs[scaleBase], pairs[scaleBase + 1u], pairs[scaleBase + 2u]);
          rotation = vec4f(pairs[rotationBase], pairs[rotationBase + 1u],
            pairs[rotationBase + 2u], pairs[rotationBase + 3u]);
        }
        for (var axis = 0u; axis < 3u; axis++) {
          scales[scalesOffset + 3u * index + axis] = scale[axis];
        }
        for (var component = 0u; component < 4u; component++) {
          rotations[rotationsOffset + 4u * index + component] = rotation[component];
        }
        validity[validityOffset + index] = select(0u, 1u, valid);
        sourceIndices[sourceIndicesOffset + index] = select(0xffffffffu, ${y?`SOURCE_ROW_BASE + `:``}index / DESTINATION_COUNT, valid);
        destinationIndices[destinationIndicesOffset + index] = select(0xffffffffu, ${y?`DESTINATION_ROW_BASE + `:``}index % DESTINATION_COUNT, valid);
      `}),X(`publish-attributes`,{invocationCount:d,bindings:[...z,R,ie,Y,L(`positions`,s.positions,`read_write`),L(`colors`,s.colors,`read_write`),L(`opacities`,s.opacities,`read_write`)],declarations:`override DESTINATION_COUNT: u32;`+B,constants:{DESTINATION_COUNT:u},body:`
        let mass = transportMass[transportMassOffset + index];
        let fraction = parameters[parametersOffset];
        let sourceBase = sourceRowsOffset + (index / DESTINATION_COUNT) * ROW_WORDS;
        let destinationBase = destinationRowsOffset + (index % DESTINATION_COUNT) * ROW_WORDS;
        var opacity = 0.0;
        if (mass > 0.0) {
          let sourceOpacity = sourceRows[sourceBase + ROW_OPACITY] * f32(${ae});
          let destinationOpacity = destinationRows[destinationBase + ROW_OPACITY] * f32(${oe});
          opacity = clamp(mass * mix(sourceOpacity, destinationOpacity, fraction), 0.0, 1.0);
        }
        opacities[opacitiesOffset + index] = opacity;
        for (var axis = 0u; axis < 3u; axis++) {
          var position = 0.0;
          if (mass > 0.0) {
            position = mix(sourceRows[sourceBase + axis], destinationRows[destinationBase + axis], fraction);
          }
          positions[positionsOffset + 3u * index + axis] = position;
        }
        for (var component = 0u; component < 4u; component++) {
          var color = 0.0;
          if (mass > 0.0) {
            color = mix(sourceRows[sourceBase + ROW_COLOR + component],
              destinationRows[destinationBase + ROW_COLOR + component], fraction);
          }
          colors[colorsOffset + 4u * index + component] = color;
        }
      `}),X(`publish-map`,{...F,invocationCount:p,bindings:[L(`destinationRows`,D),Y,L(`barycentricPositions`,s.barycentricPositions,`read_write`)],declarations:`override DESTINATION_COUNT: u32;`+B+U,constants:{DESTINATION_COUNT:u},body:`
        ${I}
        let row = workgroupIndex;
        let lane = localInvocationIndex;
        var mass = 0.0;
        var moment = vec3f(0.0);
        if (lane < DESTINATION_COUNT) {
          mass = transportMass[transportMassOffset + row * DESTINATION_COUNT + lane];
          if (mass > 0.0) {
            let destinationBase = destinationRowsOffset + lane * ROW_WORDS;
            moment = mass * vec3f(destinationRows[destinationBase],
              destinationRows[destinationBase + 1u], destinationRows[destinationBase + 2u]);
          }
        }
        let total = morphSum(mass, lane);
        let first = morphSum(moment.x, lane);
        let second = morphSum(moment.y, lane);
        let third = morphSum(moment.z, lane);
        if (lane == 0u) {
          var position = vec3f(morphMissing());
          if (total > 0.0) { position = vec3f(first, second, third) / total; }
          let rowBase = barycentricPositionsOffset + 3u * row;
          barycentricPositions[rowBase] = position.x;
          barycentricPositions[rowBase + 1u] = position.y;
          barycentricPositions[rowBase + 2u] = position.z;
        }
      `})],state:j}}function Y(e,t,n,r,i,a,o){K(e,t,n.positions.length,r.positions.length);let{nodes:s,publication:c,state:l}=J(e,t,n,r,i,a,o);s.push(...c);let u=w,d=u(`state`,l),f=o.status,p=e=>`state[${G(e)}]`,m=p(`canSolve`),h=p(`converged`),g=p(`invalidCount`),_=p(`unresolvedCount`),v=[[`iterationCount`,f.iterationCount,p(`iterationCount`)],[`converged`,f.converged,h],[`iterationLimitReached`,f.iterationLimitReached,`${m} * (1u - ${h})`],[`invalidCount`,f.invalidCount,g],[`unresolvedCount`,f.unresolvedCount,_],[`complete`,f.complete,`select(0u, ${h}, ${g} == 0u && ${_} == 0u)`],[`approximation`,f.approximation,m],[`maximumMarginalError`,o.maximumMarginalError,`bitcast<f32>(${p(`error`)})`]];for(let[n,r,i]of v)s.push(E(e,{id:`${t}-publish-${n}`,operation:t,invocationCount:1,bindings:[d,u(`scalarOut`,r,`read_write`)],body:`scalarOut[scalarOutOffset] = ${i};`}));return s}var X=[`iterationCount`,`converged`,`iterationLimitReached`,`invalidCount`,`unresolvedCount`,`complete`,`approximation`],Z={coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`};function Q(e,r,i){let a=t(e,r,Z),o=n(e,`destination`,i,a);return i!==void 0&&t(`${e} destinationSpatialContext`,o,Z),a}var $=[`positions`,`scales`,`rotations`,`opacities`,`colors`,`transportMass`,`validity`,`sourceRows`,`destinationRows`,`barycentricPositions`,`maximumMarginalError`,`status`],re=class{id;output;spatialContext;estimatedCommandNodeCount;source;destination;parameters;maximumIterations;bindingViews;constructor(t){let n=i(t,[`id`,`search`,`source`,`destination`,`spatialContext`,`destinationSpatialContext`,`parameters`,`maximumIterations`,`output`]),r=n.id??`gpu-splat-transport-morph`;this.id=r,e(r,n.search===`exhaustive`,`search must be 'exhaustive'`),this.spatialContext=Q(r,n.spatialContext,n.destinationSpatialContext),e(r,n.source!=null,`source must be given`),e(r,n.destination!=null,`destination must be given`);let a=y(n.source),s=y(n.destination),l=_(`${r} source`,a,{colors:!0}),h=_(`${r} destination`,s,{colors:!0});for(let[e,t]of[[`source.positions.length`,l],[`destination.positions.length`,h]])d(r,e,t,1,64);let g=l*h,b=n.maximumIterations??64;d(r,`maximumIterations`,b,0,256),this.maximumIterations=b,this.estimatedCommandNodeCount=19+5*b,p(r,this.estimatedCommandNodeCount);let{parameters:x}=n;f(x,[`float32`],`${r} parameters`,r),c(r,`parameters`,x,3),e(r,n.output!=null,`output must be given`);let S=i(n.output,$);v(r,S.status,X);let C=i(S.status,X),w=Object.freeze({...S,status:C}),T=[[`output.positions`,w.positions,`float32x3`,g],[`output.scales`,w.scales,`float32x3`,g],[`output.rotations`,w.rotations,`float32x4`,g],[`output.opacities`,w.opacities,`float32`,g],[`output.colors`,w.colors,`float32x4`,g],[`output.transportMass`,w.transportMass,`float32`,g],[`output.validity`,w.validity,`uint32`,g],[`output.sourceRows`,w.sourceRows,`uint32`,g],[`output.destinationRows`,w.destinationRows,`uint32`,g],[`output.barycentricPositions`,w.barycentricPositions,`float32x3`,l],[`output.maximumMarginalError`,w.maximumMarginalError,`float32`,1],...X.map(e=>[`output.status.${e}`,C[e],`uint32`,1])];for(let[e,t,n,i]of T)f(t,[n],`${r} ${e}`,r),c(r,e,t,i);let E=Object.fromEntries(T.map(([e,t])=>[e,t])),D=Object.fromEntries([...Object.entries(a).map(([e,t])=>[`source.${e}`,t]),...Object.entries(s).map(([e,t])=>[`destination.${e}`,t]),[`parameters`,x]]);m(r,E,D),o(r,E,{separateDispatches:!0});let O={"output.positions":w.positions,"output.opacities":w.opacities,"output.colors":w.colors},k={"output.scales":w.scales,"output.rotations":w.rotations,"output.validity":w.validity,"output.sourceRows":w.sourceRows,"output.destinationRows":w.destinationRows};o(r,O),o(r,k),u(r,{...O,...k,"output.barycentricPositions":w.barycentricPositions},{"output.transportMass":w.transportMass}),this.bindingViews={...D,...E},this.parameters=x,this.source=a,this.destination=s,this.output=w}getCommandNodes(e){return a(e,this.id,this.bindingViews),Y(e,this.id,this.source,this.destination,this.parameters,this.maximumIterations,this.output)}};export{K as a,U as c,k as d,J as i,z as l,Q as n,B as o,q as r,V as s,re as t,R as u};