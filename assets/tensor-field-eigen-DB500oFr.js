import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,O as i,_ as a,j as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as c,n as l}from"./construction-snapshot-DoJVhTks.js";import{t as u}from"./gpu-raster-DyQ7IG51.js";import{a as d,i as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{b as p,c as m,d as h,i as g,u as _}from"./raster-band-utils-CSuUYOxG.js";import{t as v}from"./dense-solve-wgsl-TACaV1qx.js";import{n as y}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{p as b,r as x}from"./wgsl-common-BKrfDSni.js";import{s as S,u as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as w,n as T}from"./raster-grid-metadata-DO6MhI3g.js";import{n as E}from"./define-run-CmSjKmXo.js";import{B as D,V as O}from"./pointer-overlay-BrluZLp7.js";import{jo as k}from"./entry-preview-BpX85BBF.js";var A=`tensor-field-eigen`,j=477218581,M=Math.fround(.001),N=Object.freeze({validity:1,converged:2,iterationLimitReached:4,iterationCountShift:8,iterationCountMask:3840});function P(t={},n=new Float32Array(1)){let r=t.convergenceTolerance??1e-6;return e(A,Number.isFinite(r)&&r>=0&&r<=M,`convergenceTolerance must be finite and in [0, 1e-3] at float32 precision`),e(A,n.length>=1,`target must have at least 1 float32 rows`),n[0]=r,n}function F(e,t,n,r,i=`tensorCount`){a(e,`dimension`,t,2,3),a(e,i,n,0,j),a(e,`maximumIterations`,r,0,10)}function I(e){let t=y(e),n=t.indexOf(`  // The stopping test runs`),r=t.indexOf(`    if (sweep == maximumSweeps)`,n),i=`  tolerance: f32
`,a=`    result.values[index] = (*matrix)[index * ${e}u + index];`;if(n<0||r<0||!t.includes(i)||!t.includes(a))throw Error(`${A} shared Jacobi solver must have its expected signature and blocks`);return`${t.slice(0,n).replace(i,`  tolerance: f32,
  scaleExponent: i32,
  originalDiagonal: vec3f,
  isolated: vec3<bool>
`)}
  for (var sweep = 0u; sweep <= maximumSweeps; sweep++) {
    if (hasTensorJacobiConverged(matrix, tolerance)) { break; }
${t.slice(r).replace(a,`    let value = (*matrix)[index * ${e}u + index];
    if (isolated[index]) {
      result.values[index] = originalDiagonal[index];
    } else if (!isFiniteValue(value) || (scaleExponent < 0 && abs(value) > 0x1.fffffep123)) {
      result.status = DENSE_SOLVE_NONFINITE;
      return result;
    } else {
      result.values[index] = ldexp(value, -scaleExponent);
    }`)}`}function L(e,t){let{id:n,dimension:r,tensorCount:i,maximumIterations:a,tensors:o,mask:s,parameters:c,output:l}=t,u=N;return S(e,{id:`${n}-solve`,operation:A,invocationCount:i,bindings:[{name:`tensors`,view:o,type:`f32`,access:`read`},{name:`parameters`,view:c,type:`f32`,access:`read`},...s?[{name:`mask`,view:s,type:`u32`,access:`read`}]:[],{name:`eigenvalues`,view:l.eigenvalues,type:`f32`,access:`read_write`},{name:`eigenvectors`,view:l.eigenvectors,type:`f32`,access:`read_write`},{name:`axes`,view:l.axes,type:`f32`,access:`read_write`},{name:`anisotropy`,view:l.anisotropy,type:`f32`,access:`read_write`},{name:`validity`,view:l.validity,type:`u32`,access:`read_write`}],constants:{MAXIMUM_ITERATIONS:a},declarations:`
${x}
${b}
${v}
const DIMENSION: u32 = ${r}u;
const MATRIX_STRIDE: u32 = ${r**2}u;
const TRIANGLE_STRIDE: u32 = ${r*(r+1)/2}u;
const MAXIMUM_TOLERANCE: f32 = ${C(M)};
override MAXIMUM_ITERATIONS: u32;
const TENSOR_HIGH_SCALE_EXPONENT: i32 = -4;

fn tensorMagnitude(values: vec3f) -> f32 {
  let magnitude = abs(values);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn getTensorScaleExponent(magnitude: f32) -> i32 {
  // WGSL permits ldexp to return zero at shifts <= -127, even for a normal result.
  return clamp(frexp(magnitude).exp, -126, 126);
}

fn readTensorDiagonal(matrix: ptr<function, array<f32, ${r**2}>>) -> vec3f {
  return vec3f((*matrix)[0], (*matrix)[${r+1}], ${r===3?`(*matrix)[8]`:`0.0`});
}

fn readTensorCouplings(matrix: ptr<function, array<f32, ${r**2}>>) -> vec3f {
  return vec3f((*matrix)[${r}], ${r===3?`(*matrix)[6], (*matrix)[7]`:`0.0, 0.0`});
}

fn hasTensorJacobiConverged(matrix: ptr<function, array<f32, ${r**2}>>, tolerance: f32) -> bool {
  let couplings = readTensorCouplings(matrix);
  let couplingMagnitude = tensorMagnitude(couplings);
  if (couplingMagnitude == 0.0) { return true; }
  if (tolerance == 0.0) { return false; }
  let diagonal = readTensorDiagonal(matrix);
  let diagonalMagnitude = tensorMagnitude(diagonal);
  if (diagonalMagnitude == 0.0) { return false; }
  // Scale the two norms independently and compare exponents before mantissas.
  let couplingExponent = getTensorScaleExponent(couplingMagnitude);
  let diagonalExponent = getTensorScaleExponent(diagonalMagnitude);
  let toleranceParts = frexp(tolerance);
  let couplingNorm = frexp(length(ldexp(couplings, vec3i(-couplingExponent))));
  let limitNorm = frexp(length(ldexp(diagonal, vec3i(-diagonalExponent))) * toleranceParts.fract);
  let couplingPower = couplingExponent + couplingNorm.exp;
  let limitPower = diagonalExponent + toleranceParts.exp + limitNorm.exp;
  return couplingPower < limitPower ||
    (couplingPower == limitPower && couplingNorm.fract <= limitNorm.fract);
}

fn tensorBoundaryCorrelation(coupling: f32, firstSlack: f32, secondSlack: f32) -> f32 {
  if (coupling == 0.0) { return 0.0; }
  // A zero diagonal in a PSD matrix requires its entire row to be zero.
  if (firstSlack == 0.0 || secondSlack == 0.0) { return 2.0; }
  return ldexp(coupling, -126) / sqrt(firstSlack * secondSlack);
}

fn tensorShiftIsPositiveSemidefinite(diagonal: vec3f, couplings: vec3f) -> bool {
  let slack = vec3f(0x1.fffffep1) - ldexp(diagonal, vec3i(-126));
  let correlation = vec3f(
    tensorBoundaryCorrelation(-couplings.x, slack.x, slack.y),
    tensorBoundaryCorrelation(-couplings.y, slack.x, slack.z),
    tensorBoundaryCorrelation(-couplings.z, slack.y, slack.z));
  // Reserve 32 float32 epsilons for uncertainty in the principal minors. An
  // isolated exact boundary diagonal is handled by the zero-row test above.
  let margin = 0x1p-18;
  if (tensorMagnitude(correlation) > 1.0 - margin) { return false; }
  let determinant = 1.0 - dot(correlation, correlation) +
    2.0 * correlation.x * correlation.y * correlation.z;
  return determinant > margin;
}

${I(r)}

fn publishInvalid(row: u32) {
  // contract-allow: single-invocation At most 3 eigenpairs in a local matrix.
  for (var axis = 0u; axis < DIMENSION; axis++) {
    eigenvalues[eigenvaluesOffset + row * DIMENSION + axis] = getNaN();
    axes[axesOffset + row * DIMENSION + axis] = getNaN();
  }
  // contract-allow: single-invocation At most 9 components in the local rotation.
  for (var component = 0u; component < MATRIX_STRIDE; component++) {
    eigenvectors[eigenvectorsOffset + row * MATRIX_STRIDE + component] = getNaN();
  }
  for (var measure = 0u; measure < 4u; measure++) {
    anisotropy[anisotropyOffset + row * 4u + measure] = getNaN();
  }
  validity[validityOffset + row] = 0u;
}

fn readEigenvector(vectors: ptr<function, array<f32, ${r**2}>>, column: u32) -> vec3f {
  return vec3f((*vectors)[column], (*vectors)[DIMENSION + column],
    ${r===3?`(*vectors)[2u * DIMENSION + column]`:`0.0`});
}

// The dominant component fixes the sign. Strict comparisons break magnitude ties in axis order.
fn orientAxis(direction: vec3f) -> vec3f {
  var dominant = direction.x;
  if (abs(direction.y) > abs(dominant)) { dominant = direction.y; }
  if (abs(direction.z) > abs(dominant)) { dominant = direction.z; }
  return select(direction, -direction, dominant < 0.0);
}

fn getTensorAnisotropy(spectrum: vec3f) -> vec4f {
  let largest = max(abs(spectrum.x), max(abs(spectrum.y), abs(spectrum.z)));
  if (largest == 0.0) { return vec4f(0.0); }
  // Work with ratios so neither sum of squares nor trace can overflow or underflow.
  let scaled = ldexp(spectrum, vec3i(-getTensorScaleExponent(largest)));
  let average = (scaled.x + scaled.y + scaled.z) / f32(DIMENSION);
  let centered = vec3f(scaled.xy - vec2f(average), select(0.0, scaled.z - average, DIMENSION == 3u));
  let fractional = sqrt((f32(DIMENSION) / f32(DIMENSION - 1u)) *
    dot(centered, centered) / dot(scaled, scaled));
  let magnitude = abs(scaled);
  let largerPair = max(magnitude.x, magnitude.y);
  let smallerPair = min(magnitude.x, magnitude.y);
  let major = max(largerPair, magnitude.z);
  let middle = max(smallerPair, min(largerPair, magnitude.z));
  let minor = min(smallerPair, magnitude.z);
  let trace = major + middle + minor;
  return vec4f(fractional, (major - middle) / trace, 2.0 * (middle - minor) / trace, 3.0 * minor / trace);
}
`,body:`
  ${s?`if (mask[maskOffset + index] == 0u) { publishInvalid(index); return; }`:``}
  let tolerance = parameters[parametersOffset];
  if (!isFiniteValue(tolerance) || tolerance < 0.0 || tolerance > MAXIMUM_TOLERANCE) {
    publishInvalid(index);
    return;
  }
  var matrix: array<f32, ${r**2}>;
  var vectors: array<f32, ${r**2}>;
  var largestEntry = 0.0;
  var inputElement = tensorsOffset + index * TRIANGLE_STRIDE;
  // Read the upper triangle in row order, writing the shared solver's lower triangle.
  // contract-allow: single-invocation At most 3 columns in a local matrix.
  for (var column = 0u; column < DIMENSION; column++) {
    // contract-allow: single-invocation At most 3 elements in a local matrix column.
    for (var row = column; row < DIMENSION; row++) {
      let value = tensors[inputElement];
      if (!isFiniteValue(value)) { publishInvalid(index); return; }
      matrix[row * DIMENSION + column] = value;
      largestEntry = max(largestEntry, abs(value));
      inputElement++;
    }
  }

  // Keep the usual input in original units to retain small diagonals in graded tensors.
  // At the extreme ends, rescale by an exact power of two to protect the rotations.
  let diagonal = readTensorDiagonal(&matrix);
  let couplings = readTensorCouplings(&matrix);
  let isolated = vec3<bool>(
    couplings.x == 0.0 && couplings.y == 0.0,
    couplings.x == 0.0 && couplings.z == 0.0,
    couplings.y == 0.0 && couplings.z == 0.0);
  var scaleExponent = 0;
  if (largestEntry > 0x1p125) {
    // The exact spectrum lies in range iff both shifted matrices are PSD.
    // Check before a tolerance or budget exit can hide a small overflowing coupling.
    if (!tensorShiftIsPositiveSemidefinite(diagonal, couplings) ||
        !tensorShiftIsPositiveSemidefinite(-diagonal, -couplings)) {
      publishInvalid(index);
      return;
    }
    let coupledMagnitude = max(tensorMagnitude(select(diagonal, vec3f(0.0), isolated)),
      tensorMagnitude(couplings));
    if (coupledMagnitude > 0x1p125) { scaleExponent = TENSOR_HIGH_SCALE_EXPONENT; }
  } else if (largestEntry > 0.0 && largestEntry < 0x1p-100) {
    scaleExponent = -getTensorScaleExponent(largestEntry);
  }
  if (scaleExponent != 0) {
    // contract-allow: single-invocation At most 9 components in a local matrix.
    for (var element = 0u; element < MATRIX_STRIDE; element++) {
      matrix[element] = ldexp(matrix[element], scaleExponent);
    }
  }
  var eigensystem = getSymmetricEigen_${r}(&matrix, &vectors, DIMENSION,
    MAXIMUM_ITERATIONS, tolerance, scaleExponent, diagonal, isolated);
  if (eigensystem.status != DENSE_SOLVE_OK && eigensystem.status != DENSE_SOLVE_NOT_CONVERGED) {
    publishInvalid(index);
    return;
  }
  var spectrum = vec3f(0.0);
  // contract-allow: single-invocation At most 3 eigenpairs in a local matrix.
  for (var axis = 0u; axis < DIMENSION; axis++) {
    let value = eigensystem.values[DIMENSION - 1u - axis];
    if (!isFiniteValue(value)) {
      publishInvalid(index);
      return;
    }
    spectrum[axis] = value;
  }
  let measures = getTensorAnisotropy(spectrum);
  let first = orientAxis(normalize(readEigenvector(&vectors, DIMENSION - 1u)));
  ${r===3?`
  let candidate = readEigenvector(&vectors, 1u);
  let second = orientAxis(normalize(candidate - dot(first, candidate) * first));
  let third = normalize(cross(first, second));
  var basis = mat3x3f(first, second, third);`:`
  var basis = mat2x2f(first.xy, vec2f(-first.y, first.x));`}
  // contract-allow: single-invocation At most 3 eigenpairs in a local matrix.
  for (var axis = 0u; axis < DIMENSION; axis++) {
    eigenvalues[eigenvaluesOffset + index * DIMENSION + axis] = spectrum[axis];
    axes[axesOffset + index * DIMENSION + axis] = sqrt(abs(spectrum[axis]));
    // contract-allow: single-invocation At most 3 components in a local eigenvector.
    for (var component = 0u; component < DIMENSION; component++) {
      eigenvectors[eigenvectorsOffset + index * MATRIX_STRIDE + axis * DIMENSION + component] = basis[axis][component];
    }
  }
  for (var measure = 0u; measure < 4u; measure++) {
    anisotropy[anisotropyOffset + index * 4u + measure] = measures[measure];
  }
  validity[validityOffset + index] = ${u.validity}u |
    select(${u.iterationLimitReached}u, ${u.converged}u, eigensystem.status == DENSE_SOLVE_OK) |
    (eigensystem.sweeps << ${u.iterationCountShift}u);
`})}function R(e,t){let{id:n,width:r,height:i,radius:a,column:o,row:s,columnValidity:c,rowValidity:l,tensors:u}=t;return S(e,{id:`${n}-structure`,operation:A,invocationCount:r*i,bindings:[{name:`columnGradient`,view:o,type:`f32`,access:`read`},{name:`rowGradient`,view:s,type:`f32`,access:`read`},{name:`columnValidity`,view:c,type:`u32`,access:`read`},{name:`rowValidity`,view:l,type:`u32`,access:`read`},{name:`tensors`,view:u,type:`f32`,access:`read_write`}],constants:{WIDTH:r,HEIGHT:i,RADIUS:a},declarations:`
${x}
${b}
override WIDTH: u32;
override HEIGHT: u32;
override RADIUS: u32;

fn readGradient(index: u32) -> vec2f {
  return vec2f(columnGradient[columnGradientOffset + index], rowGradient[rowGradientOffset + index]);
}

fn isGradientValid(index: u32, gradient: vec2f) -> bool {
  return columnValidity[columnValidityOffset + index] != 0u &&
    rowValidity[rowValidityOffset + index] != 0u &&
    isFiniteValue(gradient.x) && isFiniteValue(gradient.y);
}

fn restoreTensorComponent(component: f32, scaleExponent: i32) -> f32 {
  if (component == 0.0) { return 0.0; }
  let decomposed = frexp(component);
  let exponent = decomposed.exp + scaleExponent;
  if (exponent > 128) { return getNaN(); }
  if (exponent < -149) { return 0.0; }
  return ldexp(decomposed.fract, exponent);
}
`,body:`
  let destination = tensorsOffset + index * 3u;
  if (!isGradientValid(index, readGradient(index))) {
    // The solver rejects the row when any triangular element is nonfinite.
    tensors[destination] = getNaN();
    return;
  }
  let center = vec2i(i32(index % WIDTH), i32(index / WIDTH));
  let minimum = max(center - vec2i(i32(RADIUS)), vec2i(0));
  let maximum = min(center + vec2i(i32(RADIUS)), vec2i(i32(WIDTH) - 1, i32(HEIGHT) - 1));
  var largest = vec2f(0.0);
  var validCount = 0u;
  // contract-allow: single-invocation The validated GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SMOOTHING_RADIUS = 4 gives at most 9 rows.
  for (var row = minimum.y; row <= maximum.y; row++) {
    // contract-allow: single-invocation The validated GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SMOOTHING_RADIUS = 4 gives at most 9 columns.
    for (var column = minimum.x; column <= maximum.x; column++) {
      let neighbor = u32(row) * WIDTH + u32(column);
      let gradient = readGradient(neighbor);
      if (!isGradientValid(neighbor, gradient)) { continue; }
      largest = max(largest, abs(gradient));
      validCount++;
    }
  }
  // Separate component scales retain mixed products when the two gradients differ greatly.
  let scaleExponent = clamp(frexp(largest).exp, vec2i(-126), vec2i(126));
  var sum = vec3f(0.0);
  // contract-allow: single-invocation The validated GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SMOOTHING_RADIUS = 4 gives at most 9 rows.
  for (var row = minimum.y; row <= maximum.y; row++) {
    // contract-allow: single-invocation The validated GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SMOOTHING_RADIUS = 4 gives at most 9 columns.
    for (var column = minimum.x; column <= maximum.x; column++) {
      let neighbor = u32(row) * WIDTH + u32(column);
      let gradient = readGradient(neighbor);
      if (!isGradientValid(neighbor, gradient)) { continue; }
      let scaled = ldexp(gradient, -scaleExponent);
      sum += vec3f(scaled.x * scaled.x, scaled.x * scaled.y, scaled.y * scaled.y);
    }
  }
  let mean = sum / f32(validCount);
  tensors[destination] = restoreTensorComponent(mean.x, 2 * scaleExponent.x);
  tensors[destination + 1u] = restoreTensorComponent(mean.y, scaleExponent.x + scaleExponent.y);
  tensors[destination + 2u] = restoreTensorComponent(mean.z, 2 * scaleExponent.y);
`})}var z=`
fn getTensorSuperquadric(spectrum: vec3f) -> vec4f {
  let minimum = select(spectrum.y, spectrum.z, DIMENSION == 3u);
  let largest = max(abs(spectrum.x), abs(minimum));
  if (largest == 0.0) { return vec4f(1.0, 1.0, 1.0, 0.0); }
  let exponent = clamp(frexp(largest).exp, -126, 126);
  let normalized = ldexp(spectrum, vec3i(-exponent)) / ldexp(largest, -exponent);
  let mixedSigns = spectrum.x > 0.0 && minimum < 0.0;
  if (DIMENSION == 2u) {
    // Interpolate the signed superellipse power from a circle to a degenerate
    // rectangle for equal signs, or from a diamond to a four-pointed star for mixed signs.
    let ratio = min(abs(normalized.x), abs(normalized.y));
    let power = select(ratio, 2.0 + 2.0 * ratio, mixedSigns);
    return vec4f(power, power, power, 0.0);
  }

  // The shape map is symmetric under negation and reversal of the eigenvalue order.
  let reversed = spectrum.x < -spectrum.z;
  let ordered = select(normalized, -normalized.zyx, reversed);
  var exponents: vec3f;
  var poleAxis: f32;
  if (mixedSigns) {
    // In the positive-dominant half of the (u,v) square, write the normalized
    // spectrum as (1, middle, -opposite). Then (u,v) = ((1+middle)/2, 1-(middle+opposite)/2).
    // These affine formulas are the barycentric blends of the three mixed-sign
    // triangles in this half, including the hybrid (0,4,2) at (u,v) = (0.5,0.5).
    let middle = ordered.y;
    let opposite = -ordered.z;
    let beta = 2.0 + 2.0 * opposite;
    if (select(spectrum.y, -spectrum.y, reversed) < 0.0) {
      exponents = vec3f(1.0 - opposite - middle, beta, 2.0 - 2.0 * middle);
      poleAxis = 0.0;
    } else {
      exponents = vec3f(middle, beta, 2.0 + 2.0 * min(middle, opposite));
      poleAxis = 2.0;
    }
  } else {
    let trace = ordered.x + ordered.y + ordered.z;
    let linear = (ordered.x - ordered.y) / trace;
    let planar = 2.0 * (ordered.y - ordered.z) / trace;
    let beta = max(0.0, 1.0 - max(linear, planar));
    exponents = vec3f(1.0 - min(linear, planar), beta, beta);
    poleAxis = select(2.0, 0.0, linear >= planar);
  }
  return vec4f(exponents, select(poleAxis, 2.0 - poleAxis, reversed));
}
`;function B(e,t){let{id:n,dimension:r,tensorCount:i,output:a}=t;return S(e,{id:`${n}-superquadric`,operation:A,invocationCount:i,bindings:[{name:`eigenvalues`,view:a.eigenvalues,type:`f32`,access:`read`},{name:`validity`,view:a.validity,type:`u32`,access:`read`},{name:`superquadric`,view:a.superquadric,type:`f32`,access:`read_write`}],declarations:`
${x}
const DIMENSION: u32 = ${r}u;
${z}
`,body:`
  let validityWord = validity[validityOffset + index];
  var shape = vec4f(getNaN());
  if ((validityWord & ${N.validity}u) != 0u) {
    let source = eigenvaluesOffset + DIMENSION * index;
    let spectrum = vec3f(eigenvalues[source], eigenvalues[source + 1u],
      ${r===3?`eigenvalues[source + 2u]`:`0.0`});
    shape = getTensorSuperquadric(spectrum);
  }
  let destination = superquadricOffset + 4u * index;
  superquadric[destination] = shape.x;
  superquadric[destination + 1u] = shape.y;
  superquadric[destination + 2u] = shape.z;
  superquadric[destination + 3u] = shape.w;
`})}var V=8,H=class{id;estimatedCommandNodeCount;dimension;tensorCount;maximumIterations;parameters;mask;tensors;gradient;output;constructor(t){let n=l(t,[`id`,`dimension`,`tensorCount`,`tensors`,`gradient`,`maximumIterations`,`parameters`,`mask`,`output`]),r=n.id??`tensor-field-eigen`;if(this.id=r,this.dimension=n.dimension,this.maximumIterations=n.maximumIterations??10,this.parameters=n.parameters,this.mask=n.mask,this.tensors=n.tensors,e(r,n.gradient!=null&&this.tensors===void 0&&n.tensorCount===void 0||n.gradient===void 0&&this.tensors!=null,`tensors or gradient must supply exactly one input; tensorCount belongs to the tensors route`),e(r,n.output!=null,`output must supply the six result views`),this.output=l(n.output,[`eigenvalues`,`eigenvectors`,`axes`,`anisotropy`,`superquadric`,`validity`]),n.gradient){let t=l(n.gradient,[`grid`,`column`,`row`,`smoothingRadius`]);e(r,this.dimension===2,`dimension must be 2 for gradient input`),e(r,t.grid?.affine!=null,`gradient.grid must provide raster metadata with a six-value affine`),e(r,t.column?.storage!=null,`gradient.column must be a raster band with storage`),e(r,t.row?.storage!=null,`gradient.row must be a raster band with storage`),this.gradient=Object.freeze({grid:T(t.grid),column:Object.freeze(m(t.column)),row:Object.freeze(m(t.row)),smoothingRadius:t.smoothingRadius??0}),this.tensorCount=w(`${r} gradient`,this.gradient.grid),a(r,`gradient.smoothingRadius`,this.gradient.smoothingRadius,0,4),W(r,`gradient.column`,this.gradient.column,this.gradient.grid,this.tensorCount),W(r,`gradient.row`,this.gradient.row,this.gradient.grid,this.tensorCount)}else this.tensorCount=n.tensorCount??NaN;F(r,this.dimension,this.tensorCount,this.maximumIterations,this.gradient?`gradient.grid cell count`:`tensorCount`),this.estimatedCommandNodeCount=this.gradient?5:this.tensorCount>0?2:0;let{dimension:i,tensorCount:o,output:c}=this;this.tensors&&U(r,`tensors`,this.tensors,`float32`,o*i*(i+1)/2),U(r,`parameters`,this.parameters,`float32`,1),this.mask!==void 0&&U(r,`mask`,this.mask,`uint32`,o),U(r,`output.eigenvalues`,c.eigenvalues,`float32`,o*i),U(r,`output.eigenvectors`,c.eigenvectors,`float32`,o*i**2),U(r,`output.axes`,c.axes,`float32`,o*i),U(r,`output.anisotropy`,c.anisotropy,`float32x4`,o),U(r,`output.superquadric`,c.superquadric,`float32x4`,o),U(r,`output.validity`,c.validity,`uint32`,o);let u={"output.eigenvalues":c.eigenvalues,"output.eigenvectors":c.eigenvectors,"output.axes":c.axes,"output.anisotropy":c.anisotropy,"output.superquadric":c.superquadric,"output.validity":c.validity};s(r,u,{tensors:this.tensors,parameters:this.parameters,mask:this.mask,"gradient.column.storage.values":this.gradient?.column.storage.kind===`buffer`?this.gradient.column.storage.values:void 0,"gradient.column.validity":this.gradient?.column.validity,"gradient.row.storage.values":this.gradient?.row.storage.kind===`buffer`?this.gradient.row.storage.values:void 0,"gradient.row.validity":this.gradient?.row.validity}),o>0&&f(r,u,{strictAlignedBindings:!0})}getCommandNodes(e){let{id:r,dimension:i,tensorCount:a,maximumIterations:o,parameters:s,output:l,mask:u,gradient:f}=this,p=this.tensors;if(a===0)return n(r,e,[p,s,u,...Object.values(l)]),[];d(e,r,{tensors:p,parameters:s,mask:u,...l,"gradient.column.storage.values":f?.column.storage.kind===`buffer`?f.column.storage.values:void 0,"gradient.column.validity":f?.column.validity,"gradient.row.storage.values":f?.row.storage.kind===`buffer`?f.row.storage.values:void 0,"gradient.row.validity":f?.row.validity});let m=[];if(f){let{grid:n,smoothingRadius:i}=f;h(`${r} gradient.column`,e,f.column,[]),h(`${r} gradient.row`,e,f.row,[]),G(e,r,f),t(e.device,r,`gradient.grid tensor scratch`,a*3*Float32Array.BYTES_PER_ELEMENT,`use a smaller raster grid`);let o=g(e,`${r}-column`,f.column,n,`reuse-canonical`),s=g(e,`${r}-row`,f.row,n,`reuse-canonical`);p=c(e,`${r}-structure-tensors`,`float32`,3*a),m.push(...o.nodes,...s.nodes,R(e,{id:r,width:n.width,height:n.height,radius:i,column:o.band.storage.values,row:s.band.storage.values,columnValidity:o.band.validity,rowValidity:s.band.validity,tensors:p}))}return m.push(L(e,{id:r,dimension:i,tensorCount:a,maximumIterations:o,parameters:s,mask:u,tensors:p,output:l}),B(e,{id:r,dimension:i,tensorCount:a,output:l})),m}};function U(e,t,n,i,a){o(n,[i],`${e} ${t}`),r(e,t,n,a)}function W(t,n,i,a,s){let c=`${t} ${n}`;i.storage.kind===`buffer`?e(t,i.storage.values!=null,`${n}.storage.values must supply a packed raster view`):i.storage.kind===`texture`&&e(t,i.storage.view!=null,`${n}.storage.view must supply a raster texture view`),_(i,a,c),e(t,Number.isFinite(Math.fround(i.scale??1)),`${n}.scale must fit in finite float32`),e(t,Number.isFinite(Math.fround(i.offset??0)),`${n}.offset must fit in finite float32`),i.storage.kind===`buffer`&&(o(i.storage.values,[i.format],`${c}.storage.values`),r(t,`${n}.storage.values`,i.storage.values,s)),i.validity!==void 0&&(o(i.validity,[`uint32`],`${c}.validity`),r(t,`${n}.validity`,i.validity,s)),i.storage.kind===`texture`?p(c,i,a):new u({id:c,metadata:a,bands:[i]})}function G(e,t,n){let r=[n.column,n.row].filter(e=>e.storage.kind!==`buffer`||e.format!==`float32`||!e.validity||e.scale!==void 0||e.offset!==void 0||e.noDataValue!==void 0);if(r.length===0)return;let a=e.device.limits,o=V;i(t,`gradient.grid.width conversion workgroups`,Math.ceil(n.grid.width/o),a.maxComputeWorkgroupsPerDimension),i(t,`gradient.grid.height conversion workgroups`,Math.ceil(n.grid.height/o),a.maxComputeWorkgroupsPerDimension),i(t,`gradient band conversion tile width`,o,a.maxComputeWorkgroupSizeX),i(t,`gradient band conversion tile height`,o,a.maxComputeWorkgroupSizeY),i(t,`gradient band conversion tile invocations`,o**2,a.maxComputeInvocationsPerWorkgroup),r.some(e=>e.storage.kind===`buffer`)&&i(t,`gradient band conversion workgroup storage bytes`,o**2*2*Float32Array.BYTES_PER_ELEMENT,a.maxComputeWorkgroupStorageSize)}var K=36,q=3,J=12,Y=[.53,.48],X=N.validity|N.converged,Z=E({parameters:k,rebuildOn:[`gradient.smoothingRadius`,`maximumIterations`],buildCache:5,caption:`Color shows fractional anisotropy for converged cells. Ellipse axes follow the GPU eigenvectors and semiaxes.`,createInputs({world:e}){let t=Math.max(12,Math.min(96,Math.round(K*e.width))),n={width:t,height:K,affine:[e.width/t,0,0,0,-1/K,1],pixelInterpretation:`area`},r=[0,0,e.width,1];return{grid:n,bounds:r,center:D(t,K,r,Y[0]*e.width,1-Y[1])}},build(e,t,n){let{grid:r,bounds:i}=t,a=r.width*r.height,o=e.allocate(`column`,`float32`,a),s=e.allocate(`row`,`float32`,a),c=e.allocate(`gradient-magnitude`,`float32`,a),l=e.allocate(`eigenvectors`,`float32`,4*a),u=e.allocate(`axes`,`float32`,2*a),d=e.allocate(`anisotropy`,`float32x4`,a),f=e.allocate(`validity`,`uint32`,a),p=e.upload(`parameters`,`float32`,P());e.graph.add(new H({dimension:2,maximumIterations:n.maximumIterations,gradient:{grid:r,smoothingRadius:n[`gradient.smoothingRadius`],column:{id:`column`,format:`float32`,storage:{kind:`buffer`,values:o.view}},row:{id:`row`,format:`float32`,storage:{kind:`buffer`,values:s.view}}},parameters:p.view,output:{eigenvalues:e.allocate(`eigenvalues`,`float32`,2*a).view,eigenvectors:l.view,axes:u.view,anisotropy:d.view,superquadric:e.allocate(`superquadric`,`float32x4`,a).view,validity:f.view}}));let m=new Float32Array(a),h=new Float32Array(a),g=new Float32Array(a);return{outputs:{magnitude:c,eigenvectors:l,axes:u,anisotropy:d,validity:f},update(){let[e,n]=O(r.width,r.height,i,t.center.column,t.center.row),[l,,u,,d,f]=r.affine;for(let t=0;t<a;t++){let i=u+(t%r.width+.5)*l,a=f+(Math.floor(t/r.width)+.5)*d,o=i-e,s=a-n,c=Math.hypot(o,s),p=c?-Math.sin(28*c)/c:0,_=.42*Math.cos(14*i+19*a);m[t]=p*o+_,h[t]=p*s+19/14*_,g[t]=Math.hypot(m[t],h[t])}o.write(m),s.write(h),c.write(g)}}},async afterRun({inputs:{grid:e,bounds:t},outputs:n,upload:r}){let[i,a,o,s]=await Promise.all([n.eigenvectors.buffer.readAsync(),n.axes.buffer.readAsync(),n.anisotropy.buffer.readAsync(),n.validity.buffer.readAsync()]),c=e.width*e.height,l=new Float32Array(i.buffer,i.byteOffset,4*c),u=new Float32Array(a.buffer,a.byteOffset,2*c),d=new Float32Array(o.buffer,o.byteOffset,4*c),f=new Uint32Array(s.buffer,s.byteOffset,c),p=Float32Array.from(f,(e,t)=>(e&X)===X?d[4*t]:NaN),m=[],h=1.45*Math.min(e.affine[0],Math.abs(e.affine[4]));for(let n=1;n<e.height;n+=q)for(let r=1;r<e.width;r+=q){let i=n*e.width+r;if((f[i]&X)!==X)continue;let[a,o]=O(e.width,e.height,t,r,n),s=u[2*i],c=u[2*i+1],d=h/(1+Math.hypot(s,c)),p=l[4*i]*s*d,g=l[4*i+1]*s*d,_=l[4*i+2]*c*d,v=l[4*i+3]*c*d,y=a+p,b=o+g;for(let e=1;e<=J;e++){let t=e*2*Math.PI/J,n=a+p*Math.cos(t)+_*Math.sin(t),r=o+g*Math.cos(t)+v*Math.sin(t);m.push(y,b,n,r),y=n,b=r}}return{anisotropy:r(`fractional-anisotropy`,`float32`,p),glyphs:m.length?r(`eigen-ellipses`,`float32x4`,Float32Array.from(m)):null}},interaction:{kind:`drag`,hint:`move ripple center`,rest:Y,resolve(e,{inputs:t,values:n}){let{grid:r,bounds:i}=t,a=D(r.width,r.height,i,e.x,e.y),o=a.index!==t.center.index;return t.center=a,{rerun:o,glyphs:[{shape:`ring`,at:O(r.width,r.height,i,a.column,a.row),radius:(n[`gradient.smoothingRadius`]+.5)/r.height}],readout:`ripple cell ${a.column+1}, ${a.row+1}`}}},draw:({inputs:{grid:e},outputs:t,extra:n})=>[{layer:`raster`,values:t.magnitude,columns:e.width,rows:e.height,range:[0,1.7],context:!0},...n?[{layer:`raster`,values:n.anisotropy,columns:e.width,rows:e.height,range:[0,1],smoothing:!0},...n.glyphs?[{layer:`lines`,segments:n.glyphs}]:[]]:[]]});export{Z as default};