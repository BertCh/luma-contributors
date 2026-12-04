import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{l as t,s as n}from"./raster-grid-004g_EJ0.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{C as a,D as o,N as s,_ as c,j as l,n as u,v as d,w as f,x as p,y as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as h}from"./spatial-context-DmS4L1rK.js";import{a as g,i as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as v}from"./raster-view-validation-CV1Y_wvR.js";import{t as y}from"./gpu-reduction-3lRYdrui.js";import{t as b}from"./gpu-scan-DYqXBYCv.js";import{d as x,s as S,u as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as w}from"./raster-band-utils-CSuUYOxG.js";import{n as T,t as E}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as D}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{p as O,r as k}from"./wgsl-common-BKrfDSni.js";import{n as A}from"./define-run-CmSjKmXo.js";import{c as j}from"./shape-segments-C12eHnty.js";import{Co as M}from"./entry-preview-BpX85BBF.js";var N=`vector-field-topology`,P=65535,F=u/16,I=2*F,L=.01;function R(n,r,a){e(n,typeof r==`object`&&!!r,`grid must be raster metadata`);let o=i(r,[`width`,`height`,`affine`,`pixelInterpretation`]);e(n,Array.isArray(o.affine)&&o.affine.length===6,`grid.affine must contain six finite values`);let s={...o,affine:Object.freeze([...o.affine])};c(n,`grid.width`,s.width,2,P),c(n,`grid.height`,s.height,2,P),c(n,`grid interpolation cell count`,(s.width-1)*(s.height-1),1,F);let l=t(n,{grid:s,cellSizeMode:a}),{northEdge:u,southEdge:d}=l.georeference;if(p(n,`grid.affine first row edge`,u),p(n,`grid.affine last row edge`,d),a===`geographic`){let t=s.pixelInterpretation===`area`?.5:0,r=l.parameterValues[1],i=l.parameterValues[5],a=Math.fround(u),o=Math.fround(d),c=[0,s.height-1].every(e=>{let n=e+t,c=s.affine[5]+s.affine[4]*n,l=Math.fround(r+Math.fround(i*n)),u=Math.fround((e+.5)/s.height);return[c,l,Math.fround(Math.fround(a*Math.fround(1-u))+Math.fround(o*u))].every(e=>Math.abs(e)<90)});e(n,c,`grid.affine sample row latitudes must be strictly between -90 and 90 degrees in geographic cellSizeMode`)}return{...l,grid:s}}function z(e,t){let n=e.degeneracyTolerance??1e-6;p(N,`degeneracyTolerance`,n,0,L);let{parameterValues:r,georeference:i}=R(N,t,e.cellSizeMode??`uniform`),a=new Float32Array(10);return a.set(r),a.set([n,i.northEdge,i.southEdge],7),a}var B=Object.freeze({source:1,sink:2,saddle:3,centre:4,spiralSource:5,spiralSink:6}),V=`
const ROOT_CLASS_BITS: u32 = 3u;
const ROOT_CLASS_MASK: u32 = 7u;
const UNRESOLVED_BIT: u32 = 64u;

fn readRootClass(metadata: u32, slot: u32) -> u32 {
  return (metadata >> (ROOT_CLASS_BITS * slot)) & ROOT_CLASS_MASK;
}
`,H=`
${T}
${V}
const ROOT_GUARD: f32 = 2.0e-6;
// Absolute coefficient error after normalizing each corner component to magnitude <= 1.
// Allow for division (up to 2.5 ULP), differencing corners (deltas of magnitude <= 2),
// and the products and sums in each cross product.
const RESULTANT_CONSTANT_ERROR: f32 = 2.0 * ROOT_GUARD;
const RESULTANT_LINEAR_ERROR: f32 = 6.0 * ROOT_GUARD;
const RESULTANT_QUADRATIC_ERROR: f32 = 6.0 * ROOT_GUARD;

struct CriticalRoot {
  position: vec2f,
  world: vec2f,
  pointClass: u32
}

struct CriticalCell {
  roots: array<CriticalRoot, 2>,
  count: u32,
  unresolved: bool,
  cellOrigin: vec2f
}

struct BilinearCell {
  lowerLeft: vec2f,
  lowerRight: vec2f,
  upperLeft: vec2f,
  upperRight: vec2f
}

fn crossProduct(first: vec2f, second: vec2f) -> f32 {
  return first.x * second.y - first.y * second.x;
}

fn isUsableCell(column: u32, row: u32) -> bool {
  let first = row * WIDTH + column;
  return isVelocityUsable(first) && isVelocityUsable(first + 1u) &&
    isVelocityUsable(first + WIDTH) && isVelocityUsable(first + WIDTH + 1u);
}

fn readCell(column: u32, row: u32) -> BilinearCell {
  let first = row * WIDTH + column;
  return BilinearCell(readVelocity(first), readVelocity(first + 1u),
    readVelocity(first + WIDTH), readVelocity(first + WIDTH + 1u));
}

fn maximumCornerMagnitude(cell: BilinearCell) -> vec2f {
  return max(max(abs(cell.lowerLeft), abs(cell.lowerRight)), max(abs(cell.upperLeft), abs(cell.upperRight)));
}

fn scaleCell(cell: BilinearCell, divisor: vec2f) -> BilinearCell {
  return BilinearCell(cell.lowerLeft / divisor, cell.lowerRight / divisor,
    cell.upperLeft / divisor, cell.upperRight / divisor);
}

fn isZeroVelocity(velocity: vec2f) -> bool {
  return all(velocity == vec2f(0.0));
}

fn getCellDerivatives(cell: BilinearCell, position: vec2f) -> mat2x2f {
  let columnDerivative = mix(cell.lowerRight - cell.lowerLeft,
    cell.upperRight - cell.upperLeft, position.y);
  let rowDerivative = mix(cell.upperLeft - cell.lowerLeft,
    cell.upperRight - cell.lowerRight, position.x);
  return mat2x2f(columnDerivative, rowDerivative);
}

fn hasIsolatedBoundaryRoot(cell: BilinearCell, position: vec2f) -> bool {
  // A nonsingular differential certifies local isolation. Normalize each component separately
  // so a small velocity component does not disappear from the determinant.
  let magnitude = maximumCornerMagnitude(cell);
  if (any(magnitude == vec2f(0.0))) { return false; }
  let derivatives = getCellDerivatives(scaleCell(cell, magnitude), position);
  let determinant = crossProduct(derivatives[0], derivatives[1]);
  return isFiniteValue(determinant) && abs(determinant) > ROOT_GUARD;
}

// Each incident cell uses the derivative of its own interpolant.
fn classifyCriticalRoot(cell: BilinearCell, position: vec2f, row: u32) -> u32 {
  let velocityScale = maxAbsComponent(maximumCornerMagnitude(cell));
  let groundScale = getGroundScale(f32(row) + position.y);
  if (velocityScale == 0.0 || !isFiniteVector(groundScale) || any(groundScale <= vec2f(0.0))) {
    return 0u;
  }
  let scaled = scaleCell(cell, vec2f(velocityScale));
  let derivatives = getCellDerivatives(scaled, position);
  let jacobian = getWorldJacobian(derivatives[0], derivatives[1], groundScale);
  if (!isFiniteVector(jacobian[0]) || !isFiniteVector(jacobian[1])) { return 0u; }
  let scale = jacobianScale(jacobian);
  if (scale == 0.0) { return 0u; }
  let normalized = mat2x2f(jacobian[0] / scale, jacobian[1] / scale);
  let determinant = crossProduct(normalized[0], normalized[1]);
  let tolerance = parameter(7u);
  if (abs(determinant) <= tolerance) { return 0u; }
  if (determinant < 0.0) { return ${B.saddle}u; }
  let trace = normalized[0].x + normalized[1].y;
  if (eigenvalueDiscriminant(normalized) < 0.0) {
    if (abs(trace) <= tolerance) { return ${B.centre}u; }
    return select(${B.spiralSink}u, ${B.spiralSource}u, trace > 0.0);
  }
  return select(${B.sink}u, ${B.source}u, trace > 0.0);
}

fn acceptRoot(
  result: ptr<function, CriticalCell>, position: vec2f, pointClass: u32
) {
  let world = worldPosition((*result).cellOrigin, position);
  if (pointClass == 0u || !isFiniteVector(world) || (*result).count == 2u) {
    (*result).unresolved = true;
    return;
  }
  (*result).roots[(*result).count] = CriticalRoot(position, world, pointClass);
  (*result).count += 1u;
}

fn acceptBoundaryRoot(
  result: ptr<function, CriticalCell>, column: u32, row: u32, position: vec2f
) {
  // The first eligible cell owns the decision, including at mask boundaries. Every eligible
  // incident cell must agree on an isolated root's class before the owner can publish it.
  let left = i32(column) - select(0, 1, position.x == 0.0);
  let right = i32(column) + select(0, 1, position.x == 1.0);
  let bottom = i32(row) - select(0, 1, position.y == 0.0);
  let top = i32(row) + select(0, 1, position.y == 1.0);
  var boundaryClass = 0u;
  for (var rowOffset = 0; rowOffset < 2; rowOffset++) {
    let candidateRow = bottom + rowOffset;
    if (candidateRow < 0 || candidateRow > top || candidateRow >= i32(CELL_HEIGHT)) { continue; }
    for (var columnOffset = 0; columnOffset < 2; columnOffset++) {
      let candidateColumn = left + columnOffset;
      if (candidateColumn < 0 || candidateColumn > right || candidateColumn >= i32(CELL_WIDTH)) { continue; }
      if (!isUsableCell(u32(candidateColumn), u32(candidateRow))) { continue; }
      if (boundaryClass == 0u && (u32(candidateColumn) != column || u32(candidateRow) != row)) { return; }
      let incidentPosition = position + vec2f(f32(i32(column) - candidateColumn), f32(i32(row) - candidateRow));
      let incidentCell = readCell(u32(candidateColumn), u32(candidateRow));
      let incidentClass = classifyCriticalRoot(incidentCell, incidentPosition, u32(candidateRow));
      if (incidentClass == 0u || (boundaryClass != 0u && incidentClass != boundaryClass) ||
          !hasIsolatedBoundaryRoot(incidentCell, incidentPosition)) {
        (*result).unresolved = true;
        return;
      }
      boundaryClass = incidentClass;
    }
  }
  acceptRoot(result, position, boundaryClass);
}

// Second lane: 1 for an interior edge zero, -1 for an uncertified or non-isolated edge, else 0.
// Edges are evaluated in increasing grid order in both incident cells, using the same raw values.
fn edgeZero(first: vec2f, second: vec2f) -> vec2f {
  if (isZeroVelocity(first) && isZeroVelocity(second)) { return vec2f(0.0, -1.0); }
  let straddles = vec2<bool>(
    (first.x < 0.0 && second.x > 0.0) || (first.x > 0.0 && second.x < 0.0),
    (first.y < 0.0 && second.y > 0.0) || (first.y > 0.0 && second.y < 0.0));
  if (!any(straddles)) { return vec2f(0.0); }
  let orientation = orientSign(first, second, vec2f(0.0));
  if (orientation == 2) { return vec2f(0.0, -1.0); }
  if (orientation != 0) { return vec2f(0.0); }
  let magnitude = max(abs(first), abs(second));
  let useColumn = straddles.x && (!straddles.y || magnitude.x >= magnitude.y);
  let divisor = select(magnitude.y, magnitude.x, useColumn);
  let firstMagnitude = select(abs(first.y), abs(first.x), useColumn) / divisor;
  let secondMagnitude = select(abs(second.y), abs(second.x), useColumn) / divisor;
  let fraction = firstMagnitude / (firstMagnitude + secondMagnitude);
  if (!(fraction > 0.0 && fraction < 1.0)) { return vec2f(0.0, -1.0); }
  return vec2f(fraction, 1.0);
}

fn testInteriorRoot(
  result: ptr<function, CriticalCell>, cell: BilinearCell, scaled: BilinearCell,
  row: u32, fractionX: f32
) {
  if (!isFiniteValue(fractionX) || fractionX < -ROOT_GUARD || fractionX > 1.0 + ROOT_GUARD) { return; }
  let bottom = mix(scaled.lowerLeft, scaled.lowerRight, fractionX);
  let top = mix(scaled.upperLeft, scaled.upperRight, fractionX);
  let slope = top - bottom;
  let useColumn = abs(slope.x) >= abs(slope.y);
  let divisor = select(slope.y, slope.x, useColumn);
  if (abs(divisor) <= ROOT_GUARD) {
    if (maxAbsComponent(bottom) <= 2.0 * ROOT_GUARD) { (*result).unresolved = true; }
    return;
  }
  let fractionY = -select(bottom.y, bottom.x, useColumn) / divisor;
  if (fractionY < -ROOT_GUARD || fractionY > 1.0 + ROOT_GUARD) { return; }
  let position = vec2f(fractionX, fractionY);
  if (any(position <= vec2f(ROOT_GUARD)) ||
      any(position >= vec2f(1.0 - ROOT_GUARD)) ||
      maxAbsComponent(mix(bottom, top, fractionY)) > 4.0 * ROOT_GUARD) {
    (*result).unresolved = true;
    return;
  }
  acceptRoot(result, position, classifyCriticalRoot(cell, position, row));
}

fn findCriticalRoots(column: u32, row: u32, cellOrigin: vec2f) -> CriticalCell {
  var result: CriticalCell;
  result.cellOrigin = cellOrigin;
  let cell = readCell(column, row);
  let minimum = min(min(cell.lowerLeft, cell.lowerRight), min(cell.upperLeft, cell.upperRight));
  let maximum = max(max(cell.lowerLeft, cell.lowerRight), max(cell.upperLeft, cell.upperRight));
  if (any(minimum > vec2f(0.0)) || any(maximum < vec2f(0.0))) { return result; }

  let vertices = array<vec2f, 4>(cell.lowerLeft, cell.lowerRight, cell.upperLeft, cell.upperRight);
  let vertexPositions = array<vec2f, 4>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0), vec2f(1.0, 1.0));
  let edges = array<vec2u, 4>(vec2u(0u, 1u), vec2u(2u, 3u), vec2u(0u, 2u), vec2u(1u, 3u));
  // A zero edge factors both components; any further zeros lie on another line. None are isolated.
  for (var edgeIndex = 0u; edgeIndex < 4u; edgeIndex++) {
    let edge = edges[edgeIndex];
    if (isZeroVelocity(vertices[edge.x]) && isZeroVelocity(vertices[edge.y])) {
      result.unresolved = true;
      return result;
    }
  }
  var boundaryCount = 0u;
  var boundaryColumn = 0.0;
  for (var vertexIndex = 0u; vertexIndex < 4u; vertexIndex++) {
    if (isZeroVelocity(vertices[vertexIndex])) {
      let position = vertexPositions[vertexIndex];
      boundaryCount += 1u;
      boundaryColumn = position.x;
      acceptBoundaryRoot(&result, column, row, position);
    }
  }
  for (var edgeIndex = 0u; edgeIndex < 4u; edgeIndex++) {
    let edge = edges[edgeIndex];
    let zero = edgeZero(vertices[edge.x], vertices[edge.y]);
    if (zero.y < 0.0) { result.unresolved = true; }
    if (zero.y <= 0.0) { continue; }
    let position = vertexPositions[edge.x] + zero.x * (vertexPositions[edge.y] - vertexPositions[edge.x]);
    boundaryCount += 1u;
    boundaryColumn = position.x;
    acceptBoundaryRoot(&result, column, row, position);
  }

  // For a given column s, a zero can occur only when the two row endpoints are collinear
  // with the origin. Their cross product is a quadratic in s (the bilinear resultant).
  let magnitude = maximumCornerMagnitude(cell);
  let scaled = scaleCell(cell, select(magnitude, vec2f(1.0), magnitude == vec2f(0.0)));
  let bottomDelta = scaled.lowerRight - scaled.lowerLeft;
  let topDelta = scaled.upperRight - scaled.upperLeft;
  let constant = crossProduct(scaled.lowerLeft, scaled.upperLeft);
  let linear = crossProduct(bottomDelta, scaled.upperLeft) + crossProduct(scaled.lowerLeft, topDelta);
  let quadratic = crossProduct(bottomDelta, topDelta);
  let polynomialScale = max(abs(constant), max(abs(linear), abs(quadratic)));
  if (polynomialScale <= 0.25 * ROOT_GUARD) {
    result.unresolved = true;
    return result;
  }
  if (boundaryCount >= 2u) { return result; }
  if (boundaryCount == 1u) {
    // Factor out the already certified edge/vertex root. Vieta's product avoids cancellation
    // when the certified root is farther from zero than the remaining root.
    if (quadratic != 0.0) {
      var remaining = -linear / quadratic - boundaryColumn;
      if (abs(boundaryColumn) >= 0.5) { remaining = (constant / boundaryColumn) / quadratic; }
      testInteriorRoot(&result, cell, scaled, row, remaining);
    }
    return result;
  }

  // The constant can exclude zeros on [0, 1] even when the discriminant is uncertain.
  if (abs(constant) > abs(linear) + abs(quadratic) +
      RESULTANT_CONSTANT_ERROR + RESULTANT_LINEAR_ERROR + RESULTANT_QUADRATIC_ERROR) {
    return result;
  }
  let scaledQuadratic = quadratic / polynomialScale;
  let scaledLinear = linear / polynomialScale;
  let scaledConstant = constant / polynomialScale;
  let squaredLinear = scaledLinear * scaledLinear;
  let product = 4.0 * scaledQuadratic * scaledConstant;
  let discriminant = squaredLinear - product;
  let constantError = RESULTANT_CONSTANT_ERROR / polynomialScale;
  let linearError = RESULTANT_LINEAR_ERROR / polynomialScale;
  let quadraticError = RESULTANT_QUADRATIC_ERROR / polynomialScale;
  // Propagate coefficient error through b^2 - 4ac, then allow for scaling and f32 arithmetic.
  let coefficientError = linearError * (2.0 * abs(scaledLinear) + linearError) +
    4.0 * (abs(scaledQuadratic) * constantError + abs(scaledConstant) * quadraticError +
      quadraticError * constantError);
  let error = coefficientError + ROOT_GUARD * (squaredLinear + abs(product) + coefficientError);
  if (discriminant < -error) { return result; }
  if (discriminant <= error) {
    // A candidate at the projected midpoint says nothing about the two possible
    // transverse coordinates. Certify neither absence nor a double root in this guard band.
    result.unresolved = true;
    return result;
  }
  if (scaledQuadratic == 0.0) {
    testInteriorRoot(&result, cell, scaled, row, -scaledConstant / scaledLinear);
    return result;
  }
  let magnitudeRoot = sqrt(discriminant);
  let stableRoot = -0.5 * (scaledLinear + select(magnitudeRoot, -magnitudeRoot, scaledLinear < 0.0));
  testInteriorRoot(&result, cell, scaled, row, stableRoot / scaledQuadratic);
  testInteriorRoot(&result, cell, scaled, row, scaledConstant / stableRoot);
  return result;
}
`,U=`
  let column = index % CELL_WIDTH;
  let row = index / CELL_WIDTH;
  rootMetadata[rootMetadataOffset + index] = 0u;
  if (!isGridUsable() || !isUsableCell(column, row)) { return; }
  // Load the origin stored by the preceding dispatch before replacing it with the root rows.
  let base = rootPositionsOffset + 4u * index;
  let cellOrigin = vec2f(rootPositions[base], rootPositions[base + 1u]);
  let result = findCriticalRoots(column, row, cellOrigin);
  var first = result.roots[0];
  var second = result.roots[1];
  if (result.count == 2u && (second.position.x < first.position.x ||
      (second.position.x == first.position.x && second.position.y < first.position.y))) {
    let swap = first;
    first = second;
    second = swap;
  }
  rootMetadata[rootMetadataOffset + index] =
    first.pointClass | (second.pointClass << ROOT_CLASS_BITS) | select(0u, UNRESOLVED_BIT, result.unresolved);
  if (result.count > 0u) {
    rootPositions[base] = first.world.x;
    rootPositions[base + 1u] = first.world.y;
    if (result.count == 2u) {
      rootPositions[base + 2u] = second.world.x;
      rootPositions[base + 3u] = second.world.y;
    }
  }
`;function ee(e,t,r,i){let a=r===`area`?`0.5`:`0.0`;return`
${O}
const WIDTH: u32 = ${e}u;
const HEIGHT: u32 = ${t}u;
const CELL_WIDTH: u32 = ${e-1}u;
const CELL_HEIGHT: u32 = ${t-1}u;
const CENTER_SHIFT: f32 = ${a};
const MAXIMUM_TOLERANCE: f32 = ${C(L)};

fn isFiniteVector(value: vec2f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}

fn parameter(word: u32) -> f32 {
  return settings[settingsOffset + word];
}

fn gridAxes() -> mat2x2f {
  return mat2x2f(vec2f(parameter(2u), parameter(4u)), vec2f(parameter(3u), parameter(5u)));
}

fn isGridUsable() -> bool {
  let axes = gridAxes();
  let tolerance = parameter(7u);
  let determinant = parameter(6u);
  return isFiniteVector(vec2f(parameter(0u), parameter(1u))) &&
    isFiniteVector(axes[0]) && isFiniteVector(axes[1]) &&
    isFiniteValue(determinant) && determinant != 0.0 &&
    isFiniteValue(tolerance) && tolerance >= 0.0 && tolerance <= MAXIMUM_TOLERANCE
    ${i===`uniform`?``:`&& axes[0].y == 0.0 && axes[1].x == 0.0 &&
    isFiniteVector(vec2f(parameter(8u), parameter(9u)))`}
    ${i===`geographic`?`&& hasUsableLatitudes()`:``};
}

fn cellWorldOrigin(column: u32, row: u32) -> vec2f {
  return vec2f(parameter(0u), parameter(1u)) + gridAxes() * vec2f(f32(column), f32(row));
}

fn worldPosition(cellOrigin: vec2f, fraction: vec2f) -> vec2f {
  return cellOrigin + gridAxes() * (vec2f(CENTER_SHIFT) + fraction);
}

${i===`geographic`?`
fn hasUsableLatitudes() -> bool {
  // Both the affine and the interpolated ground-scale rows must be usable on replay.
  let lastRow = f32(HEIGHT - 1u);
  let affineLatitudes = parameter(1u) + parameter(5u) * (vec2f(CENTER_SHIFT) + vec2f(0.0, lastRow));
  let groundLatitudes = vec2f(getGroundRowCoordinate(0.0), getGroundRowCoordinate(lastRow));
  return all(abs(affineLatitudes) < vec2f(90.0)) && all(abs(groundLatitudes) < vec2f(90.0));
}`:``}
${i===`uniform`?``:`
fn getGroundRowCoordinate(sampleRow: f32) -> f32 {
  return mix(parameter(8u), parameter(9u), (sampleRow + 0.5) / f32(HEIGHT));
}`}

fn getGroundScale(sampleRow: f32) -> vec2f {
  ${i===`uniform`?`return vec2f(1.0);`:`
  let edge = getGroundRowCoordinate(sampleRow);
  ${n(i)}
  return groundScale;`}
}

fn getWorldJacobian(columnDerivative: vec2f, rowDerivative: vec2f, groundScale: vec2f) -> mat2x2f {
  let axes = gridAxes();
  let determinant = parameter(6u);
  let column = vec2f(axes[1].y, -axes[0].y) / determinant;
  let row = vec2f(-axes[1].x, axes[0].x) / determinant;
  let derivatives = mat2x2f(columnDerivative, rowDerivative);
  return mat2x2f((derivatives * column) / groundScale.x, (derivatives * row) / groundScale.y);
}

fn maxAbsComponent(value: vec2f) -> f32 {
  return max(abs(value.x), abs(value.y));
}

fn jacobianScale(jacobian: mat2x2f) -> f32 {
  return max(maxAbsComponent(jacobian[0]), maxAbsComponent(jacobian[1]));
}

// A quarter of the radicand of the two eigenvalues, without subtracting determinant from trace^2.
fn eigenvalueDiscriminant(jacobian: mat2x2f) -> f32 {
  let halfDifference = 0.5 * (jacobian[0].x - jacobian[1].y);
  return halfDifference * halfDifference + jacobian[1].x * jacobian[0].y;
}
`}var te=`
fn readVelocity(index: u32) -> vec2f {
  return vec2f(velocityU[velocityUOffset + index], velocityV[velocityVOffset + index]);
}

fn isVelocityUsable(index: u32) -> bool {
  return validityU[validityUOffset + index] != 0u &&
    validityV[validityVOffset + index] != 0u && isFiniteVector(readVelocity(index));
}
`,ne=`
${k}
${D}
${T}
${E}

fn getSwirlingStrength(discriminant: PlanarDistanceValue) -> f32 {
  if (discriminant.significand >= 0.0) { return 0.0; }
  // Split into an even power of two and a bounded significand before taking the square root.
  let oddExponent = discriminant.exponent & 1;
  let magnitude = -discriminant.significand * select(1.0, 2.0, oddExponent != 0);
  return convertPlanarDistanceValue(getPlanarDistanceValue(
    sqrt(magnitude), (discriminant.exponent - oddExponent) / 2));
}

fn writeMissingDiagnostic(index: u32) {
  let base = diagnosticsOffset + 4u * index;
  let missing = getNaN();
  diagnostics[base] = missing;
  diagnostics[base + 1u] = missing;
  diagnostics[base + 2u] = missing;
  diagnostics[base + 3u] = missing;
  swirlingStrength[swirlingStrengthOffset + index] = missing;
  validity[validityOffset + index] = 0u;
}

fn getSampleDerivative(first: u32, second: u32, interior: bool) -> PlanarDistanceVector {
  var difference = getPlanarDistanceVector(readVelocity(second), readVelocity(first));
  // Central differences span two cells; one-sided differences span one.
  difference.x.exponent -= i32(interior);
  difference.y.exponent -= i32(interior);
  return difference;
}

fn getWorldDerivative(
  columnDerivative: PlanarDistanceVector, rowDerivative: PlanarDistanceVector,
  adjugateColumn: vec2f, groundScale: f32
) -> vec2f {
  // Keep the stencil and affine intermediates scaled until we have a world derivative.
  let weights = getPlanarDistanceVector(adjugateColumn, vec2f(0.0));
  let denominator = multiplyPlanarDistanceValues(
    getPlanarDistanceValue(parameter(6u), 0), getPlanarDistanceValue(groundScale, 0));
  let numeratorU = dotPlanarDistanceVectors(
    PlanarDistanceVector(columnDerivative.x, rowDerivative.x), weights);
  let numeratorV = dotPlanarDistanceVectors(
    PlanarDistanceVector(columnDerivative.y, rowDerivative.y), weights);
  return vec2f(
    convertPlanarDistanceValue(getPlanarDistanceValue(
      numeratorU.significand / denominator.significand, numeratorU.exponent - denominator.exponent)),
    convertPlanarDistanceValue(getPlanarDistanceValue(
      numeratorV.significand / denominator.significand, numeratorV.exponent - denominator.exponent)));
}

fn isCancellationUncertain(
  first: PlanarDistanceValue, second: PlanarDistanceValue, sum: PlanarDistanceValue
) -> bool {
  // Opposing terms can lose the sign to roundoff in the preceding sums and products.
  // An 18-bit exponent gap leaves a guard of several f32 ULPs relative to the larger term.
  return first.significand * second.significand < 0.0 &&
    (sum.significand == 0.0 || sum.exponent <= max(first.exponent, second.exponent) - 18);
}

fn getExactTraceFreeDiscriminant(
  diagonal: PlanarDistanceValue, northOffDiagonal: PlanarDistanceValue,
  eastOffDiagonal: PlanarDistanceValue
) -> PlanarDistanceValue {
  let squareExponent = 2 * diagonal.exponent;
  let productExponent = northOffDiagonal.exponent + eastOffDiagonal.exponent;
  let exponent = max(squareExponent, productExponent);
  // Near cancellation the product exponents are close. Align by powers of two before
  // the exact determinant evaluates diagonal^2 + northOffDiagonal * eastOffDiagonal.
  let first = vec2f(ldexp(diagonal.significand, squareExponent - exponent),
    -ldexp(northOffDiagonal.significand, productExponent - exponent));
  let second = vec2f(eastOffDiagonal.significand, diagonal.significand);
  return getPlanarDistanceValue(orientExactDeterminant(first, second, vec2f(0.0)), exponent);
}
`,W=`
  let column = index % WIDTH;
  let row = index / WIDTH;
  let left = index - u32(column > 0u);
  let right = index + u32(column + 1u < WIDTH);
  let firstRow = index - select(0u, WIDTH, row > 0u);
  let lastRow = index + select(0u, WIDTH, row + 1u < HEIGHT);
  let groundScale = getGroundScale(f32(row));
  if (!isGridUsable() || !isFiniteVector(groundScale) || any(groundScale <= vec2f(0.0)) ||
      !isVelocityUsable(index) || !isVelocityUsable(left) || !isVelocityUsable(right) ||
      !isVelocityUsable(firstRow) || !isVelocityUsable(lastRow)) {
    writeMissingDiagnostic(index);
    return;
  }
  let columnDerivative = getSampleDerivative(left, right, left != index && right != index);
  let rowDerivative = getSampleDerivative(firstRow, lastRow, firstRow != index && lastRow != index);
  let axes = gridAxes();
  let jacobian = mat2x2f(
    getWorldDerivative(columnDerivative, rowDerivative, vec2f(axes[1].y, -axes[0].y), groundScale.x),
    getWorldDerivative(columnDerivative, rowDerivative, vec2f(-axes[1].x, axes[0].x), groundScale.y));
  if (!isFiniteVector(jacobian[0]) || !isFiniteVector(jacobian[1])) {
    writeMissingDiagnostic(index);
    return;
  }
  let eastDiagonal = getPlanarDistanceValue(jacobian[0].x, 0);
  let northDiagonal = getPlanarDistanceValue(jacobian[1].y, 0);
  let northOffDiagonal = getPlanarDistanceValue(jacobian[1].x, 0);
  let eastOffDiagonal = getPlanarDistanceValue(jacobian[0].y, 0);
  let offDiagonalProduct = multiplyPlanarDistanceValues(northOffDiagonal, eastOffDiagonal);
  let diagonalDifference = addPlanarDistanceValues(eastDiagonal, negatePlanarDistanceValue(northDiagonal));
  let halfDifference = getPlanarDistanceValue(diagonalDifference.significand, diagonalDifference.exponent - 1);
  let halfDifferenceSquared = multiplyPlanarDistanceValues(halfDifference, halfDifference);
  var discriminant = addPlanarDistanceValues(halfDifferenceSquared, offDiagonalProduct);
  let vorticity = jacobian[0].y - jacobian[1].x;
  let divergence = jacobian[0].x + jacobian[1].y;
  // Q = (||rotation||_F^2 - ||strain||_F^2)/2, valid also for nonzero divergence.
  let diagonalSquares = addPlanarDistanceValues(
    multiplyPlanarDistanceValues(eastDiagonal, eastDiagonal),
    multiplyPlanarDistanceValues(northDiagonal, northDiagonal));
  let negativeHalfSquares = getPlanarDistanceValue(-diagonalSquares.significand, diagonalSquares.exponent - 1);
  let negatedProduct = negatePlanarDistanceValue(offDiagonalProduct);
  var scaledQ = addPlanarDistanceValues(negativeHalfSquares, negatedProduct);
  if (isCancellationUncertain(halfDifferenceSquared, offDiagonalProduct, discriminant) ||
      isCancellationUncertain(negativeHalfSquares, negatedProduct, scaledQ)) {
    if (jacobian[0].x != -jacobian[1].y) {
      writeMissingDiagnostic(index);
      return;
    }
    // With zero trace, the half-difference is exactly the east diagonal and Q = -W/4.
    discriminant = getExactTraceFreeDiscriminant(eastDiagonal, northOffDiagonal, eastOffDiagonal);
    scaledQ = negatePlanarDistanceValue(discriminant);
  }
  // W = (du/dx - dv/dy)^2 + 4 (du/dy)(dv/dx).
  let okuboWeiss = convertPlanarDistanceValue(getPlanarDistanceValue(
    discriminant.significand, discriminant.exponent + 2));
  let qCriterion = convertPlanarDistanceValue(scaledQ);
  let swirling = getSwirlingStrength(discriminant);
  if (!isFiniteVector(vec2f(vorticity, divergence)) ||
      !isFiniteVector(vec2f(okuboWeiss, qCriterion)) || !isFiniteValue(swirling)) {
    writeMissingDiagnostic(index);
    return;
  }
  let base = diagnosticsOffset + 4u * index;
  diagnostics[base] = vorticity;
  diagnostics[base + 1u] = divergence;
  diagnostics[base + 2u] = okuboWeiss;
  diagnostics[base + 3u] = qCriterion;
  swirlingStrength[swirlingStrengthOffset + index] = swirling;
  validity[validityOffset + index] = 1u;
`,G=`GPUVectorFieldTopology`;function K(e,t){let{id:n,grid:i,bandU:a,bandV:o,parameters:s,cellSizeMode:c,output:l}=t,{width:u,height:d,pixelInterpretation:f}=i,p=(u-1)*(d-1),m=w(e,`${n}-u`,a,i,`reuse-canonical`),h=w(e,`${n}-v`,o,i,`reuse-canonical`),g=x(`settings`,s),_=[g,x(`velocityU`,m.band.storage.values),x(`velocityV`,h.band.storage.values),x(`validityU`,m.band.validity),x(`validityV`,h.band.validity)],v=ee(u,d,f,c),C=v+te,T=r(e,`${n}-root-positions`,`float32x4`,p),E=r(e,`${n}-root-metadata`,`uint32`,p),D=r(e,`${n}-counts`,`uint32`,p),O=r(e,`${n}-unresolved`,`uint32`,p),k=r(e,`${n}-offsets`,`uint32`,p),{criticalPoints:A}=l,{status:j}=A,M=A.ids.length;return[...m.nodes,...h.nodes,S(e,{id:`${n}-diagnostics`,operation:G,variant:`diagnostics`,invocationCount:u*d,bindings:[..._,x(`diagnostics`,l.diagnostics,`read_write`),x(`swirlingStrength`,l.swirlingStrength,`read_write`),x(`validity`,l.validity,`read_write`)],declarations:C+ne,body:W}),S(e,{id:`${n}-cell-origins`,operation:G,variant:`cell-origins`,invocationCount:p,bindings:[g,x(`rootPositions`,T,`read_write`)],declarations:v,body:`
  let origin = cellWorldOrigin(index % CELL_WIDTH, index / CELL_WIDTH);
  let base = rootPositionsOffset + 4u * index;
  rootPositions[base] = origin.x;
  rootPositions[base + 1u] = origin.y;
`}),S(e,{id:`${n}-critical-points`,operation:G,variant:`critical-points`,invocationCount:p,bindings:[..._,x(`rootPositions`,T,`read_write`),x(`rootMetadata`,E,`read_write`)],declarations:C+H,body:U}),S(e,{id:`${n}-counts`,operation:G,variant:`counts`,invocationCount:p,bindings:[x(`rootMetadata`,E),x(`counts`,D,`read_write`),x(`unresolved`,O,`read_write`)],declarations:V,body:`
  let metadata = rootMetadata[rootMetadataOffset + index];
  counts[countsOffset + index] = u32(readRootClass(metadata, 0u) != 0u) + u32(readRootClass(metadata, 1u) != 0u);
  unresolved[unresolvedOffset + index] = u32((metadata & UNRESOLVED_BIT) != 0u);
`}),...new b({id:`${n}-scan`,input:D,output:k}).getCommandNodes(e),...new y({id:`${n}-reduce-unresolved`,input:O,output:j.unresolvedCount,operation:`sum`}).getCommandNodes(e),...M>0?[S(e,{id:`${n}-scatter`,operation:G,variant:`scatter`,invocationCount:p,bindings:[x(`rootMetadata`,E),x(`rootPositions`,T),x(`offsets`,k),x(`outputPositions`,A.positions,`read_write`),x(`outputClasses`,A.classes,`read_write`),x(`outputIds`,A.ids,`read_write`)],declarations:V+`
override CAPACITY: u32;`,constants:{CAPACITY:M},body:`
  let metadata = rootMetadata[rootMetadataOffset + index];
  let offset = offsets[offsetsOffset + index];
  for (var slot = 0u; slot < 2u; slot++) {
    let pointClass = readRootClass(metadata, slot);
    let destination = offset + slot;
    if (pointClass == 0u || destination >= CAPACITY) { return; }
    let source = rootPositionsOffset + 4u * index + 2u * slot;
    outputPositions[outputPositionsOffset + 2u * destination] = rootPositions[source];
    outputPositions[outputPositionsOffset + 2u * destination + 1u] = rootPositions[source + 1u];
    outputClasses[outputClassesOffset + destination] = pointClass;
    outputIds[outputIdsOffset + destination] = index;
  }
`})]:[],S(e,{id:`${n}-status`,operation:G,variant:`status`,invocationCount:1,bindings:[g,x(`counts`,D),x(`offsets`,k),x(`unresolvedCount`,j.unresolvedCount),x(`written`,j.count,`read_write`),x(`required`,j.requiredCount,`read_write`),x(`overflow`,j.overflow,`read_write`),x(`complete`,j.complete,`read_write`)],declarations:v+`
override CAPACITY: u32;`,constants:{CAPACITY:M},body:`
  let last = CELL_WIDTH * CELL_HEIGHT - 1u;
  let total = offsets[offsetsOffset + last] + counts[countsOffset + last];
  let dropped = total > CAPACITY;
  written[writtenOffset] = min(CAPACITY, total);
  required[requiredOffset] = total;
  overflow[overflowOffset] = u32(dropped);
  complete[completeOffset] = u32(!dropped && unresolvedCount[unresolvedCountOffset] == 0u && isGridUsable());
`})]}var q=[`count`,`requiredCount`,`overflow`,`unresolvedCount`,`complete`],J=20,Y=class{id;spatialContext;estimatedCommandNodeCount;grid;bandU;bandV;parameters;cellSizeMode;output;bindingViews;constructor(t){let n=i(t,[`id`,`u`,`v`,`grid`,`spatialContext`,`cellSizeMode`,`parameters`,`output`]),r=n.id??`vector-field-topology`,a=n.cellSizeMode??`uniform`,{cellCount:o,grid:u}=R(r,n.grid,a),p=X(r,`u`,n.u,o),g=X(r,`v`,n.v,o),y=h(r,n.spatialContext,{coordinateSpaces:[`planar`,`longitude-latitude`],metricsByCoordinateSpace:{planar:[`none`,`native`],"longitude-latitude":[`none`]}});e(r,y.coordinateSpace===`longitude-latitude`==(a===`geographic`),`longitude-latitude spatialContext and geographic cellSizeMode must be supplied together`);let b={"u.storage.values":p.storage.values,"u.validity":p.validity,"v.storage.values":g.storage.values,"v.validity":g.validity,parameters:n.parameters};l(n.parameters,[`float32`],`${r} parameters`,r),s(r,`parameters`,n.parameters,10),e(r,n.output&&typeof n.output==`object`,`output must contain raster and criticalPoints views`);let{diagnostics:x,swirlingStrength:S,validity:C,criticalPoints:w}=i(n.output,[`diagnostics`,`swirlingStrength`,`validity`,`criticalPoints`]);e(r,w&&typeof w==`object`,`output.criticalPoints must contain compact views and status`);let T=i(w,[`ids`,`positions`,`classes`,`status`]),E=T.status;e(r,E&&typeof E==`object`,`output.criticalPoints.status must contain one uint32 view per status field`);for(let t=E;t&&t!==Object.prototype;t=Object.getPrototypeOf(t))for(let n of Reflect.ownKeys(t)){if(t!==E){let e=Object.getOwnPropertyDescriptor(t,n);if(n===`constructor`||typeof e?.value==`function`)continue}e(r,q.some(e=>e===n),`output.criticalPoints.status.${String(n)} is unsupported; expected count, requiredCount, overflow, unresolvedCount or complete`)}let D=i(E,q);m(r,{ids:T.ids,status:D},`output.criticalPoints`),c(r,`output.criticalPoints.ids capacity`,T.ids.length,0,I);for(let[e,t,n,i]of[[o,`output.diagnostics`,x,`float32x4`],[o,`output.swirlingStrength`,S,`float32`],[o,`output.validity`,C,`uint32`],[T.ids.length,`output.criticalPoints.positions`,T.positions,`float32x2`],[T.ids.length,`output.criticalPoints.classes`,T.classes,`uint32`],...q.map(e=>[1,`output.criticalPoints.status.${e}`,D[e],`uint32`])])l(n,[i],`${r} ${t}`,r),s(r,t,n,e);let O={"output.diagnostics":x,"output.swirlingStrength":S,"output.validity":C,"output.criticalPoints.ids":T.ids,"output.criticalPoints.positions":T.positions,"output.criticalPoints.classes":T.classes,...Object.fromEntries(q.map(e=>[`output.criticalPoints.status.${e}`,D[e]]))};f(r,O,b),_(r,O);let k={inputs:[D.unresolvedCount],outputs:[D.count,D.requiredCount,D.overflow,D.complete]};v(`${r} output.criticalPoints.status (reading unresolvedCount)`,k.inputs,k.outputs,[k]),this.id=r,this.spatialContext=y,this.estimatedCommandNodeCount=J,d(r,this.estimatedCommandNodeCount),this.grid=u,this.bandU=p,this.bandV=g,this.parameters=n.parameters,this.cellSizeMode=a,this.output={diagnostics:x,swirlingStrength:S,validity:C,criticalPoints:{...T,status:D}},this.bindingViews={...b,...O}}getCommandNodes(e){let{id:t,grid:n,bandU:r,bandV:i,parameters:s,cellSizeMode:c,output:l}=this;return o(t,e,Object.values(this.bindingViews)),g(e,t,Object.fromEntries(Object.entries(this.bindingViews).filter(([,e])=>e&&e.length>0))),a(e.device,t,`interpolation cell position scratch`,(n.width-1)*(n.height-1)*16,`use a smaller grid`),K(e,{id:t,grid:n,bandU:r,bandV:i,parameters:s,cellSizeMode:c,output:l})}};function X(t,n,r,a){e(t,typeof r==`object`&&!!r,`${n} must be a raster band`);let{storage:o,format:c,...u}=i(r,[`storage`,`format`,`id`,`validity`,`scale`,`offset`,`noDataValue`]);e(t,typeof o==`object`&&!!o,`${n}.storage must be a buffer-backed float32 raster storage`);let d=o.kind;e(t,d===`buffer`&&c===`float32`,`${n} must be a buffer-backed float32 raster band`);let{values:f}=i(o,[`values`]);return e(t,typeof u.id==`string`&&u.id.length>0,`${n}.id must be a nonempty raster band identifier`),u.scale!==void 0&&p(t,`${n}.scale`,u.scale),u.offset!==void 0&&p(t,`${n}.offset`,u.offset),u.noDataValue!==void 0&&!Number.isNaN(u.noDataValue)&&p(t,`${n}.noDataValue`,u.noDataValue),l(f,[`float32`],`${t} ${n}.storage.values`,t),s(t,`${n}.storage.values`,f,a),u.validity!==void 0&&(l(u.validity,[`uint32`],`${t} ${n}.validity`,t),s(t,`${n}.validity`,u.validity,a)),{...u,format:c,storage:{kind:d,values:f}}}var Z=48,Q=16,$=.22,re=A({parameters:M,rebuildOn:[`u.scale`,`v.scale`],caption:`Swirling strength in a synthetic Lamb–Oseen vortex. The colored dot marks the GPU-classified core.`,createInputs({world:e}){let t=Math.max(16,Math.min(128,Math.round(Z*e.width/2)*2)),n=t*Z;return{grid:{width:t,height:Z,pixelInterpretation:`area`,affine:[e.width/t,0,0,0,-1/Z,1]},center:[e.width/2,.5],velocityU:new Float32Array(n),velocityV:new Float32Array(n)}},build(e,{grid:t,center:n,velocityU:r,velocityV:i},a){let o=e.allocate(`u`,`float32`,r.length),s=e.allocate(`v`,`float32`,i.length),c=e.upload(`parameters`,`float32`,z({},t)),l=e.allocate(`swirling-strength`,`float32`,r.length),u=e.allocate(`positions`,`float32x2`,Q),d=e.allocate(`classes`,`uint32`,Q),f=t=>e.allocate(t,`uint32`,1),p=f(`count`);return e.graph.add(new Y({grid:t,u:{id:`u`,storage:{kind:`buffer`,values:o.view},format:`float32`,scale:a[`u.scale`]},v:{id:`v`,storage:{kind:`buffer`,values:s.view},format:`float32`,scale:a[`v.scale`]},parameters:c.view,output:{diagnostics:e.allocate(`diagnostics`,`float32x4`,r.length).view,swirlingStrength:l.view,validity:e.allocate(`validity`,`uint32`,r.length).view,criticalPoints:{ids:e.allocate(`ids`,`uint32`,Q).view,positions:u.view,classes:d.view,status:{count:p.view,requiredCount:f(`required-count`).view,overflow:f(`overflow`).view,unresolvedCount:f(`unresolved-count`).view,complete:f(`complete`).view}}}})),{outputs:{swirlingStrength:l,positions:j(e,`critical-points`,u,p),classes:d},update(){let[e,,a,,c,l]=t.affine;for(let o=0;o<r.length;o++){let s=a+(o%t.width+.5)*e-n[0],u=l+(Math.floor(o/t.width)+.5)*c-n[1],d=(s**2+u**2)/$**2,f=d===0?1:-Math.expm1(-d)/d;r[o]=-u*f,i[o]=s*f}o.write(r),s.write(i)}}},interaction:{kind:`drag`,hint:`move the vortex`,rest:[.5,.5],resolve(e,{inputs:t,world:n}){let r=t.center,i=Math.max(.08*n.width,Math.min(.92*n.width,e.x)),a=Math.max(.08,Math.min(.92,e.y)),o=i!==r[0]||a!==r[1];return r[0]=i,r[1]=a,{rerun:o,glyphs:[{shape:`ring`,at:[i,a],radius:$*.25}],readout:`vortex x ${i.toFixed(2)} · y ${a.toFixed(2)}`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,values:t.swirlingStrength,columns:e.grid.width,rows:e.grid.height,ramp:`sequential`,range:[0,1.5],smoothing:!0},{layer:`dots`,positions:t.positions,values:t.classes,radius:.024}]});export{re as default};