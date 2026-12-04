import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{C as r,D as i,F as a,N as o,O as s,_ as c,j as l,w as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,s as p}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as m,s as h,t as g,y as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as v}from"./wgsl-common-BKrfDSni.js";import{i as y,n as b,t as x}from"./splat-scene-BBLMb_cA.js";import{a as S,c as C,i as w}from"./splat-limits-CvlJG0xx.js";import{t as T}from"./gpu-reduction-3lRYdrui.js";import{t as E}from"./gpu-sort-DJW-ayr2.js";import{t as D}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as O}from"./binary-search-wgsl-KqEjkes6.js";import{t as k}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{r as A}from"./scan-total-B7xJNn_n.js";import{t as j}from"./sorted-segment-offsets-CEdZBaHs.js";import{a as M}from"./splat-frame-port-TZgT9z1c.js";import{n as N,t as P}from"./splat-voxel-grid-BAR_1WPC.js";var F=`GPUSplatRayGrid`;function I(t,n){e(t,n!=null,`rayGrid.status must be given`);let r=M(t,`rayGrid.status`,n,[`overflow`,`candidateOverflow`,`unresolvedCount`,`complete`],`; use overflow, candidateOverflow, unresolvedCount or complete for ray-grid loss`);for(let n of[`count`,`requiredCount`,`overflow`])e(t,r[n]!==void 0,`rayGrid.status.${n} must be given`);for(let e of[`count`,`requiredCount`,`invalidCount`]){let n=r[e];n!==void 0&&l(n,[`uint32`],`${t} rayGrid.status.${e}`)}return r}var L=`
fn hasUsableGridSettings() -> bool {
  let originWords = bitcast<vec3u>(vec3f(settings[settingsOffset], settings[settingsOffset + 1u], settings[settingsOffset + 2u]));
  let cellSizeWord = bitcast<u32>(settings[settingsOffset + 3u]);
  let supportSigmaWord = bitcast<u32>(settings[settingsOffset + 4u]);
  // The packer requires a finite float32 reciprocal for cell size. 2^-128
  // has an infinite float32 reciprocal; 0x00200001 is its next float32 value.
  return all((originWords & vec3u(0x7f800000u)) != vec3u(0x7f800000u))
    && cellSizeWord >= 0x00200001u && cellSizeWord < 0x7f800000u
    && supportSigmaWord > 0u && supportSigmaWord < 0x7f800000u;
}
`,R=`
${D}
${k}

fn getGridUnitValue(value: f32, exponentShift: i32) -> f32 {
  if (exponentShift == 0) { return value; }
  let word = bitcast<u32>(value);
  let magnitude = word & 0x7fffffffu;
  if (magnitude < 0x00800000u) {
    let promoted = ldexp(f32(magnitude), exponentShift - 149);
    return select(promoted, -promoted, (word >> 31u) != 0u);
  }
  return ldexp(value, exponentShift);
}

fn getGridSum(first: f32, second: f32) -> vec2f {
  let total = first + second;
  return vec2f(total, getAdditionRoundingError(first, second, total));
}

fn addGridWide(first: vec2f, second: vec2f) -> vec2f {
  let leading = getGridSum(first.x, second.x);
  let trailing = getGridSum(first.y, second.y);
  let remainder = getGridSum(leading.y, trailing.x);
  let total = getGridSum(leading.x, remainder.x);
  return getGridSum(total.x, total.y + (remainder.y + trailing.y));
}

fn getGridProduct(first: f32, second: f32) -> vec2f {
  let product = first * second;
  return vec2f(product, getMultiplicationRoundingError(first, second, product));
}

fn getGridWideSquare(value: vec2f) -> vec2f {
  let square = getGridProduct(value.x, value.x);
  return addGridWide(square, vec2f(2.0 * value.x * value.y, 0.0));
}

fn encodeGridExtent(normalized: vec2f, exponent: i32) -> vec2f {
  if (normalized.x <= 0.0 || !isSplatFinite(normalized.x) || !isSplatFinite(normalized.y)) {
    return vec2f(-1.0, 0.0);
  }
  let parts = frexp(normalized.x);
  let extentExponent = exponent + parts.exp;
  // ldexp may flush a subnormal radius. A negative radius marks numerical loss.
  if (extentExponent < -125 || extentExponent > 128) { return vec2f(-1.0, 0.0); }
  return vec2f(ldexp(parts.fract, extentExponent),
    ldexp(ldexp(normalized.y, -parts.exp), extentExponent));
}

fn getGridAxisAlignedExtent(scale: f32, supportFraction: f32, supportExponent: i32) -> vec2f {
  let parts = frexp(scale);
  return encodeGridExtent(getGridProduct(parts.fract, supportFraction), parts.exp + supportExponent);
}

fn getSupportExtent(
  axis: vec3f, scales: vec3f, supportFraction: f32, supportExponent: i32
) -> vec2f {
  // sqrt(Sigma_kk) is the length of the kth row of R diag(scale).
  // Rescale before squaring to keep the norm finite for very large or small splats.
  let weightedAxis = axis * scales;
  let magnitude = abs(weightedAxis);
  let largest = max(magnitude.x, max(magnitude.y, magnitude.z));
  if (largest < 0x1p-126f || !isSplatFinite(largest)) { return vec2f(-1.0, 0.0); }
  let exponent = frexp(largest).exp;
  let normalized = ldexp(weightedAxis, vec3i(-exponent));
  let weightError = ldexp(vec3f(
    getMultiplicationRoundingError(axis.x, scales.x, weightedAxis.x),
    getMultiplicationRoundingError(axis.y, scales.y, weightedAxis.y),
    getMultiplicationRoundingError(axis.z, scales.z, weightedAxis.z)
  ), vec3i(-exponent));
  let squared = addGridWide(addGridWide(
    getGridWideSquare(vec2f(normalized.x, weightError.x)),
    getGridWideSquare(vec2f(normalized.y, weightError.y))),
    getGridWideSquare(vec2f(normalized.z, weightError.z)));
  let root = sqrt(squared.x);
  // Keep the residual against the squared support when taking the square root.
  // At least one normalized weight has magnitude >= 0.5.
  let rootResidual = addGridWide(squared, -getGridProduct(root, root));
  let rootError = rootResidual.x / (2.0 * root);
  let radius = addGridWide(getGridProduct(root, supportFraction),
    getGridProduct(rootError, supportFraction));
  return encodeGridExtent(radius, exponent + supportExponent);
}

fn getAxisExtent(
  axis: u32, axes: mat3x3f, scales: vec3f, quaternion: vec4u,
  supportFraction: f32, supportExponent: i32
) -> vec2f {
  // A pure coordinate-axis rotation preserves its own axis. An isotropic
  // transverse plane is also invariant. Exact quarter turns swap its scales.
  let nextAxis = (axis + 1u) % 3u;
  let lastAxis = (axis + 2u) % 3u;
  let imaginary = quaternion.yzw;
  if (imaginary[nextAxis] == 0u && imaginary[lastAxis] == 0u) {
    return getGridAxisAlignedExtent(scales[axis], supportFraction, supportExponent);
  }
  if (imaginary[axis] == 0u &&
      (imaginary[nextAxis] == 0u || imaginary[lastAxis] == 0u)) {
    let transverseAxis = select(nextAxis, lastAxis, imaginary[lastAxis] == 0u);
    let rotationAxis = select(lastAxis, nextAxis, imaginary[lastAxis] == 0u);
    if (scales[axis] == scales[transverseAxis] || quaternion.x == 0u) {
      return getGridAxisAlignedExtent(scales[axis], supportFraction, supportExponent);
    }
    if (quaternion.x == imaginary[rotationAxis]) {
      return getGridAxisAlignedExtent(scales[transverseAxis], supportFraction, supportExponent);
    }
  }
  return getSupportExtent(axes[axis], scales, supportFraction, supportExponent);
}

fn isGridWideNegative(value: vec2f) -> bool {
  return value.x < 0.0 || (value.x == 0.0 && value.y < 0.0);
}

fn isFaceBeforePlane(face: f32, correction: vec2f, cellFraction: f32, boundary: u32) -> bool {
  let plane = getGridProduct(f32(boundary), cellFraction);
  let difference = addGridWide(getGridSum(face, -plane.x),
    addGridWide(correction, vec2f(-plane.y, 0.0)));
  return isGridWideNegative(difference);
}

// -2 marks numerical loss, -1 is below the grid and dimension is above it.
fn getFaceCell(
  centre: f32, centreError: f32, signedRadius: vec2f, cellSize: f32, dimension: u32
) -> i32 {
  let distance = getGridSum(centre, signedRadius.x);
  // The correction has its own low part. Keep it separate from the leading
  // face until the cell plane cancels the leading distance.
  let correction = addGridWide(getGridSum(centreError, distance.y), vec2f(signedRadius.y, 0.0));
  let face = addGridWide(vec2f(distance.x, 0.0), correction);
  if (!isSplatFinite(distance.x) || !isSplatFinite(face.x)) { return -2; }
  if (isGridWideNegative(face)) { return -1; }

  // Only reject distances safely past the upper edge. The factor of two
  // protects a face just inside the edge from a separately rounded quotient.
  if (face.x / (2.0 * f32(dimension)) > cellSize) { return i32(dimension); }
  let cell = frexp(cellSize);
  // Work in the cell size's exponent so the boundary product and quotient
  // are bounded even when the grid's scene-space extent would overflow.
  let scaledFace = ldexp(distance.x, -cell.exp);
  let scaledCorrection = ldexp(correction, vec2i(-cell.exp));
  if (!isSplatFinite(scaledFace) || !isSplatFinite(scaledCorrection.x) || !isSplatFinite(scaledCorrection.y)) {
    return -2;
  }
  let candidate = min(u32(ldexp(face.x, -cell.exp) / cell.fract), dimension);
  // The quotient locates the candidate to well within one cell. Compare
  // its two faces with product roundoff to resolve near-integer quotients.
  if (candidate > 0u && isFaceBeforePlane(scaledFace, scaledCorrection, cell.fract, candidate)) {
    return i32(candidate) - 1;
  }
  if (candidate < dimension && !isFaceBeforePlane(scaledFace, scaledCorrection, cell.fract, candidate + 1u)) {
    return i32(candidate) + 1;
  }
  return i32(candidate);
}
`;function z(e,n){let{id:r,rayGrid:i,workingPairCount:a}=n,{cellOffsets:o,rowCount:c,status:l}=i,u=c>0?7+Number(!!n.scene.mask):5+Number(!!l.invalidCount)+Number(!!l.unresolvedCount)+Number(!!l.complete);s(r,c>0?`count-cells storage bindings`:`empty status storage bindings`,u,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let d=()=>g(e,{id:`${r}-clear-cell-offsets`,operation:F,view:o,type:`u32`,value:`0u`});if(c===0)return[H(e,n),d()];let f=t(e,`${r}-boxes`,`uint32x3`,c),p=t(e,`${r}-row-counts`,`uint32`,c),m=t(e,`${r}-row-offsets`,`uint32`,c),h=l.unresolvedCount??t(e,`${r}-unresolved-count`,`uint32`,1);return[B(e,n,f,p),...A(e,{id:`${r}-scan`,operation:F,counts:p,offsets:m,rowCount:c,total:l.requiredCount}),...V(e,n,f,h),H(e,n,h),...a>0?U(e,n,f,m):[d()]]}function B(e,{id:t,rayGrid:n,scene:r,cellCount:i,maximumRowCells:a},o,s){return h(e,{id:`${t}-count-cells`,operation:F,variant:`count-cells`,bindings:[m(`positions`,r.positions),m(`scales`,r.scales),m(`rotations`,r.rotations),m(`opacities`,r.opacities),m(`settings`,n.parameters),...r.mask?[m(`rowMask`,r.mask)]:[],m(`boxes`,o,`read_write`),m(`rowCounts`,s,`read_write`)],invocationCount:n.rowCount,constants:{GRID_COLUMNS:n.dimensions[0],GRID_ROWS:n.dimensions[1],GRID_LAYERS:n.dimensions[2],GRID_CELL_COUNT:i,MAXIMUM_ROW_CELLS:a},declarations:`${y}
${L}
${R}
override GRID_COLUMNS: u32;
override GRID_ROWS: u32;
override GRID_LAYERS: u32;
override GRID_CELL_COUNT: u32;
override MAXIMUM_ROW_CELLS: u32;`,body:`let box = boxesOffset + index * 3u;
  // A first-cell word outside the grid classifies rows whose pair count is zero.
  boxes[box] = GRID_CELL_COUNT;
  rowCounts[rowCountsOffset + index] = 0u;
  ${r.mask?`if (rowMask[rowMaskOffset + index] == 0u) { return; }`:``}
  let positionWord = positionsOffset + index * 3u;
  let scaleWord = scalesOffset + index * 3u;
  let rotationWord = rotationsOffset + index * 4u;
  let position = vec3f(positions[positionWord], positions[positionWord + 1u], positions[positionWord + 2u]);
  let sceneScale = vec3f(scales[scaleWord], scales[scaleWord + 1u], scales[scaleWord + 2u]);
  let rotation = vec4f(rotations[rotationWord], rotations[rotationWord + 1u], rotations[rotationWord + 2u], rotations[rotationWord + 3u]);
  if (!isSplatRowValid(position, sceneScale, rotation, opacities[opacitiesOffset + index])) {
    boxes[box] = GRID_CELL_COUNT + 1u;
    return;
  }
  if (!hasUsableGridSettings()) { return; }
  // For an orthogonal row some rotation coefficient has magnitude >= 1/sqrt(3).
  // Promote scales below 2^-102 so rotation cannot flush terms large enough
  // to change the norm, unless another scale would overflow the exponent shift.
  let scaleWords = bitcast<vec3u>(sceneScale);
  let scaleShift = select(0, 24, any(scaleWords < vec3u(0x0c800000u)));
  if (scaleShift != 0 && any(scaleWords >= vec3u(0x73800000u))) {
    boxes[box] = GRID_CELL_COUNT + 2u;
    return;
  }
  let scale = vec3f(
    getGridUnitValue(sceneScale.x, scaleShift),
    getGridUnitValue(sceneScale.y, scaleShift),
    getGridUnitValue(sceneScale.z, scaleShift)
  );
  let packedCellSize = settings[settingsOffset + 3u];
  let packedSupportSigma = settings[settingsOffset + 4u];
  let supportWord = bitcast<u32>(packedSupportSigma);
  let supportIsSubnormal = supportWord < 0x00800000u;
  let support = frexp(select(packedSupportSigma, f32(supportWord), supportIsSubnormal));
  // Promote the working length unit for very small grids so subnormal scene distances
  // survive the bounds calculations. The threshold is 2^-102 (24 exponents above 2^-126).
  let unitShift = select(0, 24, bitcast<u32>(packedCellSize) < 0x0c800000u);
  let supportExponent = support.exp + select(0, -149, supportIsSubnormal) + unitShift - scaleShift;
  let cellSize = getGridUnitValue(packedCellSize, unitShift);
  let origin = vec3f(
    getGridUnitValue(settings[settingsOffset], unitShift),
    getGridUnitValue(settings[settingsOffset + 1u], unitShift),
    getGridUnitValue(settings[settingsOffset + 2u], unitShift)
  );
  let workingPosition = vec3f(
    getGridUnitValue(position.x, unitShift),
    getGridUnitValue(position.y, unitShift),
    getGridUnitValue(position.z, unitShift)
  );
  let centre = workingPosition - origin;
  let centreError = vec3f(
    getAdditionRoundingError(workingPosition.x, -origin.x, centre.x),
    getAdditionRoundingError(workingPosition.y, -origin.y, centre.y),
    getAdditionRoundingError(workingPosition.z, -origin.z, centre.z)
  );
  let isSphere = all(scaleWords == vec3u(scaleWords.x));
  let quaternion = bitcast<vec4u>(rotation) & vec4u(0x7fffffffu);
  var axes: mat3x3f;
  if (!isSphere) { axes = transpose(getSplatRotationMatrix(rotation)); }
  let dimensionWords = vec3u(GRID_COLUMNS, GRID_ROWS, GRID_LAYERS);
  var lower: vec3i;
  var upper: vec3i;
  // Three scene axes, independent of scene size and grid dimensions.
  for (var axis = 0u; axis < 3u; axis++) {
    var radius: vec2f;
    if (isSphere) {
      radius = getGridAxisAlignedExtent(scale[axis], support.fract, supportExponent);
    } else {
      radius = getAxisExtent(axis, axes, scale, quaternion, support.fract, supportExponent);
    }
    if (radius.x < 0.0) {
      boxes[box] = GRID_CELL_COUNT + 2u;
      return;
    }
    lower[axis] = getFaceCell(centre[axis], centreError[axis], -radius, cellSize, dimensionWords[axis]);
    upper[axis] = getFaceCell(centre[axis], centreError[axis], radius, cellSize, dimensionWords[axis]);
  }
  if (any(lower == vec3i(-2)) || any(upper == vec3i(-2))) {
    boxes[box] = GRID_CELL_COUNT + 2u;
    return;
  }
  let dimensions = vec3i(dimensionWords);
  if (any(upper < vec3i(0)) || any(lower >= dimensions)) { return; }
  let minimum = vec3u(max(lower, vec3i(0)));
  let maximum = vec3u(min(dimensions - vec3i(1), upper));
  // Reversed bounds signal inconsistent geometry, not a wrapping uint32 extent.
  if (any(maximum < minimum)) {
    boxes[box] = GRID_CELL_COUNT + 2u;
    return;
  }
  let extent = maximum - minimum + vec3u(1u);
  let planeCells = extent.x * extent.y;
  let boxCells = planeCells * extent.z;
  if (boxCells > MAXIMUM_ROW_CELLS) {
    boxes[box] = GRID_CELL_COUNT + 2u;
    return;
  }
  boxes[box] = minimum.x + GRID_COLUMNS * (minimum.y + GRID_ROWS * minimum.z);
  boxes[box + 1u] = extent.x;
  boxes[box + 2u] = planeCells;
  rowCounts[rowCountsOffset + index] = boxCells;`})}function V(e,{id:n,cellCount:r,rayGrid:i},a,o){let{rowCount:s,status:c}=i,l=t(e,`${n}-unresolved-rows`,`uint32`,s),u=c.invalidCount?t(e,`${n}-invalid-rows`,`uint32`,s):void 0;return[h(e,{id:`${n}-diagnostics`,operation:F,variant:`diagnostics`,bindings:[m(`boxes`,a),m(`unresolvedRows`,l,`read_write`),...u?[m(`invalidRows`,u,`read_write`)]:[]],invocationCount:s,declarations:`override GRID_CELL_COUNT: u32;`,constants:{GRID_CELL_COUNT:r},body:`let firstCell = boxes[boxesOffset + index * 3u];
  unresolvedRows[unresolvedRowsOffset + index] = select(0u, 1u, firstCell == GRID_CELL_COUNT + 2u);
  ${u?`invalidRows[invalidRowsOffset + index] = select(0u, 1u, firstCell == GRID_CELL_COUNT + 1u);`:``}`}),...new T({id:`${n}-unresolved-count`,operation:`sum`,input:l,output:o}).getCommandNodes(e),...c.invalidCount&&u?new T({id:`${n}-invalid-count`,operation:`sum`,input:u,output:c.invalidCount}).getCommandNodes(e):[]]}function H(e,{id:t,rayGrid:n},r){let{sceneRows:i,status:a}=n;return h(e,{id:`${t}-status`,operation:F,variant:`status`,bindings:[m(`settings`,n.parameters),m(`count`,a.count,`read_write`),m(`requiredCount`,a.requiredCount,r?`read`:`read_write`),m(`overflow`,a.overflow,`read_write`),m(`candidateOverflow`,a.candidateOverflow,`read_write`),...r?[m(`unresolvedCount`,r)]:[],...!r&&a.unresolvedCount?[m(`unresolvedCount`,a.unresolvedCount,`read_write`)]:[],...!r&&a.invalidCount?[m(`invalidCount`,a.invalidCount,`read_write`)]:[],...a.complete?[m(`complete`,a.complete,`read_write`)]:[]],invocationCount:1,declarations:`${L}
override PAIR_CAPACITY: u32;`,constants:{PAIR_CAPACITY:i.length},body:`${r?`let required = requiredCount[requiredCountOffset];
  let unresolved = unresolvedCount[unresolvedCountOffset];`:`let required = 0u;
  let unresolved = 0u;
  requiredCount[requiredCountOffset] = 0u;
  ${a.unresolvedCount?`unresolvedCount[unresolvedCountOffset] = 0u;`:``}
  ${a.invalidCount?`invalidCount[invalidCountOffset] = 0u;`:``}`}
  let lostCandidates = unresolved > 0u || !hasUsableGridSettings();
  let lostPairs = required > PAIR_CAPACITY;
  count[countOffset] = min(required, PAIR_CAPACITY);
  overflow[overflowOffset] = select(0u, 1u, lostPairs);
  candidateOverflow[candidateOverflowOffset] = select(0u, 1u, lostCandidates);
  ${a.complete?`complete[completeOffset] = select(0u, 1u, !lostPairs && !lostCandidates);`:``}`})}function U(e,{id:n,rayGrid:r,cellCount:i,workingPairCount:a},o,s){let c=r=>t(e,`${n}-${r}`,`uint32`,a),l=c(`cell-keys`),u=c(`source-rows`),d=c(`sorted-keys`),f=c(`sorted-rows`);return[h(e,{id:`${n}-expand-pairs`,operation:F,variant:`expand-pairs`,bindings:[m(`pairCount`,r.status.count),m(`boxes`,o),m(`rowOffsets`,s),m(`cellKeys`,l,`read_write`),m(`sourceRows`,u,`read_write`)],invocationCount:a,constants:{SCENE_ROWS:r.rowCount,GRID_COLUMNS:r.dimensions[0],GRID_PLANE:r.dimensions[0]*r.dimensions[1],GRID_CELL_COUNT:i},declarations:`${O(`rowOffsets`)}
override SCENE_ROWS: u32;
override GRID_COLUMNS: u32;
override GRID_PLANE: u32;
override GRID_CELL_COUNT: u32;`,body:`if (index >= pairCount[pairCountOffset]) {
    cellKeys[cellKeysOffset + index] = GRID_CELL_COUNT;
    sourceRows[sourceRowsOffset + index] = 0u;
    return;
  }
  // Upper bound skips zero-count rows sharing the next nonempty row's offset.
  let row = upperBoundRowOffsets(0u, SCENE_ROWS, index) - 1u;
  let localSlot = index - rowOffsets[rowOffsetsOffset + row];
  let box = boxesOffset + row * 3u;
  let width = boxes[box + 1u];
  let planeCells = boxes[box + 2u];
  let planeSlot = localSlot % planeCells;
  let cell = boxes[box] + planeSlot % width + GRID_COLUMNS * (planeSlot / width) +
    GRID_PLANE * (localSlot / planeCells);
  cellKeys[cellKeysOffset + index] = cell;
  sourceRows[sourceRowsOffset + index] = row;`}),...new E({id:`${n}-pair-sort`,keys:l,values:u,outputKeys:d,outputValues:f,keyBits:32-Math.clz32(i)}).getCommandNodes(e),h(e,{id:`${n}-publish-pairs`,operation:F,variant:`publish-pairs`,bindings:[m(`count`,r.status.count),m(`sortedRows`,f),m(`sceneRows`,r.sceneRows,`read_write`)],invocationCount:a,body:`if (index < count[countOffset]) {
    sceneRows[sceneRowsOffset + index] = sortedRows[sortedRowsOffset + index];
  }`}),j(e,{id:`${n}-cell-offsets`,operation:F,segmentCount:i,sortedKeys:d,segmentOffsets:r.cellOffsets})]}function W(t,n=`gpu-splat-ray-grid`){e(n,t!=null,`settings must be given`),e(n,t.origin!==void 0&&t.origin.length===3,`origin must have 3 coordinates`);let r=new Float32Array(8);for(let e=0;e<3;e++)d(n,`origin[${e}]`,t.origin[e]),r[e]=t.origin[e];d(n,`cellSize`,t.cellSize),e(n,Math.fround(t.cellSize)>0&&Number.isFinite(Math.fround(1/Math.fround(t.cellSize))),`cellSize must be positive with a finite float32 reciprocal`),r[3]=t.cellSize;let i=t.supportSigma??3.33;return d(n,`supportSigma`,i),e(n,Math.fround(i)>0,`supportSigma must be positive`),r[4]=i,r}function G(t,n){e(t,n!=null,`rayGrid must be given`),e(t,n.dimensions!==void 0&&n.dimensions.length===3,`rayGrid.dimensions must have 3 axes`);for(let[e,r]of n.dimensions.entries())c(t,`rayGrid.dimensions[${e}]`,r,1,P,`GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS`);let r=n.dimensions[0]*n.dimensions[1]*n.dimensions[2];return c(t,`rayGrid cell count`,r,1,N,`GPU_SPLAT_MAXIMUM_VOXEL_CELLS`),c(t,`rayGrid.rowCount`,n.rowCount,0),l(n.cellOffsets,[`uint32`],`${t} rayGrid.cellOffsets`),o(t,`rayGrid.cellOffsets`,n.cellOffsets,r+1),l(n.sceneRows,[`uint32`],`${t} rayGrid.sceneRows`),l(n.parameters,[`float32`],`${t} rayGrid.parameters`),o(t,`rayGrid.parameters`,n.parameters,8),I(t,n.status),r}function K(e){let t=Math.fround(e);return`vec2f(${t}, ${e-t})`}var ee=`
${D}
${k}

var<private> rayRoundingMask: u32;
const RAY_CAPPED_ALPHA = ${K(S)};
const RAY_CAPPED_COMPLEMENT = ${K(.01)};
const RAY_FLOOR_FACTOR = ${K(Math.sqrt(C))};

fn rayRound(value: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) ^ rayRoundingMask);
}

fn raySplitSum(first: f32, second: f32) -> vec2f {
  let high = rayRound(first + second);
  return vec2f(high, getAdditionRoundingError(first, second, high));
}

fn rayAdd(first: vec2f, second: vec2f) -> vec2f {
  let leading = raySplitSum(first.x, second.x);
  return raySplitSum(leading.x, (leading.y + first.y) + second.y);
}

fn rayMultiply(first: vec2f, second: vec2f) -> vec2f {
  let product = rayRound(first.x * second.x);
  let error = getMultiplicationRoundingError(first.x, second.x, product);
  return raySplitSum(product, (error + first.x * second.y) + first.y * second.x);
}

// Call only with a finite, normal nonzero divisor and a representable quotient.
fn rayDivide(numerator: vec2f, denominator: vec2f) -> vec2f {
  let quotient = rayRound(numerator.x / denominator.x);
  let error = rayAdd(numerator, -rayMultiply(denominator, vec2f(quotient, 0.0)));
  return raySplitSum(quotient, (error.x + error.y) / denominator.x);
}

fn raySqrt(squared: vec2f) -> vec2f {
  let root = rayRound(sqrt(squared.x));
  let error = rayAdd(squared, -rayMultiply(vec2f(root, 0.0), vec2f(root, 0.0)));
  return raySplitSum(root, (error.x + error.y) / (2.0 * root));
}

fn rayLess(first: vec2f, second: vec2f) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}

// Geometry uses divisions and a square root. Resolve equality within the residual
// arithmetic's own rounding noise (2^-43 relative), far below one float32 ULP.
fn compareRayGeometry(first: vec2f, second: vec2f) -> i32 {
  let gap = rayAdd(first, -second).x;
  let tolerance: f32 = max(abs(first.x), abs(second.x)) * 0x1p-43f;
  if (abs(gap) <= tolerance) { return 0; }
  return select(-1, 1, gap > 0.0);
}

fn rayLiftVector(value: vec3f) -> mat3x2f {
  return mat3x2f(vec2f(value.x, 0.0), vec2f(value.y, 0.0), vec2f(value.z, 0.0));
}

fn rayDot(first: mat3x2f, second: mat3x2f) -> vec2f {
  return rayAdd(rayAdd(rayMultiply(first[0], second[0]), rayMultiply(first[1], second[1])),
    rayMultiply(first[2], second[2]));
}

fn rayCross(first: mat3x2f, second: mat3x2f) -> mat3x2f {
  return mat3x2f(
    rayAdd(rayMultiply(first[1], second[2]), -rayMultiply(first[2], second[1])),
    rayAdd(rayMultiply(first[2], second[0]), -rayMultiply(first[0], second[2])),
    rayAdd(rayMultiply(first[0], second[1]), -rayMultiply(first[1], second[0]))
  );
}

fn rayDivideVector(value: mat3x2f, scale: vec3f) -> mat3x2f {
  return mat3x2f(
    rayDivide(value[0], vec2f(scale.x, 0.0)),
    rayDivide(value[1], vec2f(scale.y, 0.0)),
    rayDivide(value[2], vec2f(scale.z, 0.0))
  );
}

fn rayRotateVector(value: mat3x2f, axes: mat3x3f) -> mat3x2f {
  return mat3x2f(
    rayDot(value, rayLiftVector(axes[0])),
    rayDot(value, rayLiftVector(axes[1])),
    rayDot(value, rayLiftVector(axes[2]))
  );
}

fn rayComplement(value: f32) -> vec2f {
  // Canonical decimal complement for the 0.99 cap and its encoded threshold.
  return select(raySplitSum(1.0, -value), RAY_CAPPED_COMPLEMENT, value == f32(${S}));
}

fn rayOpacity(transparency: vec2f) -> f32 {
  return clamp(rayAdd(vec2f(1.0, 0.0), -transparency).x, 0.0, 1.0);
}

fn rayReachesOpacity(transparency: vec2f, threshold: f32) -> bool {
  return isSplatFinite(threshold) && threshold < 1.0 &&
    !rayLess(rayComplement(threshold), transparency);
}
`,te=24576,ne=4096,re=2097152,ie=2097152,ae=34028234663852886e22,oe=32,q=12,J=8,se=[`float32`,`float32x2`,`float32x3`,`float32x4`,`uint32`],ce=new Set(`parameters.rayDefaults.rayScene.rayDetails.rayOffsets.sceneRows.rayRecords.rayResults.rayOverflow.rayValidity.index.origin.direction.tMin.tMax.invalidRay.zeroLength.missedGrid.truncated.transmittance.opacity.densityIntegral.segmentTransmittance.segmentOpacity.opacityAfterResponse.segmentTransparency.segmentHasResponse.remainingTransparency.transparencyAfterResponse.responsePeak.contributionCount`.split(`.`));function Y(e){return e[0].toUpperCase()+e.slice(1)}function X(e,t){let n=t.rowByteLength/4,r=t.format===`uint32`?`u32`:`f32`,i=n===1?r:`vec${n}f`,a=Array.from({length:n},(t,n)=>`${e}[address + ${n}u]`);return`fn read${Y(e)}(row: u32) -> ${i} {
    let address = ${e}Offset + row * ${n}u;
    return ${n===1?a[0]:`${i}(${a.join(`, `)})`};
  }`}var le={value:0},ue={value:ae},Z={minimumAlpha:0,tMin:1,tMax:2};function Q(e,t){return`parameterIndex`in e?`readParameters(${e.parameterIndex}u)`:`readRayDefaults(${t}u)`}function de(e,t,n){let r=e.kind===`views`&&!e.targets&&!e.segments,i=[n?t:void 0,r?e.tMin??le:void 0,r?e.tMax??ue:void 0];if(i.some(e=>e&&`value`in e))return Float32Array.from(i,e=>e&&`value`in e?e.value:0)}function fe(e){if(e.kind===`generated`)return n(e,[`kind`,`generate`,`rayCount`]);if(e.targets!==void 0)return n(e,[`kind`,`origins`,`targets`]);let t=n(e,[`kind`,`origins`,`directions`,`segments`,`tMin`,`tMax`]);return{...t,tMin:t.tMin&&{...t.tMin},tMax:t.tMax&&{...t.tMax}}}function $(t,n,r,i){r&&(`parameterIndex`in r?(e(t,i!=null,`${n} needs parameters`),c(t,`${n}.parameterIndex`,r.parameterIndex,0,i.length-1)):e(t,Number.isFinite(Math.fround(r.value)),`${n} must be finite float32`))}function pe(t){let r=n(t,[`id`,`operation`,`scene`,`rayGrid`,`dispatch`,`walk`,`includeSegmentTransmittance`,`includeSegmentOpacity`,`integrateDensity`,`responses`,`parameters`,`parameterValues`,`minimumAlpha`,`includeZeroAlphaResponses`,`maximumRayCells`,`maximumCellSplats`,`maximumCellResponses`,`inputs`,`outputs`,`candidateOverflow`,`declarations`,`initialize`,`visit`,`finish`]),{id:i,parameters:s,candidateOverflow:d}=r,f=r.parameterValues?.slice();e(i,!s||!f,`supply parameters or parameterValues, not both`);let p=s??f;e(i,r.scene!=null,`scene must be given`),e(i,r.rayGrid!=null,`rayGrid must be given`),e(i,r.dispatch!=null,`dispatch must be given`);let m=x(r.scene),h=n(r.rayGrid,[`dimensions`,`rowCount`,`parameters`,`cellOffsets`,`sceneRows`,`status`]),g={...h,status:I(i,h.status)};G(i,g);let v={...g,dimensions:[...g.dimensions]};c(i,`rayGrid.sceneRows length`,v.sceneRows.length,0);let y=b(i,m);c(i,`scene row count`,y,0,ie,`GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS`),e(i,v.rowCount===y,`rayGrid.rowCount must match scene row count`),e(i,r.walk===`ordered`||r.walk===`unordered`,`walk must be 'ordered' or 'unordered'`),e(i,r.dispatch.kind===`views`||r.dispatch.kind===`generated`,`dispatch.kind must be 'views' or 'generated'`);let S=fe(r.dispatch),C={},T;if(S.kind===`views`){e(i,S.origins!=null,`origins must be given`),l(S.origins,[`float32x3`],`${i} origins`),T=S.origins.length,C.origins=S.origins;let t=S.targets??S.directions,n=S.targets?`targets`:`directions`;e(i,t!=null,`${n} must be given`),l(t,[`float32x3`],`${i} ${n}`),o(i,n,t,T),C[n]=t,S.targets||(S.segments&&(l(S.segments,[`float32x2`],`${i} segments`),o(i,`segments`,S.segments,T),C.segments=S.segments),$(i,`tMin`,S.tMin,p),$(i,`tMax`,S.tMax,p))}else T=S.rayCount;c(i,`ray count`,T,0,re,`GPU_SPLAT_MAXIMUM_RAY_COUNT`),s&&l(s,[`float32`],`${i} parameters`);let E=r.minimumAlpha?{...r.minimumAlpha}:{value:w};$(i,`minimumAlpha`,E,p),`value`in E&&e(i,E.value>=0&&E.value<=1,`minimumAlpha must be in [0, 1]`);let D=r.maximumRayCells??1024,O=r.maximumCellSplats??256,k=r.maximumCellResponses??32;c(i,`maximumRayCells`,D,1,te,`GPU_SPLAT_MAXIMUM_RAY_CELLS`),c(i,`maximumCellSplats`,O,1,ne,`GPU_SPLAT_MAXIMUM_CELL_SPLATS`),c(i,`maximumCellResponses`,k,1,128,`GPU_SPLAT_MAXIMUM_CELL_RESPONSES`);let A={...r.inputs},j={...r.outputs},M=new Set(ce);for(let[t,n]of[...Object.entries(A),...Object.entries(j)])_(i,`ray binding`,t),e(i,/^[a-z]/.test(t)&&!M.has(t),`ray binding ${t} must start with a lowercase letter and be unique and unreserved`),M.add(t),l(n,se,`${i} ${t}`);for(let[e,t]of Object.entries(j))o(i,`output.${e}`,t,T);d&&(l(d,[`uint32`],`${i} candidateOverflow`),o(i,`candidateOverflow`,d,1));let N={...j,"aggregate candidateOverflow":d},P={...Object.fromEntries(Object.entries(m).map(([e,t])=>[`scene.${e}`,t])),"rayGrid.parameters":v.parameters,"rayGrid.cellOffsets":v.cellOffsets,"rayGrid.sceneRows":v.sceneRows,...Object.fromEntries(Object.entries(v.status).map(([e,t])=>[`rayGrid.status.${e}`,t])),...Object.fromEntries(Object.entries(C).map(([e,t])=>[`ray.${e}`,t])),...A,parameters:s};u(i,N,P);let F=new Map;for(let[t,n]of Object.entries(N)){if(!n)continue;let r=n.buffer.defaultBuffer?a(n.buffer.defaultBuffer):n.buffer;e(i,!F.has(r),`output.${t} must not share a buffer with output.${F.get(r)}`),F.set(r,t)}let L=y>0&&v.sceneRows.length>0,R=de(S,E,L&&r.responses!==!1);return{...r,scene:m,rayGrid:v,dispatch:S,rayCount:T,rowCount:y,hasCandidates:L,rayInputs:C,inputs:A,outputs:j,minimumAlpha:E,parameterValues:f,maximumRayCells:D,maximumCellSplats:O,maximumCellResponses:k,estimatedCommandNodeCount:T===0?Number(!!d):2+Number(L)+Number(S.kind===`views`)+Number(!!f)+Number(!!R)+Math.ceil(Object.keys(j).length/7)}}function me(e,n){let{id:a,candidateOverflow:o,rayCount:s,rowCount:c,scene:l,rayGrid:u,rayInputs:d,hasCandidates:g,dispatch:_,parameters:v,parameterValues:b,inputs:x,outputs:S}=n;i(a,e,[...Object.values(l),u.parameters,u.cellOffsets,u.sceneRows,...Object.values(u.status),...Object.values(d),...Object.values(x),...Object.values(S),v,o]);let C=n.operation??a,w=[];function T(t,n){w.push(h(e,{id:`${a}-${t}`,operation:C,...n}))}let E={gridOverflowIn:u.status.overflow,gridCandidateLossIn:u.status.candidateOverflow,gridCompleteIn:u.status.complete,gridUnresolvedIn:u.status.unresolvedCount},D=Object.entries(E).filter(e=>e[1]!==void 0),O=D.map(([e,t])=>m(e,t)),k=D.map(([e])=>`${e}[${e}Offset] ${e===`gridCompleteIn`?`==`:`!=`} 0u`).join(` || `);if(s===0)return o&&(f(e,a,{candidateOverflow:o,...E}),T(`grid-loss`,{bindings:[...O,m(`rayOverflow`,o,`read_write`)],invocationCount:1,body:`rayOverflow[rayOverflowOffset] = u32(${k});`})),w;f(e,a,{...x,...S,...d,parameters:v,candidateOverflow:o,gridParameters:u.parameters,...E,...g?{positions:l.positions,scales:l.scales,rotations:l.rotations,sceneOpacity:l.opacities,sceneMask:l.mask,gridCount:u.status.count,offsets:u.cellOffsets,sceneRows:u.sceneRows}:{}});let A=b?p(e,`${a}-parameters-storage`,b):void 0,j=A?.parameters??v;A&&w.push(...A.nodes);let M=de(_,n.minimumAlpha,g&&n.responses!==!1),N=M?p(e,`${a}-ray-defaults-storage`,M):void 0;N&&w.push(...N.nodes);let P=Object.entries(S),F=P.reduce((e,[,t])=>e+t.rowByteLength/4,0),I=(n,i,o)=>(r(e.device,a,n,o*4,`use a smaller ray batch or scene`),t(e,`${a}-${n}-storage`,i,o)),L=g?I(`ray-scene`,`uint32`,c*q):void 0,R=I(`ray-details`,`uint32`,8),z=_.kind===`views`?I(`ray-records`,`float32`,s*J):void 0,B=F?I(`ray-results`,`uint32`,s*F):void 0;if(L&&T(`pack-scene`,{bindings:[m(`centresIn`,l.positions),m(`scalesIn`,l.scales),m(`rotationsIn`,l.rotations),m(`amplitudesIn`,l.opacities),...l.mask?[m(`maskIn`,l.mask)]:[],m(`rayScene`,L,`read_write`)],invocationCount:c,body:`
let address = raySceneOffset + index * ${q}u;
let centre = centresInOffset + index * 3u;
let scale = scalesInOffset + index * 3u;
let rotation = rotationsInOffset + index * 4u;
rayScene[address] = bitcast<u32>(centresIn[centre]);
rayScene[address + 1u] = bitcast<u32>(centresIn[centre + 1u]);
rayScene[address + 2u] = bitcast<u32>(centresIn[centre + 2u]);
rayScene[address + 3u] = bitcast<u32>(scalesIn[scale]);
rayScene[address + 4u] = bitcast<u32>(scalesIn[scale + 1u]);
rayScene[address + 5u] = bitcast<u32>(scalesIn[scale + 2u]);
rayScene[address + 6u] = bitcast<u32>(rotationsIn[rotation]);
rayScene[address + 7u] = bitcast<u32>(rotationsIn[rotation + 1u]);
rayScene[address + 8u] = bitcast<u32>(rotationsIn[rotation + 2u]);
rayScene[address + 9u] = bitcast<u32>(rotationsIn[rotation + 3u]);
rayScene[address + 10u] = bitcast<u32>(amplitudesIn[amplitudesInOffset + index]);
rayScene[address + 11u] = ${l.mask?`maskIn[maskInOffset + index]`:`1u`};`}),T(`pack-grid`,{bindings:[m(`gridParametersIn`,u.parameters),...O,...g?[m(`gridCountIn`,u.status.count)]:[],m(`rayDetails`,R,`read_write`),...o?[m(`rayOverflow`,o,`read_write`)]:[]],invocationCount:1,body:`
rayDetails[rayDetailsOffset] = bitcast<u32>(gridParametersIn[gridParametersInOffset]);
rayDetails[rayDetailsOffset + 1u] = bitcast<u32>(gridParametersIn[gridParametersInOffset + 1u]);
rayDetails[rayDetailsOffset + 2u] = bitcast<u32>(gridParametersIn[gridParametersInOffset + 2u]);
rayDetails[rayDetailsOffset + 3u] = bitcast<u32>(gridParametersIn[gridParametersInOffset + 3u]);
rayDetails[rayDetailsOffset + 4u] = bitcast<u32>(gridParametersIn[gridParametersInOffset + 4u]);
let gridLoss = u32(${k});
rayDetails[rayDetailsOffset + 5u] = gridLoss;
rayDetails[rayDetailsOffset + 6u] = ${g?`gridCountIn[gridCountInOffset]`:`0u`};
rayDetails[rayDetailsOffset + 7u] = 0u;
${o?`rayOverflow[rayOverflowOffset] = gridLoss;`:``}`}),z){let e=d.targets?`targets`:`directions`;T(`pack-rays`,{bindings:[...Object.entries(d).map(([e,t])=>m(e,t)),m(`rayRecords`,z,`read_write`)],declarations:Object.entries(d).map(([e,t])=>X(e,t)).join(`
`),invocationCount:s,body:`
let first = readOrigins(index);
let second = read${Y(e)}(index);
let address = rayRecordsOffset + index * ${J}u;
rayRecords[address] = first.x;
rayRecords[address + 1u] = first.y;
rayRecords[address + 2u] = first.z;
rayRecords[address + 3u] = second.x;
rayRecords[address + 4u] = second.y;
rayRecords[address + 5u] = second.z;
${d.segments?`let segment = readSegments(index); rayRecords[address + 6u] = segment.x; rayRecords[address + 7u] = segment.y;`:``}`})}let V=0,H=P.map(([e,t])=>{let n=t.rowByteLength/4,r=V;return V+=n,{name:e,view:t,stride:n,word:r}}),U=H.map(({name:e,view:t,stride:n,word:r})=>{let i=t.format===`uint32`?`u32`:n===1?`f32`:`vec${n}f`;return`fn write${Y(e)}(row: u32, value: ${i}) {
    let address = rayResultsOffset + row * ${F}u + ${r}u;
    ${Array.from({length:n},(e,t)=>{let r=n===1?`value`:`value[${t}u]`;return`rayResults[address + ${t}u] = ${i===`u32`?r:`bitcast<u32>(${r})`};`}).join(`
    `)}
  }`}),W=[y,ee,he,L?_e():ge,g?ve(!!n.integrateDensity):``,...j?[X(`parameters`,j)]:[],...N?[X(`rayDefaults`,N.parameters)]:[],...Object.entries(x).map(([e,t])=>X(e,t)),...U,n.declarations].join(`
`);if(T(`ray-walk`,{bindings:[m(`rayDetails`,R),...L?[m(`rayScene`,L),m(`rayOffsets`,u.cellOffsets),m(`sceneRows`,u.sceneRows)]:[],...z?[m(`rayRecords`,z)]:[],...j?[m(`parameters`,j)]:[],...N?[m(`rayDefaults`,N.parameters)]:[],...Object.entries(x).map(([e,t])=>m(e,t)),...B?[m(`rayResults`,B,`read_write`)]:[],...o?[m(`rayOverflow`,o,`atomic`)]:[]],workgroupSize:32,invocationCount:s,declarations:W,body:xe(n)}),B)for(let e=0;e<H.length;e+=7){let t=H.slice(e,e+7);T(`publish-${e/7}`,{bindings:[m(`rayResults`,B),...t.map(({name:e,view:t})=>m(`output${Y(e)}`,t,`read_write`))],invocationCount:s,body:t.flatMap(({name:e,view:t,word:n,stride:r})=>{let i=`output${Y(e)}`;return Array.from({length:r},(e,a)=>{let o=`rayResults[rayResultsOffset + index * ${F}u + ${n+a}u]`;return`${i}[${i}Offset + index * ${r}u + ${a}u] = ${t.format===`uint32`?o:`bitcast<f32>(${o})`};`})}).join(`
`)})}return w}var he=`
const RAY_FAR = 0x1.fffffep127f;

fn isRayVectorFinite(value: vec3f) -> bool {
  return all((bitcast<vec3u>(value) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
}

fn getRayLargestComponent(value: vec3f) -> f32 {
  return max(max(abs(value.x), abs(value.y)), abs(value.z));
}

fn isRayDirectionZero(value: vec3f) -> bool {
  return all((bitcast<vec3u>(value) & vec3u(0x7fffffffu)) == vec3u(0u));
}

struct RayDirectionRatios {
  vector: vec3f,
  slope: mat3x2f,
  magnitude: vec2f,
  magnitudeSquared: vec2f,
  dominantAxis: u32,
}

fn getRayDirectionRatios(value: vec3f, residual: vec3f) -> RayDirectionRatios {
  let words = bitcast<vec3u>(value);
  let absoluteWords = words & vec3u(0x7fffffffu);
  var dominantAxis = select(0u, 1u, absoluteWords.y > absoluteWords.x);
  dominantAxis = select(dominantAxis, 2u, absoluteWords.z > absoluteWords[dominantAxis]);
  let exponent = absoluteWords[dominantAxis] >> 23u;
  var ratios: vec3f;
  if (exponent == 0u) {
    // In an all-subnormal vector every component has the same binary exponent.
    let mantissas = vec3f(absoluteWords);
    ratios = select(mantissas, -mantissas, (words & vec3u(0x80000000u)) != vec3u(0u));
  } else {
    // Scale by a power of two so the input direction ratios survive normalization.
    ratios = ldexp(value, vec3i(127 - i32(exponent)));
  }
  var slope = rayLiftVector(ratios);
  if (exponent != 0u && any(residual != vec3f(0.0))) {
    let low = ldexp(residual, vec3i(127 - i32(exponent)));
    slope = mat3x2f(vec2f(ratios.x, low.x), vec2f(ratios.y, low.y), vec2f(ratios.z, low.z));
  }
  let squared = rayDot(slope, slope);
  return RayDirectionRatios(ratios, slope, raySqrt(squared), squared, dominantAxis);
}

// A nonrepresentable plane time lies outside the useful float32 segment extent.
fn getRayPlaneTime(position: vec2f, direction: vec2f, plane: vec2f) -> vec2f {
  let difference = rayAdd(plane, -position);
  if (difference.x == 0.0) { return vec2f(0.0); }
  let magnitude = abs(direction.x);
  if (!isSplatFinite(difference.x) || magnitude < 0x1p-126f ||
      (magnitude < 1.0 && abs(difference.x) >= RAY_FAR * magnitude)) {
    return vec2f(select(-RAY_FAR, RAY_FAR, (difference.x > 0.0) == (direction.x > 0.0)), 0.0);
  }
  return rayDivide(difference, direction);
}

fn isRayIntervalOwner(peak: vec2f, begin: vec2f, end: vec2f,
                      includeBegin: bool, includeEnd: bool) -> bool {
  return (rayLess(begin, peak) || (includeBegin && all(peak == begin))) &&
    (rayLess(peak, end) || (includeEnd && all(peak == end)));
}

fn rayGridPlane(cell: i32, cellSize: f32) -> vec2f {
  return rayMultiply(vec2f(f32(cell), 0.0), vec2f(cellSize, 0.0));
}

struct RayInterval {
  begin: vec2f,
  end: vec2f,
  beginIncluded: bool,
  endIncluded: bool,
  valid: bool,
}

fn clipRayToBox(origin: mat3x2f, direction: mat3x2f, high: mat3x2f,
                begin: vec2f, end: vec2f) -> RayInterval {
  var interval = RayInterval(begin, end, true, true, true);
  for (var axis = 0u; axis < 3u; axis++) {
    if (abs(direction[axis].x) < 0x1p-126f) {
      if (rayLess(origin[axis], vec2f(0.0)) || !rayLess(origin[axis], high[axis])) {
        return RayInterval(vec2f(0.0), vec2f(0.0), false, false, false);
      }
    } else {
      let first = getRayPlaneTime(origin[axis], direction[axis], vec2f(0.0));
      let last = getRayPlaneTime(origin[axis], direction[axis], high[axis]);
      let reversed = rayLess(last, first);
      let near = select(first, last, reversed);
      let far = select(last, first, reversed);
      let nearIncluded = direction[axis].x > 0.0;
      if (rayLess(interval.begin, near)) {
        interval.begin = near;
        interval.beginIncluded = nearIncluded;
      } else if (all(interval.begin == near)) {
        interval.beginIncluded = interval.beginIncluded && nearIncluded;
      }
      if (rayLess(far, interval.end)) {
        interval.end = far;
        interval.endIncluded = !nearIncluded;
      } else if (all(interval.end == far)) {
        interval.endIncluded = interval.endIncluded && !nearIncluded;
      }
    }
  }
  interval.valid = rayLess(interval.begin, interval.end) ||
    (all(interval.begin == interval.end) && interval.beginIncluded && interval.endIncluded);
  return interval;
}
`,ge=`
fn readRayScenePositions(row: u32) -> vec3f { return vec3f(0.0); }
fn readRaySceneScales(row: u32) -> vec3f { return vec3f(0.0); }
fn readRaySceneRotations(row: u32) -> vec4f { return vec4f(1.0, 0.0, 0.0, 0.0); }
`;function _e(){return`
fn getRaySceneAddress(row: u32) -> u32 { return raySceneOffset + row * ${q}u; }
fn readRayScenePositions(row: u32) -> vec3f {
  let address = getRaySceneAddress(row);
  return bitcast<vec3f>(vec3u(rayScene[address], rayScene[address + 1u], rayScene[address + 2u]));
}
fn readRaySceneScales(row: u32) -> vec3f {
  let address = getRaySceneAddress(row) + 3u;
  return bitcast<vec3f>(vec3u(rayScene[address], rayScene[address + 1u], rayScene[address + 2u]));
}
fn readRaySceneRotations(row: u32) -> vec4f {
  let address = getRaySceneAddress(row) + 6u;
  return bitcast<vec4f>(vec4u(rayScene[address], rayScene[address + 1u], rayScene[address + 2u], rayScene[address + 3u]));
}
fn readRaySceneOpacity(row: u32) -> f32 {
  return bitcast<f32>(rayScene[getRaySceneAddress(row) + 10u]);
}
fn isRaySceneUnmasked(row: u32) -> bool {
  return rayScene[getRaySceneAddress(row) + 11u] != 0u;
}
`}function ve(e){return`
struct RayGaussian {
  peak: vec2f,
  m2: f32,
  metricLength: f32,
  eligible: bool,
  unresolved: bool,
  peakAtCentre: bool,
}

fn getRayGaussian(origin: vec3f, ratios: RayDirectionRatios, centre: vec3f, scale: vec3f,
                  rotation: vec4f, supportSigma: f32) -> RayGaussian {
  let outside = RayGaussian(vec2f(0.0), 0.0, 0.0, false, false, false);
  let unresolved = RayGaussian(vec2f(0.0), 0.0, 0.0, false, true, false);
  if (any(bitcast<vec3u>(scale) < vec3u(0x00800000u))) { return unresolved; }
  let delta = mat3x2f(
    raySplitSum(centre.x, -origin.x), raySplitSum(centre.y, -origin.y), raySplitSum(centre.z, -origin.z)
  );
  let dominantComponent = ratios.vector[ratios.dominantAxis];
  let anchor = rayRound(delta[ratios.dominantAxis].x / dominantComponent);
  if (!isSplatFinite(anchor)) { return unresolved; }
  // Remove the large along-ray component in the original direction ratios. The low
  // parts retain the actual local displacement even after a distant subtraction.
  let slope = ratios.slope;
  let anchorPair = vec2f(anchor, 0.0);
  let nearby = mat3x2f(
    rayAdd(delta[0], -rayMultiply(anchorPair, slope[0])),
    rayAdd(delta[1], -rayMultiply(anchorPair, slope[1])),
    rayAdd(delta[2], -rayMultiply(anchorPair, slope[2]))
  );
  var metricDirection = slope;
  var metricOffset = nearby;
  var metricSquared = ratios.magnitudeSquared;
  var exponent = 0;
  let spherical = all(scale == vec3f(scale.x));
  if (!spherical) {
    let axes = getSplatRotationMatrix(rotation);
    metricDirection = rayDivideVector(rayRotateVector(slope, axes), scale);
    metricOffset = rayDivideVector(rayRotateVector(nearby, axes), scale);
    let largest = getRayLargestComponent(vec3f(metricDirection[0].x, metricDirection[1].x, metricDirection[2].x));
    if (!isSplatFinite(largest) || largest < 0x1p-126f) { return unresolved; }
    // Keep the squared metric direction in a representable range.
    exponent = frexp(largest).exp - 1;
    metricDirection = mat3x2f(
      ldexp(metricDirection[0], vec2i(-exponent)), ldexp(metricDirection[1], vec2i(-exponent)),
      ldexp(metricDirection[2], vec2i(-exponent))
    );
    metricSquared = rayDot(metricDirection, metricDirection);
  }

  // Metric projection for t*. The spherical route is independent of scale.
  let projected = rayDivide(rayDot(metricDirection, metricOffset), metricSquared);
  let correction = ldexp(projected, vec2i(-exponent));
  let peak = rayMultiply(rayAdd(anchorPair, correction), ratios.magnitude);
  if (!isSplatFinite(peak.x)) { return unresolved; }
  // Use ||v x offset||² <= ||v||² sigma², with no rounded quotient in the predicate.
  let metricCross = rayCross(metricDirection, metricOffset);
  var perpendicular = metricCross;
  if (spherical) { perpendicular = rayDivideVector(metricCross, scale); }
  let residualSquared = rayDot(perpendicular, perpendicular);
  if (!isSplatFinite(residualSquared.x)) { return unresolved; }
  let support = vec2f(supportSigma, 0.0);
  let limit = rayMultiply(metricSquared, rayMultiply(support, support));
  var comparisonOutside = rayLess(limit, residualSquared);
  if (spherical && isSplatFinite(limit.x) && compareRayGeometry(residualSquared, limit) == 0) {
    // Close to the support surface, avoid division roundoff before a sphere's comparison.
    let radius = rayMultiply(vec2f(scale.x, 0.0), support);
    let sphereLimit = rayMultiply(metricSquared, rayMultiply(radius, radius));
    let unscaledSquared = rayDot(metricCross, metricCross);
    if (sphereLimit.x >= 0x1p-126f && isSplatFinite(sphereLimit.x) && isSplatFinite(unscaledSquared.x)) {
      comparisonOutside = rayLess(sphereLimit, unscaledSquared);
    }
  }
  if (isSplatFinite(limit.x) && comparisonOutside) { return outside; }
  if (limit.x == 0.0 && residualSquared.x == 0.0 &&
      (any(metricCross[0] != vec2f(0.0)) || any(metricCross[1] != vec2f(0.0)) ||
        any(metricCross[2] != vec2f(0.0)))) { return unresolved; }
  let m2 = max(0.0, rayDivide(residualSquared, metricSquared).x);
  var metricLength = 1.0 / scale.x;
  if (!spherical) {
    metricLength = ldexp(sqrt(metricSquared.x) / ratios.magnitude.x, exponent);
  }
  if (!isSplatFinite(m2)) { return unresolved; }
  // No projection is needed if the centre is exactly at the original-slope anchor.
  let peakAtCentre = all(nearby[0] == vec2f(0.0)) && all(nearby[1] == vec2f(0.0)) &&
    all(nearby[2] == vec2f(0.0));
  return RayGaussian(peak, m2, metricLength, true, false, peakAtCentre);
}

fn getRayComplement(alpha: f32) -> f32 {
  return rayComplement(alpha).x;
}

// The distance order of two spheres on an axial ray is the order of their centers
// along the ray. Resolve it without a projection when the general comparison ties.
fn compareRayResponsePeaks(peak: vec2f, otherPeak: vec2f, row: u32, otherRow: u32,
                           exactAxis: u32, axialDirection: f32) -> i32 {
  let order = compareRayGeometry(peak, otherPeak);
  if (order != 0 || exactAxis == 3u) { return order; }
  let scale = readRaySceneScales(row);
  let otherScale = readRaySceneScales(otherRow);
  if (any(scale != vec3f(scale.x)) || any(otherScale != vec3f(otherScale.x))) { return order; }
  let centre = readRayScenePositions(row)[exactAxis];
  let otherCentre = readRayScenePositions(otherRow)[exactAxis];
  if (centre == otherCentre) { return 0; }
  return select(-1, 1, (centre > otherCentre) == (axialDirection > 0.0));
}

${e?ye:``}
`}var ye=`
${v}

fn getRayDensityArgument(delta: f32, multiplier: f32) -> f32 {
  if (delta == 0.0) { return 0.0; }
  if (!isSplatFinite(delta)) { return select(-12.0, 12.0, delta > 0.0); }
  if (multiplier > 1.0 && abs(delta) > 12.0 / multiplier) {
    return select(-12.0, 12.0, delta > 0.0);
  }
  return clamp(delta * multiplier, -12.0, 12.0);
}

fn getRayDensity(tMin: f32, upperBound: vec2f, gaussian: RayGaussian, amplitude: f32) -> f32 {
  if (amplitude == 0.0) { return 0.0; }
  // Keep the erf multiplier normal for a very wide Gaussian. Rescale its coordinate
  // differences inversely. The original width still measures the integral in scene units.
  let shift: i32 = select(0, 16, gaussian.metricLength < 0x1p-125f);
  let multiplier: f32 = ldexp(gaussian.metricLength, shift) * 0.7071067811865476;
  let lower = getRayDensityArgument(ldexp(rayAdd(vec2f(tMin, 0.0), -gaussian.peak).x, -shift), multiplier);
  let upper = getRayDensityArgument(ldexp(rayAdd(upperBound, -gaussian.peak).x, -shift), multiplier);
  let width = rayAdd(upperBound, vec2f(-tMin, 0.0)).x;
  let middle = (lower + upper) * 0.5;
  // A midpoint expansion avoids subtracting nearly equal erfc values. The omitted term
  // is fourth order in the scaled width.
  if (isSplatFinite(width) && abs(middle) < 10.0) {
    let scaledWidth: f32 = ldexp(width, -shift) * multiplier;
    if (scaledWidth * (1.0 + abs(middle)) < 0.025) {
      let correction = (2.0 * middle * middle - 1.0) * scaledWidth * scaledWidth / 12.0;
      return (amplitude * exp(-middle * middle) * (1.0 + correction)) * width;
    }
  }
  var difference: f32;
  if (upper <= 0.0) {
    difference = erfcValue(-upper) - erfcValue(-lower);
  } else {
    difference = erfcValue(lower) - erfcValue(upper);
  }
  return ((amplitude * max(0.0, difference)) * 1.2533141373155003) / gaussian.metricLength;
}

fn cellContainsDensityRow(row: u32, firstPair: u32, lastPair: u32) -> bool {
  var low = firstPair;
  var high = lastPair;
  for (var search = 0u; search < ${oe}u; search++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    let candidate = sceneRows[sceneRowsOffset + middle];
    if (candidate == row) { return true; }
    if (candidate < row) { low = middle + 1u; }
    else { high = middle; }
  }
  return false;
}
`;function be(e){if(e.kind===`generated`)return e.generate;let t=`
let rayAddress = rayRecordsOffset + index * ${J}u;
origin = vec3f(rayRecords[rayAddress], rayRecords[rayAddress + 1u], rayRecords[rayAddress + 2u]);
let secondPoint = vec3f(rayRecords[rayAddress + 3u], rayRecords[rayAddress + 4u], rayRecords[rayAddress + 5u]);
`;return e.targets?`${t}
let endpointDelta = mat3x2f(raySplitSum(secondPoint.x, -origin.x),
  raySplitSum(secondPoint.y, -origin.y), raySplitSum(secondPoint.z, -origin.z));
direction = vec3f(endpointDelta[0].x, endpointDelta[1].x, endpointDelta[2].x);
directionResidual = vec3f(endpointDelta[0].y, endpointDelta[1].y, endpointDelta[2].y);
invalidRay = !isRayVectorFinite(secondPoint) || !isRayVectorFinite(direction);
zeroLength = !invalidRay && isRayDirectionZero(direction);
let directionScale = getRayLargestComponent(direction);
invalidRay = invalidRay || (!zeroLength && directionScale < 0x1p-126f);
`:`${t}
direction = secondPoint;
tMin = ${e.segments?`rayRecords[rayAddress + 6u]`:Q(e.tMin??le,Z.tMin)};
tMax = ${e.segments?`rayRecords[rayAddress + 7u]`:Q(e.tMax??ue,Z.tMax)};
`}function xe(e){let{rayGrid:t,dispatch:n,candidateOverflow:r,hasCandidates:i}=e,a=t.dimensions.join(`, `),o=i&&e.responses!==!1?`
    if (clipped.valid && gridPairCount > 0u) {
      let minimumAlpha = ${Q(e.minimumAlpha,Z.minimumAlpha)};
      ${Se(e,`clipped`,Ce(e,!1))}
    }`:``,s=i&&e.integrateDensity?`
    if (rayLess(vec2f(tMin, 0.0), rayUpper) && gridPairCount > 0u) {
      let densityClip = clipRayToBox(originInGrid, preciseDirection, gridSpanPrecise, vec2f(-RAY_FAR, 0.0), vec2f(RAY_FAR, 0.0));
      if (densityClip.valid) {
        var previousFirstPair = 0u;
        var previousLastPair = 0u;
        ${Se(e,`densityClip`,Ce(e,!0))}
      }
    }`:``;return`
rayRoundingMask = rayDetails[rayDetailsOffset + 7u];
var origin = vec3f(0.0);
var direction = vec3f(0.0);
var directionResidual = vec3f(0.0);
var tMin = 0.0;
var tMax = 0.0;
var invalidRay = false;
var zeroLength = false;
${be(n)}
invalidRay = invalidRay || !isRayVectorFinite(origin) || !isRayVectorFinite(direction) ||
  !isSplatFinite(tMin) || !isSplatFinite(tMax) || tMin > tMax ||
  (!zeroLength && isRayDirectionZero(direction));
var rayUpper = vec2f(tMax, 0.0);
var directionRatios = RayDirectionRatios(vec3f(0.0), rayLiftVector(vec3f(0.0)),
  vec2f(1.0, 0.0), vec2f(1.0, 0.0), 0u);
var preciseDirection = rayLiftVector(vec3f(0.0));
if (!invalidRay && !zeroLength) {
  directionRatios = getRayDirectionRatios(direction, directionResidual);
  ${n.kind===`views`&&n.targets?`
  let axis = directionRatios.dominantAxis;
  let endpointParameter = rayDivide(endpointDelta[axis], directionRatios.slope[axis]);
  rayUpper = rayMultiply(endpointParameter, directionRatios.magnitude);
  tMax = rayUpper.x;
  invalidRay = !isSplatFinite(tMax);`:``}
  let slope = directionRatios.slope;
  preciseDirection = mat3x2f(rayDivide(slope[0], directionRatios.magnitude),
    rayDivide(slope[1], directionRatios.magnitude), rayDivide(slope[2], directionRatios.magnitude));
  direction = directionRatios.vector / directionRatios.magnitude.x;
}

let gridOrigin = bitcast<vec3f>(vec3u(rayDetails[rayDetailsOffset], rayDetails[rayDetailsOffset + 1u], rayDetails[rayDetailsOffset + 2u]));
let cellSize = bitcast<f32>(rayDetails[rayDetailsOffset + 3u]);
let supportSigma = bitcast<f32>(rayDetails[rayDetailsOffset + 4u]);
let shape = vec3i(${a});
let gridSpan = vec3f(shape) * cellSize;
let gridHigh = fma(vec3f(shape), vec3f(cellSize), gridOrigin);
let gridValid: bool = isRayVectorFinite(gridOrigin) && isRayVectorFinite(gridHigh) &&
  isRayVectorFinite(gridSpan) && all(gridSpan > vec3f(0.0)) &&
  isSplatFinite(cellSize) && cellSize >= 0x1p-126f &&
  isSplatFinite(supportSigma) && supportSigma > 0.0;
var truncated: bool = rayDetails[rayDetailsOffset + 5u] != 0u || !gridValid;
var missedGrid = false;
var remainingTransparency = vec2f(1.0, 0.0);
var segmentTransparency = vec2f(1.0, 0.0);
var segmentHasResponse = false;
${i&&e.responses!==!1&&e.walk===`ordered`?`let transparencyFloor = rayMultiply(RAY_FLOOR_FACTOR, RAY_FLOOR_FACTOR);`:``}
var densityIntegral = 0.0;
var contributionCount = 0u;
var stop = false;
var ceasedVisits = false;
${e.initialize??``}
let rayAxis = directionRatios.dominantAxis;
let axialDirection = direction[rayAxis];
let axialComponents = vec3u(0u, 1u, 2u) == vec3u(rayAxis);
let exactAxis = select(3u, rayAxis, abs(axialDirection) == 1.0 &&
  all(select(direction == vec3f(0.0), vec3<bool>(true), axialComponents)));
if (!invalidRay && !zeroLength && gridValid) {
  let originInGrid = mat3x2f(raySplitSum(origin.x, -gridOrigin.x),
    raySplitSum(origin.y, -gridOrigin.y), raySplitSum(origin.z, -gridOrigin.z));
  let gridSpanPrecise = mat3x2f(rayGridPlane(shape.x, cellSize), rayGridPlane(shape.y, cellSize),
    rayGridPlane(shape.z, cellSize));
  let clipped = clipRayToBox(originInGrid, preciseDirection, gridSpanPrecise, vec2f(tMin, 0.0), rayUpper);
  missedGrid = !clipped.valid;
  ${i?`let gridPairCount = min(rayDetails[rayDetailsOffset + 6u], ${t.sceneRows.length}u);`:``}
  ${o}
  ${s}
}
${r?`if (truncated && atomicLoad(&rayOverflow[rayOverflowOffset]) == 0u) { atomicOr(&rayOverflow[rayOverflowOffset], 1u); }`:``}
let transmittance = remainingTransparency.x;
let opacity = rayOpacity(remainingTransparency);
let segmentTransmittance = segmentTransparency.x;
let segmentOpacity = ${e.includeSegmentOpacity?`rayOpacity(segmentTransparency)`:`0.0`};
${e.finish}
`}function Se(e,t,n){let{rayGrid:r,maximumRayCells:i}=e,a=r.dimensions[0]+r.dimensions[1]+r.dimensions[2];return`
// Use both words of the entry time before flooring. Its rounded word alone can
// place the initial point several cells away when a distant ray meets a fine grid.
let startPoint = vec3f(
  rayAdd(originInGrid[0], rayMultiply(${t}.begin, preciseDirection[0])).x,
  rayAdd(originInGrid[1], rayMultiply(${t}.begin, preciseDirection[1])).x,
  rayAdd(originInGrid[2], rayMultiply(${t}.begin, preciseDirection[2])).x
);
let gridCoordinate = clamp(startPoint / cellSize, vec3f(0.0), vec3f(shape));
var cell = clamp(vec3i(floor(gridCoordinate)), vec3i(0), shape - vec3i(1));
let step: vec3i = vec3i(select(vec3f(0.0), sign(direction), abs(direction) >= vec3f(0x1p-126f)));
// Correct a rounded initial floor by comparing against both neighbouring planes.
for (var axis = 0u; axis < 3u; axis++) {
  let lower = rayGridPlane(cell[axis], cellSize);
  let upper = rayGridPlane(cell[axis] + 1, cellSize);
  if (abs(direction[axis]) < 0x1p-126f) {
    if (cell[axis] > 0 && rayLess(originInGrid[axis], lower)) { cell[axis]--; }
    else if (cell[axis] + 1 < shape[axis] && !rayLess(originInGrid[axis], upper)) { cell[axis]++; }
  } else {
    let lowerTime = getRayPlaneTime(originInGrid[axis], preciseDirection[axis], lower);
    let upperTime = getRayPlaneTime(originInGrid[axis], preciseDirection[axis], upper);
    if (cell[axis] > 0 && !all(lowerTime == ${t}.begin) &&
        rayLess(${t}.begin, lowerTime) == (step[axis] > 0)) { cell[axis]--; }
    else if (cell[axis] + 1 < shape[axis] && (all(upperTime == ${t}.begin) ||
        rayLess(upperTime, ${t}.begin) == (step[axis] > 0))) { cell[axis]++; }
  }
}
var cellBegin = ${t}.begin;
var ownsBegin = ${t}.beginIncluded;
var visitedCells = 0u;
for (var gridStep = 0u; gridStep < ${a}u; gridStep++) {
  let farTime = vec2f(RAY_FAR, 0.0);
  var planeTimes = mat3x2f(farTime, farTime, farTime);
  for (var axis = 0u; axis < 3u; axis++) {
    if (abs(direction[axis]) >= 0x1p-126f) {
      let planeIndex = cell[axis] + select(0, 1, step[axis] > 0);
      let plane = rayGridPlane(planeIndex, cellSize);
      planeTimes[axis] = getRayPlaneTime(originInGrid[axis], preciseDirection[axis], plane);
    }
  }
  var crossing = planeTimes[0];
  if (rayLess(planeTimes[1], crossing)) { crossing = planeTimes[1]; }
  if (rayLess(planeTimes[2], crossing)) { crossing = planeTimes[2]; }
  let crosses = !rayLess(${t}.end, crossing);
  let cellEnd = select(${t}.end, select(crossing, cellBegin, rayLess(crossing, cellBegin)), crosses);
  let crossesAxis = vec3<bool>(all(planeTimes[0] == crossing),
    all(planeTimes[1] == crossing), all(planeTimes[2] == crossing));
  let nextCell: vec3i = cell + select(vec3i(0), step, select(vec3<bool>(false), crossesAxis, crosses));
  let boundaryOwner = max(cell, nextCell);
  let boundaryInGrid = all(boundaryOwner < shape);
  let ownerIsCurrent = all(boundaryOwner == cell);
  let ownerIsNext = all(boundaryOwner == nextCell);
  let done = !rayLess(crossing, ${t}.end) || any(nextCell < vec3i(0)) || any(nextCell >= shape);
  let endIncluded = ${t}.endIncluded || !all(cellEnd == ${t}.end);
  let visitBoundary = crosses && boundaryInGrid && endIncluded && !ownerIsCurrent && (done || !ownerIsNext);
  for (var intervalIndex = 0u; intervalIndex < 2u; intervalIndex++) {
    let pointOnly = intervalIndex == 1u;
    if (pointOnly && !visitBoundary) { break; }
    let intervalCell = select(cell, boundaryOwner, pointOnly);
    let intervalBegin = select(cellBegin, cellEnd, pointOnly);
    let intervalEnd = cellEnd;
    let includeBegin = ownsBegin || pointOnly;
    let includeEnd = endIncluded && (!crosses || ownerIsCurrent || pointOnly);
    if (all(intervalBegin == intervalEnd) && !(includeBegin && includeEnd)) { continue; }
    if (visitedCells >= ${i}u) { truncated = true; break; }
    visitedCells++;
    ${n}
  }
  if (done) { break; }
  if (visitedCells >= ${i}u || gridStep + 1u == ${a}u) {
    truncated = true;
    break;
  }
  cell = nextCell;
  cellBegin = cellEnd;
  ownsBegin = ownerIsNext;
}
`}function Ce(e,t){let{rayGrid:n,maximumCellSplats:r,maximumCellResponses:i,rowCount:a,dispatch:o}=e,s=o.kind===`views`&&o.targets?`
    let originCoordinate = origin[rayAxis];
    let targetCoordinate = secondPoint[rayAxis];
    if (centre[rayAxis] < min(originCoordinate, targetCoordinate) ||
        centre[rayAxis] > max(originCoordinate, targetCoordinate)) { continue; }`:`
    let exactPeak = raySplitSum(centre[rayAxis], -origin[rayAxis]) * axialDirection;
    if (rayLess(exactPeak, rayLower) || rayLess(rayUpper, exactPeak)) { continue; }`,c=!t&&e.walk===`ordered`,l=!c||e.includeSegmentTransmittance||e.includeSegmentOpacity,u=e.visit??``;return`
let cellIndex = u32(intervalCell.x) + ${n.dimensions[0]}u *
  (u32(intervalCell.y) + ${n.dimensions[1]}u * u32(intervalCell.z));
let firstPair = rayOffsets[rayOffsetsOffset + cellIndex];
let lastPair = rayOffsets[rayOffsetsOffset + cellIndex + 1u];
if (lastPair < firstPair || lastPair > gridPairCount) {
  truncated = true;
  ${t?`previousFirstPair = 0u; previousLastPair = 0u;`:``}
  continue;
}
let listed = lastPair - firstPair;
truncated = truncated || listed > ${r}u;
${c?`
var sortedRows: array<u32, ${i}>;
var sortedData: array<vec4f, ${i}>;
var keptResponses = 0u;
var responseCount = 0u;`:``}
var previousRow = 0u;
var hasPreviousRow = false;
${t?`var sortedCell = true;`:``}
for (var candidate = 0u; candidate < ${r}u; candidate++) {
  if (candidate >= listed) { break; }
  let row = sceneRows[sceneRowsOffset + firstPair + candidate];
  if (row >= ${a}u || (hasPreviousRow && row <= previousRow)) {
    truncated = true;
    ${t?`sortedCell = false;`:``}
    continue;
  }
  previousRow = row;
  hasPreviousRow = true;
  ${t?`if (cellContainsDensityRow(row, previousFirstPair, previousLastPair)) { continue; }`:``}
  if (!isRaySceneUnmasked(row)) { continue; }
  let centre = readRayScenePositions(row);
  let scale = readRaySceneScales(row);
  let rotation = readRaySceneRotations(row);
  let rowOpacity = readRaySceneOpacity(row);
  if (!isSplatRowValid(centre, scale, rotation, rowOpacity)) { continue; }
  let gaussian = getRayGaussian(origin, directionRatios, centre, scale, rotation, supportSigma);
  truncated = truncated || gaussian.unresolved;
  if (!gaussian.eligible) { continue; }
  let amplitude = select(rowOpacity * exp(-0.5 * gaussian.m2), rowOpacity, gaussian.m2 == 0.0);
  ${t?`if (amplitude > 0.0) {
    if (!isSplatFinite(gaussian.metricLength) || gaussian.metricLength < 0x1p-126f) {
      truncated = true;
    } else {
      let integral = getRayDensity(tMin, rayUpper, gaussian, amplitude);
      let total = densityIntegral + integral;
      if (isSplatFinite(total)) { densityIntegral = total; } else { truncated = true; }
    }
  }`:`
  let peak = gaussian.peak;
  let t = peak.x;
  let rayLower = vec2f(tMin, 0.0);
  let lowerOrder = compareRayGeometry(peak, rayLower);
  let upperOrder = compareRayGeometry(peak, rayUpper);
  if (lowerOrder < 0 || upperOrder > 0) { continue; }
  let sphereOnAxis = exactAxis < 3u && all(scale == vec3f(scale.x));
  if (sphereOnAxis && (lowerOrder == 0 || upperOrder == 0)) {
    ${s}
  }
  if (gaussian.peakAtCentre &&
      ((!clipped.beginIncluded && compareRayGeometry(peak, clipped.begin) == 0) ||
       (!clipped.endIncluded && compareRayGeometry(peak, clipped.end) == 0))) {
    // The original centre is the response coordinate. Comparing it directly avoids
    // rounding a collinear peak and its open slab crossing through different paths.
    if (!rayLess(raySplitSum(centre.x, -gridOrigin.x), gridSpanPrecise[0]) ||
        !rayLess(raySplitSum(centre.y, -gridOrigin.y), gridSpanPrecise[1]) ||
        !rayLess(raySplitSum(centre.z, -gridOrigin.z), gridSpanPrecise[2])) { continue; }
  }
  // Clipping to user endpoints still allows for projection roundoff on general rays.
  var ownershipPeak = peak;
  if (rayLess(peak, rayLower)) { ownershipPeak = rayLower; }
  if (rayLess(rayUpper, peak)) { ownershipPeak = rayUpper; }
  if (!isRayIntervalOwner(ownershipPeak, intervalBegin, intervalEnd, includeBegin, includeEnd)) { continue; }
  let m2 = gaussian.m2;
  let alpha = min(${S}, amplitude);
  if (!(alpha >= minimumAlpha)${e.includeZeroAlphaResponses?``:` || alpha <= 0.0`}) { continue; }
  // For an axial ray and a sphere, positive metric distance proves strict falloff.
  // A rounded alpha can conceal that falloff when the cutoff equals the row opacity.
  if (sphereOnAxis && m2 > 0.0 && minimumAlpha > 0.0 &&
      minimumAlpha < f32(${S}) && rowOpacity == minimumAlpha &&
      alpha == minimumAlpha) { continue; }
  ${l?`segmentTransparency = rayMultiply(segmentTransparency, rayComplement(alpha));
  segmentHasResponse = segmentHasResponse || alpha > 0.0;`:``}
  ${c?we(i):`
  if (!ceasedVisits) {
    let responsePeak = peak;
    let transmittance = 1.0;
    let weight = alpha;
    let preciseWeight = select(vec2f(weight, 0.0), RAY_CAPPED_ALPHA, alpha == f32(${S}));
    let transparencyAfterResponse = rayMultiply(remainingTransparency, rayComplement(alpha));
    let opacityAfterResponse = rayOpacity(transparencyAfterResponse);
    ${u}
    remainingTransparency = transparencyAfterResponse;
    contributionCount++;
    ceasedVisits = stop;
  }`}`}
}
${t?`previousFirstPair = firstPair;
previousLastPair = select(firstPair, lastPair, sortedCell);`:``}
${c?`
truncated = truncated || responseCount > ${i}u;
for (var response = 0u; response < ${i}u; response++) {
  if (response >= keptResponses || ceasedVisits) { break; }
  let row = sortedRows[response];
  let sample = sortedData[response];
  let responsePeak = sample.xy;
  let t = responsePeak.x;
  let alpha = sample.z;
  let m2 = sample.w;
  let transmittance = remainingTransparency.x;
  let complement = rayComplement(alpha);
  let alphaWords = select(rayAdd(vec2f(1.0, 0.0), -complement), RAY_CAPPED_ALPHA,
    alpha == f32(${S}));
  let preciseWeight = rayMultiply(remainingTransparency, alphaWords);
  let weight = preciseWeight.x;
  let transparencyAfterResponse = rayMultiply(remainingTransparency, complement);
  let opacityAfterResponse = rayOpacity(transparencyAfterResponse);
  ${u}
  remainingTransparency = transparencyAfterResponse;
  contributionCount++;
  ceasedVisits = stop || rayLess(remainingTransparency, transparencyFloor);
}`:``}
`}function we(e){return`
  responseCount++;
  if (ceasedVisits) { continue; }
  var insertion = keptResponses;
  if (insertion == ${e}u) {
    let last = insertion - 1u;
    let ordering = compareRayResponsePeaks(peak, sortedData[last].xy, row, sortedRows[last], exactAxis, axialDirection);
    if (ordering > 0 || (ordering == 0 && row >= sortedRows[last])) { continue; }
    insertion = last;
  }
  for (var shift = 0u; shift < ${e}u; shift++) {
    if (insertion == 0u) { break; }
    let previous = insertion - 1u;
    let ordering = compareRayResponsePeaks(peak, sortedData[previous].xy, row, sortedRows[previous], exactAxis, axialDirection);
    if (ordering > 0 || (ordering == 0 && row >= sortedRows[previous])) { break; }
    sortedData[insertion] = sortedData[previous];
    sortedRows[insertion] = sortedRows[previous];
    insertion = previous;
  }
  sortedData[insertion] = vec4f(peak, alpha, m2);
  sortedRows[insertion] = row;
  keptResponses = min(keptResponses + 1u, ${e}u);
`}export{pe as a,z as c,me as i,ie as n,W as o,ae as r,G as s,re as t};