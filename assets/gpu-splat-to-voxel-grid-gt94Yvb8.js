import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{c as n,d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{l as a,r as o,s,u as c}from"./fixed-point-accumulator-UHrsJ1AF.js";import{a as l,i as u,s as d}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as f,D as p,N as m,_ as h,j as g,v as _,w as v,x as y}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as b}from"./splat-limits-CvlJG0xx.js";import{i as x,n as S,o as C,r as w,t as T}from"./splat-scene-BBLMb_cA.js";import{r as E}from"./splat-voxel-grid-BAR_1WPC.js";import{t as D}from"./scaled-quotient-wgsl-UDyhQag6.js";import{d as O,s as k}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as A,t as j}from"./splat-density-wgsl-rKD1kaGt.js";function M(e){return(Number(!!e.density)+Number(!!e.occupancy))*3+Number(!!e.count)}var N=`GPUSplatToVoxelGrid`,P=`
${A}
${C}
fn isVoxelAxisCoincident(centre: f32, cellSize: f32, origin: f32, position: f32) -> bool {
  let step = getFrameProduct(centre, cellSize);
  let base = getFrameProduct(origin, 1.0);
  let negativePosition = getFrameProduct(position, -1.0);
  let zero = FRAME_DYADIC_ZERO;
  // Sum the two largest terms first. If they cancel, a much smaller third term cannot be lost
  // during alignment. If they leave a residual, equality still requires matching exponents.
  if (step.exponent <= min(base.exponent, negativePosition.exponent)) {
    let difference = sumFrameTerms(base, negativePosition, zero, zero, zero);
    return sumFrameTerms(difference, step, zero, zero, zero).words.x == 0u;
  }
  if (base.exponent <= min(step.exponent, negativePosition.exponent)) {
    let difference = sumFrameTerms(step, negativePosition, zero, zero, zero);
    return sumFrameTerms(difference, base, zero, zero, zero).words.x == 0u;
  }
  let partial = sumFrameTerms(step, base, zero, zero, zero);
  return sumFrameTerms(partial, negativePosition, zero, zero, zero).words.x == 0u;
}
fn isVoxelCentreCoincident(index: vec3f, cellSize: f32, origin: vec3f, position: vec3f) -> bool {
  let centre = index + vec3f(0.5);
  return isVoxelAxisCoincident(centre.x, cellSize, origin.x, position.x) &&
    isVoxelAxisCoincident(centre.y, cellSize, origin.y, position.y) &&
    isVoxelAxisCoincident(centre.z, cellSize, origin.z, position.z);
}
`,F=`
const DISPLACEMENT_SCALE: f32 = 0.0000152587890625; // 2^-16
fn isVoxelVectorFinite(value: vec3f) -> bool {
  return isSplatFinite(value.x) && isSplatFinite(value.y) && isSplatFinite(value.z);
}
fn getVoxelCellCoordinate(position: f32, origin: f32, cellSize: f32) -> f32 {
  // Halve before subtracting if the finite inputs have a nonfinite difference.
  let difference = position - origin;
  if (isSplatFinite(difference)) {
    return getScaledQuotient(difference, cellSize, 1.0, 0);
  }
  return getScaledQuotient(position * 0.5 - origin * 0.5, cellSize, 1.0, 1);
}
struct VoxelAxisSpread {
  largest: f32,
  normalizedLength: f32,
}
fn getVoxelAxisSpread(axis: vec3f, scale: vec3f) -> VoxelAxisSpread {
  let weighted = min(abs(axis), vec3f(1.0)) * scale;
  let largest = max(weighted.x, max(weighted.y, weighted.z));
  if (!(largest > 0.0)) { return VoxelAxisSpread(0.0, 1.0); }
  let normalizedLength = length(vec3f(getScaledQuotient(weighted.x, largest, 1.0, 0),
    getScaledQuotient(weighted.y, largest, 1.0, 0), getScaledQuotient(weighted.z, largest, 1.0, 0)));
  return VoxelAxisSpread(largest, normalizedLength);
}
fn getVoxelRadius(spread: VoxelAxisSpread, cellSize: f32, inverseSupport: f32) -> f32 {
  let scaleParts = frexp(spread.largest);
  return getScaledQuotient(spread.normalizedLength * scaleParts.fract, cellSize, inverseSupport, scaleParts.exp);
}
struct VoxelDisplacement {
  offset: vec3f,
  power: i32,
}
fn getVoxelDisplacement(index: vec3f, cellSize: f32, anchor: vec3f, remainder: vec3f,
    scaledAnchor: vec3f) -> VoxelDisplacement {
  let centre = index + vec3f(0.5);
  let offset = fma(centre, vec3f(cellSize), anchor) + remainder;
  // Keep the affine (at most 8192 cell steps) and the rotation dot products finite
  // when a large scene displacement overflows. Restore the scale in the quotient.
  if (!isVoxelVectorFinite(offset) || any(abs(offset) > vec3f(0x1p126f))) {
    let scaledOffset = fma(centre, vec3f(cellSize * DISPLACEMENT_SCALE), scaledAnchor) +
      remainder * DISPLACEMENT_SCALE;
    return VoxelDisplacement(scaledOffset, 16);
  }
  return VoxelDisplacement(offset, 0);
}
fn voxelAxisContains(offset: f32, power: i32, spread: VoxelAxisSpread, supportSquared: f32) -> bool {
  if (offset == 0.0) { return true; }
  if (!isSplatFinite(offset) || !(spread.largest > 0.0)) { return false; }
  let normalized = getScaledQuotient(offset, spread.largest, spread.normalizedLength, power);
  let squared = normalized * normalized;
  return isSplatFinite(squared) && squared <= supportSquared;
}
fn getVoxelAxesMembership(displacement: VoxelDisplacement, xSpread: VoxelAxisSpread,
    ySpread: VoxelAxisSpread, zSpread: VoxelAxisSpread, supportSquared: f32) -> vec3<bool> {
  return vec3<bool>(
    voxelAxisContains(displacement.offset.x, displacement.power, xSpread, supportSquared),
    voxelAxisContains(displacement.offset.y, displacement.power, ySpread, supportSquared),
    voxelAxisContains(displacement.offset.z, displacement.power, zSpread, supportSquared)
  );
}
fn isVoxelAxisAligned(axis: vec3f) -> bool {
  let magnitude = abs(axis);
  return all(magnitude == select(vec3f(0.0), vec3f(1.0), magnitude > vec3f(0.0))) &&
    dot(magnitude, magnitude) == 1.0;
}
fn getVoxelLogDepth(alpha: f32) -> f32 {
  // The first eight terms of -log1p(-alpha) avoid cancellation in 1 - alpha.
  // For alpha <= 1/8 the tail is at most alpha^9 / (9 * (1 - alpha)).
  if (alpha <= 0.125) {
    let high = 0.2 + alpha * (1.0 / 6.0 + alpha * (1.0 / 7.0 + alpha * 0.125));
    let low = 0.5 + alpha * (1.0 / 3.0 + alpha * (0.25 + alpha * high));
    return alpha * (1.0 + alpha * low);
  }
  return -log(1.0 - alpha);
}
`,I=`
fn getVoxelOccupancy(logDepth: f32) -> f32 {
  // Avoid cancellation in 1 - exp(-logDepth) for very small optical depths.
  if (logDepth < 0.000244140625) { return logDepth - 0.5 * logDepth * logDepth; }
  return 1.0 - exp(-logDepth);
}
`;function L(e,t){let{id:n,cellCount:i,scene:a,output:c,dimensions:l,initialValues:u}=t,[f,p,m]=l,h=M(c),g=c.density?i:0,_=(h-1)*i,v=r(e,`${n}-sums`,`uint32`,i*h),y=r(e,`${n}-diagnostics`,`uint32`,3),{parameters:S,nodes:C}=d(e,`${n}-initial-parameters`,t.parameters??u);if(C.push(k(e,{id:`${n}-clear`,operation:N,bindings:[O(`sums`,v,`read_write`),O(`diagnostics`,y,`read_write`),O(`parameters`,S)],invocationCount:v.length,declarations:x,body:`
        sums[sumsOffset + index] = 0u;
        if (index == 0u) {
          diagnostics[diagnosticsOffset] = 0u;
          diagnostics[diagnosticsOffset + 1u] = 0u;
          let cellSize = parameters[parametersOffset + 3u];
          let supportWord = bitcast<u32>(parameters[parametersOffset + 4u]);
          let minimumAlphaWord = bitcast<u32>(parameters[parametersOffset + 5u]);
          // Support in [2^-63, 2^64) has a finite, normal float32 square.
          let valid: bool = isSplatFinite(parameters[parametersOffset]) &&
            isSplatFinite(parameters[parametersOffset + 1u]) &&
            isSplatFinite(parameters[parametersOffset + 2u]) &&
            bitcast<u32>(cellSize) >= 0x00800000u && bitcast<u32>(cellSize) < 0x7f800000u &&
            supportWord >= 0x20000000u && supportWord < 0x5f800000u &&
            (minimumAlphaWord <= 0x3f800000u || minimumAlphaWord == 0x80000000u);
          diagnostics[diagnosticsOffset + 2u] = select(0u, 1u, valid);
        }`})),a.positions.length>0){let r=c.density?`addFixedPointToSums(cellIndex, quantizeFixedPoint(term, DENSITY_UNIT_EXPONENT));`:``,i=c.occupancy?`let alpha = min(${b}, term);
        addFixedPointToSums(cellIndex + ${g}u, quantizeFixedPoint(getVoxelLogDepth(alpha), OCCUPANCY_UNIT_EXPONENT));`:``,l=c.count?`let opacityWord = bitcast<u32>(opacity);
              let coincident = (minimumAlphaWord & 0x7fffffffu) != 0u && opacityWord == minimumAlphaWord &&
                isVoxelCentreCoincident(voxelIndex, cellSize, origin, position);
              if (getSplatDensitySupports(distanceSquared, opacityWord, minimumAlphaWord, coincident)) {
                atomicAdd(&sums[sumsOffset + cellIndex + ${_}u], 1u);
              }`:``;C.push(k(e,{id:`${n}-scatter`,operation:N,bindings:[O(`positions`,a.positions),O(`scales`,a.scales),O(`rotations`,a.rotations),O(`opacities`,a.opacities),...a.mask?[O(`mask`,a.mask)]:[],O(`parameters`,S),O(`sums`,v,`atomic`),O(`diagnostics`,y,`atomic`)],invocationCount:a.positions.length,declarations:`
        override GRID_COLUMNS: u32;
        override GRID_ROWS: u32;
        override GRID_LAYERS: u32;
        override MAXIMUM_REACH_CELLS: u32;
        ${c.density?`override DENSITY_UNIT_EXPONENT: i32;`:``}
        ${c.occupancy?`override OCCUPANCY_UNIT_EXPONENT: i32;`:``}
        ${x}
        ${j}
        ${c.count?P:``}
        ${D}
        ${o}
        ${s(`sums`)}
        ${F}`,constants:{GRID_COLUMNS:f,GRID_ROWS:p,GRID_LAYERS:m,MAXIMUM_REACH_CELLS:t.maximumReachCells,...c.density?{DENSITY_UNIT_EXPONENT:t.densityUnitExponent}:{},...c.occupancy?{OCCUPANCY_UNIT_EXPONENT:t.occupancyUnitExponent}:{}},body:`
        ${a.mask?`if (mask[maskOffset + index] == 0u) { return; }`:``}
        let positionAddress = positionsOffset + index * 3u;
        let scaleAddress = scalesOffset + index * 3u;
        let position = vec3f(positions[positionAddress], positions[positionAddress + 1u],
          positions[positionAddress + 2u]);
        let scale = vec3f(scales[scaleAddress], scales[scaleAddress + 1u], scales[scaleAddress + 2u]);
        let rotationAddress = rotationsOffset + index * 4u;
        let rotation = vec4f(rotations[rotationAddress], rotations[rotationAddress + 1u],
          rotations[rotationAddress + 2u], rotations[rotationAddress + 3u]);
        let opacity = opacities[opacitiesOffset + index];
        if (!isSplatRowValid(position, scale, rotation, opacity)) {
          atomicAdd(&diagnostics[diagnosticsOffset], 1u);
          return;
        }
        if (atomicLoad(&diagnostics[diagnosticsOffset + 2u]) == 0u) { return; }

        let origin = vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
          parameters[parametersOffset + 2u]);
        let cellSize = parameters[parametersOffset + 3u];
        let supportSigma = parameters[parametersOffset + 4u];
        let minimumAlphaWord = bitcast<u32>(parameters[parametersOffset + 5u]);

        let gridCentre = vec3f(getVoxelCellCoordinate(position.x, origin.x, cellSize),
          getVoxelCellCoordinate(position.y, origin.y, cellSize),
          getVoxelCellCoordinate(position.z, origin.z, cellSize)) - vec3f(0.5);
        if (!isVoxelVectorFinite(gridCentre)) {
          // Float32 could not localize the centre. Treat the footprint as unresolved.
          atomicAdd(&diagnostics[diagnosticsOffset + 1u], 1u);
          return;
        }
        let axes = getSplatRotationMatrix(rotation);
        let sceneAxes = transpose(axes);
        let axisAligned = isVoxelAxisAligned(axes[0]) && isVoxelAxisAligned(axes[1]) &&
          isVoxelAxisAligned(axes[2]);
        let inverseSupport = 1.0 / supportSigma;
        let xSpread = getVoxelAxisSpread(sceneAxes[0], scale);
        let ySpread = getVoxelAxisSpread(sceneAxes[1], scale);
        let zSpread = getVoxelAxisSpread(sceneAxes[2], scale);
        let radius = vec3f(getVoxelRadius(xSpread, cellSize, inverseSupport),
          getVoxelRadius(ySpread, cellSize, inverseSupport),
          getVoxelRadius(zSpread, cellSize, inverseSupport));
        let last = vec3f(f32(GRID_COLUMNS - 1u), f32(GRID_ROWS - 1u), f32(GRID_LAYERS - 1u));
        // An overflowing radius is conservative over the whole axis. Round outward
        // before converting the other intervals to candidate centres.
        let finiteRadius = vec3<bool>(isSplatFinite(radius.x), isSplatFinite(radius.y),
          isSplatFinite(radius.z));
        let finiteExtent = select(vec3f(0.0), radius, finiteRadius);
        let padding = max(max(abs(gridCentre), finiteExtent), vec3f(1.0)) * 0.000000476837158203125;
        let firstCandidate = select(vec3f(0.0),
          max(ceil((gridCentre - finiteExtent) - padding), vec3f(0.0)), finiteRadius);
        let lastCandidate = select(last, min(floor((gridCentre + finiteExtent) + padding), last),
          finiteRadius);
        if (any(firstCandidate > lastCandidate)) { return; }

        let reach = vec3f(f32(MAXIMUM_REACH_CELLS));
        let reachFirst = ceil(gridCentre - reach);
        let reachLast = floor(gridCentre + reach);
        let clippedFirst = max(firstCandidate, reachFirst);
        let clippedLast = min(lastCandidate, reachLast);
        // Evaluate (cell * cellSize + origin - position) in scene units. Subtract
        // comparable same-sign coordinates first (Sterbenz). Otherwise combine the
        // positive cell step with the larger coordinate before adding the smaller one.
        let sameSign = (origin < vec3f(0.0)) == (position < vec3f(0.0));
        let originFirst = select(abs(origin) >= abs(position),
          abs(origin) * 0.5 > abs(position), sameSign);
        let positionFirst = select(abs(position) > abs(origin),
          abs(position) * 0.5 > abs(origin), sameSign);
        let anchor = select(select(origin - position, origin, originFirst), -position, positionFirst);
        let remainder = select(select(vec3f(0.0), -position, originFirst), origin, positionFirst);
        let scaledOrigin = origin * DISPLACEMENT_SCALE;
        let scaledPosition = position * DISPLACEMENT_SCALE;
        let scaledAnchor = select(select(scaledOrigin - scaledPosition,
          scaledOrigin, originFirst), -scaledPosition, positionFirst);
        let supportSquared = supportSigma * supportSigma;
        let hasLeftCandidates = firstCandidate < reachFirst;
        let hasRightCandidates = lastCandidate > reachLast;
        if (any(hasLeftCandidates) || any(hasRightCandidates)) {
          // Only a signed permutation makes the projected-axis test agree with the
          // scatter's inverse transform at inclusive edges. For other matrices keep
          // the padded bound conservative: a rounded rotation can accept an omitted centre.
          if (!axisAligned) {
            atomicAdd(&diagnostics[diagnosticsOffset + 1u], 1u);
          } else {
            // Refine padding-only candidates in scene units for axis-aligned footprints.
            let belowCentre = clamp(floor(gridCentre), firstCandidate, lastCandidate);
            let aboveCentre = clamp(ceil(gridCentre), firstCandidate, lastCandidate);
            let belowMembership = getVoxelAxesMembership(
              getVoxelDisplacement(belowCentre, cellSize, anchor, remainder, scaledAnchor),
              xSpread, ySpread, zSpread, supportSquared);
            let aboveMembership = getVoxelAxesMembership(
              getVoxelDisplacement(aboveCentre, cellSize, anchor, remainder, scaledAnchor),
              xSpread, ySpread, zSpread, supportSquared);
            if (all(select(aboveMembership, vec3<bool>(true), belowMembership))) {
              let left = clamp(reachFirst - vec3f(1.0), firstCandidate, lastCandidate);
              let right = clamp(reachLast + vec3f(1.0), firstCandidate, lastCandidate);
              let leftMembership = getVoxelAxesMembership(
                getVoxelDisplacement(left, cellSize, anchor, remainder, scaledAnchor),
                xSpread, ySpread, zSpread, supportSquared);
              let rightMembership = getVoxelAxesMembership(
                getVoxelDisplacement(right, cellSize, anchor, remainder, scaledAnchor),
                xSpread, ySpread, zSpread, supportSquared);
              let losesLeft = any(select(vec3<bool>(false), leftMembership, hasLeftCandidates));
              let losesRight = any(select(vec3<bool>(false), rightMembership, hasRightCandidates));
              if (losesLeft || losesRight) { atomicAdd(&diagnostics[diagnosticsOffset + 1u], 1u); }
            }
          }
        }
        if (any(clippedFirst > clippedLast)) { return; }
        // Both clipped endpoints are now inside the grid and span at most 2 * reach + 1.
        let first = vec3u(clippedFirst);
        let finalCell = vec3u(clippedLast);
        let narrowest = min(min(scale.x, scale.y), scale.z);
        // Leave headroom for separate affine terms and both quaternion products in the thin path,
        // including the largest encoded quaternion after the helper's capped power-of-two scale.
        let canCompensate: bool = !axisAligned && cellSize <= 0x1p90f &&
          all(max(abs(origin), abs(position)) <= vec3f(0x1p103f));
        for (var layer = first.z; layer <= finalCell.z; layer++) {
          for (var row = first.y; row <= finalCell.y; row++) {
            for (var column = first.x; column <= finalCell.x; column++) {
              let voxelIndex = vec3f(f32(column), f32(row), f32(layer));
              let displacement = getVoxelDisplacement(voxelIndex, cellSize, anchor, remainder, scaledAnchor);
              var local = sceneAxes * displacement.offset;
              let extent = max(max(abs(displacement.offset.x), abs(displacement.offset.y)),
                abs(displacement.offset.z));
              if (canCompensate && displacement.power == 0 && extent * 0x1p-12f > narrowest) {
                // The rotation can cancel along a thin axis even when the affine offset is exact.
                local = getSplatDensityThinAffineOffset(voxelIndex + vec3f(0.5),
                  cellSize, origin, position, rotation);
              }
              if (!isVoxelVectorFinite(local)) { continue; }
              let normalized = vec3f(
                getScaledQuotient(local.x, scale.x, 1.0, displacement.power),
                getScaledQuotient(local.y, scale.y, 1.0, displacement.power),
                getScaledQuotient(local.z, scale.z, 1.0, displacement.power));
              if (!isVoxelVectorFinite(normalized)) { continue; }
              let distanceSquared = dot(normalized, normalized);
              if (!isSplatFinite(distanceSquared) || distanceSquared > supportSquared) { continue; }

              let term = opacity * exp(-0.5 * distanceSquared);
              let cellIndex = column + GRID_COLUMNS * (row + GRID_ROWS * layer);
              ${r}
              ${i}
              ${l}
            }
          }
        }`}))}let w=[...c.density?[O(`density`,c.density,`read_write`)]:[],...c.occupancy?[O(`occupancy`,c.occupancy,`read_write`)]:[],...c.count?[O(`count`,c.count,`read_write`)]:[]];C.push(k(e,{id:`${n}-finish`,operation:N,bindings:[O(`sums`,v),...w],invocationCount:i,declarations:`
      ${c.density?`override DENSITY_UNIT_EXPONENT: i32;`:``}
      ${c.occupancy?`override OCCUPANCY_UNIT_EXPONENT: i32;`:``}
      ${o}
      ${I}
      fn readVoxelSum(address: u32, unitExponent: i32) -> f32 {
        return getFixedPointFloat(vec3u(sums[address], sums[address + 1u], sums[address + 2u]), unitExponent);
      }`,constants:{...c.density?{DENSITY_UNIT_EXPONENT:t.densityUnitExponent}:{},...c.occupancy?{OCCUPANCY_UNIT_EXPONENT:t.occupancyUnitExponent}:{}},body:`
      ${c.density?`density[densityOffset + index] = readVoxelSum(sumsOffset + index * 3u, DENSITY_UNIT_EXPONENT);`:``}
      ${c.occupancy?`occupancy[occupancyOffset + index] = getVoxelOccupancy(readVoxelSum(
        sumsOffset + (index + ${g}u) * 3u, OCCUPANCY_UNIT_EXPONENT));`:``}
      ${c.count?`count[countOffset + index] = sums[sumsOffset + index + ${_}u];`:``}`}));let{invalidCount:T,candidateOverflow:E,approximation:A,unresolvedCount:L,complete:R}=c.status;return C.push(k(e,{id:`${n}-status`,operation:N,bindings:[O(`diagnostics`,y),O(`invalidCount`,T,`read_write`),O(`candidateOverflow`,E,`read_write`),O(`approximation`,A,`read_write`),O(`unresolvedCount`,L,`read_write`),...R?[O(`complete`,R,`read_write`)]:[]],invocationCount:1,body:`
      let unresolvedRows = diagnostics[diagnosticsOffset + 1u];
      let approximationFlag = select(0u, 1u, unresolvedRows > 0u);
      let overflowFlag = max(approximationFlag, 1u - diagnostics[diagnosticsOffset + 2u]);
      invalidCount[invalidCountOffset] = diagnostics[diagnosticsOffset];
      unresolvedCount[unresolvedCountOffset] = unresolvedRows;
      candidateOverflow[candidateOverflowOffset] = overflowFlag;
      approximation[approximationOffset] = approximationFlag;
      ${R?`complete[completeOffset] = 1u - overflowFlag;`:``}`})),C}var R=`gpu-splat-to-voxel-grid`,z=8388608;function B(e,t){return E(R,t),V(R,e,t)}function V(t,n,r){let i=Math.fround(n.supportSigma??3),a=n.minimumAlpha??.00392156862745098,o=Math.fround(i*i);return e(t,i>0&&o>=2**-126&&Number.isFinite(o),`supportSigma must be positive with a finite normal float32 square`),y(t,`minimumAlpha`,a,0,1),new Float32Array([...r.origin,r.cellSize,i,a])}var H=[`positions`,`scales`,`rotations`,`opacities`,`mask`],U=[`density`,`occupancy`,`count`],W=[`invalidCount`,`candidateOverflow`,`approximation`,`unresolvedCount`,`complete`],G=class{id;spatialContext;estimatedCommandNodeCount;scene;dimensions;cellCount;maximumReachCells;parameters;initialValues;output;bindingViews;densityUnitExponent;occupancyUnitExponent;constructor(r){let{id:o=R,scene:s,grid:l,parameters:d,spatialContext:f,output:p,maximumReachCells:y,supportSigma:b,minimumAlpha:x}=i(r,[`id`,`scene`,`grid`,`parameters`,`spatialContext`,`output`,`maximumReachCells`,`supportSigma`,`minimumAlpha`]);this.id=o;let C=y??8;h(o,`maximumReachCells`,C,1,8,`GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS`),this.maximumReachCells=C,this.spatialContext=n(t(o,f,{coordinateSpaces:[`planar`],metrics:[`native`]})),e(o,l!=null,`grid must be given`);let D=i(l,[`origin`,`cellSize`,`dimensions`]),O={...D,origin:D.origin&&[...D.origin],dimensions:D.dimensions&&[...D.dimensions]};this.cellCount=E(o,O),this.dimensions=O.dimensions,this.initialValues=V(o,{supportSigma:b,minimumAlpha:x},O),d!==void 0&&(g(d,[`float32`],`${o} parameters`),m(o,`parameters`,d,6)),this.parameters=d,e(o,s!=null,`scene must be given`),this.scene=T(s);let k=S(o,this.scene);h(o,`scene row count`,k,0,z,`GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS`),c(o,`scene row count`,k),this.densityUnitExponent=a(1,k),this.occupancyUnitExponent=a(5,k),this.estimatedCommandNodeCount=3+Number(k>0)+Number(d===void 0),_(o,this.estimatedCommandNodeCount),e(o,p!=null,`output must be given`);let A=i(p,U);e(o,U.some(e=>A[e]!==void 0),`output must give at least one of density, occupancy or count`);let j={};for(let e of U){let t=A[e];t!==void 0&&(g(t,[e===`count`?`uint32`:`float32`],`${o} output.${e}`),m(o,`output.${e}`,t,this.cellCount),j[`output.${e}`]=t)}let M=p.status;w(o,M,W);let N=i(M,W);for(let t of W){let n=N[t];(t!==`complete`||n!==void 0)&&(e(o,n!=null,`output.status.${t} must be given`),g(n,[`uint32`],`${o} output.status.${t}`),m(o,`output.status.${t}`,n,1),j[`output.status.${t}`]=n)}this.output={...A,status:N};let P=Object.fromEntries(Object.entries(this.scene).map(([e,t])=>[`scene.${e}`,t]));v(o,j,{...P,parameters:d}),u(o,j),this.bindingViews={...k>0?Object.fromEntries(H.map(e=>[`scene.${e}`,this.scene[e]])):{},parameters:d,...j}}getCommandNodes(e){let{id:t,cellCount:n,output:r}=this;p(t,e,Object.values(this.scene)),l(e,t,this.bindingViews);let i=n*M(r)*Uint32Array.BYTES_PER_ELEMENT;for(let[n,r]of[[`voxel scratch`,i],[`diagnostics scratch`,3*Uint32Array.BYTES_PER_ELEMENT],...this.parameters?[]:[[`parameter scratch`,this.initialValues.byteLength]]])h(t,`${n} allocation byteLength`,r,0,e.device.limits.maxBufferSize,`device maxBufferSize`),f(e.device,t,n,r,`reduce grid.dimensions or request fewer voxel fields`);return L(e,{id:t,cellCount:n,scene:this.scene,dimensions:this.dimensions,maximumReachCells:this.maximumReachCells,parameters:this.parameters,initialValues:this.initialValues,output:r,densityUnitExponent:this.densityUnitExponent,occupancyUnitExponent:this.occupancyUnitExponent})}};export{z as n,B as r,G as t};