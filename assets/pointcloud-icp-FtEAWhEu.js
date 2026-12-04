import{o as e,s as t,u as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as r,g as i,m as a,n as o,r as s}from"./construction-snapshot-DoJVhTks.js";import{t as c}from"./gpu-sort-DJW-ayr2.js";import{D as l,N as u,O as d,T as f,_ as p,v as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as g}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{p as _,r as v}from"./wgsl-common-BKrfDSni.js";import{a as y,o as b,r as x,t as S}from"./pointcloud-grid-index-Q_wrDRH7.js";import{a as C,i as w,n as T,t as E}from"./pointcloud-kernel-nodes-Dezkgqvk.js";import{a as D}from"./pointcloud-limits-D7Eoz48I.js";import{r as O,t as k}from"./pointcloud-local-origin-D2ecC5-G.js";import{t as A}from"./pointcloud-norm-comparison-wgsl-DglO8EwC.js";import{n as j}from"./dense-solve-wgsl-TACaV1qx.js";import{a as M}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as N,r as P}from"./pointcloud-chunk-kernel-nodes-BLEtAgtM.js";import{t as F}from"./gpu-reduction-3lRYdrui.js";import{n as ee,t as te}from"./horn-rotation-wgsl-BwprmZuP.js";import{n as I,o as L,r as R}from"./analysis-validation-error-CvcPbFHS.js";import{n as z}from"./define-run-CmSjKmXo.js";import{a as B}from"./pointer-overlay-BrluZLp7.js";import{c as V,n as H,o as U,r as W}from"./text-fVlFSh6m.js";import{t as G}from"./convert-CetlEYhY.js";import{u as K}from"./helpers-Drz5mMx0.js";import{i as ne,n as re,t as ie}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{gh as q}from"./entry-preview-BpX85BBF.js";import{c as J,n as ae}from"./pointcloud-display-run-DDueSZqC.js";function oe(e){return` let offset=vec3f(${e}(base+45u),${e}(base+46u),${e}(base+47u))-centroid;
 // Row-major skew matrix of the offset: transfer * n = cross(offset, n).
 var transfer:array<f32,9>;transfer[1]=-offset.z;transfer[2]=offset.y;transfer[3]=offset.z;transfer[5]=-offset.x;transfer[6]=-offset.y;transfer[7]=offset.x;
 var blockSystem:array<f32,42>;
 for(var row=0u;row<6u;row++){for(var column=0u;column<6u;column++){blockSystem[row*7u+column]=${e}(base+3u+row*6u+column);}blockSystem[row*7u+6u]=${e}(base+39u+row);}
 // Rotation rows, then rotation columns: each reads only the translation rows or columns, which do not change.
 for(var row=0u;row<3u;row++){for(var column=0u;column<7u;column++){for(var term=0u;term<3u;term++){blockSystem[row*7u+column]+=transfer[row*3u+term]*blockSystem[(3u+term)*7u+column];}}}
 for(var row=0u;row<6u;row++){for(var column=0u;column<3u;column++){for(var term=0u;term<3u;term++){blockSystem[row*7u+column]+=blockSystem[row*7u+3u+term]*transfer[column*3u+term];}}}
 for(var entry=0u;entry<42u;entry++){system[entry]+=blockSystem[entry];}`}var se=1e-5;function ce(e,t){return`${e}
var centre=vec3f(0.0);var centreWeight=0.0;
for(var point=index*256u;point<min((index+1u)*256u,${t}u);point++){
 let weight=readWeights(point);if(weight<=0.0){continue;}
 let normal=safeNormal(readTargetNormals(readMatchIds(point)));if(dot(normal,normal)<0.5){continue;}
 let position=rotation*readSource(point)+translation;centreWeight+=weight;centre+=(position-centre)*(weight/centreWeight);
}
var system:array<f32,36>;var right:array<f32,6>;var count=0u;var totalWeight=0.0;var residualSum=0.0;
for(var point=index*256u;point<min((index+1u)*256u,${t}u);point++){
 let weight=readWeights(point);if(weight<=0.0){continue;}
 let normal=safeNormal(readTargetNormals(readMatchIds(point)));if(dot(normal,normal)<0.5){continue;}
 let position=rotation*readSource(point)+translation;let difference=readMatches(point)-position;
 let rotational=cross(position-centre,normal);let residual=dot(difference,normal);
 var jacobian:array<f32,6>;jacobian[0]=rotational.x;jacobian[1]=rotational.y;jacobian[2]=rotational.z;jacobian[3]=normal.x;jacobian[4]=normal.y;jacobian[5]=normal.z;
 count++;totalWeight+=weight;residualSum+=weight*residual*residual;
 for(var row=0u;row<6u;row++){right[row]+=weight*jacobian[row]*residual;for(var column=0u;column<6u;column++){system[row*6u+column]+=weight*jacobian[row]*jacobian[column];}}
}
let base=index*48u;writeMoments(base,f32(count));writeMoments(base+1u,totalWeight);writeMoments(base+2u,residualSum);
for(var entry=0u;entry<36u;entry++){writeMoments(base+3u+entry,system[entry]);}for(var entry=0u;entry<6u;entry++){writeMoments(base+39u+entry,right[entry]);}
writeMoments(base+45u,centre.x);writeMoments(base+46u,centre.y);writeMoments(base+47u,centre.z);`}function le(e,t,n,r,i){return`${e}
for(var entry=0u;entry<17u;entry++){writeNext(entry,readState(entry));}
var system:array<f32,42>;var count=0.0;var weight=0.0;var residualSum=0.0;var centroid=vec3f(0.0);
for(var batchIndex=0u;batchIndex<${typeof t==`number`?`${t}u`:t};batchIndex++){
 let base=batchIndex*48u;let blockWeight=readMoments(base+1u);if(!(blockWeight>0.0)){continue;}
 count+=readMoments(base);weight+=blockWeight;residualSum+=readMoments(base+2u);
 centroid+=(vec3f(readMoments(base+45u),readMoments(base+46u),readMoments(base+47u))-centroid)*(blockWeight/weight);
}
for(var batchIndex=0u;batchIndex<${typeof t==`number`?`${t}u`:t};batchIndex++){
 let base=batchIndex*48u;if(!(readMoments(base+1u)>0.0)){continue;}
${oe(`readMoments`)}
}
let residual=sqrt(residualSum/max(weight,1e-30));writeHistory(${typeof n==`number`?`${n}u`:n},vec3f(count,residual,0.0));
if(readState(16u)!=1.0){return;}if(count<6.0){writeNext(16u,2.0);return;}
var scale:array<f32,6>;
for(var row=0u;row<6u;row++){let diagonal=system[row*7u+row];if(!(diagonal>0.0)){writeNext(16u,3.0);return;}scale[row]=1.0/sqrt(diagonal);}
for(var row=0u;row<6u;row++){for(var column=0u;column<6u;column++){system[row*7u+column]=system[row*7u+column]*scale[row]*scale[column];}system[row*7u+6u]*=scale[row];}
for(var column=0u;column<6u;column++){
 var pivot=column;for(var row=column+1u;row<6u;row++){if(abs(system[row*7u+column])>abs(system[pivot*7u+column])){pivot=row;}}
 if(!(abs(system[pivot*7u+column])>${se})){writeNext(16u,3.0);return;}
 for(var entry=column;entry<7u;entry++){let temporary=system[column*7u+entry];system[column*7u+entry]=system[pivot*7u+entry];system[pivot*7u+entry]=temporary;}
 let divisor=system[column*7u+column];for(var entry=column;entry<7u;entry++){system[column*7u+entry]/=divisor;}
 for(var row=0u;row<6u;row++){if(row==column){continue;}let factor=system[row*7u+column];for(var entry=column;entry<7u;entry++){system[row*7u+entry]-=factor*system[column*7u+entry];}}
}
let angular=vec3f(system[6]*scale[0],system[13]*scale[1],system[20]*scale[2]);let centroidTranslation=vec3f(system[27]*scale[3],system[34]*scale[4],system[41]*scale[5]);
if(!all(abs(angular)<=vec3f(3.402823e38))||!all(abs(centroidTranslation)<=vec3f(3.402823e38))){writeNext(16u,3.0);return;}
let angle=length(angular);let axis=angular/max(angle,1e-30);let sine=sin(angle);let halfSine=sin(0.5*angle);let versine=2.0*halfSine*halfSine;
let identity=mat3x3f(vec3f(1,0,0),vec3f(0,1,0),vec3f(0,0,1));
let outer=mat3x3f(axis*axis.x,axis*axis.y,axis*axis.z);
let skew=mat3x3f(vec3f(0,axis.z,-axis.y),vec3f(-axis.z,0,axis.x),vec3f(axis.y,-axis.x,0));
// Rodrigues rotation minus the identity, formed without the cancellation of 1 - cos(angle).
let rotationChange=(outer-identity)*versine+skew*sine;
let deltaRotation=identity+rotationChange;
// A rotation about the centroid is the same rotation about the origin plus a translation.
let deltaTranslation=centroidTranslation-rotationChange*centroid;
let updatedRotation=deltaRotation*rotation;let updatedTranslation=deltaRotation*translation+deltaTranslation;
for(var column=0u;column<3u;column++){for(var row=0u;row<3u;row++){writeNext(column*4u+row,updatedRotation[column][row]);}}
writeNext(12u,updatedTranslation.x);writeNext(13u,updatedTranslation.y);writeNext(14u,updatedTranslation.z);
let step=length(deltaTranslation);let rotationStep=max(max(length(rotationChange[0]),length(rotationChange[1])),length(rotationChange[2]));
if(step<=${typeof r==`number`?Math.fround(r):r}&&rotationStep<=${typeof i==`number`?Math.fround(i):i}){writeNext(16u,0.0);}
writeHistory(${typeof n==`number`?`${n}u`:n},vec3f(count,residual,step));`}var Y=A+`
fn isPointCloudICPPairWithinCutoff(point: vec3f, position: vec3f, distance: f32,
    maximumDistance: f32, maximumDistanceSquared: f32) -> bool {
  if (pointCloudNormKeysSeparated(distance, maximumDistanceSquared)) {
    return !(distance > maximumDistanceSquared);
  }
  return comparePointCloudNorms(point, position, vec3f(maximumDistance, 0.0, 0.0), vec3f(0.0)) <= 0;
}

fn isPreferredPointCloudICPPair(point: vec3f, position: vec3f, distance: f32, candidate: u32,
    nearest: vec3f, distanceSquared: f32, nearestId: u32) -> bool {
  if (nearestId == 0xffffffffu) { return true; }
  if (pointCloudNormKeysSeparated(distance, distanceSquared)) {
    return !(distance > distanceSquared);
  }
  let comparison = comparePointCloudNorms(point, position, nearest, position);
  return comparison < 0 || (comparison == 0 && candidate < nearestId);
}
`;function ue(e,t,n,r,i,a){let o=`for (var candidate=0u;candidate<${r}u;candidate++){`,s=`}`;return a&&i&&(o=`let lower=vec3i(clamp(floor(${a.getCoordinate(`-maximumDistance`)})-vec3f(1.0),vec3f(0.0),vec3f(${i.dimensions.join(`,`)})));
let upper=vec3i(clamp(floor(${a.getCoordinate(`maximumDistance`)})+vec3f(1.0),vec3f(-1.0),vec3f(${i.dimensions.map(e=>e-1).join(`,`)})));
for(var depth=lower.z;depth<=upper.z;depth++){for(var row=lower.y;row<=upper.y;row++){for(var column=lower.x;column<=upper.x;column++){
let cell=(u32(depth)*${i.dimensions[1]}u+u32(row))*${i.dimensions[0]}u+u32(column);
for(var slot=readOffsets(cell);slot<readOffsets(cell+1u);slot++){let candidate=readSortedIndices(slot);`,s=`}}}}`),`${e}
let position = rotation * readSource(index) + translation;
let maximumDistance = ${t};
let maximumDistanceSquared = ${n};
var nearest=vec3f(0.0);var nearestId=0xffffffffu;var distanceSquared=maximumDistanceSquared;
if(${S}){
 ${o}
 let point = readTargetPositions(candidate);
 let difference = point - position;
 if (!all((bitcast<vec3u>(difference) & vec3u(0x7fffffffu)) < vec3u(0x7f800000u))) { continue; }
 let distance = dot(difference, difference);
 if (!isPointCloudICPPairWithinCutoff(point, position, distance, maximumDistance, maximumDistanceSquared)) { continue; }
 if (!isPreferredPointCloudICPPair(point, position, distance, candidate, nearest, distanceSquared, nearestId)) { continue; }
 nearestId = candidate; nearest = point; distanceSquared = distance;
 ${s}
}
`}function de(e,t=`readDispatchParameter(0u)`,n){let r=n?.stride??48;return`let mergeBegin = index * 256u;
let mergeEnd = min(mergeBegin + 256u, ${t});
`+(e?`var system:array<f32,42>;var count=0.0;var weight=0.0;var residualSum=0.0;var centroid=vec3f(0.0);${n?.declarations??``}
for(var batchIndex=mergeBegin;batchIndex<mergeEnd;batchIndex++){
 let base=batchIndex*${r}u;let blockWeight=readPartials(base+1u);if(!(blockWeight>0.0)){continue;}
 count+=readPartials(base);weight+=blockWeight;residualSum+=readPartials(base+2u);
 centroid+=(vec3f(readPartials(base+45u),readPartials(base+46u),readPartials(base+47u))-centroid)*(blockWeight/weight);${n?.accumulateCentroid??``}
}
for(var batchIndex=mergeBegin;batchIndex<mergeEnd;batchIndex++){
 let base=batchIndex*${r}u;if(!(readPartials(base+1u)>0.0)){continue;}
${oe(`readPartials`)}${n?.accumulateMoments??``}
}
let outputBase = index * ${r}u;
writeMoments(outputBase, count); writeMoments(outputBase + 1u, weight); writeMoments(outputBase + 2u, residualSum);
for (var row = 0u; row < 6u; row++) {
  for (var column = 0u; column < 6u; column++) { writeMoments(outputBase + 3u + row * 6u + column, system[row * 7u + column]); }
  writeMoments(outputBase + 39u + row, system[row * 7u + 6u]);
}
writeMoments(outputBase + 45u, centroid.x); writeMoments(outputBase + 46u, centroid.y); writeMoments(outputBase + 47u, centroid.z);${n?.publish??``}
`:`var count=0u;var weightSum=0.0;var residualSum=0.0;var sourceMean=vec3f(0.0);var targetMean=vec3f(0.0);
var covariance=mat3x3f(vec3f(0.0),vec3f(0.0),vec3f(0.0));
for(var batchIndex=mergeBegin;batchIndex<mergeEnd;batchIndex++){
 let base=batchIndex*18u;let weight=readPartials(base+1u);if(weight<=0.0){continue;}
 count+=u32(readPartials(base));residualSum+=readPartials(base+2u);
 let firstMean=vec3f(readPartials(base+3u),readPartials(base+4u),readPartials(base+5u));
 let secondMean=vec3f(readPartials(base+6u),readPartials(base+7u),readPartials(base+8u));
 let firstDelta=firstMean-sourceMean;let secondDelta=secondMean-targetMean;
 let nextWeight=weightSum+weight;
 covariance+=mat3x3f(firstDelta*secondDelta.x,firstDelta*secondDelta.y,firstDelta*secondDelta.z)*(weightSum*weight/nextWeight);
 for(var column=0u;column<3u;column++){for(var row=0u;row<3u;row++){covariance[column][row]+=readPartials(base+9u+column*3u+row);}}
 sourceMean+=firstDelta*(weight/nextWeight);targetMean+=secondDelta*(weight/nextWeight);weightSum=nextWeight;
}
let outputBase = index * 18u;
writeMoments(outputBase, f32(count)); writeMoments(outputBase + 1u, weightSum); writeMoments(outputBase + 2u, residualSum);
for (var axis = 0u; axis < 3u; axis++) { writeMoments(outputBase + 3u + axis, sourceMean[axis]); writeMoments(outputBase + 6u + axis, targetMean[axis]); }
for (var column = 0u; column < 3u; column++) { for (var row = 0u; row < 3u; row++) { writeMoments(outputBase + 9u + column * 3u + row, covariance[column][row]); } }
`)}var X=60,fe=1e-6,pe=1e-5,me=1e-6,he=.25,ge=_+j(3)+`
fn covarianceFromWords(diagonalX: f32, crossXY: f32, crossXZ: f32,
    diagonalY: f32, crossYZ: f32, diagonalZ: f32) -> mat3x3f {
  return mat3x3f(
    vec3f(diagonalX, crossXY, crossXZ),
    vec3f(crossXY, diagonalY, crossYZ),
    vec3f(crossXZ, crossYZ, diagonalZ)
  );
}

fn factorCovariance(covariance: mat3x3f, lower: ptr<function, array<f32, 9>>) -> DenseCholesky_3 {
  for (var row = 0u; row < 3u; row++) {
    for (var column = 0u; column <= row; column++) {
      (*lower)[row * 3u + column] = covariance[column][row];
    }
  }
  return factorDenseCholesky_3(lower, 3u, true, ${fe});
}

fn covarianceJacobianColumn(
    rotatedSourceCovariance: mat3x3f, whitening: mat3x3f, residual: vec3f, axis: vec3f
) -> vec3f {
  let left = mat3x3f(
    cross(axis, rotatedSourceCovariance[0]),
    cross(axis, rotatedSourceCovariance[1]),
    cross(axis, rotatedSourceCovariance[2])
  );
  // C' = [axis]× S - S [axis]×, with S = R C_source Rᵀ. If C = A Aᵀ,
  // W = A⁻¹ is lower triangular, and W C' Wᵀ = W A' + (W A')ᵀ.
  // Taking the lower triangle and halving the diagonal gives W A'.
  let transformed = whitening * (left + transpose(left)) * transpose(whitening);
  let lower = mat3x3f(
    vec3f(0.5 * transformed[0][0], transformed[0][1], transformed[0][2]),
    vec3f(0.0, 0.5 * transformed[1][1], transformed[1][2]),
    vec3f(0.0, 0.0, 0.5 * transformed[2][2])
  );
  // The normal equations use minus the residual derivative, as for the position term.
  return lower * residual;
}
`,_e=`
let base = covarianceWordsOffset + index * 6u;
let covariance = covarianceFromWords(
  covarianceWords[base], covarianceWords[base + 1u], covarianceWords[base + 2u],
  covarianceWords[base + 3u], covarianceWords[base + 4u], covarianceWords[base + 5u]
);
var lower: array<f32, 9>;
if (factorCovariance(covariance, &lower).status != 0u) {
  atomicStore(&invalidCovariance[invalidCovarianceOffset], 1u);
}
`;function ve(e,t){return`
let base = index * 25u;
writePairs(base, 0.0);
let matchedRow = readMatchIds(index);
if (matchedRow == 0xffffffffu) { return; }
${e}
let sourceBase = index * 6u;
let targetBase = matchedRow * 6u;
let sourceMatrix = covarianceFromWords(
  readSourceCovariance(sourceBase), readSourceCovariance(sourceBase + 1u),
  readSourceCovariance(sourceBase + 2u), readSourceCovariance(sourceBase + 3u),
  readSourceCovariance(sourceBase + 4u), readSourceCovariance(sourceBase + 5u)
);
let targetMatrix = covarianceFromWords(
  readTargetCovariance(targetBase), readTargetCovariance(targetBase + 1u),
  readTargetCovariance(targetBase + 2u), readTargetCovariance(targetBase + 3u),
  readTargetCovariance(targetBase + 4u), readTargetCovariance(targetBase + 5u)
);
var lower: array<f32, 9>;
let rotatedSourceCovariance = rotation * sourceMatrix * transpose(rotation);
let factorization = factorCovariance(targetMatrix + rotatedSourceCovariance, &lower);
if (factorization.status != 0u) { return; }

// Solve L W = D by rows. W is triangular because D is diagonal.
var whitenFirst = vec3f(factorization.scale[0] / lower[0], 0.0, 0.0);
var whitenSecond = vec3f(-lower[3] * whitenFirst.x, factorization.scale[1], 0.0) / lower[4];
var whitenThird =
  (vec3f(0.0, 0.0, factorization.scale[2]) - lower[6] * whitenFirst - lower[7] * whitenSecond) / lower[8];
let position = rotation * readSource(index);
let matchedPosition = readTargetPositions(matchedRow);
let difference = matchedPosition - (position + translation);
var residual = vec3f(dot(whitenFirst, difference), dot(whitenSecond, difference), dot(whitenThird, difference));
// Three squares at this component limit still sum to a finite float32.
if (any(abs(residual) > vec3f(0x1p+63f))) { return; }
let distanceSquared = dot(residual, residual);
if (!isFiniteValue(distanceSquared)) { return; }
${t}
if (!(weight > 0.0) || !isFiniteValue(weight)) { return; }
let rootWeight = sqrt(weight);
let whitening = transpose(mat3x3f(whitenFirst, whitenSecond, whitenThird));
var covarianceColumns: mat3x3f;
for (var axis = 0u; axis < 3u; axis++) {
  var generator = vec3f(0.0);
  generator[axis] = 1.0;
  let column = rootWeight * covarianceJacobianColumn(
    rotatedSourceCovariance, whitening, residual, generator
  );
  if (!isFiniteValue(column.x) || !isFiniteValue(column.y) || !isFiniteValue(column.z)) { return; }
  covarianceColumns[axis] = column;
}
whitenFirst *= rootWeight;
whitenSecond *= rootWeight;
whitenThird *= rootWeight;
residual *= rootWeight;
if (!isFiniteValue(whitenFirst.x) || !isFiniteValue(whitenSecond.x) || !isFiniteValue(whitenSecond.y) ||
    !isFiniteValue(whitenThird.x) || !isFiniteValue(whitenThird.y) || !isFiniteValue(whitenThird.z)) { return; }
writePairs(base, weight);
writePairs(base + 1u, position.x);
writePairs(base + 2u, position.y);
writePairs(base + 3u, position.z);
writePairs(base + 4u, residual.x);
writePairs(base + 5u, residual.y);
writePairs(base + 6u, residual.z);
writePairs(base + 7u, whitenFirst.x);
writePairs(base + 8u, whitenSecond.x);
writePairs(base + 9u, whitenSecond.y);
writePairs(base + 10u, whitenThird.x);
writePairs(base + 11u, whitenThird.y);
writePairs(base + 12u, whitenThird.z);
for (var axis = 0u; axis < 3u; axis++) {
  for (var component = 0u; component < 3u; component++) {
    writePairs(base + 13u + axis * 3u + component, covarianceColumns[axis][component]);
  }
}
writePairs(base + 22u, matchedPosition.x);
writePairs(base + 23u, matchedPosition.y);
writePairs(base + 24u, matchedPosition.z);
`}function ye(e){return`
let begin = index * 256u;
let end = min(begin + 256u, ${e}u);
var centre = vec3f(0.0);
var totalWeight = 0.0;
var targetCentre = vec3f(0.0);
var count = 0.0;
for (var point = begin; point < end; point++) {
  let base = point * 25u;
  let weight = readPairs(base);
  if (!(weight > 0.0)) { continue; }
  let position = vec3f(readPairs(base + 1u), readPairs(base + 2u), readPairs(base + 3u));
  totalWeight += weight;
  centre += (position - centre) * (weight / totalWeight);
  let matchedPosition = vec3f(readPairs(base + 22u), readPairs(base + 23u), readPairs(base + 24u));
  count += 1.0;
  targetCentre += (matchedPosition - targetCentre) / count;
}
var system: array<f32, 36>;
var right: array<f32, 6>;
var residualSum = 0.0;
var targetScatter: mat3x3f;
for (var point = begin; point < end; point++) {
  let base = point * 25u;
  if (!(readPairs(base) > 0.0)) { continue; }
  let position = vec3f(readPairs(base + 1u), readPairs(base + 2u), readPairs(base + 3u));
  let residual = vec3f(readPairs(base + 4u), readPairs(base + 5u), readPairs(base + 6u));
  let whiteningRows = mat3x3f(
    vec3f(readPairs(base + 7u), 0.0, 0.0),
    vec3f(readPairs(base + 8u), readPairs(base + 9u), 0.0),
    vec3f(readPairs(base + 10u), readPairs(base + 11u), readPairs(base + 12u))
  );
  let targetOffset = vec3f(readPairs(base + 22u), readPairs(base + 23u), readPairs(base + 24u)) - targetCentre;
  targetScatter += mat3x3f(targetOffset * targetOffset.x, targetOffset * targetOffset.y, targetOffset * targetOffset.z);
  residualSum += dot(residual, residual);
  for (var component = 0u; component < 3u; component++) {
    let whitened = whiteningRows[component];
    let rotational = cross(position - centre, whitened) + vec3f(
      readPairs(base + 13u + component),
      readPairs(base + 16u + component),
      readPairs(base + 19u + component)
    );
    var jacobian = array<f32, 6>(rotational.x, rotational.y, rotational.z, whitened.x, whitened.y, whitened.z);
    for (var row = 0u; row < 6u; row++) {
      right[row] += jacobian[row] * residual[component];
      for (var column = 0u; column < 6u; column++) {
        system[row * 6u + column] += jacobian[row] * jacobian[column];
      }
    }
  }
}
let result = index * ${X}u;
writeMoments(result, count);
writeMoments(result + 1u, totalWeight);
writeMoments(result + 2u, residualSum);
for (var entry = 0u; entry < 36u; entry++) { writeMoments(result + 3u + entry, system[entry]); }
for (var entry = 0u; entry < 6u; entry++) { writeMoments(result + 39u + entry, right[entry]); }
writeMoments(result + 45u, centre.x);
writeMoments(result + 46u, centre.y);
writeMoments(result + 47u, centre.z);
for (var axis = 0u; axis < 3u; axis++) {
  writeMoments(result + 48u + axis, targetCentre[axis]);
  for (var row = 0u; row < 3u; row++) {
    writeMoments(result + 51u + axis * 3u + row, targetScatter[axis][row]);
  }
}
`}function be(e){return de(!0,`${e}u`,{stride:X,declarations:`
var targetCentre = vec3f(0.0); var targetScatter: mat3x3f;`,accumulateCentroid:`
 let blockTarget = vec3f(readPartials(base + 48u), readPartials(base + 49u), readPartials(base + 50u));
 targetCentre += (blockTarget - targetCentre) * (readPartials(base) / count);`,accumulateMoments:`
 let targetOffset = vec3f(readPartials(base + 48u), readPartials(base + 49u), readPartials(base + 50u)) - targetCentre;
 for (var column = 0u; column < 3u; column++) {
   for (var row = 0u; row < 3u; row++) {
     targetScatter[column][row] += readPartials(base + 51u + column * 3u + row)
       + readPartials(base) * targetOffset[column] * targetOffset[row];
   }
 }`,publish:`
for (var column = 0u; column < 3u; column++) {
  writeMoments(outputBase + 48u + column, targetCentre[column]);
  for (var row = 0u; row < 3u; row++) {
    writeMoments(outputBase + 51u + column * 3u + row, targetScatter[column][row]);
  }
}`})}var xe=v+_+j(6)+g(3,!1)+`
fn getGeneralizedICPVectorLength(value: vec3f) -> f32 {
  let scale = max(abs(value.x), max(abs(value.y), abs(value.z)));
  if (scale == 0.0) { return 0.0; }
  return scale * length(value / scale);
}
`;function Se(e,t,n,r,i){return`
let iteration = u32(readState(19u));
let count = readMoments(0u);
let weight = readMoments(1u);
var residual = 0.0;
if (weight > 0.0) { residual = sqrt(readMoments(2u) / weight); }
writeState(17u, count);
writeState(18u, select(getNaN(), residual, isFiniteValue(residual)));
writeState(19u, f32(iteration + 1u));
writeHistory(iteration, vec3f(count, readState(18u), 0.0));
if (count < 3.0) { writeState(16u, ${i.insufficientMatches}.0); return; }
if (!isFiniteValue(residual)) { writeState(16u, ${i.degenerate}.0); return; }
// Repeated matches to a point or line can make the source Jacobian look full rank.
// Require two observable directions in the distinct geometry on the target side.
var targetScatter: array<f32, 9>;
for (var entry = 0u; entry < 9u; entry++) { targetScatter[entry] = readMoments(51u + entry); }
let targetSpectrum = getSymmetricEigen_3(&targetScatter, 3u, 8u, 1e-7);
if (targetSpectrum.status != 0u || !(targetSpectrum.values[2] > 0.0) ||
    !(targetSpectrum.values[1] > ${me} * targetSpectrum.values[2])) {
  writeState(16u, ${i.degenerate}.0);
  return;
}
var system: array<f32, 36>;
var right: array<f32, 6>;
for (var entry = 0u; entry < 36u; entry++) { system[entry] = readMoments(3u + entry); }
for (var entry = 0u; entry < 6u; entry++) { right[entry] = readMoments(39u + entry); }
var factorization = factorDenseCholesky_6(&system, 6u, true, ${pe});
if (factorization.status != 0u || !solveDenseCholesky_6(&system, &factorization, &right)) {
  writeState(16u, ${i.degenerate}.0);
  return;
}

let angular = vec3f(right[0], right[1], right[2]);
let linear = vec3f(right[3], right[4], right[5]);
let angle = getGeneralizedICPVectorLength(angular);
let displacement = getGeneralizedICPVectorLength(linear);
let distanceLimit = ${t};
if (!isFiniteValue(angle) || !isFiniteValue(displacement) || !(distanceLimit > 0.0) ||
    !isFiniteValue(distanceLimit)) {
  writeState(16u, ${i.degenerate}.0);
  return;
}
var stepScale = 1.0;
if (angle > ${he}) { stepScale = ${he} / angle; }
if (displacement > distanceLimit) { stepScale = min(stepScale, distanceLimit / displacement); }
let axis = angular / select(angle, 1.0, angle == 0.0);
let stepAngle = angle * stepScale;
let sine = sin(stepAngle);
let halfSine = sin(0.5 * stepAngle);
let versine = 2.0 * halfSine * halfSine;
let identity = mat3x3f(vec3f(1,0,0), vec3f(0,1,0), vec3f(0,0,1));
let outer = mat3x3f(axis * axis.x, axis * axis.y, axis * axis.z);
let skew = mat3x3f(vec3f(0,axis.z,-axis.y), vec3f(-axis.z,0,axis.x), vec3f(axis.y,-axis.x,0));
let rotationChange = (outer - identity) * versine + skew * sine;
let centre = vec3f(readMoments(45u), readMoments(46u), readMoments(47u));
${e}
let updatedRotation = (identity + rotationChange) * rotation;
// The centroid was accumulated from R p, without t. Rotation is about (centre + t).
let updatedTranslation = translation + (linear * stepScale - rotationChange * centre);
if (!isFiniteValue(updatedTranslation.x) || !isFiniteValue(updatedTranslation.y) ||
    !isFiniteValue(updatedTranslation.z)) {
  writeState(16u, ${i.degenerate}.0);
  return;
}
for (var column = 0u; column < 3u; column++) {
  for (var row = 0u; row < 3u; row++) {
    writeState(column * 4u + row, updatedRotation[column][row]);
  }
}
writeState(12u, updatedTranslation.x);
writeState(13u, updatedTranslation.y);
writeState(14u, updatedTranslation.z);
let step = displacement * stepScale;
let rotationStep = max(max(length(rotationChange[0]), length(rotationChange[1])), length(rotationChange[2]));
if (stepScale == 1.0 && step <= ${n} && rotationStep <= ${r}) {
  writeState(16u, ${i.converged}.0);
}
writeHistory(iteration, vec3f(count, residual, step));
`}var Ce=20,we=`
let rotation = mat3x3f(
  vec3f(readState(0u), readState(1u), readState(2u)),
  vec3f(readState(4u), readState(5u), readState(6u)),
  vec3f(readState(8u), readState(9u), readState(10u))
);
let translation = vec3f(readState(12u), readState(13u), readState(14u));
`;function Te(e){let{robust:t,parameters:r}=e;switch(t?.method){case`huber`:return`
let robustScale = ${r?`readParameters(2u)`:n(t.scale)};
if (!(robustScale > 0.0) || !isFiniteValue(robustScale)) { return; }
let distance = sqrt(distanceSquared);
var weight = 1.0;
if (distance > robustScale) { weight = robustScale / distance; }
`;case`tukey`:return`
let robustSquare = ${r?`readParameters(3u)`:n(t.scale**2)};
if (!(distanceSquared < robustSquare) || !isFiniteValue(robustSquare)) { return; }
let remaining = 1.0 - distanceSquared / robustSquare;
let weight = remaining * remaining;
`;default:return`let weight = 1.0;`}}function Ee(i,a,o,s,c,u){let{source:d,target:f,sourceCovariance:p,targetCovariance:m,parameters:h,targetGrid:g,output:{transform:_,history:v,inlierMask:b,status:S}}=o,w=o.output.globalAlignment?.status.approximation,D=Math.ceil(d.length/256),O=d.length>0&&f.length>0;l(a,i,[d,f,p,m,h,_,v,b,S,w]),M(i,a,{...O?{source:d,target:f}:{},sourceCovariance:p.length?p:void 0,targetCovariance:m.length?m:void 0,parameters:h,transform:_,history:v,inlierMask:d.length?b:void 0,status:S,approximation:w});let k=[D];for(;k.at(-1)>1;)k.push(Math.ceil(k.at(-1)/256));C(i,a,{"generalized ICP state":80,"generalized ICP covariance validation flag":4,...O&&{"generalized ICP matches":d.length*4,"generalized ICP whitened pairs":d.length*25*4,"generalized ICP block moments":D*X*4,"generalized ICP indirect dispatch slots":(2+k.length)*12}}),O&&g&&y(i,a,f,g.dimensions);let A=r(i,`${a}-generalized-state`,`float32`,Ce),j=r(i,`${a}-invalid-covariance`,`uint32`,1),N=h?{parameters:h}:{},P=T(i,{id:`${a}-generalized-initialize`,length:1,inputs:N,outputs:{state:A,invalidCovariance:j},body:`
${h?`for (var entry = 0u; entry < 16u; entry++) { writeState(entry, readParameters(entry + 6u)); }`:c.map((e,t)=>`writeState(${t}u, ${n(e)});`).join(`
`)}
writeState(16u, ${O?u.iterationLimit:u.insufficientMatches}.0);
writeState(17u, 0.0);
writeState(18u, 0.0);
writeState(19u, 0.0);
writeInvalidCovariance(0u, 0u);`});for(let[e,n]of[[`source`,p],[`target`,m]])n.length&&P.push(t(i,{id:`${a}-check-${e}-covariance`,operation:`GPUPointCloud`,invocationCount:n.length/6,bindings:[{name:`covarianceWords`,view:n,type:`f32`,access:`read`},{name:`invalidCovariance`,view:j,type:`atomic<u32>`,access:`read_write`}],declarations:ge,body:_e}));if(P.push(...T(i,{id:`${a}-generalized-covariance-status`,length:1,inputs:{invalidCovariance:j},outputs:{state:A},body:`if (readInvalidCovariance(0u) != 0u) { writeState(16u, ${u.invalidCovariance}.0); }`})),O){let c=g?x(i,`${a}-target-index`,f,g,!1,`north`,void 0,!0):void 0;c&&P.push(...c.nodes);let l=r(i,`${a}-generalized-matches`,`uint32`,d.length),_=r(i,`${a}-generalized-pairs`,`float32`,d.length*25),y=k.map((e,t)=>r(i,`${a}-generalized-moment-level-${t}`,`float32`,e*X)),S=h?`readParameters(0u)`:n(o.maximumDistance),C=ue(we,S,h?`readParameters(1u)`:n(o.maximumDistance**2),f.length,g,c),w=ve(we,Te(o)),O=e(i,{id:`${a}-generalized-dispatch`,operation:`GPUPointCloud`,shapes:[[d.length],...k.map(e=>[e]),[1]]}),j=(e,n)=>{let r=Object.entries(e.inputs),a=[...r,...Object.entries(e.outputs)].map(([e,t],n)=>({name:e,view:t,type:t.format===`uint32`?`u32`:`f32`,access:n<r.length?`read`:`read_write`}));return t(i,{id:e.id,operation:`GPUPointCloud`,invocationCount:e.length,bindings:a,declarations:E(e)+(e.declarations??``),body:e.body,...n===void 0?{}:O.getGate(n)})},M=(e,t)=>[j({id:`${a}-generalized-match-${e}`,length:d.length,inputs:{source:d,...N,targetPositions:f,state:A,...c?{sortedIndices:c.sortedIndices,offsets:c.offsets}:{}},outputs:{matchIds:l},declarations:Y+(c?.declarations??``),body:`
if (readState(16u) == ${u.invalidCovariance}.0) { writeMatchIds(index, 0xffffffffu); return; }
${C}writeMatchIds(index, nearestId);`},t),j({id:`${a}-generalized-pair-${e}`,length:d.length,inputs:{source:d,targetPositions:f,matchIds:l,state:A,sourceCovariance:p,targetCovariance:m,...N},outputs:{pairs:_},declarations:ge,body:w},t)],F=Se(we,S,h?`readParameters(4u)`:n(o.translationTolerance??1e-5),h?`readParameters(5u)`:n(o.rotationTolerance??1e-5),u);for(let e=0;e<s;e++){P.push(...T(i,{id:`${a}-generalized-gate-${e}`,length:1,inputs:{state:A},outputs:{dispatch:O.view},body:`${O.armWGSL}
if (readState(16u) != ${u.iterationLimit}.0) { ${O.disarmWGSL} }`}),...M(String(e),0),j({id:`${a}-generalized-moments-${e}`,length:D,inputs:{pairs:_},outputs:{moments:y[0]},body:ye(d.length)},1));for(let t=1;t<y.length;t++)P.push(j({id:`${a}-generalized-merge-${e}-${t}`,length:k[t],inputs:{partials:y[t-1]},outputs:{moments:y[t]},body:be(k[t-1])},t+1));P.push(j({id:`${a}-generalized-solve-${e}`,length:1,inputs:{moments:y.at(-1),...N},outputs:{state:A,history:v},declarations:xe,body:F},k.length+1))}P.push(...M(`final`),...T(i,{id:`${a}-generalized-mask`,length:d.length,inputs:{pairs:_},outputs:{inlierMask:b},body:`writeInlierMask(index, u32(readPairs(index * 25u) > 0.0));`}))}else d.length&&P.push(...T(i,{id:`${a}-generalized-empty-mask`,length:d.length,inputs:{},outputs:{inlierMask:b},body:`writeInlierMask(index, 0u);`}));return P.push(...T(i,{id:`${a}-generalized-freeze-history`,length:s,inputs:{state:A},outputs:{history:v},body:`if (index >= u32(readState(19u))) {
  writeHistory(index, vec3f(readState(17u), readState(18u), 0.0));
}`}),...T(i,{id:`${a}-generalized-publish`,length:1,inputs:{state:A},outputs:{transform:_,status:S,...w?{approximation:w}:{}},body:`
for (var entry = 0u; entry < 16u; entry++) { writeTransform(entry, readState(entry)); }
writeStatus(0u, u32(readState(16u)));
${w?`writeApproximation(0u, 0u);`:``}`})),P}var De=`
fn isFiniteCoarsePoint(point: vec3f) -> bool {
  return all((bitcast<vec3u>(point) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
}
fn getCoarseMagnitude(point: vec3f) -> f32 {
  return max(abs(point.x), max(abs(point.y), abs(point.z)));
}
`;function Oe(e,t){return`
${_}
${g(3)}
${De}
fn readCloudSample(cloud: u32, row: u32) -> vec3f {
  if (cloud == 0u) { return readSourceSamples(row); }
  return readTargetSamples(row);
}
fn isPresentCloudSample(cloud: u32, row: u32) -> bool {
  return cloud == 0u || readTargetSampleRows(row) != 0xffffffffu;
}
fn writeCoarseFrame(cloud: u32) {
  let base = cloud * 4u;
  let sampleCount = select(${t}u, ${e}u, cloud == 0u);
  // Zero axes mark an unusable frame, and overwrite a prior submission on every exit.
  for (var entry = 0u; entry < 4u; entry++) { writeFrames(base + entry, vec3f(0.0)); }
  var scale = 0.0;
  for (var row = 0u; row < 16u; row++) {
    if (row >= sampleCount) { break; }
    if (!isPresentCloudSample(cloud, row)) { continue; }
    let point = readCloudSample(cloud, row);
    if (isFiniteCoarsePoint(point)) { scale = max(scale, getCoarseMagnitude(point)); }
  }
  if (!(scale > 0.0)) { return; }
  var count = 0u;
  var center = vec3f(0.0);
  var covariance = mat3x3f();
  for (var row = 0u; row < 16u; row++) {
    if (row >= sampleCount) { break; }
    if (!isPresentCloudSample(cloud, row)) { continue; }
    let point = readCloudSample(cloud, row);
    if (!isFiniteCoarsePoint(point)) { continue; }
    let scaled = getPointCloudQuotient3(point, scale);
    count++;
    let difference = scaled - center;
    center += difference / f32(count);
    let updatedDifference = scaled - center;
    covariance += mat3x3f(
      difference * updatedDifference.x, difference * updatedDifference.y,
      difference * updatedDifference.z);
  }
  if (count < 3u || !isFiniteCoarsePoint(center * scale)) { return; }
  var matrix: array<f32, 9>;
  var vectors: array<f32, 9>;
  for (var row = 0u; row < 3u; row++) {
    for (var column = 0u; column <= row; column++) {
      matrix[row * 3u + column] = covariance[column][row];
    }
  }
  let decomposition = getSymmetricEigen_3(&matrix, &vectors, 3u, 8u, 1e-6);
  if (decomposition.status != 0u ||
      !(decomposition.values[1] > max(decomposition.values[2] * 1e-6, 1e-30))) { return; }
  let first = safeNormal(vec3f(vectors[2], vectors[5], vectors[8]));
  let second = vec3f(vectors[1], vectors[4], vectors[7]);
  let third = safeNormal(cross(first, second));
  writeFrames(base, center * scale);
  writeFrames(base + 1u, first);
  writeFrames(base + 2u, cross(third, first));
  writeFrames(base + 3u, third);
}
`}function ke(e,t,n){return`
${_}
${g(4)}
${De}
struct CoarsePose {
  rotation: mat3x3f,
  translation: vec3f,
  valid: bool,
}
fn getInitialCoarsePose() -> CoarsePose {
  return CoarsePose(
    mat3x3f(vec3f(readInitialState(0u), readInitialState(1u), readInitialState(2u)),
            vec3f(readInitialState(4u), readInitialState(5u), readInitialState(6u)),
            vec3f(readInitialState(8u), readInitialState(9u), readInitialState(10u))),
    vec3f(readInitialState(12u), readInitialState(13u), readInitialState(14u)), true);
}
fn getPrincipalCoarsePose(choice: u32) -> CoarsePose {
  let sourceAxes = mat3x3f(readFrames(1u), readFrames(2u), readFrames(3u));
  let targetAxes = mat3x3f(readFrames(5u), readFrames(6u), readFrames(7u));
  if (!(dot(sourceAxes[2], sourceAxes[2]) > 0.5 && dot(targetAxes[2], targetAxes[2]) > 0.5)) {
    return CoarsePose();
  }
  let firstSign = select(1.0, -1.0, (choice & 1u) != 0u);
  let secondSign = select(1.0, -1.0, (choice & 2u) != 0u);
  let signedAxes = mat3x3f(targetAxes[0] * firstSign, targetAxes[1] * secondSign,
                          targetAxes[2] * firstSign * secondSign);
  let rotation = signedAxes * transpose(sourceAxes);
  let translation = readFrames(4u) - rotation * readFrames(0u);
  return CoarsePose(rotation, translation, isFiniteCoarsePoint(translation));
}
fn getFourPointCoarsePose(hypothesis: u32, maximumDistance: f32) -> CoarsePose {
  let targetCount = ${t}u;
  let tupleCount = targetCount * targetCount * targetCount * targetCount;
  let tuple = hypothesis % tupleCount;
  let firstTargetRow = tuple % targetCount;
  let secondTargetRow = (tuple / targetCount) % targetCount;
  let thirdTargetRow = (tuple / (targetCount * targetCount)) % targetCount;
  let fourthTargetRow = tuple / (targetCount * targetCount * targetCount);
  if (firstTargetRow == secondTargetRow || firstTargetRow == thirdTargetRow ||
      firstTargetRow == fourthTargetRow || secondTargetRow == thirdTargetRow ||
      secondTargetRow == fourthTargetRow || thirdTargetRow == fourthTargetRow) {
    return CoarsePose();
  }
  let targetRows = vec4u(readTargetSampleRows(firstTargetRow), readTargetSampleRows(secondTargetRow),
                         readTargetSampleRows(thirdTargetRow), readTargetSampleRows(fourthTargetRow));
  if (any(targetRows == vec4u(0xffffffffu))) { return CoarsePose(); }
  let sourceCount = ${e}u;
  let firstSourceRow = (hypothesis / tupleCount) * sourceCount / ${Math.max(n,1)}u;
  var sourceBase = array<vec3f, 4>(readSourceSamples(firstSourceRow),
    readSourceSamples((firstSourceRow + 1u) % sourceCount),
    readSourceSamples((firstSourceRow + 2u) % sourceCount),
    readSourceSamples((firstSourceRow + 3u) % sourceCount));
  var targetBase = array<vec3f, 4>(readTargetSamples(firstTargetRow), readTargetSamples(secondTargetRow),
    readTargetSamples(thirdTargetRow), readTargetSamples(fourthTargetRow));
  var sourceCenter = vec3f(0.0);
  var targetCenter = vec3f(0.0);
  for (var row = 0u; row < 4u; row++) {
    if (!isFiniteCoarsePoint(sourceBase[row]) || !isFiniteCoarsePoint(targetBase[row])) {
      return CoarsePose();
    }
    sourceCenter += sourceBase[row] * 0.25;
    targetCenter += targetBase[row] * 0.25;
  }
  var scale = 0.0;
  for (var row = 0u; row < 4u; row++) {
    sourceBase[row] -= sourceCenter;
    targetBase[row] -= targetCenter;
    if (!isFiniteCoarsePoint(sourceBase[row]) || !isFiniteCoarsePoint(targetBase[row])) {
      return CoarsePose();
    }
    scale = max(scale, max(getCoarseMagnitude(sourceBase[row]), getCoarseMagnitude(targetBase[row])));
  }
  if (!(scale > 0.0)) { return CoarsePose(); }
  // Each normalized coordinate is at most one in magnitude. No relevant normalized residual
  // exceeds four for a fit that passes the corresponding six-edge congruence check.
  var radius = 4.0;
  if (scale > maximumDistance * 0.25) {
    radius = getScaledQuotient(maximumDistance, scale, 1.0, 0);
  }
  for (var row = 0u; row < 4u; row++) {
    sourceBase[row] = getPointCloudQuotient3(sourceBase[row], scale);
    targetBase[row] = getPointCloudQuotient3(targetBase[row], scale);
  }
  // If each corresponding point is within radius, the difference of any two edge lengths
  // is at most twice radius by the triangle inequality.
  for (var firstRow = 0u; firstRow < 4u; firstRow++) {
    for (var secondRow = firstRow + 1u; secondRow < 4u; secondRow++) {
      let sourceLength = distance(sourceBase[firstRow], sourceBase[secondRow]);
      let targetLength = distance(targetBase[firstRow], targetBase[secondRow]);
      if (abs(sourceLength - targetLength) > 2.0 * radius) { return CoarsePose(); }
    }
  }
  var covariance = mat3x3f();
  for (var row = 0u; row < 4u; row++) {
    covariance += mat3x3f(sourceBase[row] * targetBase[row].x, sourceBase[row] * targetBase[row].y,
                          sourceBase[row] * targetBase[row].z);
  }
  ${te}
  let largest = decomposition.values[3];
  if (decomposition.status != 0u ||
      !(largest - decomposition.values[2] > max(abs(largest) * 1e-6, 1e-30))) {
    return CoarsePose();
  }
  ${ee}
  // Reject reflected or loosely congruent tuples that the proper rigid fit places outside tolerance.
  for (var row = 0u; row < 4u; row++) {
    let residual = deltaRotation * sourceBase[row] - targetBase[row];
    if (!(dot(residual, residual) <= radius * radius)) { return CoarsePose(); }
  }
  let translation = targetCenter - deltaRotation * sourceCenter;
  return CoarsePose(deltaRotation, translation, isFiniteCoarsePoint(translation));
}
fn getCoarsePose(hypothesis: u32, maximumDistance: f32) -> CoarsePose {
  if (hypothesis == 0u) { return getInitialCoarsePose(); }
  if (hypothesis < 5u) {
    return getPrincipalCoarsePose(hypothesis - 1u);
  }
  return getFourPointCoarsePose(hypothesis - 5u, maximumDistance);
}
`}function Ae(e,t,n,r,i,a){return`
let maximumDistance = ${n};
let maximumDistanceSquared = ${r};
var score = 0xffffffffu;
// A packed, supported maximumDistance has a finite positive float32 square and a finite reciprocal.
if (!isFiniteValue(maximumDistance) || !(maximumDistance >= 0x1p-126)) {
  writeScores(index, score);
  return;
}
let pose = getCoarsePose(index, maximumDistance);
if (pose.valid) {
  var count = 0u;
  var squaredError = 0.0;
  for (var row = 0u; row < 16u; row++) {
    if (row >= ${e}u) { break; }
    let sourcePoint = readSourceSamples(row);
    if (!isFiniteCoarsePoint(sourcePoint)) { continue; }
    let position = pose.rotation * sourcePoint + pose.translation;
    if (!isFiniteCoarsePoint(position)) { continue; }
    var nearest = vec3f(0.0);
    var nearestId = 0xffffffffu;
    var distanceSquared = maximumDistanceSquared;
    for (var referenceRow = 0u; referenceRow < 16u; referenceRow++) {
      if (referenceRow >= ${t}u) { break; }
      let candidate = readTargetSampleRows(referenceRow);
      if (candidate == 0xffffffffu) { continue; }
      let point = readTargetSamples(referenceRow);
      let difference = point - position;
      if (!isFiniteCoarsePoint(difference)) { continue; }
      let distance = dot(difference, difference);
      if (!isPointCloudICPPairWithinCutoff(
          point, position, distance, maximumDistance, maximumDistanceSquared)) { continue; }
      if (!isPreferredPointCloudICPPair(
          point, position, distance, candidate, nearest, distanceSquared, nearestId)) { continue; }
      nearest = point;
      nearestId = candidate;
      distanceSquared = distance;
    }
    if (nearestId == 0xffffffffu || !(${i} > 0.0)) { continue; }
    ${a?`let normal = safeNormal(readTargetNormals(nearestId));
    if (!(dot(normal, normal) > 0.5)) { continue; }`:``}
    let normalized = (nearest - position) / maximumDistance;
    count++;
    squaredError += min(1.0, dot(normalized, normalized));
  }
  // Five high bits sort by descending support; the low 27 sort by nonnegative error.
  // Drop five mantissa bits to keep both fields in a single uint32 reduction key.
  if (count >= ${a?6:3}u) {
    score = ((16u - count) << 27u) |
      (bitcast<u32>(squaredError) >> 5u);
  }
}
writeScores(index, score);
`}function je(e,t){let n=Math.min(e,16),r=Math.min(t,16),i=n>=4&&r>=4?Math.min(n-3,4):0;return{sourceSampleCount:n,targetSampleCount:r,baseCount:i,hypothesisCount:5+i*r**4}}function Me(e,t){let{id:n,source:i,targetPositions:a,initialState:o,state:s,parameters:c,maximumDistance:l,targetIndex:u,maximumDistanceSquared:d,weightExpression:f,targetNormals:p}=t,{sourceSampleCount:m,targetSampleCount:h,baseCount:g,hypothesisCount:_}=je(i.length,a.length),v=r(e,`${n}-source-samples`,`float32x3`,m),y=r(e,`${n}-target-samples`,`float32x3`,h),b=r(e,`${n}-target-sample-rows`,`uint32`,h),x=r(e,`${n}-frames`,`float32x3`,8),S=r(e,`${n}-scores`,`uint32`,_),C=r(e,`${n}-best-score`,`uint32`,1),w=r(e,`${n}-tied-indices`,`uint32`,_),E=r(e,`${n}-best-index`,`uint32`,1),D=T(e,{id:`${n}-sample`,length:Math.max(m,h),inputs:{source:i,targetPositions:a,...u},outputs:{sourceSamples:v,targetSamples:y,targetSampleRows:b},declarations:`
// floor(index * rowCount / sampleCount) without overflow for uint32 row counts.
fn getCoarseSampleRow(index: u32, rowCount: u32, sampleCount: u32) -> u32 {
  return index * (rowCount / sampleCount) + (index * (rowCount % sampleCount)) / sampleCount;
}
`,body:`
if (index < ${m}u) {
  let row = getCoarseSampleRow(index, ${i.length}u, ${m}u);
  writeSourceSamples(index, readSource(row));
}
if (index < ${h}u) {
  let eligibleCount = ${u?`readOffsets(${u.offsets.length-1}u)`:`${a.length}u`};
  let sampleCount = min(eligibleCount, ${h}u);
  // The row ID marks padding. Keep the coordinates finite so the shader needs no NaN constant.
  var point = vec3f(0.0);
  var targetRow = 0xffffffffu;
  if (index < sampleCount) {
    let row = getCoarseSampleRow(index, eligibleCount, sampleCount);
    targetRow = ${u?`readSortedIndices(row)`:`row`};
    point = readTargetPositions(targetRow);
  }
  writeTargetSamples(index, point);
  writeTargetSampleRows(index, targetRow);
}
`});D.push(...T(e,{id:`${n}-pca`,length:2,inputs:{sourceSamples:v,targetSamples:y,targetSampleRows:b},outputs:{frames:x},declarations:Oe(m,h),body:`writeCoarseFrame(index);`}));let O={initialState:o,sourceSamples:v,targetSamples:y,targetSampleRows:b,frames:x,...c?{parameters:c}:{}},k=ke(m,h,g);return D.push(...T(e,{id:`${n}-score`,length:_,inputs:{...O,...p?{targetNormals:p}:{}},outputs:{scores:S},declarations:k+Y,body:Ae(m,h,l,d,f,!!p)}),...new F({id:`${n}-score-minimum`,input:S,output:C,operation:`min`}).getCommandNodes(e),...T(e,{id:`${n}-select`,length:_,inputs:{scores:S,bestScore:C},outputs:{tiedIndices:w},body:`writeTiedIndices(index, select(0xffffffffu, index, readScores(index) == readBestScore(0u)));`}),...new F({id:`${n}-index-minimum`,input:w,output:E,operation:`min`}).getCommandNodes(e),...T(e,{id:`${n}-initialize`,length:1,inputs:{...O,bestIndex:E},outputs:{state:s},declarations:k,body:`
for (var entry = 0u; entry < 17u; entry++) { writeState(entry, readInitialState(entry)); }
let hypothesis = readBestIndex(0u);
if (hypothesis == 0u || hypothesis >= ${_}u) { return; }
let pose = getCoarsePose(hypothesis, ${l});
if (!pose.valid) { return; }
for (var column = 0u; column < 3u; column++) {
  for (var row = 0u; row < 3u; row++) {
    writeState(column * 4u + row, pose.rotation[column][row]);
  }
  writeState(12u + column, pose.translation[column]);
}
`})),D}function Ne(t,n){let{id:r,sourceCount:i,sortId:a,work:o,proposal:s,trimState:{progress:c,acceptedState:l}}=n,u=o.flatMap(e=>{if(e.type!==`compute`)return[];let t=e.workload?.maximumInvocationCount,n=e.kernel?.workgroupSize[0];if(t!==void 0&&n!==void 0)return[[t,n]];let o=e.id.slice(a.length),s=i<=256;return R(r,e.id.startsWith(a)&&(s?o===`-bitonic-local`||o===`-copy-pair`:/^-radix-digit-\d+-(?:histogram|scatter)$/.test(o)),`trim work node ${e.id} must declare dispatch geometry or be a supported packed GPUSort phase`),[[s?1:i,256]]}),d=e(t,{id:`${r}-dispatch`,operation:r,shapes:u}),f=e=>`
${d.armWGSL}
if (readProgress(${e}u) == 0u) { ${d.disarmWGSL} }`,p=T(t,{id:r,length:1,inputs:s?{proposal:s}:{progress:c},outputs:{dispatch:d.view,...s?{progress:c,acceptedState:l}:{}},body:s?`
if (readProgress(0u) != 0u && readProposal(16u) >= 2.0) {
  // A failed solve copied the previous pose. Its already-ranked correspondence is current.
  writeAcceptedState(16u, readProposal(16u));
  writeProgress(0u, 0u);
}
${f(0)}`:f(1)}),m=0;return[...p,...o.map(e=>{if(e.type!==`compute`)return e;let{condition:t,extraResources:n}=d.getGate(m++);return{...e,condition:t,resources:[...e.resources??[],...n]}})]}function Pe(e,t){let{id:n,iteration:r,maximumIterations:i,minimumFitCount:a,trimState:o,proposal:s,moments:c,history:l}=t;return T(e,{id:n,length:1,inputs:{proposal:s,moments:c},outputs:{...o,...r>0?{history:l}:{}},body:`
if (readProgress(0u) == 0u) { return; }
let count = readMoments(0u);
let supported = count >= ${a}.0;
let code = readProposal(16u);
if (supported || ${r===0}) {
  for (var entry = 0u; entry < 16u; entry++) { writeAcceptedState(entry, readProposal(entry)); }
  let residual = sqrt(readMoments(2u) / max(readMoments(1u), 1e-30));
  writeFrozenHistory(0u, vec3f(count, residual, 0.0));
  writeAcceptedState(16u, code);
}
if (!supported) {
  writeAcceptedState(16u, 2.0);
  writeProgress(0u, 0u);
  ${r===0?``:`
  writeProgress(1u, 1u);
  // Preserve the attempted round's pre-update diagnostics and report no accepted step.
  let previousHistory = readHistory(${r-1}u);
  writeHistory(${r-1}u, vec3f(previousHistory.xy, 0.0));`}
} else if (code == 0.0 || ${r===i}) {
  writeProgress(0u, 0u);
}
`})}var Fe=512,Ie=12,Le=16777216,Re=16777216,ze=715827872,Be=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];function Ve(e){if(e!=null)return Object.freeze(e.length===16?Array.from({length:16},(t,n)=>Object.hasOwn(e,n)?e[n]:NaN):[])}function He(e,t){let n=t.initialTransform??Be;R(e,n.length===16&&n.every(e=>Number.isFinite(e)&&Number.isFinite(Math.fround(e))),`initialTransform must hold 16 finite float32 numbers`),R(e,n[3]===0&&n[7]===0&&n[11]===0&&n[15]===1,`initialTransform must be a column-major rigid transform with bottom row 0, 0, 0, 1`);for(let t=0;t<3;t++)for(let r=0;r<3;r++){let i=0;for(let e=0;e<3;e++)i+=n[t*4+e]*n[r*4+e];R(e,Math.abs(i-Number(t===r))<1e-4,`initialTransform rotation must be orthonormal`)}let r=n[0]*(n[5]*n[10]-n[9]*n[6])-n[4]*(n[1]*n[10]-n[9]*n[2])+n[8]*(n[1]*n[6]-n[5]*n[2]);R(e,r>0,`initialTransform rotation must not be a reflection`),t.origin&&R(e,t.origin.every(Number.isFinite),`origin must hold finite numbers`);let i=t.origin?O(n,t.origin):n;return R(e,i.every(e=>Number.isFinite(Math.fround(e))),`initialTransform in the local frame must hold 16 finite float32 values`),i}var Ue=[`parameters`,`id`,`source`,`target`,`origin`,`initialTransform`,`maximumDistance`,`targetGrid`,`metric`,`targetNormals`,`sourceCovariance`,`targetCovariance`,`robust`,`overlapRatio`,`globalAlignment`,`maximumIterations`,`translationTolerance`,`rotationTolerance`,`output`],We=[`transform`,`history`,`inlierMask`,`status`,`globalAlignment`],Ge=class{props;id;maximumIterations;estimatedCommandNodeCount;localInitialTransform;trimmedPointCount;constructor(e){let t=o(e,Ue);this.id=t.id??`gpu-pointcloud-icp`;let n=t.targetGrid&&o(t.targetGrid,[`origin`,`cellSize`,`dimensions`]),r=t.output&&o(t.output,We),i=r?.globalAlignment;R(this.id,i===void 0||typeof i==`object`&&!!i&&!Array.isArray(i),`output.globalAlignment must be a status container object`);let a=i&&o(i,[`status`]).status;R(this.id,a===void 0||typeof a==`object`&&!!a&&!Array.isArray(a),`output.globalAlignment.status must be a status object`);let c=a&&s(this.id,a,[`approximation`],`output.globalAlignment.status`),l=Object.freeze({...t,...n&&{targetGrid:Object.freeze({...n,origin:Array.isArray(n.origin)?Object.freeze(n.origin.slice()):n.origin,dimensions:Array.isArray(n.dimensions)?Object.freeze(n.dimensions.slice()):n.dimensions})},...t.origin&&{origin:Object.freeze([...t.origin])},...t.initialTransform!=null&&{initialTransform:Ve(t.initialTransform)},...t.robust&&typeof t.robust==`object`&&{robust:o(t.robust,[`method`,`scale`])},output:r&&Object.freeze({transform:r.transform,history:r.history,inlierMask:r.inlierMask,status:r.status,...c&&{globalAlignment:Object.freeze({status:c})}})});R(this.id,l.globalAlignment===void 0||typeof l.globalAlignment==`boolean`,`globalAlignment must be a boolean`);let g=l.metric===`generalized`;g?R(this.id,!l.globalAlignment,`globalAlignment must be false or omitted for metric 'generalized'`):R(this.id,l.sourceCovariance===void 0&&l.targetCovariance===void 0,`sourceCovariance and targetCovariance require metric 'generalized'`),f(this.id,l,{source:{required:!0,viewType:`data`,formats:[`float32x3`]},target:{required:!0,viewType:`data`,formats:[`float32x3`]},targetNormals:{required:!1,viewType:`data`,formats:[`float32x3`]},sourceCovariance:{required:g,viewType:`data`,formats:[`float32`]},targetCovariance:{required:g,viewType:`data`,formats:[`float32`]},parameters:{required:!1,viewType:`data`,formats:[`float32`]},"output.transform":{required:!0,viewType:`data`,formats:[`float32`]},"output.history":{required:!0,viewType:`data`,formats:[`float32x3`]},"output.inlierMask":{required:!0,viewType:`data`,formats:[`uint32`]},"output.status":{required:!0,viewType:`data`,formats:[`uint32`]},"output.globalAlignment.status.approximation":{required:l.globalAlignment===!0||i!==void 0,viewType:`data`,formats:[`uint32`]}}),g&&(d(this.id,`source.length for generalized ICP`,l.source.length,Re),d(this.id,`target.length for generalized ICP`,l.target.length,ze),u(this.id,`sourceCovariance`,l.sourceCovariance,l.source.length*6),u(this.id,`targetCovariance`,l.targetCovariance,l.target.length*6)),this.props=l;let _=l.output.globalAlignment?.status.approximation;w(this.id,{source:l.source,target:l.target,targetNormals:l.metric===`point-to-plane`?l.targetNormals:void 0,sourceCovariance:l.sourceCovariance,targetCovariance:l.targetCovariance,parameters:l.parameters},{transform:l.output.transform,history:l.output.history,inlierMask:l.output.inlierMask,status:l.output.status,approximation:_},[{outputs:{transform:l.output.transform,status:l.output.status,approximation:_}},{inputs:{parameters:l.parameters},outputs:{history:l.output.history}},{inputs:{targetNormals:l.metric===`point-to-plane`?l.targetNormals:void 0},outputs:{inlierMask:l.output.inlierMask}}]),this.maximumIterations=l.maximumIterations??20,p(this.id,`maximumIterations`,this.maximumIterations,1,100),l.overlapRatio!==void 0&&(R(this.id,Number.isFinite(l.overlapRatio)&&l.overlapRatio>0&&l.overlapRatio<=1,`overlapRatio must be in (0, 1]`),R(this.id,l.metric===void 0||l.metric===`point-to-point`,`overlapRatio requires metric 'point-to-point'`),R(this.id,l.robust===void 0,`overlapRatio requires robust to be omitted`),d(this.id,`source.length for overlapRatio`,l.source.length,Le)),this.trimmedPointCount=l.overlapRatio===void 0?void 0:Math.ceil(l.source.length*l.overlapRatio);let v=Math.ceil((this.trimmedPointCount??l.source.length)/256),y=0;for(;v>1;)v=Math.ceil(v/256),y++;let x=4+this.maximumIterations*(4+y*2)+(l.targetGrid?Fe:0)+(this.trimmedPointCount!==void 0&&l.source.length>0?7+2*(this.maximumIterations+1+y)+(this.maximumIterations+2)*72:0)+(l.globalAlignment?16:0);this.estimatedCommandNodeCount=g?9+this.maximumIterations*(5+y)+(l.targetGrid?Fe:0):x,m(this.id,this.estimatedCommandNodeCount),h(this.id,`maximumDistance`,l.maximumDistance),R(this.id,l.maximumDistance>0&&Math.fround(l.maximumDistance**2)>0&&Number.isFinite(Math.fround(l.maximumDistance**2)),`maximumDistance must be positive with a finite nonzero float32 square`),h(this.id,`translationTolerance`,l.translationTolerance??1e-5,0),h(this.id,`rotationTolerance`,l.rotationTolerance??1e-5,0),u(this.id,`transform`,l.output.transform,16),u(this.id,`history`,l.output.history,this.maximumIterations),u(this.id,`inlierMask`,l.output.inlierMask,l.source.length),u(this.id,`status`,l.output.status,1),_&&u(this.id,`output.globalAlignment.status.approximation`,_,1),I(this.id,`metric`,l.metric??`point-to-point`,[`point-to-point`,`point-to-plane`,`generalized`]),l.metric===`point-to-plane`&&R(this.id,l.targetNormals?.length===l.target.length,`targetNormals must hold one row per target point for the point-to-plane metric`),l.robust&&(I(this.id,`robust.method`,l.robust.method,[`huber`,`tukey`]),h(this.id,`robust.scale`,l.robust.scale),R(this.id,Math.fround(l.robust.scale)>0,`robust.scale must be positive`),l.robust.method===`tukey`&&R(this.id,Math.fround(l.robust.scale**2)>0&&Number.isFinite(Math.fround(l.robust.scale**2)),`robust.scale must have a finite nonzero float32 square for the tukey method`)),this.localInitialTransform=He(this.id,l),l.parameters&&u(this.id,`parameters`,l.parameters,22),l.targetGrid?b(this.id,`targetGrid`,l.targetGrid):R(this.id,l.source.length*l.target.length<=D,`source x target is ${l.source.length*l.target.length}, above the ${D} limit of a search without an index; pass targetGrid`)}getAbsoluteTransform(e){return this.props.origin?k(e,this.props.origin):Array.from(e)}getCommandNodes(e){if(this.props.metric===`generalized`)return Ee(e,this.id,{...this.props,sourceCovariance:this.props.sourceCovariance,targetCovariance:this.props.targetCovariance},this.maximumIterations,this.localInitialTransform,{converged:0,iterationLimit:1,insufficientMatches:2,degenerate:3,invalidCovariance:5});let{source:t,target:i,parameters:a,output:{transform:o,history:s,inlierMask:l,status:u}}=this.props,d=this.props.output.globalAlignment?.status.approximation,f=this.trimmedPointCount!==void 0&&t.length>0,p=this.trimmedPointCount??t.length,m=Math.max(3,this.trimmedPointCount??3),h=Math.ceil(p/256),v=this.props.globalAlignment&&t.length>=3&&i.length>=3?je(t.length,i.length):void 0;M(e,this.id,{source:t,target:i,transform:o,history:s,inlierMask:l,status:u,approximation:d,parameters:a,targetNormals:this.props.metric===`point-to-plane`?this.props.targetNormals:void 0}),C(e,this.id,{"ICP matches":t.length*12,"ICP weights and match IDs":t.length*4,"ICP block moments":h*(this.props.metric===`point-to-plane`?48:18)*4,"ICP state":68,...f&&{"ICP trim keys and rows":t.length*4,"ICP trim sort histogram":Math.ceil(t.length/256)*16*4,"ICP trim indirect dispatch slots":912},...v&&{"ICP coarse source samples":v.sourceSampleCount*12,"ICP coarse target samples":v.targetSampleCount*12,"ICP coarse target sample rows":v.targetSampleCount*4,"ICP coarse PCA frames":96,"ICP coarse hypothesis scores and IDs":v.hypothesisCount*4}}),this.props.targetGrid&&y(e,this.id,i,this.props.targetGrid.dimensions),N(e,this.id,Ie,1);let b=[0,1].map(t=>r(e,`${this.id}-state-${t}`,`float32`,17)),S=r(e,`${this.id}-matches`,`float32x3`,t.length),w=this.props.metric===`point-to-plane`,E=w?r(e,`${this.id}-match-ids`,`uint32`,t.length):void 0,D=f?{residualKeys:r(e,`${this.id}-residual-keys`,`uint32`,t.length),sourceRows:r(e,`${this.id}-source-rows`,`uint32`,t.length),rankedKeys:r(e,`${this.id}-ranked-keys`,`uint32`,t.length),rankedRows:r(e,`${this.id}-ranked-rows`,`uint32`,t.length)}:void 0,O=D?{progress:r(e,`${this.id}-trim-progress`,`uint32`,2),acceptedState:r(e,`${this.id}-trim-accepted`,`float32`,17),frozenHistory:r(e,`${this.id}-trim-frozen-history`,`float32x3`,1)}:void 0,k=D?void 0:r(e,`${this.id}-weights`,`float32`,t.length),A=r(e,`${this.id}-moments`,`float32`,h*(w?48:18)),j=[A],F=[],I=h;for(;I>1;)F.push(I),I=Math.ceil(I/256),j.push(r(e,`${this.id}-moment-level-${j.length}`,`float32`,I*(w?48:18)));let L=j.at(-1),R=this.localInitialTransform,z=v?r(e,`${this.id}-caller-state`,`float32`,17):b[0],B=T(e,{id:`${this.id}-initialize`,length:1,inputs:a?{parameters:a}:{},outputs:{state:z},body:a?`for (var entry = 0u; entry < 16u; entry++) { writeState(entry, readParameters(entry + 6u)); } writeState(16u, 1.0);`:`${R.map((e,t)=>`writeState(${t}u, ${Math.fround(e)});`).join(`
`)} writeState(16u, 1.0);`}),V=`let rotation = mat3x3f(vec3f(readState(0u),readState(1u),readState(2u)), vec3f(readState(4u),readState(5u),readState(6u)), vec3f(readState(8u),readState(9u),readState(10u)));
let translation = vec3f(readState(12u),readState(13u),readState(14u));`,H=this.props.targetGrid?x(e,`${this.id}-target-index`,i,this.props.targetGrid,!1,`north`,void 0,!0):void 0;H&&B.push(...H.nodes);let U=a?`readParameters(0u)`:n(this.props.maximumDistance),W=a?`readParameters(1u)`:n(this.props.maximumDistance**2),G=this.props.robust,K=G?G.method===`huber`?`min(1.0,getScaledQuotient(${a?`readParameters(2u)`:Math.fround(G.scale)},max(sqrt(distanceSquared),1e-30),1.0,0))`:`pow(max(0.0,1.0-getScaledQuotient(distanceSquared,${a?`readParameters(3u)`:Math.fround(G.scale**2)},1.0,0)),2.0)`:`1.0`;v&&B.push(...Me(e,{id:`${this.id}-coarse`,source:t,targetPositions:i,initialState:z,state:b[0],parameters:a,maximumDistance:U,maximumDistanceSquared:W,weightExpression:K,targetNormals:w?this.props.targetNormals:void 0,targetIndex:H&&{sortedIndices:H.sortedIndices,offsets:H.offsets}})),D&&O&&B.push(...T(e,{id:`${this.id}-source-rows`,length:t.length,inputs:{},outputs:{sourceRows:D.sourceRows,progress:O.progress},body:`writeSourceRows(index, index); if (index == 0u) { writeProgress(0u, 1u); writeProgress(1u, 0u); }`}));let ne=ue(V,U,W,i.length,this.props.targetGrid,H),re=D?`writeResidualKeys(index, select(0xffffffffu, bitcast<u32>(distanceSquared) & 0x7fffffffu, nearestId != 0xffffffffu));`:`let weight=select(0.0,${K},nearestId!=0xffffffffu);
writeWeights(index,weight);`,ie=D?`for(var rank=index*256u;rank<min((index+1u)*256u,${p}u);rank++){
 if(readRankedKeys(rank)==0xffffffffu){break;}
 let point=readRankedRows(rank);let weight=1.0;count++;`:`for(var point=index*256u;point<min((index+1u)*256u,${t.length}u);point++){
 let weight=readWeights(point);if(weight<=0.0){continue;}count++;`,q=(n,r)=>{let o=T(e,{id:`${this.id}-match-${n}`,length:t.length,inputs:{source:t,...a?{parameters:a}:{},targetPositions:i,state:r,...H?{sortedIndices:H.sortedIndices,offsets:H.offsets}:{}},outputs:{...D?{residualKeys:D.residualKeys}:{weights:k},...E?{matchIds:E}:{matches:S}},declarations:Y+(H?.declarations??``),body:`${ne}${re}${E?`writeMatchIds(index,nearestId);`:`writeMatches(index,nearest);`}`});return D&&o.push(...new c({id:`${this.id}-trim-${n}`,keys:D.residualKeys,values:D.sourceRows,outputKeys:D.rankedKeys,outputValues:D.rankedRows,algorithm:t.length<=256?`bitonic`:`radix`}).getCommandNodes(e)),o},J=n=>{let r=b[n%2],a=q(n,r);a.push(...T(e,{id:`${this.id}-moments-${n}`,length:h,inputs:{source:t,...w?{targetPositions:i}:{matches:S},...D?{rankedKeys:D.rankedKeys,rankedRows:D.rankedRows}:{weights:k},state:r,...E?{matchIds:E,targetNormals:this.props.targetNormals}:{}},outputs:{moments:A},declarations:w?`fn readMatches(row: u32) -> vec3f { return readTargetPositions(readMatchIds(row)); }`:void 0,body:w?ce(V,t.length):`${V}
var count=0u;var weightSum=0.0;var residualSum=0.0;var sourceMean=vec3f(0.0);var targetMean=vec3f(0.0);
var covariance=mat3x3f(vec3f(0.0),vec3f(0.0),vec3f(0.0));
${ie}
 let transformed=rotation*readSource(point)+translation;let matched=readMatches(point);
 let sourceDelta=transformed-sourceMean;weightSum+=weight;sourceMean+=sourceDelta*(weight/weightSum);targetMean+=(matched-targetMean)*(weight/weightSum);
 let targetDelta=matched-targetMean;
 covariance+=mat3x3f(sourceDelta*targetDelta.x,sourceDelta*targetDelta.y,sourceDelta*targetDelta.z)*weight;
 let difference=matched-transformed;residualSum+=weight*dot(difference,difference);
}
let base=index*18u;writeMoments(base,f32(count));writeMoments(base+1u,weightSum);writeMoments(base+2u,residualSum);
for(var axis=0u;axis<3u;axis++){writeMoments(base+3u+axis,sourceMean[axis]);writeMoments(base+6u+axis,targetMean[axis]);}
for(var column=0u;column<3u;column++){for(var row=0u;row<3u;row++){writeMoments(base+9u+column*3u+row,covariance[column][row]);}}`}));for(let[t,r]of F.entries())a.push(...P(e,{id:`${this.id}-merge-${n}-${t}`,length:Math.ceil(r/256),inputs:{partials:j[t]},outputs:{moments:j[t+1]},runtimeWords:[r],body:de(w)}));O?B.push(...Ne(e,{id:`${this.id}-trim-gate-${n}`,sourceCount:t.length,sortId:`${this.id}-trim-${n}`,trimState:O,proposal:r,work:a}),...Pe(e,{id:`${this.id}-trim-checkpoint-${n}`,iteration:n,maximumIterations:this.maximumIterations,minimumFitCount:m,trimState:O,proposal:r,moments:L,history:s})):B.push(...a)};for(let t=0;t<this.maximumIterations;t++)J(t),B.push(...P(e,{id:`${this.id}-solve-${t}`,length:1,runtimeWords:[t,+!!h],inputs:{moments:L,state:b[t%2],...a?{parameters:a}:{},...O?{progress:O.progress,frozenHistory:O.frozenHistory}:{}},outputs:{next:b[(t+1)%2],history:s},declarations:w?void 0:_+g(4),body:w?le(V,`readDispatchParameter(1u)`,`readDispatchParameter(0u)`,a?`readParameters(4u)`:this.props.translationTolerance??1e-5,a?`readParameters(5u)`:this.props.rotationTolerance??1e-5):`${O?`
if (readProgress(0u) == 0u) {
  writeHistory(readDispatchParameter(0u), readFrozenHistory(0u));
  return;
}
`:``}${V}
for (var entry = 0u; entry < 17u; entry++) { writeNext(entry, readState(entry)); }
var count=0u;var weightSum=0.0;var residualSum=0.0;var sourceMean=vec3f(0.0);var targetMean=vec3f(0.0);
var covariance=mat3x3f(vec3f(0.0),vec3f(0.0),vec3f(0.0));
for(var batchIndex=0u;batchIndex<readDispatchParameter(1u);batchIndex++){
 let base=batchIndex*18u;let weight=readMoments(base+1u);if(weight<=0.0){continue;}
 count+=u32(readMoments(base));residualSum+=readMoments(base+2u);
 let firstMean=vec3f(readMoments(base+3u),readMoments(base+4u),readMoments(base+5u));
 let secondMean=vec3f(readMoments(base+6u),readMoments(base+7u),readMoments(base+8u));
 let firstDelta=firstMean-sourceMean;let secondDelta=secondMean-targetMean;
 let nextWeight=weightSum+weight;
 covariance+=mat3x3f(firstDelta*secondDelta.x,firstDelta*secondDelta.y,firstDelta*secondDelta.z)*(weightSum*weight/nextWeight);
 for(var column=0u;column<3u;column++){for(var row=0u;row<3u;row++){covariance[column][row]+=readMoments(base+9u+column*3u+row);}}
 sourceMean+=firstDelta*(weight/nextWeight);targetMean+=secondDelta*(weight/nextWeight);weightSum=nextWeight;
}
let residual=sqrt(residualSum/max(weightSum,1e-30));
writeHistory(readDispatchParameter(0u),vec3f(f32(count),residual,0.0));
if(readState(16u)!=1.0){return;}if(count<${m}u||weightSum<=0.0){writeNext(16u,2.0);return;}
covariance*=1.0/weightSum;
${te}
if (decomposition.status != 0u) { writeNext(16u,4.0); return; }
let largest = decomposition.values[3];
let runnerUp = decomposition.values[2];
if (!(largest - runnerUp > max(abs(largest) * 1e-6,1e-30))) { writeNext(16u,3.0); return; }
${ee}
let deltaTranslation = targetMean - deltaRotation * sourceMean;
let updatedRotation = deltaRotation * rotation; let updatedTranslation = deltaRotation * translation + deltaTranslation;
for (var column = 0u; column < 3u; column++) { for (var row = 0u; row < 3u; row++) { writeNext(column*4u+row, updatedRotation[column][row]); } }
writeNext(12u,updatedTranslation.x); writeNext(13u,updatedTranslation.y); writeNext(14u,updatedTranslation.z);
let step = length(deltaTranslation);
let rotationStep = max(max(length(deltaRotation[0]-vec3f(1,0,0)),length(deltaRotation[1]-vec3f(0,1,0))),length(deltaRotation[2]-vec3f(0,0,1)));
if (step <= ${a?`readParameters(4u)`:Math.fround(this.props.translationTolerance??1e-5)} && rotationStep <= ${a?`readParameters(5u)`:Math.fround(this.props.rotationTolerance??1e-5)}) { writeNext(16u,0.0); }
writeHistory(readDispatchParameter(0u),vec3f(f32(count),residual,step));`}));return O?(J(this.maximumIterations),B.push(...Ne(e,{id:`${this.id}-trim-rollback-gate`,sourceCount:t.length,sortId:`${this.id}-trim-rollback`,trimState:O,work:q(`rollback`,O.acceptedState)}))):B.push(...q(this.maximumIterations,b[this.maximumIterations%2])),E&&B.push(...T(e,{id:`${this.id}-final-plane-mask`,length:t.length,inputs:{weights:k,matchIds:E,targetNormals:this.props.targetNormals},outputs:{inlierMask:l},body:`var valid=false;if(readWeights(index)>0.0){let normal=safeNormal(readTargetNormals(readMatchIds(index)));valid=dot(normal,normal)>0.5;}writeInlierMask(index,u32(valid));`})),E||B.push(...T(e,{id:`${this.id}-final-mask`,length:t.length,inputs:D?{rankedKeys:D.rankedKeys,rankedRows:D.rankedRows}:{weights:k},outputs:{inlierMask:l},body:D?`writeInlierMask(readRankedRows(index), u32(index < ${p}u && readRankedKeys(index) != 0xffffffffu));`:`writeInlierMask(index, u32(readWeights(index) > 0.0));`})),B.push(...T(e,{id:`${this.id}-publish`,length:1,inputs:{state:O?.acceptedState??b[this.maximumIterations%2]},outputs:{transform:o,status:u,...d?{approximation:d}:{}},body:`for (var entry = 0u; entry < 16u; entry++) { writeTransform(entry,readState(entry)); } writeStatus(0u,u32(readState(16u)));`+(d?` writeApproximation(0u, ${+!!this.props.globalAlignment}u);`:``)})),B}},Z=64,Ke=class{id;points;transform;footprint;constructor(e,t,n,r){this.id=e,this.points=t,this.transform=n,this.footprint=r}getCommandNodes(e){let{id:t,points:n,transform:r,footprint:o}=this,s=ie(t,o.length,Z,e.device.limits.maxComputeWorkgroupsPerDimension),c=`
const pointsOffset: u32 = ${i(n)}u;
const transformOffset: u32 = ${i(r)}u;
const footprintOffset: u32 = ${i(o)}u;
@group(0) @binding(0) var<storage, read> points: array<f32>;
@group(0) @binding(1) var<storage, read> transform: array<f32>;
@group(0) @binding(2) var<storage, read_write> footprint: array<f32>;
@compute @workgroup_size(${Z})
fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${re(s,Z)}
  if (index >= ${o.length}u) { return; }
  let point = vec4f(
    points[pointsOffset + index * 3u],
    points[pointsOffset + index * 3u + 1u],
    points[pointsOffset + index * 3u + 2u],
    1.0
  );
  for (var component = 0u; component < 2u; component++) {
    var sum = 0.0;
    for (var column = 0u; column < 4u; column++) {
      sum += transform[transformOffset + column * 4u + component] * point[column];
    }
    footprint[footprintOffset + index * 2u + component] = sum;
  }
}`;return[L({id:t,resources:[{buffer:n,usage:`storage-read`},{buffer:r,usage:`storage-read`},{buffer:o,usage:`storage-read-write`}],workload:{operation:`TransformedPoints`,variant:`xy`,commandCount:1,maximumWorkgroupCount:s.x*s.y*s.z,maximumInvocationCount:s.x*s.y*s.z*Z,readByteLength:o.length*12,writeByteLength:o.length*8},compile:({device:e})=>{let i=new ne(e,{id:t,source:c,shaderLayout:{bindings:[`points`,`transform`,`footprint`].map((e,t)=>({name:e,type:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:t})=>{let c={points:a(n,t),transform:a(r,t),footprint:a(o,t)};i.dispatch(e,{bindings:c,...s})},destroy:()=>i.destroy()}}})]}};function qe(e,t,n,r){let i=e.allocate(t,`float32x2`,n.length);return e.graph.add(new Ke(`${t}-transform`,n.view,r.view,i.view)),i}var Je=9e3,Q=1500,$=400,Ye=4,Xe=[.66,.07,.97,.3],Ze=[.62,.66,.76],Qe=[.3,.7,1],$e=[1,.6,.2],et=[.832,-.555],tt=6;function nt(e){return e===void 0||(e&tt)!==0}function rt({random:e,world:t}){let n=K(e,t.width,Je),r=new Float32Array(Q*3);for(let e=0;e<Q;e++)r.set(n.positions.subarray(e*6*3,e*6*3+3),e*3);return{width:t.width,target:r,rmseTop:.05}}var it=z({parameters:q,caption:`The King County scan (gray), a rotated and shifted copy of it (blue) and that copy after ICP (orange); the curve is the RMSE per iteration. Closest-point matching on this nearly flat terrain approaches the scan gradually, so a large rotation may not be fully undone within the iterations.`,createInputs:rt,build(e,t,n){let r=e.upload(`target`,`float32x3`,t.target),i=e.upload(`source`,`float32x3`,new Float32Array(Q*3)),a=e.allocate(`transform`,`float32`,16),o=e.allocate(`history`,`float32x3`,n.iterations),s=e.allocate(`status`,`uint32`,1);e.graph.add(new Ge({source:i.view,target:r.view,maximumDistance:n.maximumDistance,maximumIterations:n.iterations,output:{transform:a.view,history:o.view,inlierMask:e.allocate(`inlier-mask`,`uint32`,Q).view,status:s.view}}));let c=at(e),l=qe(e,`aligned-footprint`,i,a);return{outputs:{target:qe(e,`target-footprint`,r,c),initial:qe(e,`initial-footprint`,i,c),aligned:ae(e,`converged-footprint`,l,s,Q,{components:2,statusIndex:0,invalidBits:tt}),status:s,rmse:G(e,`rmse`,o,n.iterations,{componentStart:1})},update:e=>{let n=e.rotation*Math.PI/180,r=t.width/2,a=0,o=Float32Array.from({length:Q*3},(i,a)=>{let o=Math.floor(a/3),s=t.target[o*3]-r,c=t.target[o*3+1]-.5;return a%3==0?r+s*Math.cos(n)-c*Math.sin(n)+e.shift*et[0]:a%3==1?.5+s*Math.sin(n)+c*Math.cos(n)+e.shift*et[1]:t.target[a]});for(let e=0;e<Q;e++)a+=(o[e*3]-t.target[e*3])**2+(o[e*3+1]-t.target[e*3+1])**2;t.rmseTop=Math.max(Math.sqrt(a/Q),.01),i.write(o)}}},rebuildOn:[`iterations`,`maximumDistance`],async afterRun({outputs:e,upload:t,values:n}){let r=await e.status.buffer.readAsync(),i=new Uint32Array(r.buffer.slice(r.byteOffset,r.byteOffset+r.byteLength))[0],a=await e.aligned.buffer.readAsync(),o=new Float32Array(a.buffer.slice(a.byteOffset,a.byteOffset+a.byteLength)),s=await e.initial.buffer.readAsync(),c=new Float32Array(s.buffer.slice(s.byteOffset,s.byteOffset+s.byteLength)),l=[];for(let e=0;e<$;e+=Ye)l.push(c[e*2],c[e*2+1],o[e*2],o[e*2+1]);return{links:t(`links`,`float32x4`,Float32Array.from(l)),iterations:n.iterations,status:i}},interaction:B(q,{kind:`pad`,hint:`rotate across, shift up`,x:`rotation`,y:`shift`,decorate:(e,t,{inputs:n,outputs:r,peek:i})=>{let a=n.width/2,o=[],s=e.rotation*Math.PI/180;for(let e=0;e<=12;e++){let t=e/12*s;o.push(a+Math.cos(t)*.12,.5+Math.sin(t)*.12)}let c=i(r.rmse),l=i(r.status)?.[0];return{glyphs:[{shape:`crosshair`,at:[a,.5],size:6},{shape:`polyline`,points:o}],readout:`${J(l)}${nt(l)?` (alignment hidden)`:``} · rotation ${e.rotation}° · shift ${e.shift.toFixed(3)}${c?` · RMSE ${c[0].toFixed(3)} -> ${c[c.length-1].toFixed(3)}`:``}`}}}),draw:({inputs:e,outputs:t,extra:n,theme:r,world:i})=>{let a=U(i,Xe),o=H({rectangle:a,x:{range:[1,Math.max(2,n?.iterations??2)],ticks:3,title:`iteration`},y:{range:[0,e.rmseTop],ticks:2,title:`RMSE`}});return[{layer:`dots`,context:!0,positions:t.target,count:$,color:[...Ze,.9],radius:5.2},{layer:`dots`,context:!0,positions:t.initial,count:$,color:[...Qe,.95],radius:2.6},...n?[{layer:`lines`,segments:n.links,color:[...r.ink,.6],radius:.9}]:[],{layer:`dots`,positions:t.aligned,count:$,color:[...$e,1],radius:2.6},{layer:`text`,...o.grid},{layer:`chart`,kind:`line`,values:t.rmse,range:[0,e.rmseTop],rectangle:Xe,radius:2.4,color:[.3,.75,1,1]},{layer:`text`,...V(o,W({corner:`top-left`,entries:[{label:`target`,swatch:Ze},{label:`source before ICP`,swatch:Qe},{label:`source after ICP: ${J(n?.status)}${nt(n?.status)?` (hidden)`:``}`,swatch:$e}]}))}]}});function at(e){return e.upload(`identity`,`float32`,Float32Array.from({length:16},(e,t)=>+(t%5==0)))}export{it as default};