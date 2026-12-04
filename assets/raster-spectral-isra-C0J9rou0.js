import{s as e}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{o as n,r,s as i}from"./spectral-unmixing-parameters-BFNQXQT6.js";import{d as a,n as o}from"./construction-snapshot-DoJVhTks.js";import{_ as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as c,o as l,t as u}from"./raster-kernel-utils-DFXVd3el.js";import{n as d}from"./raster-binding-validation-DX5ukTOn.js";import{n as f}from"./define-run-CmSjKmXo.js";import{c as p}from"./pointer-overlay-BrluZLp7.js";import{Lc as m}from"./entry-preview-BpX85BBF.js";import{i as h,r as g}from"./gestures-1xRYRQUE.js";var _=2**-63;function v(t,n,i,o){let{bandCount:s,cellCount:l,endmemberCount:f,output:p}=i,m=`GPURasterSpectralISRA`;d(t,n,[],{"cellCount status scratch":l*16});let h=a(t,`${n}-diagnostics`,`uint32`,l*4);return[e(t,{id:`${n}-solve`,operation:m,invocationCount:l,workgroupSize:64,bindings:[c(`values`,i.values),c(`endmembers`,i.endmembers),c(`parameters`,i.parameters),...i.mask?[c(`mask`,i.mask)]:[],c(`abundances`,p.abundances,!0),c(`residual`,p.residual,!0),c(`diagnostics`,h,!0)],declarations:`
const BAND_COUNT: u32 = ${s}u;
const ENDMEMBER_COUNT: u32 = ${f}u;
${u}
${r}
fn readSignature(member: u32, band: u32) -> f32 {
  return endmembers[endmembersOffset + member * BAND_COUNT + band];
}`,body:`
let spectrumOffset = valuesOffset + index * BAND_COUNT;
let statusOffset = diagnosticsOffset + index * 4u;
let tolerance = readTolerance();
var usableBands: array<bool, ${s}>;
var validBandCount = 0u;
var hasNegative = false;
var signatureScale = 0.0;
var spectrumScale = 0.0;
for (var band = 0u; band < BAND_COUNT; band++) {
  let observation = values[spectrumOffset + band];
  if (!finite(observation)${i.mask?` || mask[maskOffset + index * BAND_COUNT + band] == 0u`:``}) { continue; }
  var bandUsable = true;
  var bandScale = 0.0;
  var negativeSignature = false;
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    let signature = readSignature(member, band);
    if (!finite(signature)) { bandUsable = false; break; }
    bandScale = max(bandScale, signature);
    negativeSignature = negativeSignature || signature < 0.0;
  }
  if (!bandUsable) { continue; }
  usableBands[band] = true;
  validBandCount++;
  hasNegative = hasNegative || negativeSignature || observation < 0.0;
  signatureScale = max(signatureScale, bandScale);
  spectrumScale = max(spectrumScale, observation);
}

var fitValid = validTolerance(tolerance) && validBandCount >= ENDMEMBER_COUNT &&
  !hasNegative && signatureScale > 0.0;
var iterationCount = 0u;
var converged = false;
var residualValue = missing();
var abundance: array<f32, ${f}>;
var outputAbundance: array<f32, ${f}>;
if (fitValid) {
  var gram: array<f32, ${f**2}>;
  var crossProducts: array<f32, ${f}>;
  let responseDivisor = select(1.0, spectrumScale, spectrumScale > 0.0);
  for (var band = 0u; band < BAND_COUNT; band++) {
    if (!usableBands[band]) { continue; }
    let observed = values[spectrumOffset + band] / responseDivisor;
    var normalized: array<f32, ${f}>;
    for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
      normalized[member] = readSignature(member, band) / signatureScale;
    }
    for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
      crossProducts[member] += normalized[member] * observed;
      for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
        gram[member * ENDMEMBER_COUNT + other] += normalized[member] * normalized[other];
      }
    }
  }
  var normalScale = 0.0;
  var crossScale = 0.0;
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    let diagonal = gram[member * ENDMEMBER_COUNT + member];
    abundance[member] = select(0.0, 1.0, diagonal > 0.0 && spectrumScale > 0.0);
    normalScale += diagonal;
    crossScale = max(crossScale, crossProducts[member]);
  }

  for (var iteration = 0u; iteration < ${o}u; iteration++) {
    // All ratios use the same old abundance, not partially updated coefficients.
    var candidate: array<f32, ${f}>;
    for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
      var denominator = 0.0;
      for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
        denominator += gram[member * ENDMEMBER_COUNT + other] * abundance[other];
      }
      if (!finite(denominator)) { fitValid = false; break; }
      if (denominator > 0.0 && abundance[member] > 0.0) {
        candidate[member] = abundance[member] * (crossProducts[member] / denominator);
      }
      fitValid = fitValid && finite(candidate[member]);
    }
    if (!fitValid) { break; }
    abundance = candidate;
    iterationCount++;

    var mapping = 0.0;
    for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
      var denominator = 0.0;
      for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
        denominator += gram[member * ENDMEMBER_COUNT + other] * abundance[other];
      }
      // L * (x - max(0, x - gradient/L)) = min(L*x, gradient), with L = trace(E'E).
      if (!finite(denominator)) { fitValid = false; break; }
      mapping = max(mapping,
        abs(min(normalScale * abundance[member], denominator - crossProducts[member])));
    }
    if (!fitValid) { break; }
    if (mapping <= tolerance * crossScale) { converged = true; break; }
  }

  if (fitValid) {
    var squaredError = 0.0;
    for (var band = 0u; band < BAND_COUNT; band++) {
      if (!usableBands[band]) { continue; }
      var error = -values[spectrumOffset + band] / responseDivisor;
      for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
        error += (readSignature(member, band) / signatureScale) * abundance[member];
      }
      if (error != 0.0 && abs(error) < ${_}) {
        fitValid = false;
        break;
      }
      squaredError += error * error;
    }
    let originalNorm = sqrt(squaredError) * spectrumScale;
    residualValue = originalNorm * originalNorm;
    fitValid = fitValid && finite(residualValue);
    let scaleRatio = spectrumScale / signatureScale;
    for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
      if (abundance[member] != 0.0) {
        if (finite(scaleRatio) && scaleRatio > 0.0) {
          outputAbundance[member] = abundance[member] * scaleRatio;
        } else {
          outputAbundance[member] = (abundance[member] * spectrumScale) / signatureScale;
        }
        fitValid = fitValid && finite(outputAbundance[member]);
      }
    }
  }
}

for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
  abundances[abundancesOffset + index * ENDMEMBER_COUNT + member] =
    select(missing(), outputAbundance[member], fitValid);
}
residual[residualOffset + index] = select(missing(), residualValue, fitValid);
diagnostics[statusOffset] = u32(fitValid);
diagnostics[statusOffset + 1u] = iterationCount;
diagnostics[statusOffset + 2u] = u32(fitValid && converged);
diagnostics[statusOffset + 3u] = u32(fitValid && !converged);`}),e(t,{id:`${n}-publish`,operation:m,invocationCount:l,workgroupSize:64,bindings:[c(`diagnostics`,h),c(`validity`,p.validity,!0),c(`iterationCount`,p.iterationCount,!0),c(`converged`,p.converged,!0),c(`iterationLimitReached`,p.iterationLimitReached,!0)],body:`
let statusOffset = diagnosticsOffset + index * 4u;
validity[validityOffset + index] = diagnostics[statusOffset];
iterationCount[iterationCountOffset + index] = diagnostics[statusOffset + 1u];
converged[convergedOffset + index] = diagnostics[statusOffset + 2u];
iterationLimitReached[iterationLimitReachedOffset + index] = diagnostics[statusOffset + 3u];`})]}var y=256,b=8,x=1073741823,S=class{id;props;maximumIterations;constructor(e){let n=o(e,[`id`,`cellCount`,`bandCount`,`endmemberCount`,`values`,`endmembers`,`mask`,`parameters`,`maximumIterations`,`output`]);this.id=n.id??`raster-spectral-isra`,t(this.id,n.output!==null&&typeof n.output==`object`,`output must contain the six caller-owned result views`);let r=o(n.output,[`abundances`,`residual`,`validity`,`iterationCount`,`converged`,`iterationLimitReached`]);this.props=Object.freeze({...n,output:r}),this.maximumIterations=n.maximumIterations??128;let{id:a}=this,{cellCount:c,bandCount:l,endmemberCount:u}=n;s(a,`cellCount`,c,1,x),s(a,`bandCount`,l,1,y),s(a,`endmemberCount`,u,1,b),t(a,l>=u,`bandCount must be at least endmemberCount`),s(a,`cellCount times bandCount`,c*l),s(a,`maximumIterations`,this.maximumIterations,0,512),i(a,this.props,[[`output.abundances`,r.abundances,`float32`,c*u],[`output.residual`,r.residual,`float32`,c],[`output.validity`,r.validity,`uint32`,c],[`output.iterationCount`,r.iterationCount,`uint32`,c],[`output.converged`,r.converged,`uint32`,c],[`output.iterationLimitReached`,r.iterationLimitReached,`uint32`,c]],[{inputs:[n.values,n.endmembers,n.parameters,...n.mask?[n.mask]:[]],outputs:[r.abundances,r.residual]},{inputs:[],outputs:[r.validity,r.iterationCount,r.converged,r.iterationLimitReached]}],[[`endmembers`,n.endmembers,`float32`,u*l]])}getCommandNodes(e){let{id:t,props:n,maximumIterations:r}=this;return l(t,e,[n.values,n.endmembers,n.parameters,...n.mask?[n.mask]:[]],Object.values(n.output)),v(e,t,n,r)}},C=24,w=16,T=384;function E(n,r,i){t(`spectral-isra-display`,r.format===`float32`&&r.length===i.length*2,`abundances must contain two float32 words per color row`),t(`spectral-isra-display`,i.format===`float32x4`,`colors must be float32x4`),t(`spectral-isra-display`,i.buffer!==r.buffer,`colors must use a different buffer from abundances`),n.graph.add(e(n.graph,{id:`abundance-colors`,operation:`SpectralIsraDisplayColors`,invocationCount:i.length,bindings:[{name:`abundances`,view:r.view,type:`f32`,access:`read`},{name:`colors`,view:i.view,type:`f32`,access:`read_write`}],body:`
let source = abundancesOffset + 2u * index;
let destination = colorsOffset + 4u * index;
let warm = abundances[source];
let cool = abundances[source + 1u];
let exponents = bitcast<vec2u>(vec2f(warm, cool)) & vec2u(0x7f800000u);
let finite = all(exponents != vec2u(0x7f800000u));
var color = vec4f(0.0);
if (finite) {
  color = vec4f(min(1.0, warm), min(1.0, 0.34 * warm + 0.56 * cool), min(1.0, cool), 1.0);
}
colors[destination] = color.r;
colors[destination + 1u] = color.g;
colors[destination + 2u] = color.b;
colors[destination + 3u] = color.a;`}))}var D=f({parameters:m,rebuildOn:[`maximumIterations`],caption:`Orange and blue show coefficients of two supplied signatures in a synthetic three-band raster.`,createInputs(){let e=new Float32Array(T*3),t=new Uint32Array(e.length).fill(1),n=new Float32Array(T);for(let r=0;r<T;r++){let i=r%C/23,a=Math.floor(r/C)/15,o=Math.exp(-10*((i-.27)**2+(a-.36)**2)),s=Math.exp(-9*((i-.71)**2+(a-.62)**2));n[r]=o+s,e.set([o+s,o,s],3*r),i>.36&&i<.55&&a>.46&&(t[3*r+1]=0)}return{columns:C,rows:w,spectra:e,mask:t,firstBand:n}},build(e,t,{maximumIterations:r,tolerance:i}){let a=e.allocate(`abundances`,`float32`,T*2),o=e.allocate(`residual`,`float32`,T),s=e.allocate(`iteration-count`,`uint32`,T),c=e.upload(`parameters`,`uint32`,n({tolerance:i}));e.graph.add(new S({cellCount:T,bandCount:3,endmemberCount:2,maximumIterations:r,values:e.upload(`spectra`,`float32`,t.spectra).view,mask:e.upload(`mask`,`uint32`,t.mask).view,endmembers:e.upload(`endmembers`,`float32`,Float32Array.of(1,1,0,1,0,1)).view,parameters:c.view,output:{abundances:a.view,residual:o.view,iterationCount:s.view,validity:e.allocate(`validity`,`uint32`,T).view,converged:e.allocate(`converged`,`uint32`,T).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,T).view}}));let l=e.allocate(`abundance-colors`,`float32x4`,T);return E(e,a,l),{outputs:{abundances:a,colors:l,residual:o,iterationCount:s,firstBand:e.upload(`first-band`,`float32`,t.firstBand)},update:e=>c.write(n({tolerance:e.tolerance}))}},interaction:{kind:`probe`,hint:`inspect a fit`,rest:[.47,.52],resolve(e,{inputs:t,outputs:n,world:r,peek:i}){let{index:a,column:o,row:s}=g(t,r,e),c=i(n.abundances),l=i(n.iterationCount)?.[a];return{glyphs:[h(t,r,o,s)],readout:c&&Number.isFinite(c[a*2])?`orange ${p(c[a*2])} · blue ${p(c[a*2+1])}${l===void 0?``:` · ${l} iter`}`:`Waiting for a usable fit`}}},draw:({outputs:e})=>[{layer:`raster`,context:!0,values:e.firstBand,columns:C,rows:w,range:[0,1.2]},{layer:`image`,colors:e.colors,columns:C,rows:w}]});export{E as addSpectralIsraDisplayColors,D as default};