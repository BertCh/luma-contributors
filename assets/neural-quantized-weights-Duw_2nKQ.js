import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./construction-snapshot-DoJVhTks.js";import{N as n,_ as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as i,i as a,t as o}from"./neural-kernel-D38m0asm.js";function s(t,n,a,s,c=`weights`){let{bits:l,groupSize:u}=n;r(t,`${c} rows`,a,1,o),r(t,`${c} columns`,s,1,o),e(t,l===4||l===8,`${c}.bits must be 4 or 8`),r(t,`${c}.groupSize`,u,1,o);let d=i(t,`${c} element count`,a,s),f=Math.ceil(s/u),p=a*f,m=Math.ceil(d/(8/l)),h=Math.ceil(m/4);return{groupCount:f,scaleCount:p,valueByteLength:m,scaleWordOffset:h,wordCount:h+Math.ceil(p/2)}}function c(e,t,r,i,a){let o=`neural-quantized-weights`,{valueByteLength:c,scaleCount:l,scaleWordOffset:u,wordCount:d}=s(o,r,i,a);n(o,`packedValues`,e,c),n(o,`scales bytes`,{length:t.byteLength},l*2);let f=new Uint32Array(d);for(let t=0;t<e.length;t++)f[Math.floor(t/4)]|=e[t]<<t%4*8;for(let e=0;e<l;e++){let n=t instanceof DataView?t.getUint16(e*2,!0):t[e];f[u+Math.floor(e/2)]|=n<<e%2*16}return f}var l={name:`neuralHalfScales`,source:`enable f16;`};function u(n,r,i,o,c,u=`weights`,d=!0){e(n,!!r,`${u} must supply a float32, int8 or int4 view`);let{format:f}=r;if(f===`float32`){let{values:e}=t(r,[`values`]);return{floatValues:e,binding:a(n,u,e,`float32`,i*o,`read`,`weights`),declarations:`fn loadWeight(row: u32, column: u32) -> f32 {
        return weights[weightsOffset + row * ${o}u + column];
      }`}}e(n,f===`int8`||f===`int4`,`${u}.format must be float32, int8 or int4`),e(n,d,`${u} must be float32 unless transposeRight is true`);let{groupSize:p,words:m}=t(r,[`groupSize`,`words`]),h=f===`int8`?8:4,{groupCount:g,scaleWordOffset:_,wordCount:v}=s(n,{bits:h,groupSize:p},i,o,u),y=32/h,b=c?`let scaleHalf = (scaleWord >> (scaleLane * 16u)) & 0xffffu;
      var scale: f32;
      if ((scaleHalf & 0x7c00u) == 0u) {
        // Widen a binary16 subnormal without f16 arithmetic that may flush it to zero.
        scale = unpack2x16float(scaleWord)[scaleLane];
      } else {
        scale = f32(bitcast<vec2<f16>>(scaleWord)[scaleLane]);
      }`:`let scale = unpack2x16float(scaleWord)[scaleLane];`,x=h===8?`bitcast<i32>(bits << 24u) >> 24u`:`i32(bits) - 8`;return{binding:a(n,u,m,`uint32`,v,`read`,`weights`),modules:c?[l]:void 0,declarations:`fn loadWeight(row: u32, column: u32) -> f32 {
      let element = row * ${o}u + column;
      let word = weights[weightsOffset + element / ${y}u];
      let bits = (word >> ((element % ${y}u) * ${h}u)) & ${2**h-1}u;
      let scaleIndex = row * ${g}u + column / ${p}u;
      let scaleWord = weights[weightsOffset + ${_}u + scaleIndex / 2u];
      let scaleLane = scaleIndex & 1u;
      ${b}
      return f32(${x}) * scale;
    }`}}export{c as n,u as t};