import assert from "node:assert/strict";
import mountClipboard from "../clipboard_paste.mjs";

// Test the actual component's paste handler without browser clipboard access.
let listener = null;
let visible = true;
const target = {isConnected:true,getClientRects:()=>visible?[{}]:[]};
globalThis.document = {
  addEventListener(name, fn, capture) {
    assert.equal(name,"paste");
    assert.equal(capture,true);
    assert.equal(listener,null);
    listener=fn;
  },
  removeEventListener(name, fn, capture) {
    assert.equal(name,"paste");
    assert.equal(capture,true);
    assert.equal(listener,fn);
    listener=null;
  }
};
globalThis.FileReader=class {
  static LOADING=1;
  abort(){this.readyState=2;}
  readAsDataURL(file) {
    this.readyState=1;
    this.result="data:"+file.type+";base64,AAEC";
    this.readyState=2;
    this.onload();
  }
};

const calls=[];
const cleanup=mountClipboard({
  parentElement:{querySelector:()=>target},
  setTriggerValue:(name,value)=>calls.push([name,value])
});
const fire=(files=[])=>{
  const e={clipboardData:{items:files.map(f=>({kind:"file",type:f.type,getAsFile:()=>f})),files},
    prevented:false,stopped:false,
    preventDefault(){this.prevented=true;},
    stopPropagation(){this.stopped=true;}
  };
  listener(e);
  return e;
};
const png={name:"copied.png",type:"image/png",size:3};
assert.equal(fire().prevented,false);
assert.equal(calls.length,0);
assert.equal(fire([png]).prevented,true);
assert.deepEqual(calls.pop(),["pasted_image",{name:"copied.png",mime:"image/png",base64:"AAEC"}]);
assert.equal(fire([{...png,size:16*1024*1024}]).prevented,true);
assert.equal(calls.pop()[0],"paste_error");
visible=false;
assert.equal(fire([png]).prevented,false);
assert.equal(calls.length,0);
cleanup();
assert.equal(listener,null);
console.log("Clipboard paste: valid image, text-only, oversized image, visibility, cleanup PASS");
