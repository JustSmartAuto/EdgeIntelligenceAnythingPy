const fs=require('fs'),path=require('path'),http=require('http'),puppeteer=require('puppeteer-core');
const {config,ROOT}=require('./config');const {listSamples}=require('./src/dataset');
function findChrome(){const c=[process.env.CHROME_PATH,'C://Program Files\\Google\\Chrome\\Application\\chrome.exe','C://Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe','C://Program Files\\Microsoft\\Edge\\Application\\msedge.exe','C://Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe'].filter(Boolean);return c.find(p=>fs.existsSync(p));}
(async()=>{
  const {train}=listSamples(config);const imgs=train.slice(0,4).map(s=>s.filePath);
  const tfPath=path.join(ROOT,'node_modules','@tensorflow','tfjs','dist','tf.js');
  const webgpuPath=path.join(ROOT,'node_modules','@tensorflow','tfjs-backend-webgpu','dist','tf-backend-webgpu.js');
  const modelPath=path.join(ROOT,'browser','nanodet-browser.js');
  const html=fs.readFileSync(path.join(ROOT,'diag-batchmix3.html'),'utf-8');
  const server=http.createServer((req,res)=>{const u=req.url.split('?')[0];const m=u.match(/^\/img\/(\d+)$/);
    if(u==='/'){res.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});res.end(html);}
    else if(u==='/tf.js'){res.writeHead(200,{'Content-Type':'application/javascript'});fs.createReadStream(tfPath).pipe(res);}
    else if(u==='/tf-backend-webgpu.js'){res.writeHead(200,{'Content-Type':'application/javascript'});fs.createReadStream(webgpuPath).pipe(res);}
    else if(u==='/nanodet.js'){res.writeHead(200,{'Content-Type':'application/javascript'});fs.createReadStream(modelPath).pipe(res);}
    else if(m){const i=Number(m[1]);if(i<imgs.length){res.writeHead(200,{'Content-Type':'image/jpeg'});fs.createReadStream(imgs[i]).pipe(res);}else{res.writeHead(404);res.end();}}
    else{res.writeHead(404);res.end();}});
  await new Promise(r=>server.listen(0,'127.0.0.1',r));const port=server.address().port;
  const browser=await puppeteer.launch({executablePath:findChrome(),headless:'new',protocolTimeout:0,args:['--enable-unsafe-webgpu','--enable-features=WebGPU','--no-sandbox','--disable-dev-shm-usage']});
  const page=await browser.newPage();page.on('pageerror',e=>console.error('[pageerror]',e.message));
  await page.goto(`http://127.0.0.1:${port}/`,{waitUntil:'load'});
  const gtsAll=train.slice(0,4).map(s=>s.boxes.map(b=>({label:b.label,cx:b.cx,cy:b.cy,w:b.w,h:b.h})));
  await page.evaluate(g=>{window.__gtsAll=g;},gtsAll);
  const cfg={inputSize:config.inputSize,channels:config.channels,numClasses:config.numClasses,backbone:config.backbone,fpn:config.fpn,head:config.head,auxHead:config.auxHead};
  for(const rs of [1,0.1]){
    try{
      const r=await page.evaluate(async(c,v,st,bs,sn,rsc)=>window.runBatchMix(c,v,st,bs,sn,rsc),cfg,'split',40,1,true,rs);
      console.log(`\n=== regScale=${rs} ===`);
      for(const row of r.log)console.log(`  step${row.step}: GT=${row.pos} 背景=${row.bg}`);
    }catch(e){console.log(`regScale=${rs} 失败: ${e.message}`);}
  }
  await browser.close();await new Promise(r=>server.close(r));
})().catch(e=>{console.error(e);process.exitCode=1;});
