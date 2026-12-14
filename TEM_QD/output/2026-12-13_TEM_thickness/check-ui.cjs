// Run with Node on the Windows workstation. All test measurements use synthetic images.
const fs=require("fs"), path=require("path"), assert=require("assert/strict");
const {pathToFileURL}=require("url");
const req=require("module").createRequire(path.join(process.env.USERPROFILE,"test.cjs"));
const {chromium}=req(path.join(process.env.USERPROFILE,".cache","codex-runtimes","codex-primary-runtime","dependencies","node","node_modules","playwright"));
(async()=>{
 const browser=await chromium.launch({executablePath:"C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",headless:true});
 try{
  const page=await browser.newPage({viewport:{width:1460,height:920},acceptDownloads:true});
  page.setDefaultTimeout(6000);
  const errors=[];
  page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
  const dir=path.join(__dirname,'visualize');
  fs.mkdirSync(dir,{recursive:true});
  const url=pathToFileURL(path.join(__dirname,'TEM層厚計測.html')).href;
  console.log(url);
  await page.goto(url);
  console.log(await page.title());
  await page.screenshot({path:path.join(dir,"start.png")});
  const make=async (index,length)=>({
    name:"動作確認 "+index+".png",mimeType:"image/png",
    buffer:Buffer.from(await page.evaluate(([index,length])=>{
      const c=document.createElement('canvas');c.width=640;c.height=520;
      const g=c.getContext('2d');
      g.fillStyle='#4f5967';g.fillRect(0,0,640,520);
      g.fillStyle='white';g.font='bold 16px "Yu Gothic UI"';g.fillText('テスト画像 '+index+'   /   実測値ではありません',20,34);
      for(let i=0;i<3;i++){
        const y=78+110*i;
        g.fillStyle='#758396';g.fillRect(0,y,640,42);
        g.fillStyle='#dce3eb';g.fillRect(0,y+42,640,20);
        g.beginPath();g.ellipse(334+i*27,y+42,75,22,0,Math.PI,2*Math.PI);g.fill();
      }
      g.fillStyle='white';g.fillRect(36,476,200,4);g.fillText(length+' nm',112,465);
      return c.toDataURL().split(',')[1];
    },[index,length]),"base64")
  });
  const a=await make(1,20),b=await make(2,30),c=await make(3,20);
  const checkReady=async name=>page.waitForFunction(n=>source&&photo.name===n,name);
  const click=async id=>page.locator('#'+id).click();
  const snap=async name=>page.screenshot({path:path.join(dir,name+".png")});
  const pt=(x,y)=>page.evaluate(([x,y])=>{
    const r=view.getBoundingClientRect(),q=screenPt({x,y});return [q.x+r.left,q.y+r.top];
  },[x,y]);
  const line=async(x,y,X,Y,drag=false)=>{
    const a=await pt(x,y),b=await pt(X,Y);
    if(drag){await page.mouse.move(...a);await page.mouse.down();await page.mouse.move(...b,{steps:4});await page.mouse.up()}
    else{await page.mouse.click(...a);await page.mouse.click(...b)}
  };
  const calibrate=async n=>{
    await click('native');await line(36,478,236,478,true);
    await page.fill('#known',String(n));await click("apply");
  };
  await page.setInputFiles('#files',[a,b,a]);
  await checkReady(a.name);assert.equal(await page.locator('.file').count(),2);
  await click('native');await line(36,478,236,478,true);
  await page.fill('#known','0');assert.ok(await page.isDisabled('#apply'));
  await page.fill('#known','10');await click('apply');
  await page.selectOption('#stack','上段');await line(145,120,145,140);
  assert.equal(await page.evaluate(()=>nm(photo,photo.lines[0])),1);
  await click('recal');await page.fill('#known','20');await click('apply');
  assert.equal(await page.evaluate(()=>nm(photo,photo.lines[0])),2);
  await page.selectOption('#stack','中段');await line(208,230,208,250,true);
  await page.selectOption('#stack','下段');await line(311,340,311,360);
  await page.locator('[data-kind="AlGaN"]').click();await line(100,298,100,340);
  await click('in');await page.locator('[data-kind="周期"]').click();await line(485,250,485,360);
  assert.ok(Math.abs(await page.evaluate(()=>nm(photo,photo.lines.at(-1)))-11)<.001);
  await click('native');await page.locator('[data-kind="WL"]').click();
  await click('tune');await page.locator('#brightness').fill('110');await click('resetDisplay');await click('tune');
  await page.locator('.file').nth(1).click();await checkReady(b.name);
  assert.equal(await page.evaluate(()=>photo.bar),null);
  await calibrate(30);await line(134,120,134,140);
  await line(55,234,58,238);assert.equal(await page.evaluate(()=>nm(photo,photo.lines.at(-1))),.75);
  await click("undo");assert.equal(await page.evaluate(()=>photo.lines.length),1);
  await page.selectOption('#importSample','1542');await page.setInputFiles('#files',[c]);await checkReady(c.name);
  await calibrate(20);await line(355,340,355,360);
  const stats=await page.evaluate(()=>stats().totals);
  console.log(stats);
  assert.equal(stats[0].mean,2.5);assert.equal(stats[0].n,4);assert.equal(stats[0].sd,Math.SQRT1_2);
  assert.equal(stats.at(-1).sample,'1542');assert.equal(stats.at(-1).sd,null);
  await page.locator('.file').first().click();await checkReady(a.name);
  await click('native');await page.evaluate(()=>$('toast').hidden=true);
  await page.mouse.move(0,0);await snap("preview");
  await click("summary");await snap("summary");await click("done");
  const download=async id=>{
    const event=page.waitForEvent('download');await click(id);
    const file=await event;return fs.readFileSync(await file.path());
  };
  const csv=(await download('csv')).toString('utf8');
  assert.ok(csv.startsWith('\uFEFF'));assert.ok(csv.includes('"試料平均","1541"'));assert.ok(csv.includes('"2.5"'));
  const rows=csv.trim().split('\r\n').map(x=>x.split('","'));
  assert.ok(rows.every(r=>r.length===28));assert.equal(rows.find(r=>r[0].includes('試料平均'))[15],'WL');
  const png=await download('png');assert.equal(png.readUInt32BE(16),640);assert.ok(png.readUInt32BE(20)>520);
  await page.reload();await page.setInputFiles('#files',[a]);await checkReady(a.name);
  assert.equal(await page.evaluate(()=>photo.lines.length),5);assert.equal(await page.evaluate(()=>photo.bar.nm),20);
  await page.locator('.remove').first().click();assert.equal(await page.evaluate(()=>photo.lines.length),4);
  console.log("calibration, zoom, samples, SD, deletion, restoration, CSV and PNG passed");
  await page.reload();await page.setViewportSize({width:1280,height:768});
  const real=path.join(process.env.USERPROFILE,"Documents","takeuchi_lab","学会","学会data","InGaNQD(2025)","InGaN QD TEM","1541","dm3+tif","Camera 1.05 Mx Ceta 0001_BM-Ceta.tif");
  await page.setInputFiles('#files',real);await checkReady(path.basename(real));
  assert.equal(await page.evaluate(()=>source.width),2041);
  assert.equal(await page.evaluate(()=>photo.lines.length),0);
  console.log("real TIFF loaded",await page.evaluate(()=>[view.width,view.height,document.body.scrollWidth,document.body.scrollHeight]));
  await snap("tiff");
  assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
