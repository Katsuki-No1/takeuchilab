const fs=require("fs"),path=require("path"),vm=require("vm"),crypto=require("crypto");
const root=path.join(process.env.USERPROFILE,"Documents","takeuchi_lab","学会","学会data","InGaNQD(2025)","InGaN QD TEM");
const html=fs.readFileSync(path.join(__dirname,"TEM層厚計測.html"),"utf8");
const read=vm.runInThisContext(html.slice(html.indexOf("function unpackLZW"),html.indexOf("const $="))+"\nreadTIFF");
for (const samp of ["1537","1541","1542"]){
 const d=path.join(root,samp,"dm3+tif");
 const files=fs.readdirSync(d,{recursive:true}).filter(f=>/\.tiff?$/i.test(f));
 let count=0;
 for(const f of files){
 const buf=fs.readFileSync(path.join(d,f)),{rgba,w,h}=read(buf.buffer.slice(buf.byteOffset,buf.byteOffset+buf.byteLength));
 if(!count)console.log(samp,f,w,h,crypto.createHash("sha256").update(rgba).digest("hex"));
 count++;
 }
 console.log(samp,count,"TIFF decoded");
}
