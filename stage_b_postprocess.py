import os, cv2, json, math, argparse
import numpy as np
from sklearn.cluster import KMeans

p=argparse.ArgumentParser(description="Timestamp-aware transparent sprite animation exporter")
p.add_argument("--input-dir",default="intermediate"); p.add_argument("--output-dir",default="output_frames")
p.add_argument("--sprite-size",type=int,default=128); p.add_argument("--frames-per-row",type=int,default=8)
p.add_argument("--padding-ratio",type=float,default=.12); p.add_argument("--pixel-scale",type=float,default=.25)
p.add_argument("--palette-colors",type=int,default=32); p.add_argument("--target-fps",type=float,default=12)
p.add_argument("--max-frames",type=int,default=0); p.add_argument("--motion-threshold",type=float,default=0)
p.add_argument("--sequences",default="",help="JSON with sequences: [{name,start,end}], inclusive zero-based source frames")
a=p.parse_args()
if a.sprite_size<1 or a.frames_per_row<1 or not 0<a.pixel_scale<=1 or a.target_fps<0 or a.max_frames<0: p.error("Invalid size, scale, FPS or frame cap")
os.makedirs(a.output_dir,exist_ok=True)

def stylize(im):
 h,w=im.shape[:2]; small=cv2.resize(im,(max(1,round(w*a.pixel_scale)),max(1,round(h*a.pixel_scale))),interpolation=cv2.INTER_AREA)
 mask=small[:,:,3]>0; pix=small[:,:,:3][mask]
 if a.palette_colors>1 and len(pix)>a.palette_colors:
  km=KMeans(n_clusters=min(a.palette_colors,len(pix)),n_init=3,random_state=0); labels=km.fit_predict(pix)
  small[:,:,:3][mask]=np.clip(km.cluster_centers_[labels],0,255).astype(np.uint8)
 return cv2.resize(small,(w,h),interpolation=cv2.INTER_NEAREST)

def crop_square(frame,x0,y0,side):
 h,w=frame.shape[:2]; out=np.zeros((side,side,4),np.uint8)
 sx0,sy0=max(0,x0),max(0,y0); sx1,sy1=min(w,x0+side),min(h,y0+side)
 if sx1>sx0 and sy1>sy0:
  dx,dy=sx0-x0,sy0-y0; out[dy:dy+sy1-sy0,dx:dx+sx1-sx0]=frame[sy0:sy1,sx0:sx1]
 return out

for name in sorted(os.listdir(a.input_dir)):
 root=os.path.join(a.input_dir,name); fd=os.path.join(root,"frames_rgba"); bp=os.path.join(root,"bounds.json")
 if not os.path.isdir(fd) or not os.path.isfile(bp): continue
 meta=json.load(open(bp,encoding="utf8")); files=sorted(x for x in os.listdir(fd) if x.lower().endswith(".png"))
 if not files: continue
 fps=float(meta.get("source_fps") or 30); fps=fps if fps>0 else 30
 if a.sequences:
  spec=json.load(open(a.sequences,encoding="utf8")); seqs=spec.get("sequences",spec) if isinstance(spec,dict) else spec
 else: seqs=[{"name":name,"start":0,"end":len(files)-1}]
 b=meta["global_bounds"]; px=round((b["max_x"]-b["min_x"]+1)*a.padding_ratio); py=round((b["max_y"]-b["min_y"]+1)*a.padding_ratio)
 l,r=int(b["min_x"])-px,int(b["max_x"])+px; t,bt=int(b["min_y"])-py,int(b["max_y"])+py
 side=max(r-l+1,bt-t+1); cx=(l+r)//2; foot=int(meta.get("avg_foot_y",bt)); x0=cx-side//2; y0=foot+py-side+1
 pivot=int(np.clip((foot-y0)/side*a.sprite_size,0,a.sprite_size-1))
 for s in seqs:
  start=max(0,int(s["start"])); end=min(len(files)-1,int(s["end"]))
  if end<start: continue
  step=max(1,round(fps/a.target_fps)) if a.target_fps>0 else 1
  ids=list(range(start,end+1,step))
  if ids and ids[-1]!=end: ids.append(end)
  if a.max_frames and len(ids)>a.max_frames:
   ids=[ids[int(round(i))] for i in np.linspace(0,len(ids)-1,a.max_frames)]
  chosen=[]; prev=None
  for idx in ids:
   im=cv2.imread(os.path.join(fd,files[idx]),cv2.IMREAD_UNCHANGED)
   if im is None or im.ndim!=3 or im.shape[2]!=4: continue
   al=im[:,:,3].astype(np.float32)/255
   if prev is not None and a.motion_threshold>0 and np.mean(np.abs(al-prev))<a.motion_threshold and idx!=ids[-1]: continue
   chosen.append((idx,im)); prev=al
  if not chosen: continue
  sn=str(s["name"]); out=os.path.join(a.output_dir,name,sn); fr=os.path.join(out,"frames"); os.makedirs(fr,exist_ok=True); sprites=[]
  for j,(idx,im) in enumerate(chosen):
   sp=stylize(cv2.resize(crop_square(im,x0,y0,side),(a.sprite_size,a.sprite_size),interpolation=cv2.INTER_AREA))
   cv2.imwrite(os.path.join(fr,f"frame_{j:05d}.png"),sp); sprites.append(sp)
  rows=math.ceil(len(sprites)/a.frames_per_row); sheet=np.zeros((rows*a.sprite_size,a.frames_per_row*a.sprite_size,4),np.uint8)
  for j,sp in enumerate(sprites):
   yy,xx=divmod(j,a.frames_per_row); sheet[yy*a.sprite_size:(yy+1)*a.sprite_size,xx*a.sprite_size:(xx+1)*a.sprite_size]=sp
  cv2.imwrite(os.path.join(out,sn+"_spritesheet.png"),sheet)
  mapping=[{"output_frame":j,"source_frame":idx,"time_seconds":round(idx/fps,4)} for j,(idx,_) in enumerate(chosen)]
  json.dump({"sprite_size":a.sprite_size,"frames":len(sprites),"frames_per_row":a.frames_per_row,"source_fps":fps,"target_fps":a.target_fps or fps,"source_frame_range":{"start":start,"end":end},"pivot":{"x":a.sprite_size//2,"y":pivot},"frame_map":mapping},open(os.path.join(out,sn+"_meta.json"),"w",encoding="utf8"),indent=2)
  print(f"{name}/{sn}: {len(sprites)} frames; pivot y={pivot}")
