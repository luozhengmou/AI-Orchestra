"""Local-only subprocess for AI Orchestra Motion Tracker. stdin and stdout are JSON lines."""
import csv
import json
import math
import os
import re
import shutil
import subprocess as sp
import sys
import tempfile
import time
import traceback
from bisect import bisect_left
from datetime import datetime
from fractions import Fraction
from pathlib import Path

ROOT = Path.home() / 'Projects/AI-Orchestra'
REPO = ROOT / 'co-tracker'
WEIGHTS = REPO / 'checkpoints/scaled_offline.pth'
sys.path.insert(0, str(REPO))
os.environ['PATH'] = '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin'
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
os.environ['OMP_NUM_THREADS'] = '4'
FF = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-protocol_whitelist', 'file,pipe']
SIZES = {256:192, 384:288, 512:384}
THRESHOLD = 0.9


def emit(**fields):
    print(json.dumps(fields, ensure_ascii=False, allow_nan=False), flush=True)


def status(message):
    emit(status=message)


def probe(path):
    data = json.loads(sp.check_output([
        'ffprobe','-v','error','-protocol_whitelist','file,pipe','-select_streams','v:0',
        '-show_entries','stream=width,height,avg_frame_rate,r_frame_rate,time_base,duration,start_time:'
        'stream_side_data=rotation:format=start_time,duration:packet=pts,duration,flags',
        '-of','json',str(path)]))
    if not data.get('streams'):
        raise ValueError('没有可读取的视频轨道')
    stream = data['streams'][0]
    tb = Fraction(stream['time_base'])
    origin = Fraction(data['format'].get('start_time','0'))
    packets = sorted((int(p['pts']),int(p.get('duration',0))) for p in data['packets']
                     if 'pts' in p and 'D' not in p.get('flags',''))
    if not packets:
        raise ValueError('视频缺少时间戳')
    stamps = [x[0] for x in packets]
    if len(stamps) != len(set(stamps)):
        raise ValueError('源视频存在重复时间戳，无法可靠对齐')
    last = packets[-1][1] or (stamps[-1]-stamps[-2] if len(stamps)>1 else 1)
    w,h = stream['width'],stream['height']
    angle = next((x['rotation'] for x in stream.get('side_data_list',[]) if 'rotation' in x),0)
    if angle % 180:
        w,h = h,w
    info = dict(width=w,height=h,coded_width=stream['width'],coded_height=stream['height'],
                rotation=angle, fps=float(Fraction(stream['avg_frame_rate'] if stream['avg_frame_rate']!='0/0' else stream['r_frame_rate'])),
                nominal_rate=stream['r_frame_rate'],average_rate=stream['avg_frame_rate'],
                duration=float((stamps[-1]+last)*tb-origin),time_base=str(tb),
                timeline_origin_s=float(origin),video=path.name,frame_count=len(stamps))
    return info,stamps,tb,origin,last


class Clip:
    def __init__(self,req):
        self.path = Path(req['path']).resolve(strict=True)
        if self.path.suffix.lower() != '.mp4' or not self.path.is_file():
            raise ValueError('请选择本地 MP4 视频')
        self.info, stamps, self.tb, self.origin, last = probe(self.path)
        self.w,self.h = self.info['width'],self.info['height']
        a,b = Fraction(str(req['start'])),Fraction(str(req['end']))
        if req.get('initial') and a==0 and b==2 and self.info['duration']<2:
            b = Fraction(math.ceil(self.info['duration']*1000),1000)
        if a<0 or a>=b or b>self.info['duration']+0.001:
            raise ValueError(f"请检查起止时间，视频全长 {self.info['duration']:.3f} 秒")
        self.first = bisect_left(stamps,(self.origin+a)/self.tb)
        stop = bisect_left(stamps,(self.origin+b)/self.tb)
        self.pts = stamps[self.first:stop]
        self.n = len(self.pts)
        if self.n<2:
            raise ValueError('片段需要至少两帧，请调整时间')
        self.tail = (stamps[stop]-self.pts[-1]) if stop<len(stamps) else last
        self.info.update(start=float(a),end=float(b),first_frame=self.first,
                         first_time=self.sec(0),last_time=self.sec(-1),frames=self.n,
                         first_pts=self.pts[0],last_pts=self.pts[-1])
        stat = self.path.stat()
        self.info['source_id'] = f'{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}'

    def sec(self,i):
        return float(self.pts[i]*self.tb-self.origin)

    def decode(self,one=False):
        # Verify presentation timestamps after actual decoding, including B frames and VFR.
        count = 1 if one else self.n
        seek = max(0,self.sec(0)-0.5)
        vf = f'trim=start_pts={self.pts[0]}:end_pts={self.pts[count-1]+1},showinfo=checksum=0'
        args = FF+['-loglevel','info','-copyts','-ss',str(seek),'-i',str(self.path),
                   '-map','0:v:0','-vf',vf,'-fps_mode','passthrough','-frames:v',str(count),
                   '-pix_fmt','rgb24','-f','rawvideo','pipe:1']
        size = self.w*self.h*3
        with tempfile.TemporaryFile() as logs, sp.Popen(args,stdout=sp.PIPE,stderr=logs) as p:
            try:
                for i in range(count):
                    frame = p.stdout.read(size)
                    if len(frame)!=size:
                        logs.seek(0)
                        raise RuntimeError('视频解码不完整，无法对齐时间戳。'+logs.read().decode(errors='replace')[-350:])
                    yield frame
                if p.wait():
                    raise RuntimeError('FFmpeg 解码失败')
                logs.seek(0)
                pts = [int(x) for x in re.findall(rb'\bn:\s*\d+\s+pts:\s*(-?\d+)',logs.read())]
                if pts[:count] != self.pts[:count]:
                    raise ValueError('解码时间戳与 MP4 索引不一致，已停止以避免错帧')
            finally:
                if p.poll() is None:
                    p.kill()


def points_for(clip,req):
    points = req['points']
    names = set()
    if not points:
        raise ValueError('请在首帧标点')
    for p in points:
        name = p['name'].strip()
        if not name or name in names or '\n' in name or '\r' in name:
            raise ValueError('请为每个点设置不同的名称')
        if not (0<=p['x']<=clip.w-1 and 0<=p['y']<=clip.h-1):
            raise ValueError('关键点超出原始画面')
        if not re.fullmatch(r'#[0-9a-fA-F]{6}',p['color']):
            raise ValueError('无效颜色')
        names.add(name)
        p['name'] = name
    return points


def infer(clip,points,width,device):
    import torch
    from cotracker.models.build_cotracker import build_cotracker
    from cotracker.models.core.model_utils import get_points_on_a_grid
    torch.set_num_threads(4)
    h,w = SIZES[width],width
    status(f'正在加载 CoTracker3 Offline · {device.upper()}')
    model = build_cotracker(str(WEIGHTS),offline=True,window_len=60).eval().to(device)
    model.model_resolution = (h,w)
    scales = [(w-1)/(clip.w-1),(h-1)/(clip.h-1)]
    with torch.inference_mode():
        video = torch.empty((1,clip.n,3,h,w))
        status(f'解码原始帧 · {w} × {h}')
        for i,buf in enumerate(clip.decode()):
            frame = torch.frombuffer(bytearray(buf),dtype=torch.uint8).view(clip.h,clip.w,3)
            frame = frame.permute(2,0,1).unsqueeze(0).float()
            video[0,i] = torch.nn.functional.interpolate(frame,(h,w),mode='bilinear',align_corners=True)[0]
            if i%15==0 or i+1==clip.n:
                status(f'解码 · {i+1} / {clip.n} 帧')
        del frame,buf
        video = video.to(device)
        queries = torch.tensor([[[0.,p['x']*scales[0],p['y']*scales[1]] for p in points]],device=device)
        grid = get_points_on_a_grid(6,(h,w),device=device)
        queries = torch.cat((queries,torch.cat((torch.zeros_like(grid[:,:,:1]),grid),dim=-1)),dim=1)
        done = [0,0]
        def features(module,inputs,out):
            done[0]+=out.shape[0]
            status(f'{device.upper()} · 提取特征 {done[0]} / {clip.n} 帧')
        def iteration(module,inputs,out):
            done[1]+=1
            status(f'{device.upper()} · 轨迹迭代 {done[1]} / 6')
        model.fnet.register_forward_hook(features)
        model.updateformer.register_forward_hook(iteration)
        # Call the raw offline model: the public predictor overwrites query-frame outputs.
        status(f'{device.upper()} · 开始推理')
        started = time.monotonic()
        xy,vis,conf,_ = model(video,queries,iters=6,fmaps_chunk_size=8)
        n = len(points)
        xy = xy[0,:,:n].cpu().double()
        vis = vis[0,:,:n].cpu()
        conf = conf[0,:,:n].cpu()
        xy /= torch.tensor(scales,dtype=torch.float64)
        elapsed = time.monotonic()-started
        return xy.numpy(),vis.numpy(),conf.numpy(),dict(
            device=device,torch_version=str(torch.__version__),inference_seconds=elapsed,
            preprocessing=dict(inference_width=w,inference_height=h,scale_xy=scales,
                interpolation='bilinear',align_corners=True,color='RGB 0..255',stride_frames=1,
                feature_chunk_frames=8,query_frame=0,support_grid=[6,6],iterations=6,
                smoothing=False,fill_missing=False,override_query_predictions=False))


def lookup(vals,lo,hi):
    if hi-lo==1:
        return str(vals[lo])
    mid = (lo+hi)//2
    return f'if(lt(N,{mid}),{lookup(vals,lo,mid)},{lookup(vals,mid,hi)})'


def preview(folder,clip,points,xy,vis):
    from PIL import Image,ImageDraw
    dst = folder/'tracking_preview.mp4'
    times = [(p-clip.pts[0])*clip.tb.numerator for p in clip.pts]
    scale = clip.tb.denominator
    vf = f"settb=1/{scale},setpts='{lookup(times,0,len(times))}',pad=ceil(iw/2)*2:ceil(ih/2)*2,setsar=1"
    rate = str(1/(clip.tail*clip.tb))
    args = FF+['-f','rawvideo','-pix_fmt','rgb24','-s',f'{clip.w}x{clip.h}','-framerate',rate,
               '-i','pipe:0','-vf',vf,'-an','-c:v','libx264','-threads','4','-preset','veryfast',
               '-crf','17','-bf','0','-pix_fmt','yuv420p','-fps_mode','passthrough',
               '-enc_time_base',f'1/{scale}','-video_track_timescale',str(scale),
               '-movflags','+faststart',str(dst)]
    r = max(4,round(clip.w/220))
    with tempfile.TemporaryFile() as logs, sp.Popen(args,stdin=sp.PIPE,stderr=logs) as enc:
        try:
            for i,buf in enumerate(clip.decode()):
                frame = Image.frombytes('RGB',(clip.w,clip.h),buf)
                pen = ImageDraw.Draw(frame)
                for j,p in enumerate(points):
                    x,y = xy[i,j]
                    if not (math.isfinite(x) and math.isfinite(y) and 0<=x<clip.w and 0<=y<clip.h):
                        continue
                    x,y = round(x),round(y)
                    pen.ellipse((x-r-2,y-r-2,x+r+2,y+r+2),outline='#10151D',width=3)
                    pen.ellipse((x-r,y-r,x+r,y+r),outline=p['color'],width=max(2,r//3),
                                fill=p['color'] if vis[i,j]>THRESHOLD else None)
                    if vis[i,j]>THRESHOLD:
                        pen.ellipse((x-2,y-2,x+2,y+2),fill='white')
                enc.stdin.write(frame.tobytes())
                if i%10==0 or i+1==clip.n:
                    status(f'写入预览 · {i+1} / {clip.n} 帧')
            enc.stdin.close()
            if enc.wait():
                raise BrokenPipeError
        except BrokenPipeError:
            logs.seek(0)
            raise RuntimeError('预览编码失败 '+logs.read().decode(errors='replace')[-600:]) from None
        finally:
            if enc.poll() is None:
                enc.kill()
    _,stamps,tb,_,tail = probe(dst)
    if [p*tb for p in stamps] != [Fraction(t,scale) for t in times] or tail*tb!=clip.tail*clip.tb:
        raise RuntimeError('输出帧时间校验失败，未发布结果')


def save(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')


def run(req):
    began = time.monotonic()
    status('正在读取视频索引')
    clip = Clip(req)
    if req['action']=='frame':
        from PIL import Image
        buf, = clip.decode(one=True)
        Image.frombytes('RGB',(clip.w,clip.h),buf).save(req['image'],compress_level=1)
        emit(info=clip.info)
        return
    if req['source_id']!=clip.info['source_id'] or req['first_pts']!=clip.pts[0]:
        raise ValueError('视频或首帧已改变，请重新载入')
    points = points_for(clip,req)
    width = req['width']
    h = SIZES[width]
    # Conservative budget for features and temporal attention on a 16 GB Mac.
    memory = clip.n*width*h*112 + clip.n**2*(len(points)+100)*96 + clip.n*(len(points)+36)*66000
    if memory>6_500_000_000:
        raise ValueError('这段视频预计占用内存过高，请缩短片段、减少点数或降低推理分辨率')
    out = Path(req['out']).expanduser()
    out.mkdir(parents=True,exist_ok=True)
    if not os.access(out,os.W_OK):
        raise PermissionError('输出目录不可写，请重新选择')
    status('检查 PyTorch 和计算设备')
    import torch
    mps = torch.backends.mps.is_available()
    reason = None
    auto = req['device']=='auto'
    device = 'mps' if auto and mps else 'cpu'
    if auto and not mps:
        reason = 'MPS unavailable'
    try:
        result = infer(clip,points,width,device)
    except (RuntimeError,NotImplementedError,MemoryError) as exc:
        if device!='mps':
            raise
        reason = str(exc)[:500]
        status('MPS 无法完成推理，正在切换 CPU')
        result = None
    if result is None:
        import gc
        gc.collect()
        torch.mps.empty_cache()
        result = infer(clip,points,width,'cpu')
    xy,vis,conf,meta = result
    coords = 'Original display pixels, top left (0,0), x right, y down, after MP4 display rotation'
    with tempfile.TemporaryDirectory(prefix='.motion-',dir=out) as tmp:
        folder = Path(tmp)
        save(folder/'keypoints.json',dict(schema=1,source=clip.info,coordinates=coords,points=points))
        with (folder/'trajectories.csv').open('w',encoding='utf8',newline='') as fp:
            writer = csv.writer(fp)
            writer.writerow(['frame','timestamp_s','name','x','y','visibility','visible','confidence','clip_frame','clip_time_s','source_pts'])
            for i,pts in enumerate(clip.pts):
                for j,p in enumerate(points):
                    writer.writerow([clip.first+i,clip.sec(i),p['name'],*map(float,xy[i,j]),
                        float(vis[i,j]),int(vis[i,j]>THRESHOLD),float(conf[i,j]),i,
                        float((pts-clip.pts[0])*clip.tb),pts])
        status('正在生成彩色预览')
        preview(folder,clip,points,xy,vis)
        meta.update(source=clip.info,model='CoTracker3 Offline',checkpoint=WEIGHTS.name,
                    window_len=60,requested_device=req['device'],mps_available=mps,
                    fallback_reason=reason,coordinates=coords,point_count=len(points),
                    visibility_threshold=THRESHOLD,frame_base=0,interval='[start,end)',
                    preview='H.264 silent, original PTS relative to first frame, hollow if visibility <= threshold',
                    elapsed_seconds=time.monotonic()-began)
        save(folder/'metadata.json',meta)
        dst = out/('Tracking_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        folder.rename(dst)
    emit(result=str(dst),device=meta['device'],seconds=meta['elapsed_seconds'],fallback=reason)


if __name__=='__main__':
    try:
        run(json.loads(sys.stdin.readline()))
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit(error=str(exc)[:900] or type(exc).__name__)
        sys.exit(1)
