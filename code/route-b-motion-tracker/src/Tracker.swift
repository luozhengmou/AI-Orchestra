import SwiftUI
import AVKit
import UniformTypeIdentifiers

let title = "AI Orchestra Motion Tracker"
let project = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Projects/AI-Orchestra")
func clock(_ t:Double) -> String {
    let ms = Int((t * 1000).rounded())
    let base = String(format:"%02d:%02d", ms/60000, ms/1000%60)
    return ms%1000 == 0 ? base : base + String(format:".%03d",ms%1000)
}
func seconds(_ input:String) -> Double? {
    let parts = input.trimmingCharacters(in:.whitespacesAndNewlines).replacingOccurrences(of:"：", with:":").split(separator:":",omittingEmptySubsequences:false)
    guard (1...3).contains(parts.count) else { return nil }
    var total = 0.0
    for (index,part) in parts.enumerated() {
        guard let n = Double(part), n.isFinite, n >= 0, (index==0 || n<60),
              (index==parts.count-1 || n.rounded()==n) else { return nil }
        total = total * 60 + n
    }
    return total.isFinite && total < 1e9 ? (total * 1000).rounded() / 1000 : nil
}
struct Point: Identifiable,Equatable {
    let id:Int
    var name:String
    let x:Double, y:Double, hex:String
    var color:Color {
        let rgb = Int(hex.dropFirst(),radix:16) ?? 0
        return Color(red:Double(rgb>>16)/255,green:Double((rgb>>8)&255)/255,blue:Double(rgb&255)/255)
    }
    var dict:[String:Any] { ["name":name,"x":x,"y":y,"color":hex,"id":id] }
}
struct Info: Decodable {
    let width:Int, height:Int, frames:Int, first_frame:Int, first_pts:Int
    let fps:Double, duration:Double, first_time:Double, start:Double, end:Double
    let source_id:String
}
struct Event: Decodable {
    var status:String?, info:Info?, error:String?, result:String?, device:String?, seconds:Double?, fallback:String?
}
let palette = ["#18E0BE","#FF5B69","#FFD044","#549BFF","#D78AFF","#FF9542","#63EE5A","#FF75B7","#63D5FF","#CDD34F"]
final class Session: ObservableObject {
    @Published var source:URL?
    @Published var info:Info?
    @Published var frame:NSImage?
    @Published var a="00:00"; @Published var b="00:02"
    @Published var points=[Point]()
    @Published var history=[[Point]]()
    @Published var width=384; @Published var device="auto"
    @Published var folder=project.appendingPathComponent("TrackingResults")
    @Published var result:URL?
    @Published var player:AVPlayer?
    @Published var showing=false
    @Published var busy=false
    @Published var status="导入本地 MP4 开始标注"
    @Published var failure:String?
    @Published var started=Date()
    var job:Process?
    var serial=0
    var current:Bool {
        guard let i=info else { return false }
        return seconds(a)==i.start && seconds(b)==i.end
    }
    var validNames:Bool {
        let names = points.map{$0.name.trimmingCharacters(in:.whitespacesAndNewlines)}
        return !names.contains("") && Set(names).count==names.count
    }
    func pickFile(){
        let panel=NSOpenPanel()
        panel.allowedContentTypes=[.mpeg4Movie]
        panel.directoryURL=source?.deletingLastPathComponent() ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Downloads")
        if panel.runModal() == .OK, let url=panel.url { load(url) }
    }
    func pickFolder(){
        let panel=NSOpenPanel()
        panel.canChooseDirectories=true
        panel.canChooseFiles=false
        panel.canCreateDirectories=true
        if panel.runModal() == .OK, let url=panel.url { folder=url }
    }
    func resetResult(){
        player?.pause()
        showing=false; player=nil; result=nil
    }
    func add(_ x:Double,_ y:Double){
        guard current,!busy,!showing else {return}
        history.append(points)
        repeat {serial+=1} while points.contains(where:{$0.name=="P\(serial)"})
        points.append(Point(id:serial,name:"P\(serial)",x:x,y:y,hex:palette[(serial-1)%palette.count]))
        status="已标记 \(points.count) 个点，可继续点击画面"
    }
    func remove(_ id:Int){
        history.append(points)
        points.removeAll{$0.id==id}
        status="已删除 · 可撤销"
    }
    func undo(){
        if let last=history.popLast(){ points=last; status="已撤销 · \(points.count) 个点" }
    }
    func load(_ url:URL,from:String="00:00",to:String="00:02"){
        guard !busy else {return}
        a=from; b=to
        fetch(url,initial:true)
    }
    func fetch(_ url:URL,initial:Bool=false){
        guard !busy else {return}
        guard let start=seconds(a),let end=seconds(b),end>start else {
            failure="请用 分:秒 或秒数输入时间，结束时间须晚于开始时间。";return
        }
        let temp=FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString+".png")
        run(["action":"frame","path":url.path,"start":start,"end":end,"image":temp.path,"initial":initial]) { [weak self] e in
            defer {try? FileManager.default.removeItem(at:temp)}
            guard let s=self,let i=e.info,let data=try? Data(contentsOf:temp),let image=NSImage(data:data)
            else {self?.failure="读取首帧失败";return}
            if url != s.source || i.source_id != s.info?.source_id || i.first_pts != s.info?.first_pts {
                s.points=[];s.serial=0;s.history=[]
            }
            s.resetResult()
            s.source=url;s.info=i;s.frame=image;s.a=clock(i.start);s.b=clock(i.end)
            s.status="点击画面添加追踪点 · 修改起点会重置标注"
        }
    }
    func track(){
        guard let url=source,let i=info,!busy,current,!points.isEmpty,validNames else {return}
        resetResult()
        run(["action":"track","path":url.path,"start":i.start,"end":i.end,
             "source_id":i.source_id,"first_pts":i.first_pts,"points":points.map{$0.dict},
             "device":device,"width":width,"out":folder.path]) { [weak self] e in
            guard let s=self,let path=e.result else {return}
            let dir=URL(fileURLWithPath:path)
            s.result=dir
            s.player=AVPlayer(url:dir.appendingPathComponent("tracking_preview.mp4"))
            s.showing=true
            let dev=(e.device ?? "").uppercased()
            let elapsed=String(format:"%.1f",e.seconds ?? 0)
            s.status="已导出 4 个文件 · \(dev) · \(elapsed) 秒"+(e.fallback == nil ? "" : " · MPS 不可用，已切换 CPU")
            s.player?.play()
        }
    }
    func cancel(){
        guard let p=job else{return}
        if p.isRunning { p.terminate() }
        job=nil;busy=false;status="已取消，标注已保留"
    }
    func run(_ params:[String:Any],onDone:@escaping(Event)->Void){
        guard !busy else {return}
        let proc=Process(), input=Pipe(),output=Pipe()
        proc.executableURL=project.appendingPathComponent(".venv/bin/python")
        guard let script=Bundle.main.url(forResource:"tracker",withExtension:"py") else {
            failure="找不到本地追踪脚本";return
        }
        proc.arguments=["-B","-u",script.path]
        proc.currentDirectoryURL=project
        proc.standardInput=input;proc.standardOutput=output
        proc.standardError=FileHandle.standardError
        do {
            var data=try JSONSerialization.data(withJSONObject:params)
            data.append(10)
            try proc.run()
            job=proc;busy=true;started=Date();status="正在启动本地任务…"
            let payload=data
            DispatchQueue.global(qos:.userInitiated).async {
                try? input.fileHandleForWriting.write(contentsOf:payload)
                try? input.fileHandleForWriting.close()
            }
            DispatchQueue.global(qos:.userInitiated).async {
                var pending=Data(),last:Event?
                while true {
                    let chunk=output.fileHandleForReading.availableData
                    if chunk.isEmpty {break}
                    pending.append(chunk)
                    while let i=pending.firstIndex(of:10) {
                        let line=pending.prefix(upTo:i)
                        let event=try? JSONDecoder().decode(Event.self,from:Data(line))
                        pending.removeSubrange(...i)
                        if let msg=event?.status {
                            DispatchQueue.main.async { if self.job===proc {self.status=msg} }
                        } else if let e=event {last=e}
                    }
                }
                proc.waitUntilExit()
                let final=last
                DispatchQueue.main.async {
                    guard self.job===proc else {return}
                    self.busy=false;self.job=nil
                    guard proc.terminationStatus==0,let e=final,e.error==nil else {
                        self.status="任务未完成"
                        self.failure=final?.error ?? "本地进程退出 (\(proc.terminationStatus))。请尝试较短片段、较低分辨率或 CPU。"
                        return
                    }
                    onDone(e)
                }
            }
        } catch { failure="无法启动项目中已有的 Python 环境。\n\(error.localizedDescription)" }
    }
}

// Use the native AppKit player directly. The SwiftUI VideoPlayer overlay can
// abort during its first metadata lookup on this macOS runtime.
struct PlaybackView: NSViewRepresentable {
    let player: AVPlayer
    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.controlsStyle = .inline
        view.videoGravity = .resizeAspect
        view.player = player
        view.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        view.setContentCompressionResistancePriority(.defaultLow, for: .vertical)
        return view
    }
    func updateNSView(_ view: AVPlayerView, context: Context) {
        if view.player !== player { view.player = player }
    }
    static func dismantleNSView(_ view: AVPlayerView, coordinator: ()) {
        view.player = nil
    }
}

struct Stage:View {
    @ObservedObject var s:Session
    var body:some View {
        ZStack {
            Color(red:0.08,green:0.09,blue:0.11)
            if s.showing,let player=s.player {
                PlaybackView(player:player)
            } else if let i=s.info,let frame=s.frame {
                GeometryReader { geo in
                    let scale=min(geo.size.width/Double(i.width),geo.size.height/Double(i.height))
                    let w=Double(i.width)*scale,h=Double(i.height)*scale
                    ZStack(alignment:.topLeading) {
                        Image(nsImage:frame).resizable().interpolation(.high).frame(width:w,height:h)
                        ForEach(s.points){p in
                            ZStack {
                                Circle().stroke(.black.opacity(0.9),lineWidth:5)
                                Circle().stroke(p.color,lineWidth:2.8)
                                Circle().fill(.white).frame(width:3,height:3)
                            }.frame(width:14,height:14)
                                .position(x:(p.x+0.5)*scale,y:(p.y+0.5)*scale)
                        }
                    }
                    .frame(width:w,height:h)
                    .clipped().contentShape(Rectangle())
                    .onTapGesture(coordinateSpace:.local){ pos in
                        s.add(min(Double(i.width-1),max(0,pos.x/scale-0.5)),
                              min(Double(i.height-1),max(0,pos.y/scale-0.5)))
                    }
                    .position(x:geo.size.width/2,y:geo.size.height/2)
                }
            } else {
                VStack(spacing:15) {
                    Image(systemName:"film").font(.system(size:40,weight:.light))
                    Text("选择一段 MP4 视频").font(.title3.weight(.medium))
                    Button("导入视频…"){s.pickFile()}.buttonStyle(.borderedProminent).controlSize(.large)
                    Text("视频与轨迹仅在这台 Mac 上处理").font(.callout).foregroundStyle(.white.opacity(0.65))
                }.foregroundStyle(.white).disabled(s.busy)
            }
        }.clipShape(RoundedRectangle(cornerRadius:10))
    }
}
struct Inspector:View {
    @ObservedObject var s:Session
    var body:some View {
        VStack(alignment:.leading,spacing:12){
            HStack {
                Text("追踪点").font(.headline)
                Text("\(s.points.count)").foregroundStyle(.secondary)
                Spacer()
                Button {s.undo()} label:{Label("撤销",systemImage:"arrow.uturn.backward")}
                    .disabled(s.history.isEmpty || s.showing)
            }
            ScrollViewReader {reader in
                ScrollView {
                    LazyVStack(spacing:7) {
                        if s.points.isEmpty {
                            VStack(spacing:10){
                                Image(systemName:"scope").font(.title2)
                                Text("点击首帧添加追踪点")
                                Text("可直接编辑点名").font(.callout)
                            }.foregroundStyle(.secondary).frame(maxWidth:.infinity).padding(.top,30)
                        }
                        ForEach($s.points){$p in
                            HStack(spacing:10){
                                Circle().fill(p.color).frame(width:12,height:12)
                                VStack(alignment:.leading,spacing:3){
                                    TextField("名称",text:$p.name).textFieldStyle(.roundedBorder)
                                    Text(String(format:"X %.1f   Y %.1f",p.x,p.y)).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                                }
                                Button {s.remove(p.id)} label:{Image(systemName:"trash")}.buttonStyle(.plain).help("删除追踪点")
                            }.id(p.id)
                        }
                    }.padding(10)
                }.background(Color(nsColor:.textBackgroundColor),in:RoundedRectangle(cornerRadius:8))
                    .onChange(of:s.points.count){_,_ in if let p=s.points.last {reader.scrollTo(p.id,anchor:.bottom)} }
                    .disabled(s.showing)
            }.frame(minHeight:110)
            if !s.validNames {Text("名称须非空且不能重复").foregroundStyle(.orange)}
            Divider()
            Picker("计算设备",selection:$s.device){
                Text("自动 · 优先 MPS").tag("auto")
                Text("仅 CPU").tag("cpu")
            }
            Picker("推理尺寸",selection:$s.width){
                Text("256 × 192 · 省内存").tag(256)
                Text("384 × 288 · 均衡").tag(384)
                Text("512 × 384 · 原模型").tag(512)
            }
            Divider()
            HStack{
                Text("输出目录").font(.headline)
                Spacer()
                Button("选择…"){s.pickFolder()}
            }
            Text(s.folder.path.replacingOccurrences(of:NSHomeDirectory(),with:"~"))
                .lineLimit(2).truncationMode(.middle).foregroundStyle(.secondary).font(.caption).help(s.folder.path)
            Button {s.track()} label:{
                Label("开始追踪并导出",systemImage:"play.fill").font(.headline).frame(maxWidth:.infinity).padding(.vertical,4)
            }.buttonStyle(.borderedProminent).controlSize(.large)
                .disabled(s.points.isEmpty || !s.current || !s.validNames || s.showing)
        }.disabled(s.busy)
    }
}
struct MainView:View {
    @StateObject var s=Session()
    var body:some View {
        VStack(spacing:14){
            HStack(spacing:14){
                Button {s.pickFile()} label:{Label("导入 MP4",systemImage:"folder")}
                if let url=s.source,let i=s.info {
                    Text(url.lastPathComponent).lineLimit(1).truncationMode(.middle).font(.headline)
                    Spacer()
                    Text("\(i.width) × \(i.height)  ·  \(String(format:"%.2f",i.fps)) fps  ·  \(clock(i.duration))")
                        .foregroundStyle(.secondary).monospacedDigit()
                } else {Spacer();Text("CoTracker3  /  Offline").foregroundStyle(.secondary)}
            }.disabled(s.busy)
            Divider()
            HStack(spacing:18){
                VStack(alignment:.leading,spacing:12) {
                    HStack(spacing:10){
                        Text("起点")
                        TextField("00:00",text:$s.a).frame(width:90)
                        Text("终点")
                        TextField("00:02",text:$s.b).frame(width:90)
                        Button("载入首帧"){if let url=s.source{s.fetch(url)}}
                            .buttonStyle(.borderedProminent).disabled(s.current)
                        Spacer()
                        if let i=s.info,s.current {Text("\(i.frames) 帧").foregroundStyle(.secondary)}
                    }.textFieldStyle(.roundedBorder).monospacedDigit()
                        .disabled(s.busy || s.source==nil)
                    Stage(s:s)
                    HStack {
                        if s.showing {
                            Button("返回标注"){s.player?.pause();s.showing=false}
                            Text("空心圈表示预测不可见").foregroundStyle(.secondary)
                        } else if let i=s.info {
                            if s.current {
                                Text("首帧  \(clock(i.first_time))   ·   #\(i.first_frame)").monospacedDigit().foregroundStyle(.secondary)
                            } else {
                                Text("时间已改，请载入首帧").foregroundStyle(.orange)
                            }
                            if s.result != nil {
                                Button("回放"){s.showing=true;s.player?.seek(to:.zero);s.player?.play()}
                            }
                        } else {Text("起止时间支持 分:秒 或秒数").foregroundStyle(.secondary)}
                        Spacer()
                        if let dir=s.result {
                            Button("查看导出文件"){NSWorkspace.shared.open(dir)}
                        }
                    }.frame(height:24).disabled(s.busy)
                }
                Divider()
                Inspector(s:s).frame(width:254)
            }
            Divider()
            HStack(spacing:10) {
                if s.busy {ProgressView().controlSize(.small)}
                else {Image(systemName:s.result==nil ? "scope":"checkmark.circle.fill").foregroundStyle(Color.accentColor)}
                Text(s.status).lineLimit(1)
                Spacer()
                if s.busy {
                    TimelineView(.periodic(from:s.started,by:1)){ context in
                        Text("\(max(0,Int(context.date.timeIntervalSince(s.started)))) 秒").monospacedDigit().foregroundStyle(.secondary)
                    }
                    Button("取消"){s.cancel()}
                } else {Text("CoTracker3 Offline").font(.caption).foregroundStyle(.secondary)}
            }.frame(height:25)
        }.padding(.horizontal,20).padding(.vertical,16)
        .frame(minWidth:890,minHeight:600)
        .onAppear{
            NSApp.activate(ignoringOtherApps:true)
            let args=CommandLine.arguments
            if let idx=args.firstIndex(of:"--clip"),args.count>idx+3 {
                s.load(URL(fileURLWithPath:args[idx+1]),from:args[idx+2],to:args[idx+3])
            }
        }
        .onDisappear{s.cancel();s.player?.pause()}
        .alert("无法完成操作",isPresented:Binding(get:{s.failure != nil},set:{if !$0{s.failure=nil}})){
            Button("好",role:.cancel){}
        }message:{Text(s.failure ?? "")}
    }
}
final class Delegate:NSObject,NSApplicationDelegate {
    func applicationShouldTerminateAfterLastWindowClosed(_ sender:NSApplication)->Bool {true}
}
@main struct MotionTracker:App {
    @NSApplicationDelegateAdaptor(Delegate.self) var delegate
    var body:some Scene {
        Window(title,id:"tracker"){MainView()}
            .defaultSize(width:1150,height:690)
            .windowResizability(.contentMinSize)
    }
}
