"""AI Orchestra C04A/B — export and independently replay a simulation archive.

No hardware I/O, no ROS publishers/action clients, no robot network connection.
The JSON contains a position-only JointTrajectory-shaped payload; sampled velocities
are separate diagnostics so the C01 linear-position replay semantics stay unchanged.
The trajectory includes 0–8 s warm-up and 8–16 s evaluation; not hardware-ready.
"""
from pathlib import Path
import argparse
import contextlib
import json
import time
import xml.etree.ElementTree as ET
import numpy as np

mujoco = None
SCHEMA = "ai-orchestra-c04-simulation-only-v1"
START = 8.0
END = 16.0
NJOINT = 6

def load_mujoco():
    global mujoco
    if mujoco is None:
        import mujoco as mj
        mujoco = mj

def named_xyz(csv, name):
    return np.column_stack([csv[name + "_" + axis] for axis in "xyz"])

def unit(v):
    return v / np.linalg.norm(v)

def fit_rotation(ref, frame):
    a = ref - ref.mean(axis=0)
    b = frame - frame.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    handedness = np.linalg.det(vt.T @ u.T)
    return vt.T @ np.diag([1, 1, handedness]) @ u.T

def vec(v):
    return " ".join(map(str, v))

def add_vis(parent, **kw):
    return ET.SubElement(parent, "geom", dict(kw, contype="0", conaffinity="0"))

def make_scene(project):
    folder = project / "mujoco_menagerie/universal_robots_ur5e"
    scene = ET.parse(folder / "scene.xml").getroot()
    robot = ET.parse(folder / "ur5e.xml").getroot()
    scene.remove(scene.find("include"))
    for i, child in enumerate(robot):
        scene.insert(i, child)
    scene.find("compiler").set("meshdir", str((folder / "assets").resolve()))
    wrist = scene.find(".//body[@name='wrist_3_link']")
    site = wrist.find("site[@name='attachment_site']")
    bow = ET.SubElement(wrist, "body", {"name":"violin_bow", "pos":site.get("pos"), "quat":site.get("quat")})
    add_vis(bow, name="bow_stick", type="capsule", fromto="0 0 0 0.70 0 0", size="0.004", rgba="0.45 0.22 0.08 1", mass="0.055")
    add_vis(bow, name="bow_hair", type="capsule", fromto="0 0 -0.025 0.70 0 -0.025", size="0.002", rgba="0.95 0.88 0.72 1", mass="0.005")
    return scene

def build(scene):
    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))

def home_data(model):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return data

def rotation_error(current, target):
    return 0.5 * sum(np.cross(current[:, j], target[:, j]) for j in range(3))

def add_reference(scene, refs):
    world = scene.find("worldbody")
    add_vis(world, name="cello_reference", type="capsule",
            fromto=vec(np.asarray(refs).ravel()), size="0.003", rgba="0.40 0.75 1 1")
    for name, p in zip(("nut_marker","bridge_marker"),refs):
        add_vis(world, name=name, type="sphere", pos=vec(p), size="0.009", rgba="0.4 0.75 1 1")

def joint_names(model):
    if (model.nq, model.nv, model.nu, model.njnt) != (6, 6, 6, 6):
        raise ValueError("Expected original 6-joint UR5e model")
    ids=np.asarray(model.actuator_trnid[:,0], dtype=int)
    if not np.array_equal(ids,np.arange(6)) or not np.array_equal(model.jnt_qposadr,np.arange(6)):
        raise ValueError("Unexpected MuJoCo actuator / joint order")
    return [mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,i) for i in range(6)]

def bounds(model):
    lo=np.where(model.jnt_limited,model.jnt_range[:,0],-np.inf)
    hi=np.where(model.jnt_limited,model.jnt_range[:,1],np.inf)
    clo=np.where(model.actuator_ctrllimited,model.actuator_ctrlrange[:,0],-np.inf)
    chi=np.where(model.actuator_ctrllimited,model.actuator_ctrlrange[:,1],np.inf)
    return lo,hi,clo,chi

def duration(t):
    ns=int(round(float(t)*1_000_000_000))
    return {"sec":ns//1_000_000_000,"nanosec":ns%1_000_000_000}

def valid_params(x):
    p={k:float(x[k]) for k in ("kp_scale","kd_scale","preview_s")}
    if not np.isfinite(list(p.values())).all():
        raise ValueError("Nonfinite controller parameters")
    if not (.5<=p["kp_scale"]<=3. and .15<=p["kd_scale"]<=1.5 and 0<=p["preview_s"]<=.2):
        raise ValueError("Controller parameters outside C01 search bounds")
    return p

def validate_archive(a):
    if a.get("schema")!=SCHEMA or a.get("simulation_only") is not True:
        raise ValueError("Not a C04 simulation-only archive")
    msg=a["trajectory"]
    names=msg["joint_names"]
    if len(names)!=NJOINT or len(set(names))!=NJOINT or any(not isinstance(n,str) or not n for n in names):
        raise ValueError("Invalid joint names")
    t=[]; q=[]
    for point in msg["points"]:
        d=point["time_from_start"]; sec,ns=d["sec"],d["nanosec"]
        if type(sec) is not int or type(ns) is not int or sec<0 or not 0<=ns<1_000_000_000:
            raise ValueError("Invalid duration")
        if len(point["positions"])!=NJOINT:
            raise ValueError("Invalid position vector")
        t.append(sec+ns*1e-9); q.append(point["positions"])
    t=np.asarray(t,float); q=np.asarray(q,float)
    if len(t)<2 or abs(t[0])>1e-9 or not np.all(np.diff(t)>0) or not np.isfinite(q).all():
        raise ValueError("Nonfinite or nonmonotonic trajectory")
    vel=np.asarray(a["sampled_velocity_rad_s"],float)
    if vel.shape!=q.shape or not np.isfinite(vel).all():
        raise ValueError("Invalid sampled velocity metadata")
    if not np.allclose(vel,np.gradient(q,t,axis=0),rtol=1e-5,atol=1e-6):
        raise ValueError("Sampled velocity metadata does not match waypoints")
    for k in ("target_frog_m","target_tip_m"):
        arr=np.asarray(a[k],float)
        if arr.shape!=(len(t),3) or not np.isfinite(arr).all():
            raise ValueError("Invalid target metadata: "+k)
    refs=np.asarray(a["cello_reference_m"],float)
    if refs.shape!=(2,3) or not np.isfinite(refs).all():
        raise ValueError("Invalid reference metadata")
    if int(a["waypoint_count"])!=len(t) or abs(t[-1]-float(a["duration_s"]))>1e-8:
        raise ValueError("Inconsistent archive duration/count")
    valid_params(a["simulation_controller"])
    return t,q,vel,names

def read_archive(path):
    a=json.loads(Path(path).read_text(encoding="utf-8"))
    return a,validate_archive(a)

def export(args):
    load_mujoco()
    old=json.loads(args.params.read_text(encoding="utf-8"))
    if abs(float(old["seconds"])-START)>1e-6:
        raise ValueError("Expected C01 first-8-second optimization artifact")
    params=valid_params(old["best_params"])
    csv=np.genfromtxt(args.csv,names=True,delimiter=",",encoding="utf-8")
    markers=np.stack([named_xyz(csv,n) for n in ("MTip","MFrog","MBow_A","MBow_B","MBow_C")],axis=1)
    pick=np.flatnonzero(csv["Time_s"]<=END)[::4]
    times=csv["Time_s"][pick]-csv["Time_s"][pick[0]]
    if len(times)<2 or times[-1]<END-1e-6 or not np.all(np.diff(times)>0):
        raise ValueError("Expected complete C01 0-16 s input")
    markers=markers[pick]
    if not np.isfinite(markers).all():
        raise ValueError("Missing input markers")
    ref=markers[0]
    sx=unit(ref[0]-ref[1])
    sv=ref[2]-(ref[3]+ref[4])/2
    sz=unit(sv-np.dot(sv,sx)*sx)
    source_frame=np.column_stack((sx,np.cross(sz,sx),sz))
    scene=make_scene(args.project)
    model=build(scene)
    d=home_data(model)
    bid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"violin_bow")
    p0=d.xpos[bid].copy()
    R0=d.xmat[bid].reshape(3,3).copy()
    align=R0@source_frame.T
    raw_refs=np.vstack((named_xyz(csv,"MNut")[pick[0]],named_xyz(csv,"MBridge")[pick[0]]))
    refs=p0+(raw_refs-ref[1])@align.T
    add_reference(scene,refs)
    model=build(scene)
    names=joint_names(model)
    lo,hi,clo,chi=bounds(model)
    bid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"violin_bow")
    target=p0+(markers[:,1,:]-ref[1])@align.T
    orient=np.array([align@fit_rotation(ref,f)@align.T@R0 for f in markers])
    # Directly retain the same C01 IK solver, not a new optimization.
    ik=home_data(model)
    jp=np.zeros((3,model.nv)); jr=np.zeros((3,model.nv))
    qout=[]; pos_res=[]; rot_res=[]
    for i,(goal,R) in enumerate(zip(target,orient)):
        for _ in range(40):
            mujoco.mj_forward(model,ik)
            ep=goal-ik.xpos[bid]
            er=rotation_error(ik.xmat[bid].reshape(3,3),R)
            if np.linalg.norm(ep)<.0002 and np.linalg.norm(er)<.001:
                break
            mujoco.mj_jacBody(model,ik,jp,jr,bid)
            J=np.vstack((jp,jr))
            dq=J.T@np.linalg.solve(J@J.T+.001*np.eye(6),np.r_[ep,er])
            ik.qpos[:]=np.clip(ik.qpos+np.clip(dq,-.08,.08),lo,hi)
        mujoco.mj_forward(model,ik)
        pe=np.linalg.norm(goal-ik.xpos[bid])
        re=np.arccos(np.clip((np.trace(ik.xmat[bid].reshape(3,3).T@R)-1)/2,-1,1))
        if not np.isfinite([pe,re]).all() or pe>.015 or re>.15:
            raise ValueError(f"Original C01 IK threshold failed at {times[i]:.3f} s")
        qout.append(ik.qpos.copy()); pos_res.append(pe); rot_res.append(re)
    q=np.array(qout)
    vel=np.gradient(q,times,axis=0)
    target_tip=target+.70*orient[:,:,0]
    if (q<lo-1e-8).any() or (q>hi+1e-8).any() or (q<clo-1e-8).any() or (q>chi+1e-8).any():
        raise ValueError("IK trajectory exceeds modeled joint/control ranges")
    # ROS message-shaped position-only payload; velocity is separately saved below.
    # Time conversion to nanoseconds is intentional and also used by the independent reader.
    archive={
        "schema":SCHEMA,"simulation_only":True,
        "model":"MuJoCo Menagerie UR5e with collision-disabled bow/reference geometry",
        "source":"DataMocap_Player.csv (C01 0-16 s, every 4th mocap frame)",
        "duration_s":float(times[-1]),"waypoint_count":len(times),
        "simulation_controller":params,
        "trajectory":{"joint_names":names,"points":[{"positions":row.tolist(),"time_from_start":duration(t)}
                                                     for t,row in zip(times,q)]},
        "sampled_velocity_rad_s":vel.tolist(),
        "target_frog_m":target.tolist(),"target_tip_m":target_tip.tolist(),
        "cello_reference_m":refs.tolist(),
        "ik_max_position_mm":float(max(pos_res)*1000),
        "ik_max_rotation_deg":float(np.degrees(max(rot_res))),
        "note":"Offline position-only replay; no ROS connection. Velocity data is finite difference, not a hardware command."
    }
    validate_archive(archive)
    if args.archive.suffix.lower()!=".json":
        raise ValueError("Use a .json archive path")
    args.archive.write_text(json.dumps(archive,indent=2,allow_nan=False),encoding="utf-8")
    path=args.archive.with_suffix(".csv")
    np.savetxt(path,np.column_stack((times,q,vel)),delimiter=",",comments="",
               header="time_s,"+",".join(n+"_rad" for n in names)+","+",".join(n+"_rad_s" for n in names))
    # Re-read the saved representation, don't validate only in-memory values.
    read_archive(args.archive)
    print(json.dumps({"status":"exported","waypoints":len(times),"duration_s":float(times[-1]),
                      "ik_max_position_mm":archive["ik_max_position_mm"],"archive":str(args.archive),
                      "velocity_csv":str(path)},indent=2))

def check(args):
    a,(t,q,vel,names)=read_archive(args.archive)
    print(json.dumps({"status":"format_pass","simulation_only":True,"waypoint_count":len(t),
                      "duration_s":float(t[-1]),"joint_names":names,
                      "peak_sampled_vel_rad_s":np.max(np.abs(vel),axis=0).tolist(),
                      "ROS2_runtime_tested":False},indent=2))

def ros2_check(args):
    # OPTIONAL local ROS2 serialization test, deliberately without nodes or networking.
    a,(t,q,vel,names)=read_archive(args.archive)
    try:
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        from rclpy.serialization import serialize_message, deserialize_message
    except ImportError as exc:
        print(json.dumps({"status":"skipped","reason":"ROS2 Python message runtime unavailable",
                          "detail":str(exc),"format_pass":True},indent=2))
        return
    msg=JointTrajectory()
    msg.joint_names=names
    for raw in a["trajectory"]["points"]:
        p=JointTrajectoryPoint()
        p.positions=raw["positions"]
        p.time_from_start.sec=raw["time_from_start"]["sec"]
        p.time_from_start.nanosec=raw["time_from_start"]["nanosec"]
        msg.points.append(p)
    serialized=serialize_message(msg)
    recovered=deserialize_message(serialized,JointTrajectory)
    assert list(recovered.joint_names)==names and len(recovered.points)==len(t)
    assert np.array_equal(np.array([list(p.positions) for p in recovered.points]),q)
    assert all(p.time_from_start.sec==raw["time_from_start"]["sec"] and
               p.time_from_start.nanosec==raw["time_from_start"]["nanosec"]
               for p,raw in zip(recovered.points,a["trajectory"]["points"]))
    print(json.dumps({"status":"ROS2_local_serialization_pass","waypoints":len(t),
                      "serialized_bytes":len(serialized),"published":False},indent=2))

def replay(args):
    load_mujoco()
    a,(t,q,vel,names)=read_archive(args.archive)
    if t[-1]<END-1e-6 or t[-1]>END+1e-6:
        raise ValueError("Replay expects full C01 16-second archive")
    scene=make_scene(args.project)
    add_reference(scene,np.asarray(a["cello_reference_m"]))
    model=build(scene)
    if joint_names(model)!=names:
        raise ValueError("Archive / simulator joint order differs")
    lo,hi,clo,chi=bounds(model)
    if (q<lo-1e-8).any() or (q>hi+1e-8).any() or (q<clo-1e-8).any() or (q>chi+1e-8).any():
        raise ValueError("Archive exceeds modeled joint/control bounds")
    p=valid_params(a["simulation_controller"])
    old_gain=model.actuator_gainprm.copy(); old_bias=model.actuator_biasprm.copy()
    if not np.allclose(old_bias[:,1],-old_gain[:,0]) or np.any(old_bias[:,2]>=0):
        raise ValueError("Expected same C01 affine servo model")
    model.actuator_gainprm[:,0]*=p["kp_scale"]
    model.actuator_biasprm[:,1]*=p["kp_scale"]
    model.actuator_biasprm[:,2]*=p["kd_scale"]
    frog=np.asarray(a["target_frog_m"]); tip=np.asarray(a["target_tip_m"])
    d=home_data(model)
    bid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,"violin_bow")
    rows=[]; contact_pairs=set(); contact_steps=0; worst_dist=0.; exceeded=0
    peak_vel=np.zeros(6); peak_acc=np.zeros(6)
    def geo_name(i):
        return mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(i)) or f"geom_{i}"
    if args.view:
        import mujoco.viewer as viewer
        ctx=viewer.launch_passive(model,d)
    else:
        ctx=contextlib.nullcontext(None)
    started=time.monotonic()
    complete=True
    with ctx as view:
        while d.time<t[-1]-1e-9:
            if view is not None and not view.is_running():
                complete=False
                break
            for _ in range(8):
                if d.time>=t[-1]-1e-9:break
                query=min(d.time+p["preview_s"],t[-1])
                requested=np.array([np.interp(query,t,q[:,j]) for j in range(6)])
                d.ctrl[:]=np.clip(requested,clo,chi)
                oldv=d.qvel.copy(); oldt=d.time
                mujoco.mj_step(model,d)
                if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or d.time<=oldt:
                    raise RuntimeError("Simulation numerical failure")
                if (d.qpos<lo-1e-4).any() or (d.qpos>hi+1e-4).any():
                    exceeded+=1
                peak_vel=np.maximum(peak_vel,np.abs(d.qvel))
                peak_acc=np.maximum(peak_acc,np.abs(d.qvel-oldv)/(d.time-oldt))
                # Refresh kinematics/contact data for the newly integrated state.
                mujoco.mj_forward(model,d)
                penetrating=False
                for c in d.contact:
                    if c.dist<0:
                        penetrating=True
                        worst_dist=min(worst_dist,float(c.dist))
                        contact_pairs.add(tuple(sorted((geo_name(c.geom1),geo_name(c.geom2)))))
                contact_steps+=int(penetrating)
            mujoco.mj_forward(model,d)
            target=np.array([np.interp(d.time,t,frog[:,j]) for j in range(3)])
            target_tip=np.array([np.interp(d.time,t,tip[:,j]) for j in range(3)])
            actual=d.xpos[bid].copy()
            actual_tip=actual+.70*d.xmat[bid].reshape(3,3)[:,0]
            rows.append([d.time,np.linalg.norm(target-actual),np.linalg.norm(target_tip-actual_tip)])
            if view is not None:
                view.sync()
                time.sleep(max(0.,d.time-(time.monotonic()-started)))
    r=np.asarray(rows)
    if len(r)==0: raise RuntimeError("No replay samples")
    scored=r[r[:,0]>START+1e-9]
    metric=(float(np.sqrt(np.mean(scored[:,1:]**2))*1000) if len(scored) else None)
    report={
        "status":"simulation_replay_complete" if complete and d.time>=END-1e-6 else "partial",
        "independent_replay_without_mocap_or_IK":True,
        "archive_format":"pass","duration_s":float(d.time),
        "holdout_score_mm":metric,"holdout_samples":len(scored),
        "modeled_command_position_bounds":"pass",
        "modeled_actual_joint_limit_exceedance_steps":exceeded,
        "max_command_waypoint_delta_rad":np.max(np.abs(np.diff(q,axis=0)),axis=0).tolist(),
        "peak_command_sampled_velocity_rad_s":np.max(np.abs(vel),axis=0).tolist(),
        "peak_simulated_joint_velocity_rad_s":peak_vel.tolist(),
        "peak_simulated_joint_acceleration_rad_s2":peak_acc.tolist(),
        "modeled_penetrating_contact_steps":contact_steps,
        "modeled_penetrating_contact_pairs":sorted(contact_pairs),
        "max_modeled_penetration_m":-worst_dist,
        "limitations":["No actual robot or ROS2 controller connected.",
                       "No robot-specific real speed/acceleration limits tested; reported peaks only.",
                       "Collision screening limited to enabled geometries in Menagerie; bow and cello reference are collision-disabled.",
                       "Sampled velocity CSV is diagnostic, not a physical command or safety certification."]
    }
    args.report.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print("Saved "+str(args.report))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for cmd,fun in [("export",export),("check",check),("replay",replay),("ros2-check",ros2_check)]:
        s=sub.add_parser(cmd)
        s.add_argument("--archive",type=Path,default=Path("c04_sim_trajectory.json"))
        s.set_defaults(func=fun)
        if cmd in ("export","replay"):
            s.add_argument("--project",type=Path,default=Path.cwd())
        if cmd=="export":
            s.add_argument("--csv",type=Path,default=Path("DataMocap_Player.csv"))
            s.add_argument("--params",type=Path,default=Path("c01_optuna_best.json"))
        if cmd=="replay":
            s.add_argument("--report",type=Path,default=Path("c04_sim_replay_report.json"))
            s.add_argument("--view",action="store_true")
    args=p.parse_args()
    args.func(args)

if __name__=="__main__":
    main()
