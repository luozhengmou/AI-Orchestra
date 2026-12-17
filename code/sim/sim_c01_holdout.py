"""C01 fixed-parameter holdout validation in MuJoCo, simulation only."""
import argparse
from pathlib import Path
import time
import json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import mujoco.viewer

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("DataMocap_Player.csv"))
    parser.add_argument("--params", type=Path, default=Path("c01_optuna_best.json"))
    args = parser.parse_args()
    training = json.loads(args.params.read_text(encoding="utf-8"))
    holdout_start = 8.0
    holdout_end = 16.0
    if abs(float(training["seconds"])-holdout_start)>1e-6:
        raise ValueError("Expected parameters optimized on exactly the first 8 seconds.")
    best_params = {k:float(training["best_params"][k]) for k in ("kp_scale","kd_scale","preview_s")}
    if not all(np.isfinite(list(best_params.values()))):
        raise ValueError("Nonfinite controller parameters.")
    if not (0.5<=best_params["kp_scale"]<=3.0 and 0.15<=best_params["kd_scale"]<=1.5 and 0<=best_params["preview_s"]<=0.2):
        raise ValueError("Parameters outside original bounded search.")
    project = Path.cwd()
    csv = np.genfromtxt(args.csv, names=True, delimiter=",", encoding="utf-8")
    markers = np.stack([named_xyz(csv,name) for name in ("MTip","MFrog","MBow_A","MBow_B","MBow_C")], axis=1)
    pick = np.flatnonzero(csv["Time_s"] <= holdout_end)[::4]
    if len(pick)<2:
        raise ValueError("Selected excerpt has too few frames")
    markers = markers[pick]
    times = csv["Time_s"][pick] - csv["Time_s"][pick[0]]
    if not np.all(np.isfinite(markers)):
        raise ValueError("Missing/nonfinite marker values in selected excerpt")
    ref = markers[0]
    # Define a right-handed source frame: bow axis and marker triangle.
    sx = unit(ref[0] - ref[1])
    sv = ref[2] - (ref[3] + ref[4]) / 2
    sz = unit(sv - np.dot(sv, sx)*sx)
    sy = np.cross(sz, sx)
    source_frame = np.column_stack((sx, sy, sz))

    scene = make_scene(project)
    model = build(scene)
    data = home_data(model)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "violin_bow")
    p0 = data.xpos[bid].copy()
    R0 = data.xmat[bid].reshape(3,3).copy()
    align = R0 @ source_frame.T

    # Show the observed instrument's nut/bridge reference line, not an acoustic model.
    raw_refs = np.vstack((named_xyz(csv,"MNut")[pick[0]], named_xyz(csv,"MBridge")[pick[0]]))
    sim_refs = p0 + (raw_refs - ref[1]) @ align.T
    world = scene.find("worldbody")
    add_vis(world, name="cello_reference", type="capsule", fromto=vec(sim_refs.ravel()), size="0.003", rgba="0.40 0.75 1 1")
    for name, p in zip(("nut_marker","bridge_marker"),sim_refs):
        add_vis(world, name=name, type="sphere", pos=vec(p), size="0.009", rgba="0.4 0.75 1 1")
    model = build(scene)
    data = home_data(model)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "violin_bow")
    if model.nq != 6 or model.nv != 6 or model.nu != 6:
        raise ValueError("Expected the original six-joint UR5e position-actuated model")
    targets = p0 + (markers[:,1,:]-ref[1]) @ align.T
    orientations = np.array([align @ fit_rotation(ref,f) @ align.T @ R0 for f in markers])

    # Inverse kinematics with a warm start. Only the IK copy is set directly.
    ik = home_data(model)
    jp = np.zeros((3,model.nv))
    jr = np.zeros((3,model.nv))
    qout = []
    pos_res, rot_res = [], []
    failure = None
    for goal, orientation in zip(targets,orientations):
        for _ in range(40):
            mujoco.mj_forward(model, ik)
            ep = goal - ik.xpos[bid]
            er = rotation_error(ik.xmat[bid].reshape(3,3), orientation)
            error = np.r_[ep,er]
            if np.linalg.norm(ep)<0.0002 and np.linalg.norm(er)<0.001:
                break
            mujoco.mj_jacBody(model,ik,jp,jr,bid)
            J = np.vstack((jp,jr))
            dq = J.T @ np.linalg.solve(J@J.T + 0.001*np.eye(6),error)
            ik.qpos[:] = np.clip(ik.qpos + np.clip(dq,-0.08,0.08), model.jnt_range[:,0],model.jnt_range[:,1])
        mujoco.mj_forward(model,ik)
        pe = np.linalg.norm(goal-ik.xpos[bid])
        re = np.arccos(np.clip((np.trace(ik.xmat[bid].reshape(3,3).T @ orientation)-1)/2,-1,1))
        pos_res.append(pe); rot_res.append(re)
        qout.append(ik.qpos.copy())
        if pe > .015 or re > .15:
            failure = dict(time_s=float(times[len(qout)-1]),position_mm=float(pe*1000),rotation_deg=float(np.degrees(re)))
            print("IK failed the existing residual threshold:",failure)
            qout.pop(); pos_res.pop(); rot_res.pop()
            break
    n=len(qout)
    if n<2 or times[n-1]<=holdout_start:
        report=dict(status="no_valid_holdout",ik_failure=failure,planned_until_s=float(times[n-1]) if n else None)
        (project/"c01_holdout_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print("No valid holdout trajectory. Saved c01_holdout_summary.json.")
        return
    times=times[:n]; targets=targets[:n]; orientations=orientations[:n]; qout=np.array(qout)
    print(f"Planned {len(times)} target poses over {times[-1]:.2f} seconds.")
    print(f"IK maximum residual: {max(pos_res)*1000:.2f} mm, {np.degrees(max(rot_res)):.2f} deg")

    # Same target, IK solution, integrator, robot and actuator force limits as C01.
    # Search only PD gain multipliers and offline reference lookahead.
    original_gain = model.actuator_gainprm.copy()
    original_bias = model.actuator_biasprm.copy()
    if not np.allclose(original_bias[:,1], -original_gain[:,0]) or np.any(original_bias[:,2] >= 0):
        raise ValueError("Expected the original affine position-servo actuators.")
    desired_tips = targets + 0.70 * orientations[:, :, 0]
    low = model.actuator_ctrlrange[:,0]
    high = model.actuator_ctrlrange[:,1]
    baseline_params = dict(kp_scale=1.0, kd_scale=1.0, preview_s=0.0)

    def run_sim(params, keep_log=False):
        # Restore from original arrays on every trial; never modify the source XML.
        model.actuator_gainprm[:] = original_gain
        model.actuator_biasprm[:] = original_bias
        model.actuator_gainprm[:,0] *= params["kp_scale"]
        model.actuator_biasprm[:,1] *= params["kp_scale"]
        model.actuator_biasprm[:,2] *= params["kd_scale"]

        d = home_data(model)
        rows = []
        while d.time < times[-1]:
            frame_start = d.time
            for _ in range(8):
                if d.time >= times[-1]:
                    break
                query = min(d.time + params["preview_s"], times[-1])
                d.ctrl[:] = np.clip(
                    [np.interp(query,times,qout[:,j]) for j in range(model.nu)],
                    low, high
                )
                mujoco.mj_step(model,d)
                if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                    return None
            if d.time <= frame_start or not np.isfinite(d.time):
                return None
            mujoco.mj_forward(model,d)
            goal = np.array([np.interp(d.time,times,targets[:,j]) for j in range(3)])
            goal_tip = np.array([np.interp(d.time,times,desired_tips[:,j]) for j in range(3)])
            actual = d.xpos[bid].copy()
            actual_tip = actual + 0.70*d.xmat[bid].reshape(3,3)[:,0]
            frog_error = np.linalg.norm(goal-actual)
            tip_error = np.linalg.norm(goal_tip-actual_tip)
            if not np.isfinite(frog_error+tip_error) or max(frog_error,tip_error)>1.0:
                return None
            rows.append([d.time, *goal, *actual, frog_error, *goal_tip, *actual_tip, tip_error])
        r=np.asarray(rows)
        scored = r[r[:,0] > holdout_start + 1e-9]
        if len(scored)==0:
            return None
        frog=scored[:,7]*1000
        tip=scored[:,14]*1000
        metrics=dict(
            frog_rms_mm=float(np.sqrt(np.mean(frog**2))),
            tip_rms_mm=float(np.sqrt(np.mean(tip**2))),
            frog_max_mm=float(np.max(frog)),
            tip_max_mm=float(np.max(tip)),
            score_mm=float(np.sqrt(np.mean((frog**2+tip**2)/2))),
            rows=int(len(scored)),
        )
        return metrics, r if keep_log else None

    def write_log(path, r):
        header="time,target_x,target_y,target_z,actual_x,actual_y,actual_z,error_m,target_tip_x,target_tip_y,target_tip_z,actual_tip_x,actual_tip_y,actual_tip_z,tip_error_m"
        np.savetxt(path,r,delimiter=",",header=header,comments="")


    base_result = run_sim(baseline_params,True)
    best_result = run_sim(best_params,True)
    if base_result is None or best_result is None:
        report=dict(status="simulation_failed",baseline_succeeded=base_result is not None,fixed_succeeded=best_result is not None,ik_failure=failure)
        (project/"c01_holdout_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report,indent=2))
        return
    base, base_rows = base_result
    best, best_rows = best_result
    write_log(project/"c01_holdout_baseline_log.csv",base_rows)
    write_log(project/"c01_holdout_fixed_log.csv",best_rows)
    report=dict(
        experiment="C01 fixed-parameter holdout",
        status="complete" if failure is None and times[-1]>=holdout_end-1e-6 else "partial_holdout",
        planned_input_interval_s=[0.0,float(times[-1])],
        scored_interval_s=[holdout_start,float(times[-1])],
        ik_failure=failure,
        ik_max_position_mm=float(max(pos_res)*1000),
        ik_max_rotation_deg=float(np.degrees(max(rot_res))),
        fixed_params=best_params,
        baseline=base,fixed=best,
        score_improvement_pct=100*(1-best["score_mm"]/base["score_mm"]),
        frog_improvement_pct=100*(1-best["frog_rms_mm"]/base["frog_rms_mm"]),
        note="No optimization. Both runs start from the original home pose, use the original data alignment and the original model. Only the unseen interval after 8 s is scored. Trajectory logs include warm-up. This is within-performance generalization, not transfer to a new composition or robot."
    )
    (project/"c01_holdout_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    model.actuator_gainprm[:]=original_gain
    model.actuator_biasprm[:]=original_bias
    print(json.dumps(report,indent=2))
    print("Saved c01_holdout_summary.json and both holdout logs. Original results unchanged.")

if __name__ == "__main__":
    main()
