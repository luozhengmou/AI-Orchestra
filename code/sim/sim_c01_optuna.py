"""Simulation-only C01 Optuna: bounded PD/preview search; no physical robot interface."""
import argparse
from pathlib import Path
import time
import json
import optuna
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
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be at least 1")
    if args.seconds <= 0:
        parser.error("--seconds must be greater than zero")
    project = Path.cwd()
    csv = np.genfromtxt(args.csv, names=True, delimiter=",", encoding="utf-8")
    markers = np.stack([named_xyz(csv,name) for name in ("MTip","MFrog","MBow_A","MBow_B","MBow_C")], axis=1)
    pick = np.flatnonzero(csv["Time_s"] <= args.seconds)[::4]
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
            print(f"IK stopped at frame {len(qout)}: residual {pe*1000:.1f} mm, {np.degrees(re):.1f} deg")
            print("This placement cannot reproduce the full requested pose reliably. No simulation played.")
            return
    qout=np.array(qout)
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
        frog=r[:,7]*1000
        tip=r[:,14]*1000
        metrics=dict(
            frog_rms_mm=float(np.sqrt(np.mean(frog**2))),
            tip_rms_mm=float(np.sqrt(np.mean(tip**2))),
            frog_max_mm=float(np.max(frog)),
            tip_max_mm=float(np.max(tip)),
            score_mm=float(np.sqrt(np.mean((frog**2+tip**2)/2))),
            rows=int(len(r)),
        )
        return metrics, r if keep_log else None

    def write_log(path, r):
        header="time,target_x,target_y,target_z,actual_x,actual_y,actual_z,error_m,target_tip_x,target_tip_y,target_tip_z,actual_tip_x,actual_tip_y,actual_tip_z,tip_error_m"
        np.savetxt(path,r,delimiter=",",header=header,comments="")

    base_result = run_sim(baseline_params,True)
    if base_result is None:
        raise RuntimeError("Default baseline simulation failed; stop and check model.")
    base, base_rows = base_result
    print("HEADLESS BASELINE:",json.dumps(base),flush=True)
    write_log(project/"c01_optuna_baseline_log.csv",base_rows)

    def objective(trial):
        params = dict(
            kp_scale=trial.suggest_float("kp_scale",0.5,3.0,log=True),
            kd_scale=trial.suggest_float("kd_scale",0.15,1.5,log=True),
            preview_s=trial.suggest_float("preview_s",0.0,0.20),
        )
        result = run_sim(params)
        if result is None:
            trial.set_user_attr("unstable",True)
            return 1000000.0
        metrics,_ = result
        for key,value in metrics.items():
            trial.set_user_attr(key,value)
        return metrics["score_mm"]

    study=optuna.create_study(
        direction="minimize",sampler=optuna.samplers.TPESampler(seed=args.seed)
    )
    # Include the untouched controller so the search cannot lose the baseline.
    study.enqueue_trial(baseline_params)
    study.optimize(objective,n_trials=args.trials,n_jobs=1)
    best=study.best_params
    best_result=run_sim(best,True)
    if best_result is None:
        raise RuntimeError("Best trial did not reproduce a valid simulation.")
    metrics,best_rows=best_result
    write_log(project/"c01_optuna_best_log.csv",best_rows)
    # Export trials without requiring pandas in the local environment.
    import csv as csv_module
    fields=["trial","score_mm","state","kp_scale","kd_scale","preview_s","frog_rms_mm","tip_rms_mm","frog_max_mm","tip_max_mm","unstable"]
    with (project/"c01_optuna_trials.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv_module.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for trial in study.trials:
            row=dict(trial=trial.number,score_mm=trial.value,state=trial.state.name)
            row.update(trial.params)
            row.update({k:v for k,v in trial.user_attrs.items() if k in fields})
            writer.writerow(row)
    result=dict(
        experiment="C01 Optuna simulation-only",
        seconds=float(times[-1]),trials=len(study.trials),seed=args.seed,
        selection_metric="RMS of frog and virtual-tip 3D errors combined",
        baseline=base,best_params=best,best=metrics,
        score_improvement_pct=100*(1-metrics["score_mm"]/base["score_mm"]),
        frog_improvement_pct=100*(1-metrics["frog_rms_mm"]/base["frog_rms_mm"]),
        note="In-sample optimization on first eight seconds by default; no claim of transfer. Preview uses future samples of known offline script. No contact or sound simulation."
    )
    (project/"c01_optuna_best.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    model.actuator_gainprm[:]=original_gain
    model.actuator_biasprm[:]=original_bias
    print("\nRESULT:",json.dumps(result,indent=2))
    print("Saved c01_optuna_best.json, c01_optuna_trials.csv and baseline/best logs.")
    print("Original c01_retarget_log.csv and model files were not modified.")

if __name__ == "__main__":
    main()
