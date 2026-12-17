"""Simulation-only C01: replay an eight-second excerpt of human cello bow motion."""
import argparse
from pathlib import Path
import time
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
    args = parser.parse_args()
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
    rows=[]
    with mujoco.viewer.launch_passive(model,data) as viewer:
        reported = False
        while viewer.is_running():
            start=time.monotonic()
            if data.time < times[-1]:
                for _ in range(8):
                    if data.time >= times[-1]:
                        break
                    data.ctrl[:] = [np.interp(data.time,times,qout[:,j]) for j in range(model.nu)]
                    mujoco.mj_step(model,data)
                mujoco.mj_forward(model,data)
                goal=np.array([np.interp(data.time,times,targets[:,j]) for j in range(3)])
                actual=data.xpos[bid].copy()
                rows.append([data.time,*goal,*actual,np.linalg.norm(goal-actual)])
            elif not reported:
                reported=True
                if rows:
                    r=np.asarray(rows)
                    np.savetxt(project/"c01_retarget_log.csv",r,delimiter=",",header="time,target_x,target_y,target_z,actual_x,actual_y,actual_z,error_m",comments="")
                    print(f"Tracking RMS: {np.sqrt(np.mean(r[:,-1]**2))*1000:.2f} mm")
                    print("Saved c01_retarget_log.csv. Close the window to finish.")
            viewer.sync()
            time.sleep(max(0,0.016-(time.monotonic()-start)))

if __name__ == "__main__":
    main()
