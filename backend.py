import asyncio
import base64
import json
import math
import socket
import time
import cv2
import numpy as np
import websockets

# ================= CONFIGURATION =================
IP_WEBCAM_URL = "http://192.168.1.203:8080/video"  # Update to your phone's IP Webcam URL
CAR_A_IP = "192.168.43.101"                       # Update to Car A's IP address
CAR_A_PORT = 4210

WS_HOST = "0.0.0.0"
WS_PORT = 8765

JPEG_QUALITY = 50
LOOP_SLEEP_SEC = 0.015
# =================================================

# ================= ARUCO DETECTOR =================
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
ARUCO_PARAMS = cv2.aruco.DetectorParameters()
ARUCO_PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
ARUCO_PARAMS.errorCorrectionRate = 0.8
ARUCO_PARAMS.minMarkerPerimeterRate = 0.02
ARUCO_PARAMS.maxMarkerPerimeterRate = 4.0
DETECTOR = cv2.aruco.ArucoDetector(ARUCO_DICT, ARUCO_PARAMS)

ROLE_BY_ID = {
    0: "target",
    1: "object",
    2: "car_a",
    3: "car_b",
}


def detect_roles(frame: np.ndarray) -> dict:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners_list, ids, _ = DETECTOR.detectMarkers(gray)
    found = {}
    if ids is None:
        return found

    cv2.aruco.drawDetectedMarkers(frame, corners_list, ids)

    for idx, marker_id in enumerate(ids.flatten()):
        role = ROLE_BY_ID.get(int(marker_id))
        if role:
            pts = corners_list[idx].reshape((4, 2))
            cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
            dx = float(pts[1][0] - pts[0][0])
            dy = float(pts[1][1] - pts[0][1])
            angle_deg = round(math.degrees(math.atan2(dy, dx)), 1)
            found[role] = {
                "id": int(marker_id),
                "x": cx,
                "y": cy,
                "angle_deg": angle_deg,
            }
    return found


# ================= STATE & UDP =================
udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
connected_clients = set()

state = {
    "mission_active": False,
    "phase": "IDLE",
    "active_pusher": "CAR_A",
    "car_b_requested": False,
    "last_cmd": "S",
    "target_pos": None,
    "object_pos": None,
    "car_a_pos": None,
    "car_a_angle_deg": None,
    "car_b_pos": None,
    "staging_pos": None,
    "distance_to_goal_px": None,
    "logs": [],
}


def log_event(msg: str):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    state["logs"].append(line)
    state["logs"] = state["logs"][-40:]


def send_udp_to_car_a(payload: dict):
    try:
        raw = json.dumps(payload).encode("utf-8")
        udp_sock.sendto(raw, (CAR_A_IP, CAR_A_PORT))
    except Exception as exc:
        log_event(f"UDP send error: {exc}")


def compute_staging_point(obj_pt, target_pt, offset_px=75.0):
    ox, oy = obj_pt
    tx, ty = target_pt
    vx = tx - ox
    vy = ty - oy
    dist = math.hypot(vx, vy)
    if dist < 1e-5:
        return (round(ox, 1), round(oy, 1))
    ux, uy = vx / dist, vy / dist
    # Place staging point behind the object along the line away from target
    sx = ox - ux * offset_px
    sy = oy - uy * offset_px
    return (round(sx, 1), round(sy, 1))


def step_autonomous_control():
    obj = state["object_pos"]
    tgt = state["target_pos"]
    car_a = state["car_a_pos"]

    if obj and tgt:
        state["staging_pos"] = compute_staging_point(obj, tgt)
        state["distance_to_goal_px"] = round(math.hypot(tgt[0] - obj[0], tgt[1] - obj[1]), 1)
    else:
        state["staging_pos"] = None
        state["distance_to_goal_px"] = None

    if not state["mission_active"]:
        if state["phase"] not in ("IDLE", "MANUAL", "STOPPED"):
            state["phase"] = "IDLE"
        return

    if state["car_b_requested"]:
        state["phase"] = "CAR_B_ASSIST"
        state["active_pusher"] = "CAR_B"
        return

    if not obj or not tgt or not car_a:
        state["phase"] = "SEARCHING_MARKERS"
        state["last_cmd"] = "S"
        send_udp_to_car_a({"cmd": "DRIVE", "dir": "S"})
        return

    dist_goal = state["distance_to_goal_px"]
    if dist_goal is not None and dist_goal <= 150.0:
        state["phase"] = "GOAL_REACHED"
        state["mission_active"] = False
        state["last_cmd"] = "S"
        send_udp_to_car_a({"cmd": "DRIVE", "dir": "S"})
        log_event("Object reached target zone.")
        return

    state["phase"] = "PUSHING_A"
    state["active_pusher"] = "CAR_A"
    state["last_cmd"] = "F"
    send_udp_to_car_a({"cmd": "PUSH_TOWARD", "target_marker": 0, "object_marker": 1})


# ================= WEBSOCKET BROADCAST & HANDLER =================
async def broadcast_state(frame_b64: str):
    if not connected_clients:
        return
    message = json.dumps({
        "state": state,
        "frame": frame_b64,
    })
    stale = set()
    for ws in list(connected_clients):
        try:
            await ws.send(message)
        except Exception:
            stale.add(ws)
    connected_clients.difference_update(stale)


async def handle_client_command(raw_msg: str):
    try:
        data = json.loads(raw_msg)
    except json.JSONDecodeError:
        log_event("Ignored malformed JSON from dashboard.")
        return

    action = data.get("action", "")

    if action == "START_MISSION":
        state["mission_active"] = True
        state["car_b_requested"] = False
        state["active_pusher"] = "CAR_A"
        state["phase"] = "STARTING"
        send_udp_to_car_a({"cmd": "RECALL_CAR_B"})
        log_event("Mission started (Car A primary).")

    elif action == "STOP":
        state["mission_active"] = False
        state["car_b_requested"] = False
        state["phase"] = "STOPPED"
        state["last_cmd"] = "S"
        send_udp_to_car_a({"cmd": "STOP_CAR_B"})
        send_udp_to_car_a({"cmd": "DRIVE", "dir": "S"})
        log_event("Emergency STOP issued.")

    elif action == "CALL_CAR_B":
        state["car_b_requested"] = True
        state["active_pusher"] = "CAR_B"
        state["phase"] = "CAR_B_ASSIST"
        send_udp_to_car_a({"cmd": "CALL_CAR_B", "target_marker": 0, "object_marker": 1})
        log_event("Dispatched Car B via ESP-NOW.")

    elif action == "MANUAL_DRIVE":
        state["mission_active"] = False
        state["phase"] = "MANUAL"
        unit = data.get("unit", "A")
        cmd = data.get("cmd", "S")
        state["last_cmd"] = cmd
        if unit == "B":
            if cmd == "S":
                send_udp_to_car_a({"cmd": "STOP_CAR_B"})
            else:
                send_udp_to_car_a({"cmd": "CALL_CAR_B", "target_marker": 0, "object_marker": 1})
        else:
            send_udp_to_car_a({"cmd": "MANUAL_DRIVE", "unit": unit, "dir": cmd})
        log_event(f"Manual override -> Unit {unit}, Cmd {cmd}")


async def ws_handler(websocket):
    connected_clients.add(websocket)
    log_event(f"Dashboard connected ({len(connected_clients)} active).")
    try:
        async for message in websocket:
            await handle_client_command(message)
    except websockets.ConnectionClosed:
        pass
    finally:
        connected_clients.discard(websocket)
        log_event(f"Dashboard disconnected ({len(connected_clients)} active).")


# ================= VISION & CONTROL LOOP =================
async def vision_and_control_loop():
    cap = None
    fail_count = 0

    while True:
        try:
            if cap is None or not cap.isOpened():
                if cap is not None:
                    await asyncio.to_thread(cap.release)
                cap = await asyncio.to_thread(cv2.VideoCapture, IP_WEBCAM_URL)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    log_event(f"Cannot open camera stream: {IP_WEBCAM_URL}")
                    await asyncio.sleep(0.5)
                    continue
                fail_count = 0
                log_event("IP Webcam stream connected.")

            ret, frame = await asyncio.to_thread(cap.read)
            if not ret or frame is None:
                fail_count += 1
                if fail_count >= 5:
                    log_event("Camera frames interrupted; reopening stream...")
                    await asyncio.to_thread(cap.release)
                    cap = None
                    fail_count = 0
                await asyncio.sleep(0.1)
                continue

            fail_count = 0
            roles = detect_roles(frame)

            state["target_pos"] = (
                [round(roles["target"]["x"], 1), round(roles["target"]["y"], 1)]
                if "target" in roles
                else None
            )
            state["object_pos"] = (
                [round(roles["object"]["x"], 1), round(roles["object"]["y"], 1)]
                if "object" in roles
                else None
            )
            state["car_a_pos"] = (
                [round(roles["car_a"]["x"], 1), round(roles["car_a"]["y"], 1)]
                if "car_a" in roles
                else None
            )
            state["car_a_angle_deg"] = (
                roles["car_a"]["angle_deg"] if "car_a" in roles else None
            )
            state["car_b_pos"] = (
                [round(roles["car_b"]["x"], 1), round(roles["car_b"]["y"], 1)]
                if "car_b" in roles
                else None
            )

            role_colors = {
                "target": (255, 189, 56),
                "object": (0, 165, 255),
                "car_a": (0, 255, 0),
                "car_b": (247, 85, 168),
            }
            for role_name, info in roles.items():
                cx, cy = int(info["x"]), int(info["y"])
                color = role_colors[role_name]
                cv2.circle(frame, (cx, cy), 9, color, -1)
                cv2.putText(
                    frame,
                    f"{role_name.upper()} ({info['id']})",
                    (cx + 12, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            step_autonomous_control()

            if state["object_pos"] and state["target_pos"]:
                ox, oy = map(int, state["object_pos"])
                tx, ty = map(int, state["target_pos"])
                cv2.line(frame, (ox, oy), (tx, ty), (0, 255, 255), 2)
                if state["staging_pos"]:
                    sx, sy = map(int, state["staging_pos"])
                    cv2.circle(frame, (sx, sy), 8, (255, 0, 255), -1)
                    cv2.putText(
                        frame,
                        "STAGE",
                        (sx + 10, sy),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 0, 255),
                        2,
                    )

            cv2.putText(
                frame,
                f"Phase: {state['phase']} | Pusher: {state['active_pusher']}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            _, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            frame_b64 = base64.b64encode(jpg.tobytes()).decode("ascii")
            await broadcast_state(frame_b64)
            await asyncio.sleep(LOOP_SLEEP_SEC)

        except Exception as exc:
            log_event(f"Vision loop recovery after error: {exc}")
            if cap is not None:
                try:
                    await asyncio.to_thread(cap.release)
                except Exception:
                    pass
                cap = None
            await asyncio.sleep(0.3)


async def main():
    log_event(f"WebSocket server starting on ws://{WS_HOST}:{WS_PORT}")
    async with websockets.serve(ws_handler, WS_HOST, WS_PORT):
        await vision_and_control_loop()


if __name__ == "__main__":
    asyncio.run(main())