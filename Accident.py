import streamlit as st
import cv2
import pandas as pd
import numpy as np
import sqlite3
import tempfile
import os
import time
import math
import base64
import json
import logging
import threading
import urllib.error
import urllib.parse
import urllib.request

from datetime import datetime
from ultralytics import YOLO
from streamlit_webrtc import (
    RTCConfiguration,
    VideoProcessorBase,
    webrtc_streamer,
)
import av
from streamlit_autorefresh import st_autorefresh


DEFAULT_ACCIDENT_ALERT_TO = "+918530324158"


def send_accident_sms(location, detected_at):
    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    from_number = os.getenv("TWILIO_FROM_NUMBER")
    to_number = os.getenv("ACCIDENT_ALERT_TO", "").strip() or DEFAULT_ACCIDENT_ALERT_TO
    if not account_sid or not auth_token or not from_number:
        return False, (
            "SMS not sent: configure TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, "
            "and TWILIO_FROM_NUMBER in the environment, then restart Streamlit."
        )

    message = (
        f"Possible road accident detected near {location} at {detected_at}. "
        "This automated alert is not confirmation; please verify."
    )
    form_data = urllib.parse.urlencode({
        "To": to_number,
        "From": from_number,
        "Body": message,
    }).encode("utf-8")
    credentials = base64.b64encode(
        f"{account_sid}:{auth_token}".encode("utf-8")
    ).decode("ascii")
    request = urllib.request.Request(
        f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Messages.json",
        data=form_data,
        headers={
            "Authorization": f"Basic {credentials}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            if response.status not in (200, 201):
                return False, f"SMS provider returned HTTP {response.status}."
    except urllib.error.HTTPError as error:
        try:
            provider_error = json.loads(error.read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            provider_error = {}

        if isinstance(provider_error, dict):
            provider_message = provider_error.get("message")
            provider_code = provider_error.get("code")
            if isinstance(provider_message, str) and provider_message:
                detail = f"SMS provider rejected the alert (HTTP {error.code}"
                if isinstance(provider_code, (int, str)):
                    detail += f", code {provider_code}"
                return False, f"{detail}): {provider_message}"

        return False, f"SMS provider rejected the alert (HTTP {error.code})."
    except urllib.error.URLError as error:
        return False, f"Could not reach the SMS provider: {error.reason}."

    return True, "SMS accepted by Twilio."


def create_rtc_configuration():
    configured_servers = os.getenv("WEBRTC_ICE_SERVERS")
    if configured_servers:
        try:
            ice_servers = json.loads(configured_servers)
        except json.JSONDecodeError as error:
            raise ValueError(
                "WEBRTC_ICE_SERVERS must be a JSON array of ICE server objects."
            ) from error

        if (
            not isinstance(ice_servers, list)
            or not ice_servers
            or any(
                not isinstance(server, dict)
                or not (
                    isinstance(server.get("urls"), str)
                    and server["urls"]
                    or isinstance(server.get("urls"), list)
                    and server["urls"]
                    and all(isinstance(url, str) and url for url in server["urls"])
                )
                for server in ice_servers
            )
        ):
            raise ValueError(
                "WEBRTC_ICE_SERVERS must be a non-empty JSON array; "
                "each server needs a urls field."
            )
    else:
        ice_servers = [{"urls": ["stun:stun.l.google.com:19302"]}]

    return RTCConfiguration({"iceServers": ice_servers})


def has_turn_server(rtc_configuration):
    for server in rtc_configuration["iceServers"]:
        urls = server["urls"]
        if isinstance(urls, str):
            urls = [urls]
        if any(url.lower().startswith(("turn:", "turns:")) for url in urls):
            return True
    return False


def _send_accident_sms_in_background(accident_id, location, detected_at):
    try:
        sent, detail = send_accident_sms(location, detected_at)
    except Exception as error:
        logging.exception("Unexpected error while sending accident SMS.")
        sent = False
        detail = f"SMS sending failed: {type(error).__name__}."

    conn = sqlite3.connect("accidents.db", timeout=10)
    try:
        conn.execute(
            "UPDATE accidents SET notification_status = ?, notification_detail = ? "
            "WHERE id = ?",
            ("sent" if sent else "failed", detail, accident_id),
        )
        conn.commit()
    finally:
        conn.close()


def _box_iou(first, second):
    ix1 = max(first[0], second[0])
    iy1 = max(first[1], second[1])
    ix2 = min(first[2], second[2])
    iy2 = min(first[3], second[3])
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_first = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    area_second = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union else 0


def _boxes_are_near(first, second):
    gap_x = max(0, first[0] - second[2], second[0] - first[2])
    gap_y = max(0, first[1] - second[3], second[1] - first[3])
    gap = math.hypot(gap_x, gap_y)
    diagonal_first = math.hypot(first[2] - first[0], first[3] - first[1])
    diagonal_second = math.hypot(second[2] - second[0], second[3] - second[1])
    return _box_iou(first, second) >= 0.05 or gap <= 0.2 * min(diagonal_first, diagonal_second)


def _has_sudden_motion(history, frame_number, center, fps, frame_diagonal):
    if len(history) < 2:
        return False

    previous_frame, previous_x, previous_y = history[-1]
    older_frame, older_x, older_y = history[-2]
    current_seconds = (frame_number - previous_frame) / fps
    previous_seconds = (previous_frame - older_frame) / fps
    if current_seconds <= 0 or previous_seconds <= 0:
        return False

    current_vector = (center[0] - previous_x, center[1] - previous_y)
    previous_vector = (previous_x - older_x, previous_y - older_y)
    current_speed = math.hypot(*current_vector) / current_seconds
    previous_speed = math.hypot(*previous_vector) / previous_seconds
    minimum_speed = max(25.0, frame_diagonal * 0.03)

    if previous_speed >= minimum_speed and current_speed <= previous_speed * 0.3:
        return True

    if current_speed < minimum_speed or previous_speed < minimum_speed:
        return False

    direction_cosine = (
        current_vector[0] * previous_vector[0]
        + current_vector[1] * previous_vector[1]
    ) / (math.hypot(*current_vector) * math.hypot(*previous_vector))
    return direction_cosine < -0.5


# ---------------- DATABASE ----------------

def create_database():
    conn = sqlite3.connect("accidents.db")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS accidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            time TEXT,
            location TEXT,
            status TEXT,
            notification_status TEXT NOT NULL DEFAULT 'pending',
            notification_detail TEXT
        )
    """)

    columns = {
        row[1] for row in conn.execute("PRAGMA table_info(accidents)")
    }
    if "notification_status" not in columns:
        conn.execute(
            "ALTER TABLE accidents ADD COLUMN notification_status "
            "TEXT NOT NULL DEFAULT 'pending'"
        )
    if "notification_detail" not in columns:
        conn.execute(
            "ALTER TABLE accidents ADD COLUMN notification_detail TEXT"
        )

    conn.commit()
    conn.close()


def save_accident(location):
    conn = sqlite3.connect("accidents.db")

    now = datetime.now()
    detected_at = now.strftime("%Y-%m-%d %H:%M:%S")

    cursor = conn.execute("""
        INSERT INTO accidents
        (date, time, location, status, notification_status)
        VALUES (?, ?, ?, ?, ?)
    """, (
        now.strftime("%Y-%m-%d"),
        now.strftime("%H:%M:%S"),
        location,
        "Possible Accident Detected",
        "pending",
    ))
    accident_id = cursor.lastrowid
    conn.commit()
    conn.close()

    threading.Thread(
        target=_send_accident_sms_in_background,
        args=(accident_id, location, detected_at),
        daemon=True,
    ).start()
    return accident_id


# ---------------- AI MODEL ----------------

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


# ---------------- ACCIDENT DETECTION ----------------

def analyse_frame(frame):
    model = load_model()
    results = model(
        frame,
        conf=0.35,
        classes=[2, 3, 5, 7],
        verbose=False
    )

    boxes = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])

            vehicle_names = {
                2: "Car",
                3: "Motorcycle",
                5: "Bus",
                7: "Truck"
            }
            vehicle = vehicle_names.get(class_id, "Vehicle")
            boxes.append([x1, y1, x2, y2])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{vehicle} {confidence:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a = boxes[i]
            b = boxes[j]

            ix1 = max(a[0], b[0])
            iy1 = max(a[1], b[1])
            ix2 = min(a[2], b[2])
            iy2 = min(a[3], b[3])

            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area_a = (a[2] - a[0]) * (a[3] - a[1])
            area_b = (b[2] - b[0]) * (b[3] - b[1])
            union = area_a + area_b - intersection
            iou = intersection / union if union > 0 else 0

            if iou > 0.20:
                return frame, True

    return frame, False


class LiveAccidentProcessor(VideoProcessorBase):
    def __init__(self, location="Aurangabad, Maharashtra"):
        self.model = load_model()
        self.location = location
        self.collision_frames = 0
        self.accident_saved = False
        self.last_alert_time = 0

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        results = self.model(
            image,
            conf=0.35,
            classes=[2, 3, 5, 7],
            imgsz=512,
            max_det=50,
            verbose=False
        )

        boxes = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                names = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

                boxes.append([x1, y1, x2, y2])
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    image,
                    f"{names.get(class_id, 'Vehicle')} {confidence:.2f}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        collision = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a = boxes[i]
                b = boxes[j]
                ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
                ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
                intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                area_a = (a[2] - a[0]) * (a[3] - a[1])
                area_b = (b[2] - b[0]) * (b[3] - b[1])
                union = area_a + area_b - intersection
                if (intersection / union if union > 0 else 0) > 0.20:
                    collision = True
                    break
            if collision:
                break

        if collision:
            self.collision_frames += 1
        else:
            self.collision_frames = 0
            self.accident_saved = False

        if self.collision_frames >= 3:
            cv2.putText(
                image,
                "POSSIBLE ACCIDENT DETECTED!",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                3
            )

            now = time.time()
            if not self.accident_saved and now - self.last_alert_time >= 10:
                self.accident_saved = True
                self.last_alert_time = now
                save_accident(self.location)

        return av.VideoFrame.from_ndarray(image, format="bgr24")


def detect_accident(video_path, location):
    model = load_model()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Unable to open video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = max(
        int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1
    )
    cap.release()

    if width <= 0 or height <= 0:
        raise ValueError("Unable to read the video's dimensions.")

    output_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )
    if not writer.isOpened():
        writer.release()
        os.remove(output_path)
        raise RuntimeError("Unable to create the processed video.")

    progress = st.progress(0)
    track_history = {}
    recent_motion_until = {}
    overlap_frames = {}
    untracked_overlap_frames = 0
    frame_count = 0
    vehicle_detections = 0
    accident_detected = False
    detection_reason = None
    frame_diagonal = math.hypot(width, height)
    vehicle_names = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

    try:
        tracked_frames = model.track(
            source=video_path,
            stream=True,
            persist=False,
            tracker="bytetrack.yaml",
            conf=0.25,
            classes=list(vehicle_names),
            verbose=False
        )

        for result in tracked_frames:
            frame = result.orig_img.copy()
            frame_count += 1
            current_tracks = {}
            current_overlap_frames = {}
            boxes = result.boxes
            track_ids = boxes.id

            for index, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                vehicle = vehicle_names.get(class_id, "Vehicle")
                track_id = int(track_ids[index]) if track_ids is not None else None
                vehicle_detections += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{vehicle} {confidence:.2f}"
                if track_id is not None:
                    label = f"{vehicle} #{track_id} {confidence:.2f}"
                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                if track_id is not None:
                    center = ((x1 + x2) / 2, (y1 + y2) / 2)
                    history = track_history.setdefault(track_id, [])
                    if _has_sudden_motion(
                        history, frame_count, center, fps, frame_diagonal
                    ):
                        recent_motion_until[track_id] = frame_count + int(fps * 1.5)
                    history.append((frame_count, center[0], center[1]))
                    del history[:-3]
                    current_tracks[track_id] = [x1, y1, x2, y2]

            collision = False
            track_items = list(current_tracks.items())
            for first_index in range(len(track_items)):
                first_id, first_box = track_items[first_index]
                for second_id, second_box in track_items[first_index + 1:]:
                    pair = tuple(sorted((first_id, second_id)))
                    iou = _box_iou(first_box, second_box)
                    current_overlap_frames[pair] = (
                        overlap_frames.get(pair, 0) + 1 if iou > 0.20 else 0
                    )

                    if current_overlap_frames[pair] >= 3:
                        collision = True
                        detection_reason = "vehicles overlapped across consecutive frames"
                    elif (
                        _boxes_are_near(first_box, second_box)
                        and max(
                            recent_motion_until.get(first_id, 0),
                            recent_motion_until.get(second_id, 0)
                        ) >= frame_count
                    ):
                        collision = True
                        detection_reason = "vehicles came close during sudden motion"

            overlap_frames = current_overlap_frames

            if not track_items:
                # Keep the legacy overlap check available when tracking IDs are absent.
                anonymous_boxes = [
                    list(map(int, box.xyxy[0].tolist()))
                    for box in boxes
                ]
                untracked_collision = any(
                    _box_iou(anonymous_boxes[i], anonymous_boxes[j]) > 0.20
                    for i in range(len(anonymous_boxes))
                    for j in range(i + 1, len(anonymous_boxes))
                )
                untracked_overlap_frames = (
                    untracked_overlap_frames + 1 if untracked_collision else 0
                )
                if untracked_overlap_frames >= 3:
                    collision = True
                    detection_reason = "vehicles overlapped across consecutive frames"
            else:
                untracked_overlap_frames = 0

            if collision:
                if not accident_detected:
                    save_accident(location)
                accident_detected = True
                cv2.putText(
                    frame,
                    "POSSIBLE COLLISION-LIKE EVENT",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    3
                )

            writer.write(frame)
            progress.progress(min(frame_count / total_frames, 1.0))

    except Exception:
        writer.release()
        if os.path.exists(output_path):
            os.remove(output_path)
        raise
    finally:
        writer.release()

    return accident_detected, output_path, vehicle_detections, detection_reason


# ---------------- STREAMLIT UI ----------------

st.set_page_config(
    page_title="AI Accident Detection System",
    page_icon="🚗",
    layout="wide"
)

st.markdown(
    """
    <style>
    .stMainBlockContainer {
        max-width: 100%;
        padding: 1rem 1.25rem 2rem;
    }
    section[data-testid="stSidebar"] {
        min-width: 250px;
        width: 250px;
    }
    .stVideo {
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

create_database()

st.title("🚗 AI-Based Road Accident Detection System")

st.write(
    "An AI-powered system for detecting possible road "
    "accidents using video processing."
)

st.sidebar.title("System Settings")

location = st.sidebar.text_input(
    "Camera Location",
    "Aurangabad, Maharashtra"
)

st.sidebar.info(
    "Upload CCTV footage or use the browser live camera."
)

video_tab, camera_tab = st.tabs(["Upload Video", "Live Camera"])

with video_tab:
    st.subheader("Upload Road Video")
    st.caption(
        "Uses YOLO vehicle tracking plus close-approach and sudden-motion cues "
        "to flag possible collision-like events."
    )

    uploaded_file = st.file_uploader(
        "Choose a video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    if uploaded_file:

        st.video(uploaded_file)

        if st.button("Start Accident Detection"):

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".mp4"
            ) as temp_file:

                temp_file.write(uploaded_file.getbuffer())
                video_path = temp_file.name

            try:

                with st.spinner("AI is analysing the video..."):

                    detected, output, vehicle_detections, detection_reason = detect_accident(
                        video_path, location
                    )

                if detected:

                    st.error(
                        "⚠️ POSSIBLE COLLISION-LIKE EVENT DETECTED"
                    )
                    st.info(f"Detection evidence: {detection_reason}.")
                    conn = sqlite3.connect("accidents.db")
                    notification = pd.read_sql_query(
                        "SELECT notification_status, notification_detail "
                        "FROM accidents ORDER BY id DESC LIMIT 1",
                        conn,
                    )
                    conn.close()
                    if not notification.empty:
                        notification_status = notification.iloc[0]["notification_status"]
                        detail = notification.iloc[0]["notification_detail"]
                        if notification_status == "sent":
                            st.success(detail)
                        elif notification_status == "pending":
                            st.info("Sending the accident SMS in the background.")
                        else:
                            st.warning(detail or "The accident SMS could not be sent.")

                    st.warning(
                        "This is an automated visual flag, not confirmation of a crash. "
                        "Please review the processed video."
                    )

                else:

                    if vehicle_detections:
                        st.success(
                            f"No collision-like pattern was flagged. "
                            f"Detected {vehicle_detections} vehicle instances."
                        )
                    else:
                        st.warning(
                            "No target vehicles were detected. Try a clearer video "
                            "with larger, unobstructed vehicles."
                        )

                st.subheader("Processed Video")

                st.video(output)

                with open(output, "rb") as file:

                    st.download_button(
                        "Download Processed Video",
                        file,
                        file_name="accident_result.mp4"
                    )

                os.remove(output)

            except Exception as error:

                st.error(f"Error: {error}")

            finally:

                if os.path.exists(video_path):
                    os.remove(video_path)

with camera_tab:
    st.subheader("Live Camera Detection")
    st.caption(
        "Start the camera and allow browser access to begin continuous monitoring. "
        "Detection and SMS alerts do not stop the camera; use Stop when finished."
    )
    st.caption(
        "If connection setup times out, use HTTPS and configure a TURN relay "
        "with WEBRTC_ICE_SERVERS; STUN alone may be blocked by your network."
    )

    conn = sqlite3.connect("accidents.db")
    latest_accident = pd.read_sql_query(
        "SELECT id, date, time, location, notification_status, "
        "notification_detail FROM accidents ORDER BY id DESC LIMIT 1",
        conn
    )
    conn.close()

    if "known_accident_id" not in st.session_state:
        st.session_state.known_accident_id = (
            int(latest_accident.iloc[0]["id"]) if not latest_accident.empty else 0
        )

    if not latest_accident.empty:
        latest_id = int(latest_accident.iloc[0]["id"])
        if latest_id > st.session_state.known_accident_id:
            st.session_state.known_accident_id = latest_id
            st.error("⚠️ LIVE ALERT: Possible accident detected by the camera.")
            st.warning("Verify immediately and contact emergency services if necessary.")
            st.toast("Possible accident detected!", icon="🚨")
        notification_status = latest_accident.iloc[0]["notification_status"]
        notification_detail = latest_accident.iloc[0]["notification_detail"]
        if notification_status == "sent":
            st.success(notification_detail)
        elif notification_status == "pending":
            st.info("Sending the accident SMS in the background.")
        else:
            st.warning(notification_detail or "The accident SMS could not be sent.")

    try:
        rtc_configuration = create_rtc_configuration()
    except ValueError as error:
        st.error(str(error))
        st.stop()

    if has_turn_server(rtc_configuration):
        st.success("TURN relay settings are loaded by this Streamlit process.")
    else:
        st.warning(
            "This Streamlit process has no TURN relay configured (STUN only). "
            "A restrictive network may prevent the camera from connecting."
        )

    live_camera = webrtc_streamer(
        key="live-accident-camera-v2",
        video_processor_factory=lambda: LiveAccidentProcessor(location),
        rtc_configuration=rtc_configuration,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "frameRate": {"ideal": 30, "max": 30},
            },
            "audio": False,
        },
        video_html_attrs={
            "autoPlay": True,
            "playsInline": True,
            "muted": True,
            "style": {
                "width": "100%",
                "height": "92vh",
                "minHeight": "600px",
                "maxHeight": "1200px",
                "objectFit": "contain",
                "backgroundColor": "#000000",
                "borderRadius": "12px",
            }
        },
        async_processing=True,
    )

    st_autorefresh(interval=1000, key="live-accident-refresh")


# ---------------- ACCIDENT HISTORY ----------------

st.divider()

st.subheader("📋 Accident History")

conn = sqlite3.connect("accidents.db")

history = pd.read_sql_query(
    "SELECT * FROM accidents ORDER BY id DESC",
    conn
)

conn.close()

if not history.empty:

    st.dataframe(
        history,
        use_container_width=True
    )

    st.download_button(
        "Download Accident Records",
        history.to_csv(index=False),
        file_name="accident_history.csv"
    )

else:

    st.info("No accident records available.")

st.divider()

st.caption(
    "Developed using Python, YOLOv8, OpenCV, Streamlit "
    "and SQLite."
)

st.warning(
    "Educational prototype only. Vehicle-box overlap is "
    "not reliable proof of an accident. SMS alerts require "
    "configured Twilio credentials and are not emergency-service "
    "notifications. This application does not detect GPS coordinates. "
    "Always verify suspected accidents and contact emergency services directly."
)
from twilio.rest import Client
import time

account_sid = "AC17834a269a2fac13e25b5db09ce70924"
auth_token = "9fda2ce5e87e1dcf409e454e2819d168"

client = Client(account_sid, auth_token)

last_sms_time = 0

def send_accident_sms():

    global last_sms_time

    if time.time() - last_sms_time < 60:
        return

    message = client.messages.create(
        body="ALERT! Accident Detected by AI Accident Detection System. Please check immediately!",
        from_="+17372212163",
        to="+918530324158"
    )

    last_sms_time = time.time()
    print("Accident SMS Sent Successfully!")