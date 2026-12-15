# -*- coding: utf-8 -*-
# =====================================================================
#  손동작 신스 연주기 (Hand Synth) - 메인 파일
#  카메라 열기 → 손 인식 → 손가락 펴짐/접힘 판정 → 화면(HUD) 그리기
#  GOP 영상감시 모니터 느낌의 화면으로, 카메라를 "감시"가 아닌 "연주"에 사용
# =====================================================================

import os          # 파일 경로를 다루는 기본 모듈
import sys         # 프로그램 종료(sys.exit)에 사용
import time        # 현재 시각, 경과 시간 측정
import math        # 거리 계산(math.hypot)

# MediaPipe 내부의 INFO/WARNING 로그를 줄인다 (mediapipe를 import하기 전에 설정해야 함)
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2                     # OpenCV: 웹캠 영상 읽기, 화면에 선/글자 그리기
import numpy as np             # 숫자 배열 계산 (스캔라인 효과 등)
import mediapipe as mp         # 구글 MediaPipe: 손 관절 21개 점을 찾아주는 라이브러리
from mediapipe.tasks.python import BaseOptions   # 모델 파일 경로 등 기본 설정을 담는 객체
from mediapipe.tasks.python import vision         # 손 인식기(HandLandmarker)가 들어 있는 모듈

import synth_engine        # 직접 만든 소리 모듈 (같은 폴더의 synth_engine.py)

# =====================================================================
#  [설정값] 여기 숫자를 바꿔 가며 직접 조정해 보세요
# =====================================================================

# --- 카메라 ---
CAMERA_INDEX = 0          # 사용할 웹캠 번호 (내장 웹캠은 보통 0)
CAMERA_WIDTH = 1280       # 요청할 영상 가로 크기
CAMERA_HEIGHT = 720       # 요청할 영상 세로 크기
WINDOW_NAME = "HAND SYNTH // CAM 01"   # 창 제목

# --- 손 인식 모델 ---
MODEL_FILE = "hand_landmarker.task"    # 손 인식 모델 파일 이름 (이 파일과 같은 폴더)
MIN_DETECT_CONFIDENCE = 0.6            # 손을 "찾았다"고 인정할 최소 확신도 (0~1)
MIN_TRACK_CONFIDENCE = 0.5             # 손을 계속 "따라간다"고 인정할 최소 확신도
SWAP_HANDEDNESS = False                # 왼손/오른손이 반대로 나오면 True로 바꾸기

# --- 손가락 판정 민감도 (히스테리시스: 접힘 기준과 펴짐 기준을 따로 둬서 떨림 방지) ---
# 검지~새끼: (손목→손끝 거리) / (손목→둘째마디 거리) 비율
FINGER_FOLD_RATIO = 0.95   # 이 값보다 작아지면 "접힘"
FINGER_OPEN_RATIO = 1.15   # 이 값보다 커지면 "펴짐"
# 엄지: (엄지끝→새끼손가락 뿌리 거리) / (엄지 뿌리→새끼손가락 뿌리 거리) 비율
THUMB_FOLD_RATIO = 1.05    # 이 값보다 작아지면 "접힘"
THUMB_OPEN_RATIO = 1.25    # 이 값보다 커지면 "펴짐"

# --- 스와이프(손을 옆으로 쓸기) 판정 ---
SWIPE_WINDOW = 0.5        # 최근 몇 초 동안의 손 움직임을 볼지
SWIPE_MIN_DISTANCE = 0.20  # 그 시간 동안 화면 너비의 몇 % 이상 움직여야 하는지 (0.20 = 20%)
SWIPE_MIN_SPEED = 0.4      # 최소 속도 (초당 화면 너비의 몇 배)
SWIPE_MAX_VERTICAL = 0.6   # 세로 움직임이 가로의 이 비율보다 크면 스와이프가 아님
SWIPE_COOLDOWN = 0.9       # 한 번 바뀐 뒤 다시 바뀌기까지 기다리는 시간(초)

# --- 색상 (OpenCV는 RGB가 아니라 BGR 순서!) ---
COLOR_BG = (40, 26, 18)          # 어두운 남색 (배경 톤)
COLOR_PANEL = (34, 28, 24)       # 차콜 (패널 배경)
COLOR_TEAL = (168, 173, 94)      # 차분한 청록
COLOR_SLATE = (170, 130, 110)    # 슬레이트 블루
COLOR_AMBER = (80, 170, 230)     # 은은한 앰버 (포인트 색)
COLOR_TEXT = (215, 210, 200)     # 밝은 회색 글자
COLOR_DIM = (120, 105, 90)       # 흐린 글자/선
COLOR_REC = (70, 80, 200)        # REC 표시용 차분한 빨강

# --- 화면 효과 ---
VIDEO_TINT = 0.35          # 카메라 영상 위에 남색을 덮는 정도 (0=원본, 1=완전 남색)
SCANLINE_GAP = 3           # 스캔라인 간격(픽셀)
SCANLINE_DARK = 0.82       # 스캔라인 줄의 밝기 배율 (1이면 효과 없음)
FONT = cv2.FONT_HERSHEY_PLAIN   # 얇은 고정폭 느낌의 글꼴
PANEL_HEIGHT = 170         # 아래쪽 정보 패널 높이

# --- 표시용 이름 ---
FINGER_NAMES = ["THUMB", "INDEX", "MIDDLE", "RING", "PINKY"]

# =====================================================================
#  손 관절 번호 (MediaPipe 손 모델은 21개 점을 줌)
#  0=손목, 1~4=엄지, 5~8=검지, 9~12=중지, 13~16=약지, 17~20=새끼
# =====================================================================
TIP_IDS = [4, 8, 12, 16, 20]      # 각 손가락 끝
PIP_IDS = [3, 6, 10, 14, 18]      # 각 손가락 둘째 마디
# 뼈대를 그릴 때 이어줄 점 쌍
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # 엄지
    (0, 5), (5, 6), (6, 7), (7, 8),          # 검지
    (5, 9), (9, 10), (10, 11), (11, 12),     # 중지
    (9, 13), (13, 14), (14, 15), (15, 16),   # 약지
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # 새끼 + 손바닥
]

# 손가락 상태 기억용 전역 변수 (True=펴짐). 이전 상태를 알아야 히스테리시스가 가능
finger_states = {
    "Left": [True] * 5,
    "Right": [True] * 5,
}

# 스캔라인 무늬는 한 번만 만들어 두고 재사용 (매 프레임 만들면 느림)
scanline_mask = None

# 스와이프 판정용 전역 변수
swipe_history = {"Left": [], "Right": []}   # 손별 [(시간, x비율, y비율), ...]
last_swipe_time = 0.0                       # 마지막으로 악기를 바꾼 시각
last_swipe_dir = 0                          # 마지막 스와이프 방향 (+1 오른쪽, -1 왼쪽)


# =====================================================================
#  1. 준비 함수들
# =====================================================================

def open_camera():
    """웹캠을 열어서 돌려준다. 실패하면 None."""
    # cv2.VideoCapture: 카메라 장치를 여는 함수. CAP_DSHOW는 윈도우에서 빨리 열리는 방식
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():          # 장치가 열렸는지 확인
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)     # 원하는 해상도 요청
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    ok, _ = cap.read()              # 실제로 한 장 읽혀야 진짜 성공
    if not ok:
        cap.release()
        return None
    return cap


def create_hand_detector():
    """MediaPipe 손 인식기(HandLandmarker)를 만들어서 돌려준다. 실패하면 None."""
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILE)
    if not os.path.exists(model_path):
        print("[오류] 손 인식 모델 파일이 없습니다:", model_path)
        return None
    # HandLandmarkerOptions: 인식기 설정을 묶어 두는 객체
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),   # 모델 파일 지정
        running_mode=vision.RunningMode.VIDEO,    # 연속 영상 모드 (이전 프레임 정보를 이용해 빠름)
        num_hands=2,                              # 최대 두 손까지 찾기
        min_hand_detection_confidence=MIN_DETECT_CONFIDENCE,
        min_hand_presence_confidence=MIN_TRACK_CONFIDENCE,
        min_tracking_confidence=MIN_TRACK_CONFIDENCE,
    )
    # create_from_options: 위 설정으로 실제 인식기를 만든다
    return vision.HandLandmarker.create_from_options(options)


# =====================================================================
#  2. 손 인식 / 손가락 판정
# =====================================================================

def detect_hands(detector, frame, timestamp_ms):
    """
    거울 반전된 프레임에서 손을 찾는다.
    돌려주는 값: {"Left": 21개 (x, y) 픽셀 좌표 리스트, "Right": ...}
    """
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)      # OpenCV는 BGR, MediaPipe는 RGB를 씀
    # mp.Image: MediaPipe가 읽을 수 있는 이미지 형식으로 포장
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    # detect_for_video: 영상의 한 장면에서 손 찾기 (시간값은 계속 커져야 함)
    result = detector.detect_for_video(image, timestamp_ms)

    hands = {}
    for i in range(len(result.hand_landmarks)):
        # handedness: 왼손/오른손 판정. MediaPipe는 "거울 반전된 셀카 영상"을 가정하므로
        # 화면을 먼저 좌우 반전한 뒤 넣으면 실제 내 손과 이름이 맞는다
        label = result.handedness[i][0].category_name   # "Left" 또는 "Right"
        if SWAP_HANDEDNESS:
            label = "Right" if label == "Left" else "Left"
        if label in hands:          # 같은 손이 두 번 잡히면 첫 번째만 사용
            continue
        # 좌표는 0~1 비율로 오므로 화면 픽셀 크기를 곱해 준다
        points = [(lm.x * w, lm.y * h) for lm in result.hand_landmarks[i]]
        hands[label] = points
    return hands


def distance(p1, p2):
    """두 점 사이의 거리"""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def judge_fingers(hand_label, points):
    """
    손가락 5개가 펴졌는지(True) 접혔는지(False) 판정해서 리스트로 돌려준다.
    이전 상태(finger_states)를 기억해 경계값 근처에서 깜빡이지 않게 한다.
    """
    global finger_states
    states = finger_states[hand_label]
    wrist = points[0]

    for f in range(5):
        if f == 0:
            # 엄지: 옆으로 움직이므로 "엄지 끝이 새끼손가락 뿌리(17)에서 얼마나 먼가"로 판단
            ratio = distance(points[4], points[17]) / max(distance(points[2], points[17]), 1)
            fold_line, open_line = THUMB_FOLD_RATIO, THUMB_OPEN_RATIO
        else:
            # 나머지: 손끝이 둘째 마디보다 손목에서 멀면 펴진 것
            ratio = distance(points[TIP_IDS[f]], wrist) / max(distance(points[PIP_IDS[f]], wrist), 1)
            fold_line, open_line = FINGER_FOLD_RATIO, FINGER_OPEN_RATIO

        if states[f] and ratio < fold_line:        # 펴져 있다가 충분히 접히면
            states[f] = False
        elif not states[f] and ratio > open_line:  # 접혀 있다가 충분히 펴지면
            states[f] = True
    return list(states)


def reset_hand(hand_label):
    """손이 화면에서 사라지면 '모두 펴짐'으로 되돌린다 (소리가 남지 않게)"""
    finger_states[hand_label] = [True] * 5
    swipe_history[hand_label] = []      # 움직임 기록도 지움 (다시 나타날 때 순간이동을 스와이프로 착각 방지)


def detect_swipe(hand_label, points, frame_w, frame_h, now):
    """
    손바닥 중심의 최근 움직임을 보고 스와이프인지 판단한다.
    돌려주는 값: +1(오른쪽으로 쓸기), -1(왼쪽으로 쓸기), 0(아님)
    """
    global last_swipe_time, last_swipe_dir
    # 손바닥 중심 = 손목(0)과 중지 뿌리(9)의 가운데, 화면 크기에 대한 비율로 저장
    cx = (points[0][0] + points[9][0]) / 2 / frame_w
    cy = (points[0][1] + points[9][1]) / 2 / frame_h
    history = swipe_history[hand_label]
    history.append((now, cx, cy))
    while history and now - history[0][0] > SWIPE_WINDOW:   # 오래된 기록은 버림
        history.pop(0)

    if now - last_swipe_time < SWIPE_COOLDOWN or len(history) < 3:
        return 0
    dt = history[-1][0] - history[0][0]
    dx = history[-1][1] - history[0][1]          # 가로로 움직인 거리 (화면 너비 비율)
    dy = history[-1][2] - history[0][2]          # 세로로 움직인 거리
    if dt <= 0:
        return 0
    speed = abs(dx) / dt
    if abs(dx) >= SWIPE_MIN_DISTANCE and speed >= SWIPE_MIN_SPEED and abs(dy) < abs(dx) * SWIPE_MAX_VERTICAL:
        last_swipe_time = now
        last_swipe_dir = 1 if dx > 0 else -1     # 거울 화면이라 실제 손을 오른쪽으로 → x 증가
        swipe_history["Left"] = []               # 한 번 인식하면 두 손 기록 모두 초기화
        swipe_history["Right"] = []
        return last_swipe_dir
    return 0


# =====================================================================
#  3. 화면 그리기 (HUD)
# =====================================================================

def apply_monitor_style(frame):
    """카메라 영상에 남색 톤 + 스캔라인을 입혀 감시 모니터 느낌을 낸다"""
    global scanline_mask
    h, w = frame.shape[:2]
    # 남색 단색 이미지와 섞기 (cv2.addWeighted: 두 이미지를 비율대로 섞음)
    navy = np.full_like(frame, COLOR_BG)
    frame = cv2.addWeighted(frame, 1 - VIDEO_TINT, navy, VIDEO_TINT, 0)
    # 스캔라인 무늬는 처음 한 번만 만든다
    if scanline_mask is None or scanline_mask.shape[0] != h:
        scanline_mask = np.ones((h, 1, 1), dtype=np.float32)
        scanline_mask[::SCANLINE_GAP] = SCANLINE_DARK   # SCANLINE_GAP 줄마다 어둡게
    frame = (frame * scanline_mask).astype(np.uint8)
    return frame


def put_text(img, text, pos, color=COLOR_TEXT, scale=1.0, thickness=1):
    """글자 쓰기 (cv2.putText를 짧게 쓰려고 만든 함수, LINE_AA는 부드러운 글자)"""
    cv2.putText(img, text, (int(pos[0]), int(pos[1])), FONT, scale, color, thickness, cv2.LINE_AA)


def draw_corner_brackets(img, x1, y1, x2, y2, color, size=18):
    """사각형의 네 모서리에만 ㄱ자 선을 그린다 (조준경/모니터 느낌)"""
    for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (cx, cy), (cx + dx * size, cy), color, 1, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * size), color, 1, cv2.LINE_AA)


def draw_hand(img, hand_label, points, states):
    """손 뼈대와 관절 점, 손 주변 표적 박스를 그린다"""
    base_color = COLOR_TEAL if hand_label == "Left" else COLOR_SLATE
    pts = [(int(x), int(y)) for (x, y) in points]
    # 뼈대 선
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], base_color, 1, cv2.LINE_AA)
    # 관절 점
    for p in pts:
        cv2.circle(img, p, 3, base_color, -1, cv2.LINE_AA)
    # 손가락 끝: 접힌 손가락은 앰버색으로 강조
    for f in range(5):
        tip = pts[TIP_IDS[f]]
        if states[f]:
            cv2.circle(img, tip, 6, base_color, 1, cv2.LINE_AA)
        else:
            cv2.circle(img, tip, 8, COLOR_AMBER, 2, cv2.LINE_AA)
    # 손을 감싸는 표적 박스 + 라벨
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, y1, x2, y2 = min(xs) - 20, min(ys) - 20, max(xs) + 20, max(ys) + 20
    draw_corner_brackets(img, x1, y1, x2, y2, base_color)
    put_text(img, "TGT-" + ("L" if hand_label == "Left" else "R") + " " + hand_label.upper() + " HAND",
             (x1, y1 - 8), base_color, 1.0)


def draw_top_bar(img, fps):
    """화면 위쪽: CAM 01, 현재 시각, REC 표시"""
    h, w = img.shape[:2]
    # 글자가 잘 보이도록 위쪽에 반투명 어두운 띠
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 64), COLOR_PANEL, -1)
    cv2.addWeighted(overlay, 0.7, img, 0.3, 0, dst=img)
    put_text(img, "CAM 01", (20, 32), COLOR_TEXT, 1.6, 1)
    put_text(img, "// HAND SYNTH  SECTOR-GOP", (130, 32), COLOR_DIM, 1.0)
    now = time.strftime("%Y-%m-%d  %H:%M:%S")      # 현재 날짜와 시각 문자열
    put_text(img, now, (w // 2 - 110, 32), COLOR_TEXT, 1.2)
    # REC: 1초마다 점이 깜빡임
    if int(time.time() * 2) % 2 == 0:
        cv2.circle(img, (w - 110, 26), 7, COLOR_REC, -1, cv2.LINE_AA)
    put_text(img, "REC", (w - 95, 32), COLOR_TEXT, 1.4)
    put_text(img, "FPS %4.1f" % fps, (w - 110, 56), COLOR_DIM, 1.0)
    cv2.line(img, (20, 44), (w - 20, 44), COLOR_DIM, 1)
    # 화면 전체 모서리 브래킷
    draw_corner_brackets(img, 8, 8, w - 9, h - PANEL_HEIGHT - 8, COLOR_DIM, 30)


def draw_swipe_notice(img, now):
    """스와이프 직후 잠깐 동안 화면 가운데에 악기 변경 표시"""
    if now - last_swipe_time > 0.8:
        return
    h, w = img.shape[:2]
    arrow = ">>  NEXT" if last_swipe_dir > 0 else "PREV  <<"
    text = arrow + "  :  " + synth_engine.get_instrument_name()
    x = w // 2 - len(text) * 7
    y = (h - PANEL_HEIGHT) // 2
    cv2.rectangle(img, (x - 20, y - 30), (x + len(text) * 14 + 20, y + 14), COLOR_PANEL, -1)
    cv2.rectangle(img, (x - 20, y - 30), (x + len(text) * 14 + 20, y + 14), COLOR_AMBER, 1)
    put_text(img, text, (x, y), COLOR_AMBER, 1.4)


def draw_hand_panel(img, x, y, hand_label, states, note_names, detected):
    """한 손의 손가락 상태 표 (FINGER / STATE / NOTE)"""
    color = COLOR_TEAL if hand_label == "Left" else COLOR_SLATE
    title = "L-HAND  BASS" if hand_label == "Left" else "R-HAND  CHORD"
    put_text(img, title, (x, y), color, 1.2)
    if not detected:
        put_text(img, "NO SIGNAL", (x + 190, y), COLOR_DIM, 1.0)
    for f in range(5):
        row_y = y + 24 + f * 20
        folded = detected and not states[f]
        state_text = "FOLD" if folded else "OPEN"
        c = COLOR_AMBER if folded else COLOR_DIM
        put_text(img, "%-6s" % FINGER_NAMES[f], (x, row_y), COLOR_TEXT, 1.0)
        put_text(img, "[%s]" % state_text, (x + 80, row_y), c, 1.0)
        put_text(img, note_names[f], (x + 150, row_y), c if folded else COLOR_TEXT, 1.0)


def draw_bottom_panel(img, hands_states, detected, left_notes, right_notes,
                      instrument_name, playing_text, chord_text):
    """화면 아래쪽 정보 패널: 양손 상태, 현재 악기, 울리는 음/코드, 조작 안내"""
    h, w = img.shape[:2]
    top = h - PANEL_HEIGHT
    # 반투명 차콜 패널
    overlay = img.copy()
    cv2.rectangle(overlay, (0, top), (w, h), COLOR_PANEL, -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, dst=img)
    cv2.line(img, (0, top), (w, top), COLOR_TEAL, 1)

    # 왼쪽: 왼손 / 오른쪽: 오른손 (거울 화면이라 내 왼손이 화면 왼쪽에 보임)
    draw_hand_panel(img, 20, top + 24, "Left", hands_states["Left"], left_notes, detected["Left"])
    draw_hand_panel(img, w - 330, top + 24, "Right", hands_states["Right"], right_notes, detected["Right"])

    # 가운데: 악기, 울리는 음, 코드
    cx = w // 2 - 200
    put_text(img, "INSTRUMENT", (cx, top + 24), COLOR_DIM, 1.0)
    put_text(img, instrument_name, (cx + 110, top + 24), COLOR_AMBER, 1.3)
    put_text(img, "CHORD", (cx, top + 56), COLOR_DIM, 1.0)
    put_text(img, chord_text, (cx + 110, top + 58), COLOR_TEXT, 1.8, 1)
    put_text(img, "NOTES", (cx, top + 88), COLOR_DIM, 1.0)
    put_text(img, playing_text, (cx + 110, top + 88), COLOR_TEAL, 1.0)
    # 조작 안내
    put_text(img, "[FOLD FINGER] PLAY   [SWIPE L/R] INSTRUMENT   [Q] QUIT",
             (cx, h - 16), COLOR_DIM, 1.0)


# =====================================================================
#  4. 메인 루프
# =====================================================================

def main():
    cap = open_camera()
    if cap is None:
        print("[오류] 웹캠을 열 수 없습니다. 다른 프로그램(줌, 카메라 앱 등)이 사용 중인지,")
        print("       윈도우 설정 > 개인정보 > 카메라 권한이 켜져 있는지 확인하세요.")
        sys.exit(1)

    detector = create_hand_detector()
    if detector is None:
        cap.release()
        sys.exit(1)

    if not synth_engine.start_audio():         # 소리 장치 열기 (실패하면 안내 후 종료)
        cap.release()
        detector.close()
        sys.exit(1)

    print("손동작 신스 연주기 시작! 창을 선택한 상태에서 q 를 누르면 종료합니다.")
    start = time.time()
    last_time = start
    fps = 0.0
    # 화면에 보여줄 손가락별 음 이름 (synth_engine의 설정에서 가져옴)
    left_notes = synth_engine.get_note_labels("Left")
    right_notes = synth_engine.get_note_labels("Right")

    while True:
        ok, frame = cap.read()                 # 카메라에서 한 장 읽기
        if not ok:
            print("[오류] 웹캠 영상을 더 이상 읽을 수 없습니다.")
            break
        frame = cv2.flip(frame, 1)             # 좌우 반전 (거울처럼)

        timestamp_ms = int((time.time() - start) * 1000)
        hands = detect_hands(detector, frame, timestamp_ms)

        # 손가락 판정
        detected = {"Left": "Left" in hands, "Right": "Right" in hands}
        states = {}
        for label in ("Left", "Right"):
            if detected[label]:
                states[label] = judge_fingers(label, hands[label])
            else:
                reset_hand(label)
                states[label] = [True] * 5
            # 소리 엔진에 손가락 상태 전달 → 방금 접힌 손가락은 소리 켜기, 펴진 손가락은 끄기
            synth_engine.update_fingers(label, states[label])

        # 스와이프 확인 → 악기 바꾸기
        now = time.time()
        for label, points in hands.items():
            direction = detect_swipe(label, points, frame.shape[1], frame.shape[0], now)
            if direction != 0:
                name = synth_engine.change_instrument(direction)
                print("악기 변경:", name)
                break
        playing_text, chord_text = synth_engine.get_playing_info()

        # 화면 그리기
        view = apply_monitor_style(frame)
        for label, points in hands.items():
            draw_hand(view, label, points, states[label])

        now = time.time()
        fps = fps * 0.9 + (1.0 / max(now - last_time, 1e-6)) * 0.1   # 부드럽게 평균낸 FPS
        last_time = now
        draw_top_bar(view, fps)
        draw_swipe_notice(view, now)
        draw_bottom_panel(view, states, detected, left_notes, right_notes,
                          synth_engine.get_instrument_name(), playing_text, chord_text)

        cv2.imshow(WINDOW_NAME, view)          # 창에 이미지 표시
        key = cv2.waitKey(1) & 0xFF            # 1ms 동안 키 입력 확인
        if key == ord("q") or key == ord("Q"):
            break
        # 창의 X 버튼을 눌러 닫은 경우도 종료
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

    synth_engine.stop_audio()
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("종료했습니다.")


if __name__ == "__main__":
    main()
