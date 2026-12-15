# -*- coding: utf-8 -*-
# =====================================================================
#  synth_engine.py - 소리를 만드는 모듈
#  numpy로 파형을 계산하고 sounddevice로 스피커에 실시간 출력한다.
#  메인 파일(hand_synth.py)에서 import synth_engine 으로 불러 쓴다.
# =====================================================================

import threading          # 화면 쪽과 소리 쪽이 동시에 돌기 때문에 "잠금(Lock)"이 필요
import numpy as np        # 숫자 배열로 파형을 한꺼번에 계산
import sounddevice as sd  # 스피커로 소리를 실시간 출력하는 라이브러리

# =====================================================================
#  [설정값] 음, 코드, 악기 소리를 여기서 바꿀 수 있어요
# =====================================================================

# --- 오디오 장치 ---
SAMPLE_RATE = 48000       # 1초에 소리 샘플 수 (노트북 기본값인 48000이 지연이 적음)
BLOCK_SIZE = 512          # 한 번에 계산하는 샘플 수 (작을수록 반응 빠름, 너무 작으면 끊김)
PREFER_WASAPI = True      # 윈도우에서 지연이 적은 WASAPI 방식을 먼저 사용 (문제 있으면 False)
MASTER_VOLUME = 0.8      # 전체 볼륨 (0~1)
LIMIT_LEVEL = 0.7         # 이 크기를 넘으면 자동으로 볼륨을 줄여 찢어짐(클리핑) 방지

# --- 화음 설계 (조성: C 장조) ---
# 손가락 순서: 0=엄지, 1=검지, 2=중지, 3=약지, 4=새끼
# 같은 번호 손가락을 양손으로 함께 접으면 CHORD_NAMES의 코드가 완성됨
CHORD_NAMES = ["Cmaj7", "Am9", "Fmaj9", "G6", "Em7"]

# 왼손: 낮은 베이스(근음) - 노트북 스피커에서도 들리게 한 옥타브 위 음을 함께 냄
LEFT_HAND_NOTES = [
    ["C2", "C3"],   # 엄지 - C
    ["A1", "A2"],   # 검지 - A
    ["F1", "F2"],   # 중지 - F
    ["G1", "G2"],   # 약지 - G
    ["E2", "E3"],   # 새끼 - E
]

# 오른손: 근음을 뺀 부드러운 코드 보이싱 (모두 C장조 음만 사용 → 섞여도 잘 안 부딪힘)
RIGHT_HAND_NOTES = [
    ["C4", "E4", "G4", "B4"],   # 엄지 - Cmaj7 (C E G B)
    ["G3", "B3", "C4", "E4"],   # 검지 - Am9   (A 위에 G B C E = 7, 9, 3, 5)
    ["A3", "C4", "E4", "G4"],   # 중지 - Fmaj9 (F 위에 A C E G = 3, 5, 7, 9)
    ["B3", "D4", "E4", "G4"],   # 약지 - G6    (G 위에 B D E = 3, 5, 6)
    ["G3", "B3", "D4", "E4"],   # 새끼 - Em7   (E 위에 G B D = 3, 5, 7)
]

LEFT_HAND_VOLUME = 1.0    # 왼손(베이스) 볼륨
RIGHT_HAND_VOLUME = 0.75  # 오른손(코드) 볼륨

# --- 악기 설정 ---
# waves: 섞을 파형과 비율 (sine=사인파, triangle=삼각파, saw=톱니파, square=사각파)
# extra: 특정 배음(정수배 주파수)을 추가로 더함 {배수: 크기}
# cutoff: 로우패스 필터 기준 주파수(Hz). 낮을수록 부드럽고 어두운 소리
# detune: 살짝 어긋나게 겹칠 오실레이터 개수와 어긋남 정도(cent, 100cent=반음)
# attack/decay/sustain/release: ADSR 엔벨로프 (초 단위, sustain은 0~1 크기)
# vibrato/tremolo: 음높이/음량을 살짝 흔드는 효과 (rate=초당 횟수, depth=깊이)
# reverb/echo: 공간감 효과의 양 (0~1)
INSTRUMENTS = [
    {
        "name": "WARM PAD",
        "waves": {"saw": 0.6, "triangle": 0.4},
        "extra": {},
        "cutoff": 1400,
        "detune_voices": 3, "detune_cents": 9,
        "attack": 0.35, "decay": 0.6, "sustain": 0.85, "release": 1.4,
        "vibrato_rate": 4.5, "vibrato_depth": 0.0015,
        "tremolo_rate": 0.0, "tremolo_depth": 0.0,
        "reverb": 0.35, "echo": 0.2,
        "volume": 1.0,
    },
    {
        "name": "SOFT E.PIANO",
        "waves": {"sine": 1.0, "triangle": 0.2},
        "extra": {2: 0.25, 3: 0.06, 7: 0.03},   # 2·3배음 + 살짝 종소리 같은 7배음
        "cutoff": 3000,
        "detune_voices": 2, "detune_cents": 4,
        "attack": 0.008, "decay": 1.2, "sustain": 0.45, "release": 0.8,
        "vibrato_rate": 0.0, "vibrato_depth": 0.0,
        "tremolo_rate": 4.0, "tremolo_depth": 0.25,  # 일렉 피아노 특유의 출렁임
        "reverb": 0.25, "echo": 0.15,
        "volume": 1.1,
    },
    {
        "name": "GLASS PLUCK",
        "waves": {"triangle": 0.7, "sine": 0.3},
        "extra": {2: 0.35, 4: 0.2, 6: 0.08},     # 짝수 배음으로 유리 같은 맑은 느낌
        "cutoff": 5000,
        "detune_voices": 2, "detune_cents": 3,
        "attack": 0.004, "decay": 0.5, "sustain": 0.18, "release": 1.0,
        "vibrato_rate": 0.0, "vibrato_depth": 0.0,
        "tremolo_rate": 0.0, "tremolo_depth": 0.0,
        "reverb": 0.4, "echo": 0.35,
        "volume": 1.1,
    },
    {
        "name": "ANALOG STRINGS",
        "waves": {"saw": 1.0},
        "extra": {},
        "cutoff": 2200,
        "detune_voices": 3, "detune_cents": 14,  # 크게 디튠해서 여러 대가 합주하는 느낌
        "attack": 0.25, "decay": 0.8, "sustain": 0.8, "release": 0.9,
        "vibrato_rate": 5.2, "vibrato_depth": 0.003,
        "tremolo_rate": 0.0, "tremolo_depth": 0.0,
        "reverb": 0.4, "echo": 0.1,
        "volume": 0.85,
    },
]

# --- 공간 효과(리버브/에코) 세부값 ---
REVERB_COMBS = [1557, 1617, 1491, 1422]   # 리버브용 짧은 반복 길이(샘플 수, 서로 다르게)
REVERB_FEEDBACK = 0.72                    # 리버브 잔향 길이 (1에 가까울수록 김)
ECHO_TIME_LEFT = 0.31                     # 왼쪽 에코 시간(초)
ECHO_TIME_RIGHT = 0.37                    # 오른쪽 에코 시간(초)
ECHO_FEEDBACK = 0.35                      # 에코 반복 정도

TABLE_SIZE = 2048         # 파형 한 주기를 저장하는 표의 크기
STEREO_WIDTH = 0.6        # 디튠 오실레이터를 좌우로 벌리는 정도 (0~1)

# =====================================================================
#  내부 상태 (전역 변수)
# =====================================================================
stream = None                     # sounddevice 출력 스트림
lock = threading.Lock()           # voices를 화면 쪽과 소리 쪽이 동시에 건드리지 않게 하는 잠금
voices = {}                       # 지금 울리는 소리들 {("L", 0): voice, ...}
current_instrument = 0            # 현재 악기 번호
table_cache = {}                  # 만들어 둔 파형표 저장 (같은 것을 다시 계산하지 않게)
prev_folded = {"Left": [False] * 5, "Right": [False] * 5}   # 직전 손가락 접힘 상태
clock = 0.0                       # 오디오 시간 (비브라토/트레몰로 계산용)
limiter_gain = 1.0                # 자동 볼륨(리미터)의 현재 값
reverb_buffers = []               # 리버브 버퍼들
echo_buffers = []                 # 에코 버퍼들

NOTE_INDEX = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


# =====================================================================
#  1. 음 이름 / 주파수 / 파형표
# =====================================================================

def note_to_midi(name):
    """'C#4' 같은 음 이름을 MIDI 번호로 바꾼다 (C4=60, A4=69)"""
    pitch = NOTE_INDEX[name[0].upper()]
    rest = name[1:]
    if rest.startswith("#"):
        pitch += 1
        rest = rest[1:]
    elif rest.startswith("b"):
        pitch -= 1
        rest = rest[1:]
    octave = int(rest)
    return (octave + 1) * 12 + pitch


def midi_to_freq(midi):
    """MIDI 번호를 주파수(Hz)로 바꾼다 (A4=440Hz 기준, 반음마다 2의 12제곱근배)"""
    return 440.0 * 2 ** ((midi - 69) / 12)


def harmonic_amplitudes(inst, k):
    """k번째 배음(기본음의 k배 주파수)의 크기를 파형 종류에 따라 계산"""
    amp = np.zeros(len(k))
    waves = inst["waves"]
    odd = (k % 2 == 1)
    if "sine" in waves:
        amp += waves["sine"] * (k == 1)                        # 사인파: 기본음만
    if "saw" in waves:
        amp += waves["saw"] / k                                # 톱니파: 모든 배음 1/k
    if "square" in waves:
        amp += waves["square"] * odd / k                       # 사각파: 홀수 배음 1/k
    if "triangle" in waves:
        sign = np.where((k // 2) % 2 == 0, 1.0, -1.0)
        amp += waves["triangle"] * odd * sign / (k * k)        # 삼각파: 홀수 배음 1/k²
    for mult, value in inst["extra"].items():
        amp += value * (k == mult)
    return amp


def make_wavetable(inst, midi):
    """
    한 음의 파형 한 주기를 표로 미리 만들어 둔다.
    배음을 더할 때 로우패스 필터 모양으로 높은 배음을 줄여서 '필터를 거친 소리'를 미리 만든다.
    (매 순간 필터를 계산하지 않아도 되어 실시간으로 빠름)
    """
    key = (inst["name"], midi)
    if key in table_cache:
        return table_cache[key]
    freq = midi_to_freq(midi)
    max_k = int(min(SAMPLE_RATE * 0.45 / freq, 64))       # 들리지 않거나 깨지는 높은 배음은 제외
    k = np.arange(1, max_k + 1)
    amp = harmonic_amplitudes(inst, k)
    # 로우패스 필터(2차) 모양: cutoff보다 높은 배음일수록 작아짐
    amp = amp / np.sqrt(1 + (k * freq / inst["cutoff"]) ** 4)
    x = np.arange(TABLE_SIZE) / TABLE_SIZE                # 0~1 한 주기
    table = (amp[:, None] * np.sin(2 * np.pi * k[:, None] * x[None, :])).sum(axis=0)
    table = table / max(np.abs(table).max(), 1e-9)        # 최대값을 1로 맞춤
    table = table.astype(np.float32)
    table_cache[key] = table
    return table


# =====================================================================
#  2. 소리(voice) 켜기 / 끄기
# =====================================================================

def make_voice(inst, note_names, volume):
    """손가락 하나에 연결된 화음 소리 하나를 만든다 (dict로 상태 저장)"""
    midis = [note_to_midi(n) for n in note_names]
    n_det = inst["detune_voices"]
    cents = np.linspace(-inst["detune_cents"], inst["detune_cents"], n_det) if n_det > 1 else np.zeros(1)
    pans = np.linspace(-STEREO_WIDTH, STEREO_WIDTH, n_det) if n_det > 1 else np.zeros(1)
    return {
        "inst": inst,
        "tables": [make_wavetable(inst, m) for m in midis],
        "freqs": np.array([midi_to_freq(m) for m in midis]),
        "detune": 2 ** (cents / 1200),                         # cent → 주파수 배율
        "phases": np.random.rand(len(midis), n_det),           # 시작 위치를 랜덤으로 (부딪힘 방지)
        "pan_l": np.sqrt((1 - pans) / 2).astype(np.float32),   # 왼쪽 스피커 비율
        "pan_r": np.sqrt((1 + pans) / 2).astype(np.float32),   # 오른쪽 스피커 비율
        "gain": volume * inst["volume"] / n_det / np.sqrt(len(midis)),
        "level": 0.0,            # 엔벨로프 현재 크기 (0~1)
        "stage": "attack",       # attack → decay → sustain → release
    }


def note_on(key, note_names, volume):
    """손가락을 접었을 때: 소리를 시작한다"""
    inst = INSTRUMENTS[current_instrument]
    with lock:
        old = voices.get(key)
        new_voice = make_voice(inst, note_names, volume)
        if old is not None and old["inst"] is inst:
            # 아직 릴리즈 중인 같은 소리면 현재 크기에서 이어서 다시 키움 (딸깍 소리 방지)
            new_voice["level"] = old["level"]
            new_voice["phases"] = old["phases"]
        elif old is not None:
            # 다른 악기 소리가 남아 있으면 그건 다른 이름으로 옮겨서 자연스럽게 사라지게 함
            voices[(key, "fade", id(old))] = old
        voices[key] = new_voice


def note_off(key):
    """손가락을 폈을 때: 바로 끄지 않고 릴리즈(서서히 작아짐) 단계로 보낸다"""
    with lock:
        if key in voices:
            voices[key]["stage"] = "release"


def update_fingers(hand_label, open_states):
    """
    메인에서 매 프레임 손가락 상태(True=펴짐)를 넘겨주면
    '방금 접힌 손가락'은 소리를 켜고, '방금 펴진 손가락'은 소리를 끈다.
    """
    notes = LEFT_HAND_NOTES if hand_label == "Left" else RIGHT_HAND_NOTES
    volume = LEFT_HAND_VOLUME if hand_label == "Left" else RIGHT_HAND_VOLUME
    for f in range(5):
        folded = not open_states[f]
        key = (hand_label, f)
        if folded and not prev_folded[hand_label][f]:
            note_on(key, notes[f], volume)
        elif not folded and prev_folded[hand_label][f]:
            note_off(key)
        prev_folded[hand_label][f] = folded


# =====================================================================
#  3. 실시간 소리 계산 (오디오 콜백)
# =====================================================================

def advance_envelope(voice, seconds):
    """ADSR 엔벨로프를 seconds만큼 진행시키고 새 크기를 돌려준다"""
    inst = voice["inst"]
    level = voice["level"]
    stage = voice["stage"]
    if stage == "attack":
        level += seconds / max(inst["attack"], 0.001)          # 일정한 속도로 커짐
        if level >= 1.0:
            level = 1.0
            voice["stage"] = "decay"
    elif stage == "decay":
        target = inst["sustain"]
        # 지수 곡선으로 sustain 크기까지 내려감 (자연스러운 감소)
        level = target + (level - target) * np.exp(-seconds * 4 / max(inst["decay"], 0.001))
    elif stage == "release":
        level = level * np.exp(-seconds * 5 / max(inst["release"], 0.001))   # 서서히 0으로
    voice["level"] = level
    return level


def lfo(rate, depth, t):
    """느리게 흔들리는 값 (비브라토/트레몰로용 사인파)"""
    return depth * np.sin(2 * np.pi * rate * t)


def render_voice(voice, n, t0):
    """voice 하나의 소리를 n개 샘플(왼쪽, 오른쪽) 계산한다"""
    inst = voice["inst"]
    start_level = voice["level"]
    end_level = advance_envelope(voice, n / SAMPLE_RATE)
    # 트레몰로: 음량을 살짝 흔듦
    trem0 = 1 - inst["tremolo_depth"] * (0.5 + 0.5 * np.sin(2 * np.pi * inst["tremolo_rate"] * t0))
    trem1 = 1 - inst["tremolo_depth"] * (0.5 + 0.5 * np.sin(2 * np.pi * inst["tremolo_rate"] * (t0 + n / SAMPLE_RATE)))
    # 블록 시작~끝 사이를 직선으로 이어 부드럽게 변하게 함 (np.linspace: 시작~끝을 n등분)
    env = np.linspace(start_level * trem0, end_level * trem1, n, dtype=np.float32) * voice["gain"]

    vib = 1 + lfo(inst["vibrato_rate"], inst["vibrato_depth"], t0)   # 비브라토: 음높이를 살짝 흔듦
    steps = np.arange(1, n + 1)
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    for i, table in enumerate(voice["tables"]):
        inc = voice["freqs"][i] * voice["detune"] * vib / SAMPLE_RATE      # 샘플마다 진행할 위상
        phase = voice["phases"][i][:, None] + inc[:, None] * steps[None, :]
        voice["phases"][i] = phase[:, -1] % 1.0                              # 다음 블록을 위해 저장
        idx = ((phase % 1.0) * TABLE_SIZE).astype(np.int32)                 # 표에서 읽을 위치
        samples = table[idx]                                                # 파형표에서 값 읽기
        left += voice["pan_l"] @ samples      # 오실레이터들을 왼쪽 비율로 합침 (@ = 행렬곱)
        right += voice["pan_r"] @ samples
    return left * env, right * env


def apply_space(mix):
    """리버브(잔향)와 에코(메아리)를 더해 공간감을 만든다"""
    inst = INSTRUMENTS[current_instrument]
    n = len(mix)
    # 리버브: 서로 다른 길이로 반복되는 소리 여러 개를 섞음 (콤 필터)
    wet = np.zeros_like(mix)
    for i in range(len(reverb_buffers)):
        buf = reverb_buffers[i]
        delayed = buf[:n]                              # buf 길이만큼 전의 소리
        out = mix + REVERB_FEEDBACK * delayed
        reverb_buffers[i] = np.concatenate([buf[n:], out])
        wet += delayed
    wet /= len(reverb_buffers)
    # 에코: 왼쪽/오른쪽 시간을 다르게 해서 넓게 퍼지는 메아리
    echo = np.zeros_like(mix)
    for ch in range(2):
        buf = echo_buffers[ch]
        delayed = buf[:n]
        echo_buffers[ch] = np.concatenate([buf[n:], mix[:, ch] + ECHO_FEEDBACK * delayed])
        echo[:, ch] = delayed
    return mix + inst["reverb"] * wet + inst["echo"] * echo


def audio_callback(outdata, frames, time_info, status):
    """
    sounddevice가 '다음 소리 조각을 채워 줘' 하고 계속 부르는 함수.
    여기서 frames개 샘플을 계산해 outdata에 넣으면 스피커로 나간다.
    """
    global clock, limiter_gain
    mix = np.zeros((frames, 2), dtype=np.float32)
    with lock:
        finished = []
        for key, voice in voices.items():
            left, right = render_voice(voice, frames, clock)
            mix[:, 0] += left
            mix[:, 1] += right
            if voice["stage"] == "release" and voice["level"] < 0.0005:
                finished.append(key)          # 거의 안 들리면 목록에서 지움
        for key in finished:
            del voices[key]
    clock += frames / SAMPLE_RATE

    mix = apply_space(mix)

    # 리미터: 소리가 커지면 빠르게 줄이고, 작아지면 천천히 되돌림 → 클리핑 방지
    peak = np.abs(mix).max() * MASTER_VOLUME
    target = min(1.0, LIMIT_LEVEL / peak) if peak > 0 else 1.0
    if target < limiter_gain:
        new_gain = target
    else:
        new_gain = limiter_gain + (target - limiter_gain) * 0.05
    gains = np.linspace(limiter_gain, new_gain, frames, dtype=np.float32)[:, None]
    limiter_gain = new_gain
    # np.tanh: 큰 값을 부드럽게 눌러서 -1~1 안에 넣음 (마지막 안전장치)
    outdata[:] = np.tanh(mix * gains * MASTER_VOLUME)


# =====================================================================
#  4. 시작 / 종료 / 악기 / 화면 표시용 정보
# =====================================================================

def start_audio():
    """오디오 출력을 시작한다. 성공하면 True, 실패하면 안내 문구 출력 후 False"""
    global stream, reverb_buffers, echo_buffers
    reverb_buffers = [np.zeros((length, 2), dtype=np.float32) for length in REVERB_COMBS]
    echo_buffers = [np.zeros(int(ECHO_TIME_LEFT * SAMPLE_RATE), dtype=np.float32),
                    np.zeros(int(ECHO_TIME_RIGHT * SAMPLE_RATE), dtype=np.float32)]
    # 첫 음이 늦게 나지 않도록 모든 파형표를 미리 만들어 둠
    for inst in INSTRUMENTS:
        for name in sum(LEFT_HAND_NOTES + RIGHT_HAND_NOTES, []):
            make_wavetable(inst, note_to_midi(name))
    # WASAPI 장치를 먼저 시도하고, 안 되면 기본 장치(None)로 다시 시도
    candidates = [find_wasapi_device(), None] if PREFER_WASAPI else [None]
    last_error = None
    for device in candidates:
        try:
            # OutputStream: 스피커 출력 통로. callback 함수가 계속 호출되어 소리를 채운다
            stream = sd.OutputStream(device=device, samplerate=SAMPLE_RATE, blocksize=BLOCK_SIZE,
                                     channels=2, dtype="float32", latency="low",
                                     callback=audio_callback)
            stream.start()
            print("[오디오] 출력 지연 약 %.0f ms" % (stream.latency * 1000))
            return True
        except Exception as e:
            last_error = e
            stream = None
    print("[오류] 오디오 장치를 열 수 없습니다:", last_error)
    print("       스피커/이어폰이 연결되어 있는지, 다른 프로그램이 독점 사용 중인지 확인하세요.")
    return False


def find_wasapi_device():
    """윈도우의 WASAPI(지연이 가장 적은 기본 오디오 방식) 출력 장치 번호를 찾는다. 없으면 None"""
    try:
        for api in sd.query_hostapis():           # 사용 가능한 오디오 방식 목록
            if "WASAPI" in api["name"] and api["default_output_device"] >= 0:
                return api["default_output_device"]
    except Exception:
        pass
    return None


def stop_audio():
    """오디오 출력을 멈추고 닫는다"""
    global stream
    if stream is not None:
        stream.stop()
        stream.close()
        stream = None


def change_instrument(step):
    """악기를 step만큼 넘긴다 (+1 다음, -1 이전). 새 악기 이름을 돌려준다"""
    global current_instrument
    current_instrument = (current_instrument + step) % len(INSTRUMENTS)
    return get_instrument_name()


def get_instrument_name():
    """현재 악기 이름"""
    return "%d/%d %s" % (current_instrument + 1, len(INSTRUMENTS), INSTRUMENTS[current_instrument]["name"])


def get_note_labels(hand_label):
    """화면 표시용: 손가락별 연결된 음 이름 문자열 5개"""
    notes = LEFT_HAND_NOTES if hand_label == "Left" else RIGHT_HAND_NOTES
    return [" ".join(n) for n in notes]


def root_name(note):
    """'A1' → 'A' 처럼 옥타브 숫자를 뺀 음 이름"""
    return note.rstrip("0123456789")


def get_playing_info():
    """
    화면 표시용: (지금 울리는 음들 문자열, 코드 이름 문자열)
    같은 번호 손가락을 양손으로 접으면 그 코드 이름, 다르면 '코드/베이스' 형태로 보여줌
    """
    left = [f for f in range(5) if prev_folded["Left"][f]]
    right = [f for f in range(5) if prev_folded["Right"][f]]
    if not left and not right:
        return "--", "--"
    notes = []
    for f in left:
        notes += LEFT_HAND_NOTES[f]
    for f in right:
        notes += RIGHT_HAND_NOTES[f]
    notes_text = " ".join(notes)

    if left == right:                                     # 같은 손가락끼리 → 완성된 코드
        chord_text = " + ".join(CHORD_NAMES[f] for f in right)
    elif right and left:                                  # 코드 위에 다른 베이스 → 슬래시 코드
        chord_text = " + ".join(CHORD_NAMES[f] for f in right) + " / " + \
                     ",".join(root_name(LEFT_HAND_NOTES[f][0]) for f in left)
    elif right:
        chord_text = " + ".join(CHORD_NAMES[f] for f in right)
    else:
        chord_text = "BASS " + ",".join(root_name(LEFT_HAND_NOTES[f][0]) for f in left)
    return notes_text, chord_text
