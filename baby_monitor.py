#!/usr/bin/env python3
"""
아기 수면 호흡 모니터 (카메라 기반 비접촉 프로토타입)

- 호흡: 가슴/배 영역(ROI)의 광학 흐름(Optical Flow)으로 미세한 오르내림을 추출
        -> 대역통과 필터 -> FFT로 호흡수(회/분) 계산
        -> 호흡 신호가 일정 시간 사라지면 경보
- 심박(선택, --hr): 얼굴 피부의 미세한 색 변화(rPPG, POS 알고리즘)로 심박 추정
        * 밝은 조명 + 컬러 영상 + 얼굴이 보일 때만 의미 있음. 참고용.

⚠️ 의료기기가 아닙니다. 영아돌연사증후군(SIDS) 예방 효과가 없으며,
   보호자의 관찰과 안전한 수면 환경을 대신할 수 없습니다.

사용 예:
    python baby_monitor.py                         # 기본 웹캠(0번)
    python baby_monitor.py --source 1              # 다른 웹캠
    python baby_monitor.py --source rtsp://ID:PW@192.168.0.10:554/stream1
    python baby_monitor.py --source test.mp4 --roi 200,150,160,120
    python baby_monitor.py --hr                    # 심박 추정도 함께 (참고용)

키:
    r : 가슴 영역 다시 지정     s : 경보 끄기(일시)     q / ESC : 종료
"""

import argparse
import csv
import os
import subprocess
import sys
import time
from collections import deque

import cv2
import numpy as np
from scipy.signal import butter, sosfiltfilt, detrend

# ----------------------------------------------------------------------------
# 설정값
# ----------------------------------------------------------------------------
RESAMPLE_HZ = 15.0          # 신호를 균일 간격으로 재표본화하는 주파수
BREATH_BAND = (0.2, 1.3)    # 호흡 대역 (Hz) = 12~78 회/분 (영아 정상 30~60)
HR_BAND = (1.3, 3.2)        # 심박 대역 (Hz) = 78~192 회/분 (영아 정상 100~160)
BREATH_WIN_SEC = 20.0       # 호흡수 계산에 쓰는 최근 구간 길이
RMS_WIN_SEC = 6.0           # "지금 숨 쉬고 있나" 판단용 짧은 구간
HR_WIN_SEC = 10.0
FLOW_SIZE = 160             # 광학 흐름 계산 시 ROI 축소 크기(긴 변, px)


def parse_args():
    p = argparse.ArgumentParser(description="카메라 기반 아기 호흡 모니터 (프로토타입)")
    p.add_argument("--source", default="0",
                   help="카메라 번호(0,1..), RTSP/HTTP 주소, 또는 영상 파일 경로")
    p.add_argument("--roi", default=None,
                   help="가슴 영역 x,y,w,h (생략 시 실행 후 마우스로 지정)")
    p.add_argument("--apnea-sec", type=float, default=20.0,
                   help="호흡 신호가 이 시간(초) 동안 없으면 경보 (기본 20)")
    p.add_argument("--calib-sec", type=float, default=30.0,
                   help="시작 후 정상 호흡 기준값을 학습하는 시간(초)")
    p.add_argument("--sensitivity", type=float, default=0.25,
                   help="기준 호흡 세기 대비 이 비율 미만이면 '호흡 없음'으로 판단 (기본 0.25)")
    p.add_argument("--motion-thresh", type=float, default=1.5,
                   help="이 값(px/frame) 이상 움직이면 '큰 움직임'으로 처리")
    p.add_argument("--hr", action="store_true", help="rPPG 심박 추정 켜기 (참고용)")
    p.add_argument("--no-gui", action="store_true", help="화면 없이 콘솔 출력만")
    p.add_argument("--log", default=None, help="결과를 CSV 파일로 기록")
    p.add_argument("--alarm-cmd", default=None,
                   help="경보 시 실행할 명령 (예: 'aplay alarm.wav' 또는 알림 스크립트)")
    return p.parse_args()


# ----------------------------------------------------------------------------
# 신호 처리 도우미
# ----------------------------------------------------------------------------
def resample_uniform(ts, vals, fs=RESAMPLE_HZ):
    """불규칙한 프레임 시간 -> 균일 간격 신호."""
    ts = np.asarray(ts)
    vals = np.asarray(vals, dtype=np.float64)
    if len(ts) < 2 or ts[-1] - ts[0] < 1.0:
        return None, None
    t_uni = np.arange(ts[0], ts[-1], 1.0 / fs)
    if vals.ndim == 1:
        return t_uni, np.interp(t_uni, ts, vals)
    return t_uni, np.stack([np.interp(t_uni, ts, vals[:, i]) for i in range(vals.shape[1])], 1)


def bandpass(x, band, fs=RESAMPLE_HZ, order=3):
    sos = butter(order, [band[0] / (fs / 2), band[1] / (fs / 2)], btype="band", output="sos")
    padlen = 3 * (2 * len(sos) + 1)
    if len(x) <= padlen:
        return None
    return sosfiltfilt(sos, x)


def dominant_freq(x, band, fs=RESAMPLE_HZ):
    """FFT 최대 피크 주파수(Hz)와 신호 품질(대역 내 피크 집중도 0~1)."""
    n = len(x)
    nfft = max(4096, 1 << int(np.ceil(np.log2(n))))
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft((x - x.mean()) * win, nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
    m = (freqs >= band[0]) & (freqs <= band[1])
    if not m.any() or spec[m].sum() == 0:
        return None, 0.0
    sb, fb = spec[m], freqs[m]
    i = int(np.argmax(sb))
    # 피크 주변(±0.08Hz) 에너지 / 대역 전체 에너지
    near = np.abs(fb - fb[i]) <= 0.08
    quality = float(sb[near].sum() / sb.sum())
    return float(fb[i]), quality


# ----------------------------------------------------------------------------
# 호흡 추정기
# ----------------------------------------------------------------------------
class BreathingEstimator:
    def __init__(self, args):
        self.args = args
        self.prev = None
        self.ts = deque()
        self.flow = deque()     # (dx, dy) 평균 흐름
        self.baseline = None
        self.calib_rms = []
        self.start_t = None
        self.no_breath_since = None
        self.last_motion_t = -1e9
        self.state = "CALIBRATING"
        self.rate = None
        self.quality = 0.0
        self.rms = 0.0
        self.motion = 0.0
        self.disp_wave = np.zeros(0)

    def reset(self):
        self.__init__(self.args)

    def update(self, t, roi_gray):
        if self.start_t is None:
            self.start_t = t
        h, w = roi_gray.shape
        s = FLOW_SIZE / max(h, w)
        small = cv2.resize(roi_gray, (max(8, int(w * s)), max(8, int(h * s))),
                           interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (3, 3), 0)
        if self.prev is None or self.prev.shape != small.shape:
            self.prev = small
            return
        flow = cv2.calcOpticalFlowFarneback(self.prev, small, None,
                                            0.5, 3, 15, 3, 5, 1.2, 0)
        self.prev = small
        # 축소 배율을 원래 해상도로 환산
        dx = float(np.mean(flow[..., 0])) / s
        dy = float(np.mean(flow[..., 1])) / s
        self.motion = float(np.mean(np.linalg.norm(flow, axis=2))) / s

        self.ts.append(t)
        self.flow.append((dx, dy))
        while self.ts and t - self.ts[0] > BREATH_WIN_SEC + 2:
            self.ts.popleft()
            self.flow.popleft()

        if self.motion > self.args.motion_thresh:
            self.last_motion_t = t

        self._analyze(t)

    def _analyze(self, t):
        a = self.args
        _, f = resample_uniform(list(self.ts), list(self.flow))
        if f is None or len(f) < RESAMPLE_HZ * 4:
            return
        # 주된 움직임 방향(PCA)으로 투영 -> 속도 신호 -> 적분 -> 변위(가슴 높이) 신호
        f = f - f.mean(0)
        _, _, vt = np.linalg.svd(f, full_matrices=False)
        vel = f @ vt[0]
        disp = detrend(np.cumsum(vel) / RESAMPLE_HZ)
        filt = bandpass(disp, BREATH_BAND)
        if filt is None:
            return
        self.disp_wave = filt

        n_short = int(RMS_WIN_SEC * RESAMPLE_HZ)
        self.rms = float(np.sqrt(np.mean(filt[-n_short:] ** 2)))

        if len(filt) >= RESAMPLE_HZ * 8:
            self.rate, self.quality = dominant_freq(filt, BREATH_BAND)
            if self.rate is not None:
                self.rate *= 60.0

        moving = (t - self.last_motion_t) < 3.0
        elapsed = t - self.start_t

        # 1) 기준값 학습 (아기가 조용히 숨 쉬는 동안)
        if self.baseline is None:
            self.state = "CALIBRATING"
            if not moving and elapsed > 8:
                self.calib_rms.append(self.rms)
            if elapsed >= a.calib_sec and len(self.calib_rms) >= 10:
                self.baseline = float(np.median(self.calib_rms))
            return

        # 2) 감시
        if moving:
            # 크게 움직이는 중: 호흡 판단 불가, 하지만 움직임 자체가 활동 신호이므로 타이머 리셋
            self.state = "MOVING"
            self.no_breath_since = None
            return

        breathing = self.rms >= a.sensitivity * self.baseline
        if breathing:
            self.no_breath_since = None
            self.state = "OK"
            # 정상 범위(기준의 0.6~1.6배)일 때만 기준값을 천천히 갱신
            # (호흡이 서서히 약해질 때 기준이 따라 내려가 경보가 늦어지는 것을 방지)
            if 0.6 * self.baseline < self.rms < 1.6 * self.baseline:
                self.baseline = 0.998 * self.baseline + 0.002 * self.rms
        else:
            if self.no_breath_since is None:
                self.no_breath_since = t
            dur = t - self.no_breath_since
            self.state = "ALARM" if dur >= a.apnea_sec else "WEAK"

    @property
    def no_breath_dur(self):
        if self.no_breath_since is None or not self.ts:
            return 0.0
        return self.ts[-1] - self.no_breath_since


# ----------------------------------------------------------------------------
# rPPG 심박 추정기 (POS 알고리즘, Wang et al. 2017)
# ----------------------------------------------------------------------------
class HeartRateEstimator:
    def __init__(self):
        if not hasattr(cv2, "CascadeClassifier"):
            sys.exit("[오류] 이 OpenCV 버전에는 얼굴 검출기가 없습니다. "
                     "pip install \"opencv-python>=4.8,<5\" 로 설치하세요.")
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        self.det = cv2.CascadeClassifier(path)
        self.ts = deque()
        self.rgb = deque()
        self.face = None
        self.frame_i = 0
        self.bpm = None
        self.quality = 0.0

    def update(self, t, frame):
        self.frame_i += 1
        if self.face is None or self.frame_i % 15 == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.det.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
            if len(faces):
                self.face = max(faces, key=lambda r: r[2] * r[3])
        if self.face is None:
            return
        x, y, w, h = self.face
        # 이마~볼 부분(눈·입 제외 영역 위주)
        roi = frame[y + int(0.15 * h): y + int(0.75 * h), x + int(0.2 * w): x + int(0.8 * w)]
        if roi.size == 0:
            return
        b, g, r = [float(c) for c in cv2.mean(roi)[:3]]
        self.ts.append(t)
        self.rgb.append((r, g, b))
        while self.ts and t - self.ts[0] > HR_WIN_SEC + 1:
            self.ts.popleft()
            self.rgb.popleft()
        self._analyze()

    def _analyze(self):
        _, c = resample_uniform(list(self.ts), list(self.rgb), fs=30.0)
        if c is None or len(c) < 30 * 6:
            return
        cn = c / (c.mean(0) + 1e-6)
        s1 = cn[:, 1] - cn[:, 2]                       # G - B
        s2 = cn[:, 1] + cn[:, 2] - 2 * cn[:, 0]        # G + B - 2R
        pos = s1 + (np.std(s1) / (np.std(s2) + 1e-9)) * s2
        filt = bandpass(pos, HR_BAND, fs=30.0)
        if filt is None:
            return
        f, q = dominant_freq(filt, HR_BAND, fs=30.0)
        if f is not None:
            self.bpm, self.quality = f * 60.0, q


# ----------------------------------------------------------------------------
# 화면 표시
# ----------------------------------------------------------------------------
STATE_COLOR = {
    "CALIBRATING": (200, 200, 0), "OK": (0, 200, 0), "MOVING": (255, 160, 0),
    "WEAK": (0, 200, 255), "ALARM": (0, 0, 255),
}
STATE_TEXT = {
    "CALIBRATING": "Calibrating... keep baby still",
    "OK": "Breathing OK", "MOVING": "Movement detected",
    "WEAK": "Weak / no breathing signal", "ALARM": "!!! NO BREATHING DETECTED !!!",
}


def draw_wave(img, wave, x, y, w, h, color):
    cv2.rectangle(img, (x, y), (x + w, y + h), (40, 40, 40), -1)
    if len(wave) < 2:
        return
    v = wave[-int(BREATH_WIN_SEC * RESAMPLE_HZ):]
    m = max(np.max(np.abs(v)), 1e-6)
    pts = np.stack([np.linspace(x, x + w, len(v)),
                    y + h / 2 - (v / m) * (h / 2 - 4)], 1).astype(np.int32)
    cv2.polylines(img, [pts], False, color, 2)


def render(frame, roi, br, hr, args):
    out = frame.copy()
    x, y, w, h = roi
    col = STATE_COLOR[br.state]
    cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
    if hr is not None and hr.face is not None:
        fx, fy, fw, fh = hr.face
        cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh), (255, 0, 255), 1)

    H, W = out.shape[:2]
    panel_h = 130
    canvas = np.zeros((H + panel_h, W, 3), np.uint8)
    canvas[:H] = out
    if br.state == "ALARM" and int(time.time() * 2) % 2 == 0:
        cv2.rectangle(canvas, (0, 0), (W - 1, H - 1), (0, 0, 255), 12)

    cv2.putText(canvas, STATE_TEXT[br.state], (10, H + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)
    rate = f"{br.rate:.0f}/min" if br.rate and br.state in ("OK", "CALIBRATING") else "--"
    info = f"Resp: {rate}  q={br.quality:.2f}  amp={br.rms:.3f}"
    if br.baseline:
        info += f"  base={br.baseline:.3f}"
    if br.no_breath_dur > 0:
        info += f"  no-breath {br.no_breath_dur:.0f}s/{args.apnea_sec:.0f}s"
    cv2.putText(canvas, info, (10, H + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    if hr is not None:
        t = f"HR(rPPG, ref only): {hr.bpm:.0f} bpm q={hr.quality:.2f}" if hr.bpm else \
            "HR(rPPG): no face / collecting..."
        cv2.putText(canvas, t, (10, H + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    draw_wave(canvas, br.disp_wave, W // 2, H + 70, W // 2 - 10, panel_h - 78, col)
    cv2.putText(canvas, "r:ROI  s:silence  q:quit", (10, H + panel_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    return canvas


# ----------------------------------------------------------------------------
# 메인
# ----------------------------------------------------------------------------
def open_source(src):
    is_file = os.path.isfile(src)
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        sys.exit(f"[오류] 영상 소스를 열 수 없습니다: {src}")
    return cap, is_file


def select_roi(frame, gui):
    if not gui:
        sys.exit("[오류] --no-gui 모드에서는 --roi x,y,w,h 를 지정해야 합니다.")
    print("가슴~배 부분을 마우스로 드래그한 뒤 Enter/Space 를 누르세요.")
    r = cv2.selectROI("Select chest area", frame, showCrosshair=False)
    cv2.destroyWindow("Select chest area")
    if r[2] < 10 or r[3] < 10:
        sys.exit("[오류] 영역이 너무 작습니다.")
    return tuple(int(v) for v in r)


def main():
    args = parse_args()
    gui = not args.no_gui
    cap, is_file = open_source(args.source)
    fps_file = cap.get(cv2.CAP_PROP_FPS) or 30.0

    ok, frame = cap.read()
    if not ok:
        sys.exit("[오류] 첫 프레임을 읽을 수 없습니다.")
    roi = tuple(int(v) for v in args.roi.split(",")) if args.roi else select_roi(frame, gui)

    br = BreathingEstimator(args)
    hr = HeartRateEstimator() if args.hr else None

    logf = open(args.log, "w", newline="") if args.log else None
    logw = csv.writer(logf) if logf else None
    if logw:
        logw.writerow(["time_s", "state", "resp_per_min", "quality", "amp", "baseline",
                       "no_breath_s", "hr_bpm"])

    t0 = time.time()
    frame_i = 0
    last_print = -1.0
    silenced_until = -1.0
    last_alarm_cmd = -1e9
    prev_state = None

    try:
        while True:
            if frame_i > 0:
                ok, frame = cap.read()
                if not ok:
                    if is_file:
                        break
                    print("[경고] 프레임 수신 실패, 재연결 시도...")
                    time.sleep(1.0)
                    cap.release()
                    cap, _ = open_source(args.source)
                    continue
            # 파일은 영상 내부 시간, 실시간 카메라는 실제 시간 사용
            t = frame_i / fps_file if is_file else time.time() - t0
            frame_i += 1

            x, y, w, h = roi
            gray = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
            br.update(t, gray)
            if hr is not None:
                hr.update(t, frame)

            # 경보 처리
            if br.state == "ALARM" and t >= silenced_until:
                if prev_state != "ALARM":
                    print(f"\a[{t:7.1f}s] !!! 경보: {br.no_breath_dur:.0f}초 동안 호흡 신호 없음 !!!")
                if args.alarm_cmd and t - last_alarm_cmd > 10:
                    subprocess.Popen(args.alarm_cmd, shell=True)
                    last_alarm_cmd = t
            prev_state = br.state

            if t - last_print >= 1.0:
                last_print = t
                rate = f"{br.rate:5.1f}" if br.rate else "  -- "
                hrs = f"{hr.bpm:5.0f}" if hr is not None and hr.bpm else "  -- "
                line = (f"[{t:7.1f}s] {br.state:<11} 호흡 {rate}/분  품질 {br.quality:.2f}  "
                        f"세기 {br.rms:.3f}  무호흡 {br.no_breath_dur:4.1f}s")
                if hr is not None:
                    line += f"  심박(참고) {hrs}"
                print(line, flush=True)
                if logw:
                    logw.writerow([f"{t:.1f}", br.state, f"{br.rate or 0:.1f}",
                                   f"{br.quality:.3f}", f"{br.rms:.4f}",
                                   f"{br.baseline or 0:.4f}", f"{br.no_breath_dur:.1f}",
                                   f"{(hr.bpm or 0) if hr else 0:.0f}"])

            if gui:
                cv2.imshow("Baby Breathing Monitor (prototype - NOT a medical device)",
                           render(frame, roi, br, hr, args))
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("r"):
                    roi = select_roi(frame, gui)
                    br.reset()
                if k == ord("s"):
                    silenced_until = t + 60
                    print("경보 60초 일시 해제")
    finally:
        cap.release()
        if logf:
            logf.close()
        if gui:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
