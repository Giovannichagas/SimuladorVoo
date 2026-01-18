import tkinter as tk
import time
import threading
import os
from collections import deque, Counter
import json
import queue

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

import sounddevice as sd
from vosk import Model, KaldiRecognizer

# =============================
# CONFIG
# =============================
W, H = 980, 560
FPS_MS = 16

ASSET_PLANE = os.path.join("assets", "plane.png")
HAND_MODEL = os.path.join("models", "hand_landmarker.task")
VOSK_BASE_DIR = "models"


class FlightSim:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("✈️ Simulador de Voo (Gestos + Voz)")
        self.root.resizable(False, False)

        self.canvas = tk.Canvas(root, width=W, height=H, bg="#f7fbff", highlightthickness=0)
        self.canvas.pack(padx=10, pady=10)

        if not os.path.exists(ASSET_PLANE):
            raise FileNotFoundError(f"Não achei {ASSET_PLANE}. Coloque assets/plane.png")

        # --- Estado de voo ---
        self.running = True
        self.finished = False

        self.x = W // 2
        self.y = H // 2

        self.speed = 6.0
        self.target_speed = 6.0

        # comando persistente de pitch: -1 desce, 0 nivel, +1 sobe
        self.pitch_cmd = 0

        self.last_t = time.time()

        # --- UI ---
        self.plane_img = tk.PhotoImage(file=ASSET_PLANE)
        self.plane = self.canvas.create_image(self.x, self.y, image=self.plane_img)

        self.hud = self.canvas.create_text(
            12, 12, anchor="nw", fill="#111",
            font=("Segoe UI", 12, "bold"),
            text="Gestos: ✋ subir | ✊ descer | 3 dedos acelerar | ☝ nivelar | ✌ finalizar"
        )

        self.hud2 = self.canvas.create_text(
            12, 38, anchor="nw", fill="#111",
            font=("Segoe UI", 10, "bold"),
            text="Voz: subir/descer/nivelar/acelerar/desacelerar/finalizar (ES também)"
        )

        self.status = self.canvas.create_text(
            W - 12, 12, anchor="ne", fill="#0b3d91",
            font=("Segoe UI", 12, "bold"),
            text="Pronto."
        )

        self.center = self.canvas.create_text(
            W / 2, H / 2, fill="#111", font=("Segoe UI", 28, "bold"), text=""
        )

        # Horizonte simples
        self.horizon = self.canvas.create_line(0, H / 2, W, H / 2, fill="#b3d9ff", width=3)

        # --- Teclado backup ---
        root.bind("<Up>", lambda e: self.set_pitch(+1, "⌨️ SUBIR"))
        root.bind("<Down>", lambda e: self.set_pitch(-1, "⌨️ DESCER"))
        root.bind("<KeyPress-l>", lambda e: self.set_pitch(0, "⌨️ NIVELAR"))
        root.bind("<plus>", lambda e: self.bump_speed(+1.2, "⌨️ ACELERAR"))
        root.bind("<minus>", lambda e: self.bump_speed(-1.2, "⌨️ DESACELERAR"))
        root.bind("<KeyPress-q>", lambda e: self.finish("⌨️ FINALIZAR"))

        # --- Gestos (filtro de estabilidade) ---
        self.gesture_window = deque(maxlen=10)
        self.gesture_cooldown = 0.40
        self.last_apply_time = 0.0

        # thread camera
        self.hand_running = True
        self._start_hand_thread()

        # --- VOZ ---
        self.voice_running = True
        self.voice_queue = queue.Queue()
        self.voice_last_cmd = None
        self.voice_last_time = 0.0
        self.voice_cooldown = 0.9

        self.vosk_model_dir = self._find_vosk_model_dir()
        print("VOSK model dir =", self.vosk_model_dir)
        if self.vosk_model_dir:
            self._start_voice_thread()
        else:
            print("VOSK: modelo não encontrado em models/ (pasta com am/conf/graph).")

        # loop
        self.root.after(FPS_MS, self.loop)
        self.root.after(120, self.poll_gestures)
        self.root.after(150, self.poll_voice)

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # =============================
    # VOO / LOOP
    # =============================
    def loop(self):
        now = time.time()
        dt = now - self.last_t
        self.last_t = now

        if self.running and not self.finished:
            # velocidade converge para target_speed
            self.speed += (self.target_speed - self.speed) * min(1.0, dt * 2.0)
            self.speed = max(0.0, min(18.0, self.speed))

            # aplica pitch persistente
            if self.pitch_cmd == +1:
                vy = -3.0
            elif self.pitch_cmd == -1:
                vy = +3.0
            else:
                vy = 0.0

            # movimento
            self.x += self.speed
            self.y += vy

            # limites
            if self.y < 80:
                self.y = 80
            if self.y > H - 80:
                self.y = H - 80

            # loop infinito
            if self.x > W + 120:
                self.x = -120

            self.canvas.coords(self.plane, self.x, self.y)

            # horizonte (visual)
            hy = H / 2 + (self.y - H / 2) * 0.2
            self.canvas.coords(self.horizon, 0, hy, W, hy)

            self.canvas.itemconfig(
                self.status,
                text=f"Vel: {self.speed:.1f} | Cmd: {('SUBIR' if self.pitch_cmd==1 else 'DESCER' if self.pitch_cmd==-1 else 'NIVEL')}"
            )

        self.root.after(FPS_MS, self.loop)

    def set_pitch(self, cmd: int, label: str):
        if self.finished:
            return
        self.pitch_cmd = cmd
        self.canvas.itemconfig(self.status, text=f"{label} | Vel: {self.speed:.1f}")

    def bump_speed(self, delta: float, label: str):
        if self.finished:
            return
        self.target_speed = max(0.0, min(18.0, self.target_speed + delta))
        self.canvas.itemconfig(self.status, text=f"{label} | TargetVel: {self.target_speed:.1f}")

    def finish(self, label="FINALIZAR"):
        self.finished = True
        self.running = False
        self.hand_running = False
        self.voice_running = False
        self.canvas.itemconfig(self.center, text="VOO FINALIZADO ✌")
        self.canvas.itemconfig(self.status, text=label)
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    def on_close(self):
        self.finish("Fechando...")
        self.root.destroy()

    # =============================
    # CAMERA / GESTOS
    # =============================
    def _start_hand_thread(self):
        t = threading.Thread(target=self._hand_loop, daemon=True)
        t.start()

    def _open_camera(self):
        for idx in (0, 1, 2):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                print(f"✅ Câmera aberta no índice {idx}")
                return cap, idx
            cap.release()
        return None, None

    def _hand_loop(self):
        try:
            if not os.path.exists(HAND_MODEL):
                print("❌ hand_landmarker.task não encontrado em models/")
                return

            base = mp_python.BaseOptions(model_asset_path=HAND_MODEL)
            options = mp_vision.HandLandmarkerOptions(
                base_options=base,
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=1
            )
            landmarker = mp_vision.HandLandmarker.create_from_options(options)

            cap, cam_idx = self._open_camera()
            if cap is None:
                print("❌ Nenhuma câmera abriu. Verifique permissões do Windows.")
                return

            start_time = time.time()

            while self.hand_running and cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    continue

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                timestamp_ms = int((time.time() - start_time) * 1000)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                gesture = None
                if result.hand_landmarks and len(result.hand_landmarks) > 0:
                    lm = result.hand_landmarks[0]
                    gesture = self.classify_gesture(lm)

                # sem gesto = não muda nada
                if gesture:
                    self.gesture_window.append(gesture)

                cv2.putText(frame, f"Gesture: {gesture or '-'}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 180, 0), 2)
                cv2.imshow("Gestos (Q fecha camera)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            cap.release()
            cv2.destroyAllWindows()

        except Exception as e:
            print("❌ ERRO na thread da câmera:", e)

    def classify_gesture(self, lm):
        def ext(tip, pip):
            return lm[tip].y < lm[pip].y

        thumb = ext(4, 3)
        idx   = ext(8, 6)
        mid   = ext(12, 10)
        ring  = ext(16, 14)
        pink  = ext(20, 18)

        # paz (V) -> finalizar
        if idx and mid and (not ring) and (not pink):
            return "PEACE"

        # mão aberta -> subir
        if sum([thumb, idx, mid, ring, pink]) >= 4:
            return "OPEN"

        # punho -> descer
        if sum([thumb, idx, mid, ring, pink]) <= 1:
            return "FIST"

        # 3 dedos -> acelerar
        if idx and mid and ring and (not thumb) and (not pink):
            return "THREE"

        # 1 dedo -> nivelar
        if idx and (not mid) and (not ring) and (not pink):
            return "ONE"

        return None

    def poll_gestures(self):
        if self.gesture_window and not self.finished:
            now = time.time()
            if (now - self.last_apply_time) >= self.gesture_cooldown:
                counts = Counter(self.gesture_window)
                gesture, qty = counts.most_common(1)[0]

                if qty >= 5:
                    if gesture == "OPEN":
                        self.set_pitch(+1, "✋ SUBIR")
                    elif gesture == "FIST":
                        self.set_pitch(-1, "✊ DESCER")
                    elif gesture == "ONE":
                        self.set_pitch(0, "☝ NIVELAR")
                    elif gesture == "THREE":
                        self.bump_speed(+1.2, "3️⃣ ACELERAR")
                    elif gesture == "PEACE":
                        self.finish("✌ FINALIZAR")

                    self.last_apply_time = now
                    self.gesture_window.clear()

        self.root.after(120, self.poll_gestures)

    # =============================
    # VOZ (Vosk)
    # =============================
    def _find_vosk_model_dir(self):
        # encontra pasta que tenha am/conf/graph (até 2 níveis)
        if not os.path.isdir(VOSK_BASE_DIR):
            return None

        def is_model_dir(p):
            return os.path.isdir(p) and all(os.path.exists(os.path.join(p, x)) for x in ("am", "conf", "graph"))

        # nível 1
        for name in os.listdir(VOSK_BASE_DIR):
            p = os.path.join(VOSK_BASE_DIR, name)
            if is_model_dir(p):
                return p

        # nível 2
        for name in os.listdir(VOSK_BASE_DIR):
            p = os.path.join(VOSK_BASE_DIR, name)
            if not os.path.isdir(p):
                continue
            for sub in os.listdir(p):
                p2 = os.path.join(p, sub)
                if is_model_dir(p2):
                    return p2

        return None

    def _pick_input_device(self):
        devices = sd.query_devices()
        candidates = []
        for i, d in enumerate(devices):
            if d.get("max_input_channels", 0) > 0:
                name = (d.get("name") or "").lower()
                score = 0
                if "micro" in name or "mic" in name:
                    score += 10
                if "realtek" in name:
                    score += 2
                candidates.append((score, i, d))
        if not candidates:
            return None, None
        candidates.sort(reverse=True, key=lambda x: x[0])
        return candidates[0][1], candidates[0][2]

    def _start_voice_thread(self):
        t = threading.Thread(target=self._voice_loop, daemon=True)
        t.start()
        print("🎤 Voz ligada! Fale: subir/descer/nivelar/acelerar/desacelerar/finalizar (ES: subir/bajar/nivelar/rapido/lento/finalizar)")

    def _text_to_command(self, text: str):
        t = text.lower().strip()

        # SUBIR
        if any(w in t for w in ["subir", "sobe", "arriba", "sube"]):
            return "UP"

        # DESCER
        if any(w in t for w in ["descer", "desce", "abajo", "baja"]):
            return "DOWN"

        # NIVELAR
        if any(w in t for w in ["nivelar", "nivel", "reto", "recto", "plano"]):
            return "LEVEL"

        # ACELERAR
        if any(w in t for w in ["acelerar", "acelera", "turbo", "rapido", "rápido", "mas rapido", "más rápido"]):
            return "FASTER"

        # DESACELERAR
        if any(w in t for w in ["desacelerar", "lento", "devagar", "mais lento", "más lento"]):
            return "SLOWER"

        # FINALIZAR
        if any(w in t for w in ["finalizar", "terminar", "sair", "stop", "quit"]):
            return "QUIT"

        return None

    def _voice_loop(self):
        try:
            if not self.vosk_model_dir:
                print("ERRO VOZ: modelo não encontrado.")
                return

            dev_idx, dev_info = self._pick_input_device()
            if dev_idx is None:
                print("ERRO VOZ: nenhum microfone encontrado.")
                return

            sr = int(dev_info.get("default_samplerate", 16000))
            print(f"VOICE device={dev_idx} name={dev_info.get('name')}")
            print("VOICE samplerate =", sr)

            model = Model(self.vosk_model_dir)
            rec = KaldiRecognizer(model, sr)

            def callback(indata, frames, time_info, status):
                if status:
                    return

                data = bytes(indata)

                if rec.AcceptWaveform(data):
                    res = json.loads(rec.Result())
                    text = (res.get("text") or "").strip().lower()
                    if text:
                        cmd = self._text_to_command(text)
                        if cmd:
                            self.voice_queue.put(cmd)
                else:
                    pres = json.loads(rec.PartialResult())
                    p = (pres.get("partial") or "").strip().lower()
                    if p and len(p.split()) <= 2:
                        cmd = self._text_to_command(p)
                        if cmd:
                            self.voice_queue.put(cmd)

            with sd.RawInputStream(
                device=dev_idx,
                samplerate=sr,
                blocksize=8000,
                dtype="int16",
                channels=1,
                callback=callback,
            ):
                while self.voice_running:
                    time.sleep(0.1)

        except Exception as e:
            print("ERRO VOZ:", e)

    def poll_voice(self):
        if self.finished:
            return

        try:
            while True:
                cmd = self.voice_queue.get_nowait()
                now = time.time()

                if self.voice_last_cmd == cmd and (now - self.voice_last_time) < self.voice_cooldown:
                    continue

                if cmd == "UP":
                    self.set_pitch(+1, "🎤 SUBIR")
                elif cmd == "DOWN":
                    self.set_pitch(-1, "🎤 DESCER")
                elif cmd == "LEVEL":
                    self.set_pitch(0, "🎤 NIVELAR")
                elif cmd == "FASTER":
                    self.bump_speed(+1.2, "🎤 ACELERAR")
                elif cmd == "SLOWER":
                    self.bump_speed(-1.2, "🎤 DESACELERAR")
                elif cmd == "QUIT":
                    self.finish("🎤 FINALIZAR")

                self.voice_last_cmd = cmd
                self.voice_last_time = now

        except queue.Empty:
            pass

        self.root.after(150, self.poll_voice)


if __name__ == "__main__":
    root = tk.Tk()
    FlightSim(root)
    root.mainloop()
