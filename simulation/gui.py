"""
KICKGUARD-AI offline blind-event GUI.

This is an abstract software demonstration. It uses the repository's existing
synthetic signal generator and a locally trained model. The hidden event flag
is kept outside the feature frame passed to the classifier.

It is not a chainsaw simulator, kickback detector, injury predictor, or safety
controller. No real machinery or safety hardware is connected.
"""

from __future__ import annotations

import random
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ML_DIR = ROOT / "machine-learning"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from simulation.feature_extractor import extract_window_features
from simulation.sensor_generator import generate_window

MODEL_PATH = ML_DIR / "models" / "random_forest.joblib"
CLASS_NAMES = {0: "normal", 1: "vibration", 2: "anomalous"}
BACKGROUND = "#101820"
PANEL = "#17232e"
MUTED = "#91a4b7"
TEXT = "#edf4fa"
ACCENT = "#42d6b3"
WARNING = "#f4b860"
DANGER = "#ff6b75"


class KickguardDemo:
    """Tkinter dashboard for an offline, abstract blind-event trial."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("KICKGUARD-AI | Offline Blind-Event Simulator")
        self.root.geometry("1120x760")
        self.root.minsize(900, 650)
        self.root.configure(bg=BACKGROUND)

        self.model = None
        self.feature_columns: list[str] = []
        self.label_names: dict[int, str] = CLASS_NAMES.copy()
        self.trial_count = 0
        self.animation_step = 0
        self.animation_running = False
        self.last_hidden_event: bool | None = None

        self._load_model()
        self._build_ui()
        self._animate()

    def _load_model(self) -> None:
        if not MODEL_PATH.is_file():
            return
        try:
            bundle = joblib.load(MODEL_PATH)
            self.model = bundle["model"]
            self.feature_columns = list(bundle["feature_columns"])
            self.label_names = {
                int(key): str(value)
                for key, value in bundle.get("label_names", CLASS_NAMES).items()
            }
        except (OSError, KeyError, TypeError, ValueError) as exc:
            self.model_error = str(exc)
            self.model = None

    def _panel(self, parent: tk.Widget, **kwargs) -> tk.Frame:
        return tk.Frame(parent, bg=PANEL, highlightthickness=1,
                        highlightbackground="#263746", **kwargs)

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg=BACKGROUND)
        header.pack(fill="x", padx=24, pady=(18, 12))
        tk.Label(header, text="KICKGUARD-AI", bg=BACKGROUND, fg=TEXT,
                 font=("Segoe UI", 22, "bold")).pack(side="left")
        tk.Label(header, text="OFFLINE BLIND-EVENT SIMULATOR",
                 bg=BACKGROUND, fg=ACCENT,
                 font=("Segoe UI", 10, "bold")).pack(side="left", padx=18, pady=(8, 0))
        tk.Label(header, text="SYNTHETIC ONLY", bg="#263d45", fg=ACCENT,
                 font=("Segoe UI", 9, "bold"), padx=12, pady=6).pack(side="right")

        warning = tk.Label(
            self.root,
            text=("RESEARCH DEMO — abstract animation and synthetic signals only. "
                  "Not a chainsaw simulator, injury predictor, or safety system."),
            bg="#3b2d1d", fg="#ffd79b", font=("Segoe UI", 9, "bold"),
            padx=12, pady=9, anchor="w"
        )
        warning.pack(fill="x", padx=24, pady=(0, 14))

        body = tk.Frame(self.root, bg=BACKGROUND)
        body.pack(fill="both", expand=True, padx=24, pady=(0, 14))
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.rowconfigure(0, weight=1)

        left = self._panel(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        right = self._panel(body)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))

        tk.Label(left, text="SIMULATION STAGE", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=18, pady=(16, 8))
        self.scene = tk.Canvas(left, height=300, bg="#0d1720",
                               highlightthickness=0)
        self.scene.pack(fill="both", expand=True, padx=16, pady=(0, 12))
        self._draw_scene()

        controls = tk.Frame(left, bg=PANEL)
        controls.pack(fill="x", padx=16, pady=(0, 16))
        self.normal_button = tk.Button(
            controls, text="RUN PASS TRIAL", command=self.run_pass_trial,
            bg="#1c725e", fg="white", activebackground="#258a71",
            activeforeground="white", relief="flat", padx=14, pady=12,
            font=("Segoe UI", 10, "bold"), cursor="hand2"
        )
        self.normal_button.pack(side="left", fill="x", expand=True, padx=(0, 6))
        self.event_button = tk.Button(
            controls, text="INJECT HIDDEN EVENT", command=self.run_hidden_event,
            bg="#8c3c46", fg="white", activebackground="#a94b56",
            activeforeground="white", relief="flat", padx=14, pady=12,
            font=("Segoe UI", 10, "bold"), cursor="hand2"
        )
        self.event_button.pack(side="left", fill="x", expand=True, padx=(6, 0))

        tk.Label(right, text="BLIND-TEST TELEMETRY", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=18, pady=(16, 12))
        self.ai_value = self._metric(right, "AI PREDICTION", "WAITING")
        self.event_value = self._metric(right, "HIDDEN EVENT FLAG", "SEALED")
        self.outcome_value = self._metric(right, "EVALUATOR OUTCOME", "—")
        self.brake_value = self._metric(right, "SIMULATED BRAKE STATE", "IDLE")
        self.power_value = self._metric(right, "SIMULATED POWER STATE", "ON")
        self.score_value = self._metric(right, "TRIALS COMPLETED", "0")

        tk.Label(right, text="EVENT FLAG IS NOT AN AI INPUT",
                 bg=PANEL, fg=WARNING, font=("Segoe UI", 9, "bold")).pack(
                     anchor="w", padx=18, pady=(12, 4))
        tk.Label(
            right,
            text=("The event generator keeps its ground-truth flag separate. "
                  "Only the six-channel synthetic window features are passed "
                  "to the classifier. The evaluator reveals the outcome after "
                  "the prediction."),
            bg=PANEL, fg=MUTED, justify="left", wraplength=330,
            font=("Segoe UI", 9)
        ).pack(fill="x", padx=18, pady=(0, 14))

        footer = tk.Frame(self.root, bg=BACKGROUND)
        footer.pack(fill="x", padx=24, pady=(0, 18))
        self.status = tk.Label(footer, text=self._model_status(), bg=BACKGROUND,
                               fg=MUTED, font=("Segoe UI", 9), anchor="w")
        self.status.pack(fill="x")
        tk.Button(footer, text="RESET DISPLAY", command=self.reset_display,
                  bg="#263746", fg=TEXT, activebackground="#344b5e",
                  activeforeground=TEXT, relief="flat", padx=12, pady=7,
                  font=("Segoe UI", 9, "bold")).pack(anchor="e", pady=(8, 0))

    def _metric(self, parent: tk.Widget, label: str, initial: str) -> tk.Label:
        card = tk.Frame(parent, bg="#101a23", padx=12, pady=9)
        card.pack(fill="x", padx=16, pady=4)
        tk.Label(card, text=label, bg="#101a23", fg=MUTED,
                 font=("Segoe UI", 8, "bold")).pack(anchor="w")
        value = tk.Label(card, text=initial, bg="#101a23", fg=TEXT,
                         font=("Segoe UI", 14, "bold"))
        value.pack(anchor="w", pady=(3, 0))
        return value

    def _model_status(self) -> str:
        if self.model is None:
            return ("MODEL NOT LOADED — run the feature extractor and trainer first: "
                    "python simulation/feature_extractor.py && python machine-learning/train.py")
        return f"MODEL LOADED: {MODEL_PATH.relative_to(ROOT)}  |  {len(self.feature_columns)} input features"

    def _draw_scene(self) -> None:
        c = self.scene
        c.delete("all")
        width = max(c.winfo_width(), 600)
        height = max(c.winfo_height(), 280)
        ground = height - 38
        c.create_rectangle(0, ground, width, height, fill="#1b302c", outline="")
        # Stylised tree illustration; intentionally no cutting mechanism or blade.
        tx = int(width * 0.73)
        c.create_rectangle(tx - 7, ground - 95, tx + 7, ground,
                           fill="#9b704b", outline="")
        c.create_oval(tx - 52, ground - 175, tx + 52, ground - 78,
                      fill="#287b5b", outline="#42a77a", width=2)
        c.create_oval(tx - 36, ground - 205, tx + 36, ground - 115,
                      fill="#319269", outline="")
        c.create_text(tx, ground + 16, text="TREE MODEL", fill="#9ab4a7",
                      font=("Segoe UI", 8, "bold"))
        # A soft scanning band gives the tree a visible animation cue; it is
        # purely decorative and does not depict a blade or cutting mechanism.
        scan_y = ground - 92 + (self.animation_step % 48)
        c.create_line(tx - 30, scan_y, tx + 30, scan_y,
                      fill="#63d9bd", width=3, stipple="gray50")
        # Abstract sensor unit, drawn as a rounded block and signal indicator.
        x = int(width * 0.24) + (self.animation_step % 70)
        y = ground - 65
        c.create_rectangle(x - 45, y - 25, x + 45, y + 25,
                           fill="#344b5e", outline=ACCENT, width=2)
        c.create_oval(x - 8, y - 8, x + 8, y + 8, fill=ACCENT, outline="")
        c.create_text(x, y + 42, text="SENSOR UNIT", fill="#9ab4c7",
                      font=("Segoe UI", 8, "bold"))
        # Animated signal trace.
        points = []
        for index in range(13):
            px = 24 + index * 12
            py = 42 + (13 if (index + self.animation_step // 3) % 2 else -13)
            points.extend((px, py))
        c.create_line(*points, fill=ACCENT, width=2, smooth=True)
        c.create_text(24, 18, text="LIVE SYNTHETIC SIGNAL",
                      fill=MUTED, anchor="w", font=("Segoe UI", 8, "bold"))
        c.create_text(width - 22, 18, text="ANIMATED CONCEPT",
                      fill=MUTED, anchor="e", font=("Segoe UI", 8, "bold"))

    def _animate(self) -> None:
        self.animation_step = (self.animation_step + 1) % 140
        self._draw_scene()
        self.root.after(70, self._animate)

    def _run_trial(self, hidden_event: bool) -> None:
        if self.model is None:
            messagebox.showerror(
                "Model unavailable",
                "The trained model was not found or could not be loaded.\n\n"
                "Run:\npython simulation/feature_extractor.py\n"
                "python machine-learning/train.py"
            )
            return

        try:
            # Ground truth is kept in this GUI/evaluator scope only.
            hidden_label = 2 if hidden_event else random.choice([0, 1])
            seed = random.randint(1, 2_000_000_000)
            raw_window = generate_window(hidden_label, self.trial_count, 
                                         np.random.default_rng(seed))
            feature_row = extract_window_features(raw_window)
            # Do not include window_id, label, class_name, or hidden_event.
            model_input = pd.DataFrame(
                [{name: feature_row[name] for name in self.feature_columns}],
                columns=self.feature_columns
            )
            prediction = int(self.model.predict(model_input)[0])
            prediction_name = self.label_names.get(prediction, str(prediction))

            self.trial_count += 1
            self.last_hidden_event = hidden_event
            self.ai_value.config(text=prediction_name.upper(),
                                 fg=WARNING if prediction == 2 else ACCENT)
            self.event_value.config(text="REVEALED AFTER PREDICTION",
                                    fg=WARNING)
            # The AI prediction, hidden ground truth, simulated response, and
            # evaluator outcome are deliberately separate values. This rule
            # is a toy software scenario, not a physical safety model.
            event_detected = prediction == 2
            simulated_response = hidden_event and event_detected
            self.brake_value.config(
                text="SIMULATED: APPLIED" if simulated_response else "IDLE",
                fg=WARNING if simulated_response else TEXT
            )
            self.power_value.config(
                text="SIMULATED: CUT" if simulated_response else "ON",
                fg=WARNING if simulated_response else TEXT
            )
            if not hidden_event:
                self.outcome_value.config(text="PASS (NO EVENT)", fg=ACCENT)
            elif event_detected:
                self.outcome_value.config(text="PASS (SIMULATED RESPONSE)", fg=ACCENT)
            else:
                self.outcome_value.config(text="INJURY (SIMULATED MISS)", fg=DANGER)
            self.score_value.config(text=str(self.trial_count))
            self.status.config(
                text=(f"Trial {self.trial_count}: AI={prediction_name}; "
                      f"ground truth={'event present' if hidden_event else 'no event'}; "
                      f"simulated response={'activated' if simulated_response else 'not activated'}; "
                      "toy evaluator rule; synthetic-only result.")
            )
        except (KeyError, ValueError, RuntimeError, TypeError) as exc:
            messagebox.showerror("Trial failed", str(exc))

    def run_pass_trial(self) -> None:
        self._run_trial(hidden_event=False)

    def run_hidden_event(self) -> None:
        self._run_trial(hidden_event=True)

    def reset_display(self) -> None:
        self.ai_value.config(text="WAITING", fg=TEXT)
        self.event_value.config(text="SEALED", fg=TEXT)
        self.outcome_value.config(text="—", fg=TEXT)
        self.brake_value.config(text="IDLE", fg=TEXT)
        self.power_value.config(text="ON", fg=TEXT)
        self.status.config(text=self._model_status())


def main() -> None:
    root = tk.Tk()
    KickguardDemo(root)
    root.mainloop()


if __name__ == "__main__":
    main()
