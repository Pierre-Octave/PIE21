#!/usr/bin/env python3
import argparse
import json
import os
import sys
import tkinter as tk
from dataclasses import dataclass
from typing import Any, Dict

# ------------------------------
# Classes de calibration et PWM
# ------------------------------
@dataclass
class PropulsionCalibration:
    direction_prop: int = 1
    pwm_stop_prop: float = 7.5
    point_mort_prop: float = 0.56          # Valeur par défaut alignée sur test_pwm_propulsion.py
    delta_pwm_max_prop: float = 1.0
    vitesse_max_m_s_hard: float = 8.0
    vitesse_max_m_s_soft: float = 2.0


class PropulsionPWMBackend:
    def __init__(self, channel: int, hz: float, neutral_dc: float):
        self.channel = channel
        self.hz = hz
        self.neutral_dc = neutral_dc
        self.backend_name = "unknown"
        self._pwm = None
        self._set_dc = None
        self._stop_backend = None
        self._init_backend()
        self.set_duty_cycle(self.neutral_dc)

    def _init_backend(self):
        try:
            from rpi_hardware_pwm import HardwarePWM
            self.backend_name = "rpi_hardware_pwm"
            self._pwm = HardwarePWM(pwm_channel=self.channel, hz=int(self.hz))
            self._pwm.start(self.neutral_dc)
            self._set_dc = self._pwm.change_duty_cycle
            def _stop():
                try:
                    self._pwm.change_duty_cycle(self.neutral_dc)
                finally:
                    self._pwm.stop()
            self._stop_backend = _stop
            return
        except Exception:
            pass

        try:
            from raspberry_pwm import PWM
            self.backend_name = "sysfs_pwm"
            self._pwm = PWM(channel=self.channel, frequency=self.hz)
            self._pwm.start(self.neutral_dc)
            self._set_dc = self._pwm.set_duty_cycle
            def _stop():
                try:
                    self._pwm.set_duty_cycle(self.neutral_dc)
                finally:
                    self._pwm.stop()
            self._stop_backend = _stop
            return
        except Exception as e:
            raise RuntimeError(f"Impossible d'initialiser le PWM. Erreur: {e}")

    def set_duty_cycle(self, dc_percent: float):
        if self._set_dc is None:
            raise RuntimeError("PWM backend not initialized")
        dc_percent = float(max(0.0, min(100.0, dc_percent)))
        self._set_dc(dc_percent)

    def stop(self):
        if self._stop_backend is not None:
            self._stop_backend()

    def update_neutral_dc(self, neutral_dc: float, apply_now: bool = False):
        self.neutral_dc = float(neutral_dc)
        if apply_now:
            self.set_duty_cycle(self.neutral_dc)


class PropulsionController:
    def __init__(self, pwm: PropulsionPWMBackend, calib: PropulsionCalibration):
        self.pwm = pwm
        self.calib = calib
        self._last_command_m_s: float = 0.0

    def _clamp_speed(self, vitesse_m_s: float) -> float:
        if vitesse_m_s > self.calib.vitesse_max_m_s_soft:
            vitesse_m_s = self.calib.vitesse_max_m_s_soft
        if vitesse_m_s < -self.calib.vitesse_max_m_s_hard:
            vitesse_m_s = -self.calib.vitesse_max_m_s_hard
        return float(vitesse_m_s)

    def speed_to_duty_cycle(self, vitesse_m_s: float) -> float:
        v = self._clamp_speed(vitesse_m_s)
        if abs(v) < 1e-9:
            return self.calib.pwm_stop_prop

        # Normalisation de la vitesse par rapport à la vitesse max hard
        vitesse = v * (self.calib.delta_pwm_max_prop) / self.calib.vitesse_max_m_s_hard
        if v > 0:
            return self.calib.pwm_stop_prop + self.calib.direction_prop * (
                self.calib.point_mort_prop + vitesse
            )
        # Pour v < 0, la formule est symétrique avec prise en compte du point mort
        return self.calib.pwm_stop_prop - self.calib.direction_prop * (
            self.calib.point_mort_prop - vitesse
        )

    def set_speed_m_s(self, vitesse_m_s: float):
        v = self._clamp_speed(vitesse_m_s)
        dc = self.speed_to_duty_cycle(v)
        self.pwm.set_duty_cycle(dc)
        self._last_command_m_s = v
        return dc

    @property
    def last_command_m_s(self) -> float:
        return self._last_command_m_s


# ------------------------------
# Application principale avec séquence de marche arrière et point mort configurable
# ------------------------------
class MotorRealtimeApp:
    def __init__(self, config_path: str, tick_ms: int = 50):
        self.config_path = config_path
        self.tick_ms = tick_ms
        self.last_mtime = 0

        # Paramètres de séquence reverse (inspirés de test_pwm_propulsion.py)
        self.reverse_pulse_s = 0.20      # durée de l'impulsion à fond (200 ms)
        self.neutral_pause_s = 0.20      # pause au neutre après l'impulsion
        self.eps_zero = 0.02             # seuil de détection du passage par zéro
        self._sequence_active = False    # True si une séquence est en cours

        # Chargement initial
        self.config_data = self._load_config()
        motor_cfg = self.config_data.get("MOTOR", {})
        self._update_calib_from_motor(motor_cfg)

        # Initialisation PWM
        try:
            self.pwm = PropulsionPWMBackend(
                channel=motor_cfg.get("channel", 0),
                hz=motor_cfg.get("frequency", 50.0),
                neutral_dc=self.calib.pwm_stop_prop
            )
        except Exception as e:
            print(f"Erreur initialisation PWM: {e}", file=sys.stderr)
            sys.exit(1)

        self.controller = PropulsionController(pwm=self.pwm, calib=self.calib)

        # Interface Tkinter
        self.root = tk.Tk()
        self.root.title("Test moteur en temps réel")

        self.target_speed = tk.DoubleVar(value=0.0)

        frm = tk.Frame(self.root, padx=12, pady=12)
        frm.pack(fill="both", expand=True)

        tk.Label(frm, text="Contrôle moteur avec paramètres dynamiques", font=("Arial", 12, "bold")).pack(anchor="w")
        tk.Label(frm, text="Les paramètres sont mis à jour depuis le fichier JSON.", fg="gray").pack(anchor="w", pady=(0,10))

        self.slider = tk.Scale(
            frm,
            from_=-self.calib.vitesse_max_m_s_soft,
            to=self.calib.vitesse_max_m_s_soft,
            resolution=0.05,
            orient="horizontal",
            length=520,
            variable=self.target_speed,
            label="Vitesse cible (m/s)"
        )
        self.slider.pack(anchor="w", fill="x")

        self.info_label = tk.Label(frm, text="", justify="left")
        self.info_label.pack(anchor="w", pady=(10,0))

        btn_row = tk.Frame(frm)
        btn_row.pack(anchor="w", pady=(10,0))
        tk.Button(btn_row, text="STOP", command=self._on_stop).pack(side="left")
        tk.Button(btn_row, text="Quitter", command=self._on_close).pack(side="left", padx=(8,0))

        self.status = tk.Label(frm, text="Prêt", justify="left")
        self.status.pack(anchor="w", pady=(10,0))

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Lancer la surveillance
        self.root.after(500, self._check_config)
        self.root.after(self.tick_ms, self._tick)

    def _load_config(self) -> Dict[str, Any]:
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Erreur lecture config: {e}", file=sys.stderr)
            return {}

    def _update_calib_from_motor(self, motor_cfg: Dict[str, Any]):
        dc_min = motor_cfg.get("dc_min", 5.0)
        dc_max = motor_cfg.get("dc_max", 10.0)
        neutral = motor_cfg.get("neutral_dc", 7.5)
        # Lecture du point mort depuis la config (valeur par défaut 0.56)
        point_mort = motor_cfg.get("point_mort_prop", 0.56)   # <-- AJOUT
        half_range = (dc_max - dc_min) / 2.0
        # Le delta max est la plage utile après retrait du point mort
        delta_max = half_range - point_mort
        if delta_max < 0.01:
            delta_max = 0.01

        self.calib = PropulsionCalibration(
            pwm_stop_prop=neutral,
            point_mort_prop=point_mort,
            delta_pwm_max_prop=delta_max,
            vitesse_max_m_s_hard=motor_cfg.get("vitesse_max_m_s_hard", 8.0),
            vitesse_max_m_s_soft=motor_cfg.get("vitesse_max_m_s_soft", 2.0)
        )

        # Paramètres de séquence optionnels
        self.reverse_pulse_s = motor_cfg.get("reverse_pulse_s", self.reverse_pulse_s)
        self.neutral_pause_s = motor_cfg.get("neutral_pause_s", self.neutral_pause_s)
        self.eps_zero = motor_cfg.get("eps_zero", self.eps_zero)

    def _check_config(self):
        try:
            mtime = os.path.getmtime(self.config_path)
            if mtime != self.last_mtime:
                self.last_mtime = mtime
                new_config = self._load_config()
                motor = new_config.get("MOTOR", {})
                self._update_calib_from_motor(motor)

                # Mettre à jour le contrôleur
                self.controller.calib = self.calib
                self.pwm.update_neutral_dc(self.calib.pwm_stop_prop, apply_now=False)

                # Mettre à jour l'affichage (point mort maintenant visible)
                self.info_label.configure(
                    text=f"dc_min={motor.get('dc_min',5.0):.2f}, dc_max={motor.get('dc_max',10.0):.2f}\n"
                         f"neutral={self.calib.pwm_stop_prop:.2f}, point_mort={self.calib.point_mort_prop:.2f}\n"
                         f"delta_max={self.calib.delta_pwm_max_prop:.2f}"
                )
                self.status.configure(text="Configuration mise à jour")
        except Exception as e:
            self.status.configure(text=f"Erreur vérification: {e}")

        self.root.after(500, self._check_config)

    def _on_stop(self):
        self.target_speed.set(0.0)
        self._sequence_active = False   # interrompt toute séquence en cours

    def _on_close(self):
        try:
            self.controller.set_speed_m_s(0.0)
        finally:
            self.pwm.stop()
            self.root.destroy()

    # ------------------------------
    # Séquence de marche arrière (identique à recule() du script de référence)
    # ------------------------------
    def _reverse_engage_sequence(self, final_target_negative: float):
        """Exécute la séquence : impulsion à fond négatif → neutre → vitesse demandée."""
        self._sequence_active = True

        def step1():
            # Impulsion à la vitesse maximale négative (hard)
            dc = self.controller.set_speed_m_s(-self.calib.vitesse_max_m_s_hard)
            self.status.configure(
                text=f"Reverse pulse: {self.controller.last_command_m_s:.2f} m/s, Duty: {dc:.2f}%"
            )
            self.root.after(int(self.reverse_pulse_s * 1000), step2)

        def step2():
            # Retour au neutre
            dc = self.controller.set_speed_m_s(0.0)
            self.status.configure(
                text=f"Neutral pause: {self.controller.last_command_m_s:.2f} m/s, Duty: {dc:.2f}%"
            )
            self.root.after(int(self.neutral_pause_s * 1000), step3)

        def step3():
            # Envoi de la vitesse négative demandée
            dc = self.controller.set_speed_m_s(final_target_negative)
            self.status.configure(
                text=f"Reverse speed: {self.controller.last_command_m_s:.2f} m/s, Duty: {dc:.2f}%"
            )
            self._sequence_active = False

        step1()

    # ------------------------------
    # Tick modifié avec détection du passage en négatif
    # ------------------------------
    def _tick(self):
        target = self.target_speed.get()
        # Zone morte autour de zéro pour éviter les micro-variations
        if abs(target) < self.eps_zero:
            target = 0.0

        last = self.controller.last_command_m_s

        if not self._sequence_active:
            # Détection du premier passage en négatif
            if target < -self.eps_zero and last >= -self.eps_zero:
                self._reverse_engage_sequence(target)
            else:
                try:
                    dc = self.controller.set_speed_m_s(target)
                    self.status.configure(
                        text=f"Vitesse commandée: {self.controller.last_command_m_s:.2f} m/s, Duty cycle: {dc:.2f}%"
                    )
                except Exception as e:
                    self.status.configure(text=f"Erreur: {e}")
        # Si une séquence est active, on ne fait rien (les after gèrent les étapes)

        self.root.after(self.tick_ms, self._tick)

    def run(self):
        self.root.mainloop()


def main(argv):
    parser = argparse.ArgumentParser(description="Test moteur avec mise à jour en direct des paramètres.")
    parser.add_argument("--config", type=str, default="new-config.json",
                        help="Chemin vers le fichier de configuration")
    args = parser.parse_args(argv)

    if not os.path.exists(args.config):
        print(f"Fichier introuvable : {args.config}", file=sys.stderr)
        return 1

    app = MotorRealtimeApp(config_path=args.config)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))