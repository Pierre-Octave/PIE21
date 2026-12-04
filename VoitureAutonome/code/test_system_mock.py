import sys
import os
import time
import numpy as np
import traceback

# Configurer le chemin pour s'assurer que les imports fonctionnent
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config_loader import get_config
from algorithm.interfaces import (
    LiDarInterface, CameraInterface, SpeedInterface, 
    UltrasonicInterface, BatteryInterface, SteerInterface, 
    MotorInterface, ConsoleInterface
)
from algorithm.voiture_algorithm import VoitureAlgorithm
from algorithm.control_camera import DetectionStatus

# ==========================================
# TEST MOCKS WITH DATA INJECTION CAPABILITIES
# ==========================================

class TestLidar(LiDarInterface):
    def __init__(self):
        self.data = np.ones(360) * 2.0  # By default, clear 2 meters everywhere
    def get_lidar_data(self):
        return self.data
    def set_obstacle(self, angle, distance):
        self.data[int(angle) % 360] = distance
    def clear(self):
        self.data = np.ones(360) * 2.0
    def stop(self): pass

class TestUltrasonic(UltrasonicInterface):
    def __init__(self):
        self.distance = 50.0  # Safe distance
    def get_ultrasonic_data(self):
        return self.distance

class TestSpeed(SpeedInterface):
    def __init__(self):
        self.speed = 1.0  # Moving
    def get_speed(self):
        return self.speed

class TestBattery(BatteryInterface):
    def get_battery_voltage(self):
        return 7.4

# Mocking Camera specifically to return colors easily since 
# VoitureAlgorithm expects raw frames and calls extract_info.
# To safely bypass extract_info without touching the original code,
# we can just mock cv2.cvtColor in our test if we really wanted to, 
# BUT the easiest way is to mock extract_info in the algorithm!
import algorithm.voiture_algorithm as va
import algorithm.control_camera as cc

class TestCamera(CameraInterface):
    def get_resolution(self): return (640, 480)
    def get_camera_frame(self): return np.zeros((480, 640, 3), dtype=np.uint8)
    def stop(self): pass
    def cleanup(self): pass

class TestSteer(SteerInterface):
    def __init__(self):
        self.angle = 0
    def set_steering_angle(self, angle):
        self.angle = angle
    def stop(self): pass

class TestMotor(MotorInterface):
    def __init__(self):
        self.speed = 0
        self.history = []
    def set_speed(self, speed):
        self.speed = speed
        self.history.append(speed)
    def get_speed(self):
        return self.speed
    def stop(self): pass

class TestConsole(ConsoleInterface):
    def print_to_console(self, message):
        # We print purely for verifying algorithm decision
        print(f"    [ALGO] {message}")


# ==========================================
# TEST RUNNER
# ==========================================

def run_tests():
    print("=" * 60)
    print("🚗 VOITURE AUTONOME - TEST MOCK A to Z")
    print("=" * 60)

    config = get_config()

    lidar = TestLidar()
    ultrasonic = TestUltrasonic()
    speed = TestSpeed()
    battery = TestBattery()
    camera = TestCamera()
    steer = TestSteer()
    motor = TestMotor()
    console = TestConsole()

    # Override extract_info statically for testing purposes
    original_extract_info = va.extract_info
    
    # Defaults for extraction mock
    mock_detection = DetectionStatus.NONE
    mock_r, mock_g = 0.0, 0.0

    def mock_extract_info(frame, w, h):
        return (0, 0, mock_r, mock_g, mock_detection, None)
    
    va.extract_info = mock_extract_info

    try:
        # Initialize Algo
        print("\n[+] Initialisation de l'algorithme...")
        algo = VoitureAlgorithm(lidar, ultrasonic, speed, battery, camera, steer, motor, console)
        print("    -> OK")

        # ---------------------------------------------
        # SCENARIO 1 : Conduite Normale (Chemin libre)
        # ---------------------------------------------
        print("\n[+] SCÉNARIO 1 : Conduite Ligne Droite")
        lidar.clear()  # No obstacles 
        lidar.set_obstacle(90, 0.5) # Wall far right
        lidar.set_obstacle(270, 0.5) # Wall far left
        
        algo.run_step()
        
        if steer.angle > -10.0 and steer.angle < 10.0 and motor.speed > 0:
            print(f"    -> REUSSITE: La voiture va tout droit (Angle: {steer.angle:.1f}, Vitesse: {motor.speed:.1f})")
        else:
            print(f"    -> ECHEC: Comportement anormal (Angle {steer.angle}, Vitesse {motor.speed})")

        # ---------------------------------------------
        # SCENARIO 2 : Obstacle à Droite
        # ---------------------------------------------
        print("\n[+] SCÉNARIO 2 : Obstacle à Droite")
        lidar.clear()
        for i in range(300, 360):
            lidar.set_obstacle(i, 0.2) # Very close obstacle on the right-front
            
        algo.run_step()
        if steer.angle > 10:
            print(f"    -> REUSSITE: Évitement vers la Gauche (Angle Positif: {steer.angle:.1f})")
        else:
            print(f"    -> ECHEC: N'esquive pas l'obstacle (Angle: {steer.angle:.1f})")

        # ---------------------------------------------
        # SCENARIO 3 : Mur Trop Proche en Face
        # ---------------------------------------------
        print("\n[+] SCÉNARIO 3 : Mur Très Proche Face à la Voiture (Moins de 5cm)")
        lidar.clear()
        for i in range(355, 360): lidar.set_obstacle(i, 0.04) # 4 cm
        for i in range(0, 5): lidar.set_obstacle(i, 0.04)  # 4 cm
        
        # Le code de recul ("voltando") devrait être déclenché.
        motor.history.clear()
        # Mock ultrasonic reading so it breaks out of the loop
        ultrasonic.distance = 10.0 # close enough to trigger break
        
        algo.run_step()
        # In voltando, it sets speed to -1.2, waits, then sets back to 0.7
        if -1.2 in motor.history:
            print(f"    -> REUSSITE: La détection de mur frontale a déclenché le recul.")
        else:
            print(f"    -> ECHEC: Le recul n'a pas eu lieu.")

        # ---------------------------------------------
        # SCENARIO 4 : Détection Collision Matérielle (Roues bloquées)
        # ---------------------------------------------
        print("\n[+] SCÉNARIO 4 : Roues bloquées (Moteur actif, encodeur à 0)")
        lidar.clear()
        motor.set_speed(1.0)  # L'algorithme a demandé au moteur de tourner
        speed.speed = 0.00    # Les roues encodeuses renvoient 0 (blocage physique)
        alg_start = time.time()
        
        # Le trigger demande 0.5s d'effondrement
        algo._wheel_stopped_start_time = alg_start - 0.6 
        algo._collision_detected = False
        
        motor.history.clear()
        algo.run_step()
        
        if -1.2 in motor.history or -1.5 in motor.history:
            print("    -> REUSSITE: Le blocage de roue a été identifié et a déclenché le dégagement !")
        else:
            print("    -> ECHEC: La collision matérielle silencieuse (encodeur) n'a pas été captée.")

        # ---------------------------------------------
        # SCENARIO 5 : Vision Couleur - Rouge et Vert (Demi-tour U-Turn)
        # ---------------------------------------------
        print("\n[+] SCÉNARIO 5 : Détection Caméra d'une intersection Colorée (WALLS_ON_WRONG_SIDE)")
        mock_detection = DetectionStatus.WALLS_ON_WRONG_SIDE
        mock_g = 0.20
        mock_r = 0.20
        
        speed.speed = 1.0 # Back to normal rolling
        motor.history.clear()
        
        algo.run_step()
        # WALLS_ON_WRONG_SIDE triggers demi_tour -> True -> reversing_direction()
        if -2.0 in motor.history:
            print(f"    -> REUSSITE: Le U-Turn (braquage inverse) s'est exécuté car la caméra a vu du Vert à Gauche et Rouge à Droite.")
        else:
            print("    -> ECHEC: Le U-Turn n'a pas été lancé.")

        # ---------------------------------------------
        # CONCLUSION
        # ---------------------------------------------
        print("\n" + "=" * 60)
        print("✅ TOUS LES SCÉNARIOS ONT ÉTÉ TRAITÉS ET SIMULÉS DE (A à Z).")
        print("=" * 60)

    except Exception as e:
        print(f"\n[!] ERREUR CRITIQUE PENDANT LES TESTS : {e}")
        traceback.print_exc()
    finally:
        # Restore mock
        va.extract_info = original_extract_info

if __name__ == "__main__":
    run_tests()
