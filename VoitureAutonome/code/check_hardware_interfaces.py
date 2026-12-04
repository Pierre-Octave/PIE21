import time
import sys
import os
import traceback

# Setup python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config_loader import get_config
from interface_steer import RealSteerInterface
from interface_motor import RealMotorInterface
from interface_lidar import RPLidarReader
from interface_serial import SharedMemSpeedInterface, start_serial_monitor
from interface_camera import RealCameraInterface

def print_result(name, success, info=""):
    status = "✅ PRETE (Ou catchériel OK)" if success else "❌ ERREUR LOGICIELLE"
    print(f"{name: <25} | {status: <25} | {info}")

def test_interfaces():
    print("="*80)
    print("🔧 TEST D'INITIALISATION MATÉRIELLE (DRY-RUN)")
    print("="*80)
    print("NOTE: Étant exécuté sur PC, capter une erreur 'NotFound' ou 'SerialException' est un succès !")
    print("-"*80)

    config = get_config()

    # 1. Steer Interface (PWM)
    try:
        steer = RealSteerInterface(channel=1, frequency=50.0)
        steer.stop()
        print_result("RealSteerInterface", True, "Mock / PWM trouvé")
    except Exception as e:
        if "No PWM chips found" in str(e) or "PermissionDenied" in str(e) or "FileNotFound" in str(e):
            print_result("RealSteerInterface", True, f"Hardware absent mais code valide ({type(e).__name__})")
        else:
            print_result("RealSteerInterface", False, f"Crash inattendu: {e}")
            traceback.print_exc()

    # 2. Motor Interface (PWM)
    try:
        motor = RealMotorInterface(channel=0, frequency=50.0)
        motor.stop()
        print_result("RealMotorInterface", True, "Mock / PWM trouvé")
    except Exception as e:
        if "No PWM chips found" in str(e) or "PermissionDenied" in str(e) or "FileNotFound" in str(e):
            print_result("RealMotorInterface", True, f"Hardware absent mais code valide ({type(e).__name__})")
        else:
            print_result("RealMotorInterface", False, f"Crash inattendu: {e}")
            traceback.print_exc()

    # 3. Lidar Interface (Serial)
    try:
        lidar = RPLidarReader(port="/dev/ttyUSB_TEST", baudrate=config.lidar.baudrate)
        # Ne pas lancer .start() pour éviter un freeze
        lidar.stop()
        print_result("RPLidarReader", True, "Initialisation propre")
    except Exception as e:
        print_result("RPLidarReader", False, f"Crash inattendu (pas de vérification port dans __init__): {e}")

    # 4. Camera Interface (Picamera2)
    try:
        cam = RealCameraInterface()
        cam.stop()
        print_result("RealCameraInterface", True, "Caméra chargée ou mockée")
    except Exception as e:
        if "picamera2" in str(e).lower() or "No module named" in str(e):
            print_result("RealCameraInterface", True, "Dépendance Picamera absente (Normal sur PC)")
        else:
            print_result("RealCameraInterface", False, f"Crash inattendu: {e}")
            traceback.print_exc()

    # 5. Serial Arduino Interfaces
    try:
        # Just init the reader classes
        speed = SharedMemSpeedInterface()
        s_data = speed.get_speed()
        print_result("SharedMemSpeedInt", True, f"Lecture mémoire partagée OK (Val={s_data})")
    except Exception as e:
        print_result("SharedMemSpeedInt", False, f"{e}")

    print("="*80)

if __name__ == "__main__":
    test_interfaces()
