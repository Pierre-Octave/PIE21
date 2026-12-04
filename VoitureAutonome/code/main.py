import os
import sys

# ALWAYS force matplotlib to use TkAgg if we want a GUI. 
# This prevents fatal Qt thread collisions between OpenCV's Qt package and Matplotlib's Qt backend.
if not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["MPLBACKEND"] = "Agg"
else:
    os.environ["MPLBACKEND"] = "TkAgg"

import time
import numpy as np
import logging

# We do not use the 'code.' prefix here because this file is typically executed from within the 'code/' directory.
from config_loader import get_config
from visualization_manager import VisualizationManager

from interface_serial import SharedMemBatteryInterface, SharedMemUltrasonicInterface, SharedMemSpeedInterface, start_serial_monitor
from interface_lidar import RPLidarReader
from interface_motor import RealMotorInterface
from interface_steer import RealSteerInterface
from interface_camera import RealCameraInterface
from interface_console import ColorConsoleInterface

from algorithm.voiture_logger import CentralLogger
from algorithm.voiture_algorithm import VoitureAlgorithm
from algorithm.interfaces import MockLiDarInterface
 

logger_instance = CentralLogger(sensor_name="main")
logger = logger_instance.get_logger()

def main(config_path="new-config.json", is_simulation=False, show_gui=True):
    try:
        config = get_config(config_path)

        # 1. Dynamically manage the simulation state for all hardware
        if is_simulation:
            logger.info("Initializing Mock hardware for simulation...")
            from algorithm.interfaces import MockLiDarInterface, MockSteerInterface, MockMotorInterface, MockCameraInterface
            I_Lidar = MockLiDarInterface()
            I_Steer = MockSteerInterface()
            I_Motor = MockMotorInterface()
            I_Camera = MockCameraInterface()
        else:
            logger.info("Initializing Real hardware...")
            I_Lidar = RPLidarReader(port=config.lidar.port, baudrate=config.lidar.baudrate)
            I_Steer = RealSteerInterface(channel=config.steering.channel, frequency=config.steering.frequency)
            I_Motor = RealMotorInterface(channel=config.motor.channel, frequency=config.motor.frequency)
            I_Camera = RealCameraInterface()

        I_Console = ColorConsoleInterface()
        
        # 2. Only start Arduino GUI monitor if running physically
        if not is_simulation:
            logger.info("Starting Serial Monitor for Arduino sensors...")
            start_serial_monitor(port=config.serial.port, baudrate=config.serial.baudrate)
        
        # Instantiate serial interfaces. These will either hook to the alive shared serial memory (real) 
        # or just hold blank init states (if simulation is active).
        I_SpeedReading = SharedMemSpeedInterface()
        I_back_wall_distance_reading = SharedMemUltrasonicInterface()
        I_BatteryReading = SharedMemBatteryInterface()
        
        # 3. Viz manager initialization explicitly decoupled from Simulation
        # WE MOVE THIS UP so the GUI starts immediately before we wait for the LiDAR
        viz_mgr = VisualizationManager(
            enable_lidar=show_gui,
            enable_camera=show_gui,
            enable_state=False,
            enable_algorithm_view=show_gui
        )
        if show_gui:
            viz_mgr.show_all()

        # Wait until LiDAR has enough readings
        nonzero_count = np.count_nonzero(I_Lidar.get_lidar_data())
        while is_simulation == False and nonzero_count < config.lidar.field_of_view_deg/2:
            print("[Main] Waiting for lidar readings before start...")
            nonzero_count = np.count_nonzero(I_Lidar.get_lidar_data())
            
            # Keep updating the camera feed so the GUI remains active and doesn't freeze
            if show_gui:
                camera_frame = I_Camera.get_camera_frame()
                if camera_frame is not None:
                    viz_mgr.update_camera({'frame': camera_frame})
            
            time.sleep(0.1)
        
        algorithm = VoitureAlgorithm(
                        lidar=I_Lidar,
                        ultrasonic=I_back_wall_distance_reading,
                        speed=I_SpeedReading,
                        battery=I_BatteryReading, 
                        camera=I_Camera,
                        steer=I_Steer,
                        motor=I_Motor,
                        console=I_Console
                        )

        input("Press ENTER to start the code...\n")
        print("Running...")
            
        while(True):
            if show_gui:
                lidar_data_arr = I_Lidar.get_lidar_data()
                
                # Fetch actual Convolution Bubble results
                fil_lidar = np.ones(360) * 0.3
                fil_angles = np.linspace(0, np.pi, 360)
                if hasattr(algorithm, 'last_lidar_results') and algorithm.last_lidar_results:
                    fil_lidar = algorithm.last_lidar_results.get('filtered_dist', fil_lidar)
                    # Convert original degrees angles array to radians for matplotlib plotting in LidarVisualizer
                    # Note: filtered angles normally are indices (0 to 179) so they need rad mapping.
                    angles_deg = algorithm.last_lidar_results.get('filtered_angles', None)
                    if angles_deg is not None:
                        fil_angles = angles_deg * (np.pi / 180.0)

                lidar_data_dict = {
                    'raw_lidar': lidar_data_arr,
                    'filtered_lidar': fil_lidar,
                    'filtered_angles': fil_angles
                }
                viz_mgr.update_lidar(lidar_data_dict)
                
                # Fetch camera results from the algorithm
                if hasattr(algorithm, 'last_camera_results') and algorithm.last_camera_results:
                    res = algorithm.last_camera_results
                    from algorithm.control_camera import create_overlay_visualization
                    
                    # Use the frame from results to avoid double-polling, fallback to manual if missing
                    cam_frame = res.get('frame')
                    if cam_frame is None:
                        cam_frame = I_Camera.get_camera_frame()
                    
                    # Create overlay
                    overlay = create_overlay_visualization(
                        cam_frame.copy() if cam_frame is not None else None,
                        res.get('mask_r'), res.get('mask_g'),
                        res.get('avg_r', -1), res.get('avg_g', -1),
                        res.get('status')
                    )
                    
                    status_obj = res.get('status')
                    status_str = status_obj.name if status_obj else "NONE"
                    
                    viz_mgr.update_camera({
                        'frame': cam_frame,
                        'red_mask': res.get('mask_r'),
                        'green_mask': res.get('mask_g'),
                        'overlay': overlay,
                        'detection_status': status_str
                    })
                else:
                    viz_mgr.update_camera({'frame': I_Camera.get_camera_frame()})
            
            loop(algorithm)
            
    except KeyboardInterrupt:
        print("[Main] Interrupted by user.")
    finally:
        if 'I_Motor' in locals(): I_Motor.stop()
        if 'I_Steer' in locals(): I_Steer.stop()
        if 'I_Lidar' in locals() and hasattr(I_Lidar, 'stop'): I_Lidar.stop()
        if 'viz_mgr' in locals(): viz_mgr.close_all()

def loop(algorithm: VoitureAlgorithm):
    algorithm.run_step()
    time.sleep(0.05)

def parse_arguments():
    import argparse
    parser = argparse.ArgumentParser(description="Run the autonomous car algorithm.")
    parser.add_argument('--config', type=str, default="new-config.json", help='Path to configuration file')
    parser.add_argument('--simulation', action='store_true', help='Run in simulation mode')
    parser.add_argument('--no-gui', action='store_true', help='Disable matplotlib visualization windows (faster for pure headless)')
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_arguments()
    if args.simulation:
        print("Running in simulation mode.")
    
    show_gui_flag = not args.no_gui
    
    if show_gui_flag and not os.environ.get('DISPLAY') and not os.environ.get('WAYLAND_DISPLAY'):
        print("[Warning] No display detected! Auto-deactivating GUI visualization to avoid Qt plugin errors.")
        show_gui_flag = False
        
    if not show_gui_flag:
        print("GUI visualization deactivated.")
    
    main(args.config, args.simulation, show_gui_flag)