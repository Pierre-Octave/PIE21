import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve
import sys
import os

# Identify project root to import config_loader
# logs/lidar_analysis.py -> project_root is parent
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
code_dir = os.path.join(project_root, "code")
if code_dir not in sys.path:
    sys.path.append(code_dir)

from config_loader import get_config

# ==========================================
# PARAMÈTRES À CONFIGURER
# ==========================================
# Try to load real config, fallback to defaults if not found
try:
    config = get_config(os.path.join(code_dir, "new-config.json"))
except Exception:
    print("Warning: Could not load new-config.json, using defaults.")
    config = None

FILE_PATH = "./2026-04-04/12-09-38/lidar_2026-04-04_12-09-38.csv" # Update to your CSV
HEADING_OFFSET_DEG = config.lidar.heading_offset_deg if config else 0
FOV_FILTER = config.lidar.fov_filter if config else 180
MAX_PLOT_DISTANCE = 5.0 

# Paramètres de la Hitbox (Sync with config)
HITBOX_WIDTH = config.camera.offcenter if config else 0.11 # or use dedicated hitbox params if added
HITBOX_HEIGHT_FRONT = 0.11
HITBOX_HEIGHT_BACK = 0.31

# Paramètres de convolution (Sync with config)
CONVOLUTION_SIZE = config.lidar.convolution_size if config else 71
FIELD_OF_VIEW_DEG = config.lidar.field_of_view_deg if config else 180


# ==========================================
# CLASSES DE TRAITEMENT
# ==========================================
class LidarFiltering:
    """
    Port exact du pipeline de production (control_direction.py).
    Réplique: calculate_hitbox_polar → shrink_space → convolution_filter.
    """
    def __init__(self, width, height_front, height_back, conv_size=71, fov_deg=180):
        self.conv_size = conv_size
        self.fov_deg = fov_deg
        self.hitbox = self.calculate_hitbox_polar(width, height_front, height_back)
    
    def calculate_hitbox_polar(self, w, h1, h2):
        """
        Port exact de control_direction.py::calculate_hitbox_polar().
        Intersection rayon-rectangle avec rotation -pi/2 (0° = avant de la voiture).
        """
        rad_raw_angles = np.linspace(0, 2*np.pi, num=360, endpoint=False)
        polar_coords = []
        polar_angles = []
        
        for theta in rad_raw_angles:
            c = np.cos(theta)
            s = np.sin(theta)
            candidates = []
            
            if abs(c) > 1e-14:
                x_side = w if c > 0 else -w
                t_x = x_side / c
                if t_x >= 0:
                    y_at_x = s * t_x
                    if -h2 <= y_at_x <= h1:
                        candidates.append(t_x)
            
            if abs(s) > 1e-14:
                y_side = h1 if s > 0 else -h2
                t_y = y_side / s
                if t_y >= 0:
                    x_at_y = c * t_y
                    if -w <= x_at_y <= w:
                        candidates.append(t_y)
            
            if len(candidates) == 0:
                d = 0.0
            else:
                d = min(candidates)
            
            polar_coords.append(d)
            polar_angles.append(theta - np.pi/2)  # Rotation -π/2 : 0° = avant
        
        angle_indices = np.round(
            np.array(polar_angles) / (2 * np.pi / 360)
        ).astype(int) % 360
        
        new_d_linha = np.zeros(360, dtype=float)
        new_d_linha[angle_indices] = polar_coords
        return new_d_linha

    def shrink_space(self, raw_lidar):
        """
        Port exact de control_direction.py::shrink_space().
        NOTE: La production ne clamp PAS les valeurs négatives à zéro.
        Les négatifs = obstacle à l'intérieur de la hitbox → pénalité dans la convolution.
        """
        free_space_shrink_mask = raw_lidar > 0
        shrink_space_lidar = np.copy(raw_lidar)
        shrink_space_lidar[free_space_shrink_mask] -= self.hitbox[free_space_shrink_mask]
        return shrink_space_lidar
    
    def convolution_filter(self, distances):
        """
        Port exact de control_direction.py::convolution_filter().
        Utilise scipy.signal.convolve — identique à la production.
        """
        shift = self.fov_deg // 2
        kernel_size = self.conv_size
        
        # Construction du kernel identique à la production
        # NOTE: Pas de guard sur peak_start négatif — identique à production.
        # Avec K=71: peak_start=-2, Python fait kernel[-2:33] = 2000
        # ce qui utilise le negative indexing pour wrap autour du tableau.
        kernel = np.ones(kernel_size)
        center_idx = kernel_size // 2 - 20
        peak_width = 35
        peak_start = center_idx - peak_width // 2
        peak_end = peak_start + peak_width
        
        # Identique à la production — pas de guard
        kernel[peak_start:peak_end] = 2000
        
        kernel /= kernel.sum()
        
        # Roll pour centrer le FOV autour de 0° (avant)
        angles = np.arange(0, 360)
        angles = np.roll(angles, shift)
        distances = np.roll(distances, shift)
        
        # scipy.signal.convolve — identique à la production
        distances = convolve(distances, kernel, mode="same")
        
        return distances[:self.fov_deg], angles[:self.fov_deg]
    
    def filter_lidar(self, preprocessed_lidar):
        """Pipeline complet: shrink_space → convolution_filter"""
        shrinked = self.shrink_space(preprocessed_lidar)
        filtered_distances, filtered_angles = self.convolution_filter(shrinked)
        return shrinked, filtered_distances, filtered_angles


def process_old_method(raw_distances, offset, fov):
    shifted = np.roll(raw_distances, offset)
    for i in range(1, 360):
        if shifted[i] == 0.0:
            shifted[i] = shifted[i - 1]
            
    half_fov = fov / 2.0
    angle_array = np.arange(360)
    diffs = (angle_array - 0) % 360
    keep_mask = ((diffs <= half_fov) | (diffs >= 360 - half_fov))
    shifted[~keep_mask] = 0.0
    return shifted


# ==========================================
# INTERFACE GRAPHIQUE
# ==========================================
def main():
    print(f"Chargement du fichier : {FILE_PATH}...")
    try:
        df = pd.read_csv(FILE_PATH)
    except FileNotFoundError:
        print(f"Erreur : Le fichier {FILE_PATH} est introuvable.")
        return

    angle_cols = [f"angle_{i}" for i in range(360)]
    max_frames = len(df)
    if max_frames == 0:
        print("Le fichier CSV est vide.")
        return

    initial_filter = LidarFiltering(HITBOX_WIDTH, HITBOX_HEIGHT_FRONT, HITBOX_HEIGHT_BACK,
                                 CONVOLUTION_SIZE, FIELD_OF_VIEW_DEG)
    angles_rad = np.deg2rad(np.arange(360))
    
    state = {'current_frame': 0, 'kernel_size': CONVOLUTION_SIZE, 'filter': initial_filter}

    fig = plt.figure(figsize=(14, 10))
    # We add left and right margins to leave space for the text boxes and legends
    gs = fig.add_gridspec(2, 1, height_ratios=[2.5, 1], hspace=0.3, left=0.2, right=0.8)
    ax_polar = fig.add_subplot(gs[0], projection='polar')
    ax_linear = fig.add_subplot(gs[1])
    
    def update_plot():
        ax_polar.clear()
        ax_linear.clear()
        
        # Check if filter needs recreation 
        if state['filter'].conv_size != state['kernel_size']:
            state['filter'] = LidarFiltering(HITBOX_WIDTH, HITBOX_HEIGHT_FRONT, HITBOX_HEIGHT_BACK,
                                             state['kernel_size'], FIELD_OF_VIEW_DEG)
        current_filter = state['filter']
        
        # 📌 VERROUILLAGE DE L'AVANT VERS LE HAUT (Polar Plot)
        ax_polar.set_theta_zero_location("N")  # 0° forcé en haut (Nord)
        ax_polar.set_theta_direction(-1)       # Rotation horaire standard
        ax_polar.set_ylim(0, MAX_PLOT_DISTANCE)

        # Dessiner une flèche visuelle pour représenter l'avant de la voiture
        ax_polar.annotate("", xy=(0, MAX_PLOT_DISTANCE * 0.4), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="red", lw=3))
        ax_polar.text(0, MAX_PLOT_DISTANCE * 0.45, "AVANT (0\u00b0)", color="red",
                ha="center", va="bottom", fontweight='bold')

        idx = state['current_frame']
        row = df.iloc[idx]
        timestamp = row['timestamp'] if 'timestamp' in row else "N/A"
        raw_distances = row[angle_cols].values.astype(float)

        # Application de l'offset une seule fois pour bien aligner le tout
        raw_centered = np.roll(raw_distances, HEADING_OFFSET_DEG)
        
        # Ancien code: offset appliqué prealablement à 0 car raw_centered est utilisé
        old_processed = process_old_method(raw_centered, 0, FOV_FILTER)
        
        # Nouveau code: appliqué SUR le résultat de l'ancien pipeline
        shrinked, new_processed, new_angles_deg = current_filter.filter_lidar(old_processed)
        
        max_dist_linear = 5.0  # limit y-axis on linear plot
        
        # Conversion des angles du nouveau code pour le graphique polaire
        new_angles_cont = np.where(new_angles_deg > 180,
                                    new_angles_deg.astype(float) - 360,
                                    new_angles_deg.astype(float))
        sort_idx = np.argsort(new_angles_cont)
        new_angles_rad = np.deg2rad(new_angles_cont[sort_idx])
        new_processed_sorted = new_processed[sort_idx]
        new_angles_deg_sorted = new_angles_cont[sort_idx]
        
        # Obstacle & Gap Analysis (Clustering)
        obstacle_dist_threshold = 2.0  # meters
        is_gap = new_processed_sorted > obstacle_dist_threshold
        is_obs = new_processed_sorted <= obstacle_dist_threshold
        
        # Find continuous blocks of gaps
        gap_changes = np.where(is_gap[:-1] != is_gap[1:])[0]
        gap_changes = np.insert(gap_changes, 0, -1)
        gap_changes = np.append(gap_changes, len(is_gap) - 1)
        
        max_gap_width = 0
        best_gap_start = 0
        best_gap_end = 0
        
        for i in range(len(gap_changes) - 1):
            start_idx = gap_changes[i] + 1
            end_idx = gap_changes[i + 1]
            if start_idx <= end_idx and is_gap[start_idx]:  # it's a gap chunk
                angle_start = new_angles_deg_sorted[start_idx]
                angle_end = new_angles_deg_sorted[end_idx]
                gap_width = angle_end - angle_start
                if gap_width > max_gap_width:
                    max_gap_width = gap_width
                    best_gap_start = angle_start
                    best_gap_end = angle_end

        # Find continuous blocks of obstacles
        obs_changes = np.where(is_obs[:-1] != is_obs[1:])[0]
        obs_changes = np.insert(obs_changes, 0, -1)
        obs_changes = np.append(obs_changes, len(is_obs) - 1)
        
        min_obs_dist = float('inf')
        best_obs_width = 0
        
        for i in range(len(obs_changes) - 1):
            start_idx = obs_changes[i] + 1
            end_idx = obs_changes[i + 1]
            if start_idx <= end_idx and is_obs[start_idx]:  # it's an obstacle chunk
                angle_start = new_angles_deg_sorted[start_idx]
                angle_end = new_angles_deg_sorted[end_idx]
                obs_width = angle_end - angle_start
                chunk_min_dist = np.min(new_processed_sorted[start_idx:end_idx+1])
                
                if chunk_min_dist < min_obs_dist:
                    min_obs_dist = chunk_min_dist
                    best_obs_width = obs_width

        # Angle cible (direction choisie par l'algorithme = argmax)
        target_angle_linear = 0
        if len(new_processed) > 0:
            target_idx = np.argmax(new_processed)
            target_angle_deg = new_angles_deg[target_idx]
            target_angle_rad = np.deg2rad(target_angle_deg)
            target_dist = new_processed[target_idx]
            target_angle_linear = target_angle_deg if target_angle_deg <= 180 else target_angle_deg - 360

        # ========== POLAR PLOT (Top) ==========
        # Affichage de la hitbox
        ax_polar.plot(angles_rad, current_filter.hitbox, color='red', linestyle=':',
                label='Hitbox', linewidth=1.5)

        # Données brutes (centrées)
        ax_polar.plot(angles_rad, raw_centered, color='gray', marker='.', linestyle='None',
                alpha=0.5, markersize=3, label='Brutes (Centrées)')
        
        # Ancien code
        ax_polar.plot(angles_rad, old_processed, color='blue', alpha=0.5,
                label='Ancien Code (Zéro-fill + FOV)')
        
        # Données après shrink (intermédiaire, 360°)
        ax_polar.plot(angles_rad, shrinked, color='orange', marker='.', linestyle='None',
                alpha=0.4, markersize=3, label='Shrink (après Hitbox)')
        
        # Free Space Profile (Green shaded area)
        ax_polar.fill_between(new_angles_rad, 0, new_processed_sorted,
                              color='green', alpha=0.15, label='Free Space')
                              
        # Safety Margin Corridor 
        safety_margin = 0.15
        safe_space = np.maximum(new_processed_sorted - safety_margin, 0)
        ax_polar.fill_between(new_angles_rad, 0, safe_space,
                              color='lime', alpha=0.25, label='Safe Corridor')

        # Nouveau code — résultat convolution (seulement FOV°)
        ax_polar.plot(new_angles_rad, new_processed_sorted, color='green', linewidth=2.5,
                label=f'Conv (K={state["kernel_size"]}, {FIELD_OF_VIEW_DEG}\u00b0)')
        
        # Marqueur de l'angle cible choisi par l'algorithme
        if len(new_processed) > 0:
            ax_polar.plot(target_angle_rad, target_dist, 'o', color='lime',
                    markersize=12, markeredgecolor='darkgreen', markeredgewidth=2,
                    label=f'Cible: {target_angle_deg}\u00b0', zorder=10)

        # Affichage Infos Clustering
        gap_text = f"{max_gap_width:.1f}\u00b0 ({best_gap_start:.0f}\u00b0 à {best_gap_end:.0f}\u00b0)" if max_gap_width > 0 else f"Bloquée (> {obstacle_dist_threshold}m)"
        obs_text = f"{min_obs_dist:.2f}m (Largeur: {best_obs_width:.1f}\u00b0)" if min_obs_dist <= obstacle_dist_threshold else "Aucun"
        
        clustering_info_text = (
            f"Paramètres Actuels\n"
            f"─────────────────\n"
            f"K (Kernel)  : {state['kernel_size']}\n"
            f"Seuil Dist. : {obstacle_dist_threshold}m\n\n"
            f"Plus grand gap :\n"
            f"{gap_text}\n\n"
            f"Obstacle le plus proche:\n"
            f"{obs_text}"
        )
        
        # Pushed out to the left margin to avoid overlapping the circle
        ax_polar.text(-0.10, 1.05, clustering_info_text, transform=ax_polar.transAxes,
                      fontsize=10, verticalalignment='top', horizontalalignment='right', 
                      fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

        ax_polar.set_title(f"Log Lidar - Frame {idx + 1} / {max_frames}\n"
                           f"Timestamp: {timestamp}", pad=20)
                           
        # Pushed out to the right margin 
        ax_polar.legend(loc='upper left', bbox_to_anchor=(1.10, 1.05), fontsize=8)
        
        # ========== LINEAR PLOT (Bottom) ==========
        # Shift full 360 angles to [-180, 180] for plotting background signals
        full_angles_cont = np.where(np.arange(360) > 180, np.arange(360) - 360, np.arange(360))
        sort_full_idx = np.argsort(full_angles_cont)
        
        # Downsample or just plot raw for context
        ax_linear.plot(full_angles_cont[sort_full_idx], raw_centered[sort_full_idx], 
                       color='gray', alpha=0.4, label='Brutes')
        
        ax_linear.plot(new_angles_deg_sorted, new_processed_sorted, 
                       color='green', linewidth=2, label='Conv (Clearance)')
                       
        ax_linear.fill_between(new_angles_deg_sorted, 0, new_processed_sorted,
                              color='green', alpha=0.15)
                              
        if len(new_processed) > 0:
            ax_linear.axvline(x=target_angle_linear, color='lime', linestyle='--', linewidth=2, label='Target Angle')
            ax_linear.plot(target_angle_linear, target_dist, 'o', color='lime',
                           markersize=8, markeredgecolor='darkgreen', markeredgewidth=2)
                           
        ax_linear.set_xlabel("Angle (°)")
        ax_linear.set_ylabel("Clearance (m)")
        ax_linear.set_xlim(-180, 180)
        ax_linear.set_ylim(0, max_dist_linear)
        ax_linear.grid(True, linestyle='--', alpha=0.7)
        ax_linear.legend(loc='upper right', fontsize=8)
        
        fig.canvas.draw_idle()

    def on_key_press(event):
        if event.key == 'right':
            state['current_frame'] = min(state['current_frame'] + 1, max_frames - 1)
            update_plot()
        elif event.key == 'left':
            state['current_frame'] = max(state['current_frame'] - 1, 0)
            update_plot()
        elif event.key == 'up':
            state['current_frame'] = min(state['current_frame'] + 10, max_frames - 1)
            update_plot()
        elif event.key == 'down':
            state['current_frame'] = max(state['current_frame'] - 10, 0)
            update_plot()
        elif event.key in ['a', '-']:
            state['kernel_size'] = max(3, state['kernel_size'] - 2)
            if state['kernel_size'] % 2 == 0: state['kernel_size'] -= 1
            update_plot()
        elif event.key in ['s', '+']:
            state['kernel_size'] = min(359, state['kernel_size'] + 2)
            if state['kernel_size'] % 2 == 0: state['kernel_size'] += 1
            update_plot()

    fig.canvas.mpl_connect('key_press_event', on_key_press)
    update_plot()
    
    print("\n--- COMMANDES ---")
    print("Flèche Droite : Frame suivante")
    print("Flèche Gauche : Frame précédente")
    print("Flèche Haut   : +10 frames")
    print("Flèche Bas    : -10 frames")
    print("A / '-'       : Diminuer Kernel convolution")
    print("S / '+'       : Augmenter Kernel convolution")
    plt.show()

if __name__ == "__main__":
    main()