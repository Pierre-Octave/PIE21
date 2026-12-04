"""
LiDAR Calibration Simulator
============================
Simulates obstacles of known size at known distances to visualize
how different convolution kernel sizes affect obstacle detectability.

Usage:
    python lidar_calibration_sim.py

Controls:
    Left/Right arrows:  change kernel size
    Up/Down arrows:     change obstacle distance
    +/-:                change obstacle width
    Q:                  quit
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ==========================================
# SIMULATION PARAMETERS
# ==========================================
ANGULAR_RESOLUTION_DEG = 1  # 1 degree per point (360 total)
N_POINTS = 360
MAX_RANGE = 5.0  # meters

# Obstacle parameters (initial)
OBSTACLE_WIDTH_M = 0.10   # 10 cm
OBSTACLE_DISTANCE_M = 1.0 # 1 m
OBSTACLE_ANGLE_DEG = 0     # straight ahead (0°)

# Noise parameters
NOISE_STD_M = 0.02  # 2 cm noise standard deviation

# ==========================================
# PHYSICS
# ==========================================
def angular_span_deg(width_m, distance_m):
    """Exact angular span of an obstacle of given width at given distance."""
    return np.degrees(2 * np.arctan(width_m / (2 * distance_m)))

def n_lidar_points(width_m, distance_m, angular_res_deg=1.0):
    """Number of LiDAR points hitting the obstacle."""
    span = angular_span_deg(width_m, distance_m)
    return max(1, int(round(span / angular_res_deg)))

def simulate_lidar_scan(obstacle_width_m, obstacle_dist_m, obstacle_angle_deg,
                        wall_dist_m=3.0, noise_std=NOISE_STD_M):
    """
    Simulate a 360° LiDAR scan with:
    - Surrounding walls at wall_dist_m
    - One rectangular obstacle at given position
    - Gaussian noise
    """
    distances = np.full(N_POINTS, wall_dist_m, dtype=float)
    
    # Calculate angular span of obstacle
    span_deg = angular_span_deg(obstacle_width_m, obstacle_dist_m)
    half_span = span_deg / 2.0
    
    # Set obstacle readings
    for i in range(N_POINTS):
        angle_diff = (i - obstacle_angle_deg + 180) % 360 - 180  # [-180, 180]
        if abs(angle_diff) <= half_span:
            distances[i] = obstacle_dist_m
    
    # Add noise
    noise = np.random.normal(0, noise_std, N_POINTS)
    distances = np.maximum(0.01, distances + noise)
    
    return distances


def circular_convolve(distances, kernel_size):
    """Proper circular convolution for LiDAR data."""
    kernel = np.ones(kernel_size) / kernel_size
    half_k = kernel_size // 2
    padded = np.concatenate([distances[-half_k:], distances, distances[:half_k]])
    convolved = np.convolve(padded, kernel, mode='same')
    return convolved[half_k:-half_k]


def linear_convolve(distances, kernel_size):
    """Standard (buggy for LiDAR) linear convolution."""
    kernel = np.ones(kernel_size) / kernel_size
    return np.convolve(distances, kernel, mode='same')


# ==========================================
# CALIBRATION TABLE
# ==========================================
def print_calibration_table():
    """Print the full calibration table."""
    widths_cm = [5, 10, 15, 20, 30, 50]
    distances_m = [0.3, 0.5, 1.0, 1.5, 2.0, 3.0]
    
    print("\n" + "="*80)
    print("LiDAR CALIBRATION TABLE — Angular Span (°) / Number of Points")
    print("="*80)
    
    header = f"{'Width↓ / Dist→':>14s}"
    for d in distances_m:
        header += f" | {d:>5.1f}m"
    print(header)
    print("-" * len(header))
    
    for w_cm in widths_cm:
        w_m = w_cm / 100.0
        row = f"{w_cm:>10d} cm  "
        for d in distances_m:
            span = angular_span_deg(w_m, d)
            n_pts = n_lidar_points(w_m, d)
            row += f" | {span:4.1f}°/{n_pts:>2d}pt"
        print(row)
    
    print("="*80)
    print("\nRecommended kernel size: K ≤ N_points (the obstacle's point count)")
    print("If K > N_points, the obstacle signal is diluted below noise floor.\n")


# ==========================================
# INTERACTIVE VISUALIZATION
# ==========================================
def main():
    print_calibration_table()
    
    state = {
        'kernel_size': 11,
        'obstacle_dist': 1.0,
        'obstacle_width': 0.10,
    }
    
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("LiDAR Calibration Simulator", fontsize=16, fontweight='bold')
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)
    
    ax_polar = fig.add_subplot(gs[0, 0], projection='polar')
    ax_linear = fig.add_subplot(gs[0, 1])
    ax_kernel = fig.add_subplot(gs[1, 0])
    ax_table = fig.add_subplot(gs[1, 1])
    
    angles_rad = np.deg2rad(np.arange(N_POINTS))
    
    def update():
        K = state['kernel_size']
        D = state['obstacle_dist']
        W = state['obstacle_width']
        
        # Simulate
        raw = simulate_lidar_scan(W, D, OBSTACLE_ANGLE_DEG)
        circ_conv = circular_convolve(raw, K)
        lin_conv = linear_convolve(raw, K)
        
        # Physics
        span = angular_span_deg(W, D)
        n_pts = n_lidar_points(W, D)
        
        # === Polar plot ===
        ax_polar.clear()
        ax_polar.set_theta_zero_location("N")
        ax_polar.set_theta_direction(-1)
        ax_polar.set_ylim(0, MAX_RANGE)
        ax_polar.plot(angles_rad, raw, '.', color='gray', alpha=0.4, markersize=2, label='Raw')
        ax_polar.plot(angles_rad, circ_conv, color='green', linewidth=2, label=f'Circular K={K}')
        ax_polar.plot(angles_rad, lin_conv, color='red', linewidth=1, alpha=0.6, label=f'Linear K={K}')
        ax_polar.set_title(f"Polar View\nObstacle: {W*100:.0f}cm @ {D:.1f}m → {span:.1f}° ({n_pts} pts)", pad=15)
        ax_polar.legend(loc='upper right', bbox_to_anchor=(1.4, 1.1), fontsize=8)
        
        # === Linear plot (zoomed on obstacle) ===
        ax_linear.clear()
        center = OBSTACLE_ANGLE_DEG
        half_view = max(40, int(span * 3))
        idx_range = np.arange(center - half_view, center + half_view + 1) % 360
        
        angles_deg = np.array([(a + 180) % 360 - 180 for a in idx_range])
        sort_idx = np.argsort(angles_deg)
        angles_deg = angles_deg[sort_idx]
        
        ax_linear.plot(angles_deg, raw[idx_range[sort_idx]], '.', color='gray', alpha=0.5, label='Raw')
        ax_linear.plot(angles_deg, circ_conv[idx_range[sort_idx]], color='green', linewidth=2, label=f'Circular K={K}')
        ax_linear.plot(angles_deg, lin_conv[idx_range[sort_idx]], color='red', linewidth=1, alpha=0.6, label=f'Linear K={K}')
        ax_linear.axhline(y=D, color='orange', linestyle='--', alpha=0.5, label=f'Obstacle dist={D:.1f}m')
        ax_linear.axvspan(-span/2, span/2, alpha=0.15, color='blue', label=f'Angular span ({span:.1f}°)')
        ax_linear.set_xlabel("Angle (°)")
        ax_linear.set_ylabel("Distance (m)")
        ax_linear.set_title(f"Zoomed View (±{half_view}° around obstacle)")
        ax_linear.legend(fontsize=7)
        ax_linear.grid(True, alpha=0.3)
        
        # === Kernel visualization ===
        ax_kernel.clear()
        kernel = np.ones(K) / K
        ax_kernel.bar(np.arange(K) - K//2, kernel, color='steelblue', alpha=0.7)
        ax_kernel.set_xlabel("Kernel index")
        ax_kernel.set_ylabel("Weight")
        ax_kernel.set_title(f"Convolution Kernel (K={K}, uniform)")
        ax_kernel.grid(True, alpha=0.3)
        
        # === Info table ===
        ax_table.clear()
        ax_table.axis('off')
        
        # Check if obstacle is detectable
        detectable = "✅ YES" if K <= n_pts * 2 else "⚠️ MARGINAL" if K <= n_pts * 4 else "❌ NO"
        
        # Compute actual dip in convolved signal
        min_conv = np.min(circ_conv)
        bg_level = np.median(circ_conv)
        dip_pct = (1 - min_conv / bg_level) * 100 if bg_level > 0 else 0
        
        info_text = (
            f"OBSTACLE PARAMETERS\n"
            f"───────────────────────\n"
            f"Width:           {W*100:.0f} cm\n"
            f"Distance:        {D:.2f} m\n"
            f"Angular span:    {span:.1f}°\n"
            f"LiDAR points:    {n_pts}\n"
            f"\n"
            f"FILTER PARAMETERS\n"
            f"───────────────────────\n"
            f"Kernel size:     {K}\n"
            f"Detectable?      {detectable}\n"
            f"Signal dip:      {dip_pct:.1f}%\n"
            f"\n"
            f"CONTROLS\n"
            f"───────────────────────\n"
            f"← → : kernel size (K)\n"
            f"↑ ↓ : obstacle distance\n"
            f"+ - : obstacle width\n"
        )
        ax_table.text(0.05, 0.95, info_text, transform=ax_table.transAxes,
                     fontsize=10, verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        fig.canvas.draw_idle()
    
    def on_key(event):
        if event.key == 'right':
            state['kernel_size'] = min(state['kernel_size'] + 2, 181)
            # Keep odd
            if state['kernel_size'] % 2 == 0:
                state['kernel_size'] += 1
        elif event.key == 'left':
            state['kernel_size'] = max(state['kernel_size'] - 2, 3)
            if state['kernel_size'] % 2 == 0:
                state['kernel_size'] += 1
        elif event.key == 'up':
            state['obstacle_dist'] = min(state['obstacle_dist'] + 0.1, 4.0)
        elif event.key == 'down':
            state['obstacle_dist'] = max(state['obstacle_dist'] - 0.1, 0.2)
        elif event.key == '+':
            state['obstacle_width'] = min(state['obstacle_width'] + 0.02, 1.0)
        elif event.key == '-':
            state['obstacle_width'] = max(state['obstacle_width'] - 0.02, 0.02)
        elif event.key == 'q':
            plt.close()
            return
        
        update()
    
    fig.canvas.mpl_connect('key_press_event', on_key)
    update()
    plt.show()


if __name__ == "__main__":
    main()
