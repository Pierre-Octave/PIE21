import matplotlib.pyplot as plt
import numpy as np
import re
import sys
import os

def parse_lidar_logs(file_path):
    scans = []
    pattern = re.compile(r"(\d+\.\d+)\s+\[(.*?)\]")
    
    if not os.path.exists(file_path):
        print(f"Erreur : Le fichier '{file_path}' n'existe pas.")
        sys.exit(1)

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                timestamp = float(match.group(1))
                data_str = match.group(2)
                try:
                    # Conversion propre de la liste
                    values = [float(x.strip()) for x in data_str.split(',')]
                    if len(values) > 1:
                        scans.append((timestamp, values))
                except ValueError:
                    continue
    return scans

def visualize_lidar(log_file):
    scans = parse_lidar_logs(log_file)
    if not scans:
        print("Aucune donnée LIDAR valide.")
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    plt.subplots_adjust(bottom=0.1)
    
    current_idx = [0]

    def update_plot(idx):
        ax.clear()
        ts, ranges = scans[idx]
        
        # --- CORRECTIONS ---
        # 1. Inversion du sens de lecture (Flip)
        ranges = ranges[::-1] 
        
        num_points = len(ranges)
        # 2. Création des angles de 0 à 360°
        angles = np.linspace(0, 2 * np.pi, num_points)
        
        # 3. Ajustement de l'orientation
        # On veut que -89° (arrière/côté) devienne le "Zéro" ou le "Devant".
        # Pour mettre l'avant (-89°) vers le HAUT (Y+), on ajoute un offset.
        # En radian : 89 degrés environ = 1.55 rad.
        offset = np.radians(90) 
        angles = angles + offset
        
        ranges = np.array(ranges)
        mask = (ranges > 0.05) & (ranges < 10) # Filtre distances trop courtes/longues
        
        # Conversion Polaire -> Cartésien
        x = ranges[mask] * np.cos(angles[mask])
        y = ranges[mask] * np.sin(angles[mask])
        
        # --- DESSIN ---
        # Obstacles
        ax.scatter(x, y, s=10, c='red', alpha=0.7, label='Obstacles')
        
        # Dessin de la voiture au centre (0,0)
        ax.scatter(0, 0, s=300, c='blue', marker='^', label='Avant Voiture')
        
        # Décoration
        ax.set_title(f"LIDAR - Frame {idx+1}/{len(scans)} | Temps: {ts}s")
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        ax.grid(True, color='gray', linestyle='--', linewidth=0.5)
        ax.set_aspect('equal')
        ax.legend(loc='upper right')
        
        # Indicateur de direction
        ax.annotate('AVANT', xy=(0, 0.5), xytext=(0, 1.5),
                    arrowprops=dict(facecolor='black', shrink=0.05, width=1))

        plt.draw()

    def on_key(event):
        if event.key == 'right':
            current_idx[0] = (current_idx[0] + 1) % len(scans)
        elif event.key == 'left':
            current_idx[0] = (current_idx[0] - 1) % len(scans)
        elif event.key == 'q':
            plt.close()
            return
        update_plot(current_idx[0])

    fig.canvas.mpl_connect('key_press_event', on_key)
    update_plot(0)
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python lidar_viz.py <votre_fichier.txt>")
    else:
        visualize_lidar(sys.argv[1])