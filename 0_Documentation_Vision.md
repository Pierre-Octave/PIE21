# Documentation Complète du Code — VoitureAutonome

> Ce document est organisé par **pôle fonctionnel**. Pour chaque pôle :
> 1. **Organisation et documentation** des codes
> 2. **Rapport des modifications** (pourquoi, comment, où) — comparaison ancien vs actuel
> 3. **Fonctionnement actuel** détaillé
> 4. **Améliorations proposées**

---

## Table des matières

1. [Architecture Générale](#1-architecture-générale)
2. [Pôle 1 : Algorithme de Conduite](#2-pôle-1--algorithme-de-conduite)
3. [Pôle 2 : Traitement Caméra (Détection Couleur)](#3-pôle-2--traitement-caméra-détection-couleur)
4. [Pôle 3 : Calcul de Direction (LiDAR)](#4-pôle-3--calcul-de-direction-lidar)
5. [Pôle 4 : Détection de Véhicules (Vision)](#5-pôle-4--détection-de-véhicules-vision)
6. [Pôle 5 : Interfaces Matérielles](#6-pôle-5--interfaces-matérielles)
7. [Pôle 6 : Configuration et Logs](#7-pôle-6--configuration-et-logs)
8. [Pôle 7 : Analyse et Calibration (Logs)](#8-pôle-7--analyse-et-calibration-logs)
9. [Synthèse des Améliorations Proposées](#9-synthèse-des-améliorations-proposées)

---

## 1. Architecture Générale

```
VoitureAutonome/
├── code/                          ← Code principal de la voiture
│   ├── main.py                    ← Point d'entrée standard
│   ├── main_vision.py             ← Point d'entrée avec vision ⭐
│   ├── config_loader.py           ← Configuration centralisée
│   ├── visualization_manager.py   ← Visualisation temps-réel
│   ├── interface_lidar.py         ← Interface LiDAR RPLidar
│   ├── interface_camera.py        ← Interface caméra (Picamera2)
│   ├── interface_motor.py         ← Interface moteur (PWM ESC)
│   ├── interface_steer.py         ← Interface direction (servo PWM)
│   ├── interface_serial.py        ← Lecture Arduino (série)
│   ├── interface_decl.py          ← Déclarations abstraites
│   └── algorithm/                 ← Cœur algorithmique ⭐
│       ├── voiture_algorithm.py
│       ├── voiture_algorithm_vision.py  ⭐
│       ├── vehicle_detector_vision.py   ⭐
│       ├── control_camera.py
│       ├── control_direction.py
│       ├── control_speed.py
│       ├── constants.py
│       ├── interfaces.py
│       └── voiture_logger.py
├── nn_vision_code/                ← Module vision par réseau de neurones ⭐
│   ├── car_tracker.py
│   ├── sensor_fusion.py
│   └── nn/
└── logs/                          ← Scripts d'analyse hors-ligne
    ├── lidar_analysis.py
    ├── lidar_calibration_sim.py
    └── lidar_log_analysis.py
```

### Flux de données

```
Capteurs (LiDAR, Caméra, Arduino)
    → Interfaces matérielles
    → VoitureAlgorithm[Vision].run_step()
        → extract_info()        (caméra couleur)
        → shrink_space()        (hitbox LiDAR)
        → compute_steer()       (direction)
        → compute_speed()       (vitesse)
        → [VehicleDetector]     (détection véhicules) ⭐
    → Actionneurs (Moteur, Direction)
```

---

## 2. Pôle 1 : Algorithme de Conduite

**Fichiers :** `code/algorithm/voiture_algorithm.py`, `code/algorithm/voiture_algorithm_vision.py` ⭐, `code/algorithm/vehicle_detector_vision.py` ⭐, `code/main.py`, `code/main_vision.py` ⭐

---

### 2.1 Rapport des Modifications

#### `voiture_algorithm.py` — Ancien vs Actuel

| Aspect | Ancien Code | Code Actuel | Pourquoi |
|---|---|---|---|
| **Configuration** | Hardcodée (`back_dist = 15`) | `ConfigLoader` injecté + fallback `get_config()` | Paramètres ajustables sans recompilation |
| **Vérification interfaces** | `isinstance()` systématique avec `raise TypeError` | Vérifications commentées (lignes 48-68) | Les mocks héritent des abstract classes, rendant les vérifications redondantes en dev |
| **Nommage U-turn** | `demi_tour()` retourne `bool` | `maneuver_u_turn()` retourne `bool` | Nom plus explicite en anglais, cohérent avec le reste |
| **Manœuvre collision** | `simple_marche_arrire()` : recule puis avance sans vérification frontale | `execute_reverse_maneuver()` : recule (ultrason) **ET** avance avec vérification LiDAR frontale | **Sécurité** : l'ancien code risquait de reculer puis avancer directement dans un mur |
| **Fallback collision** | `voltando()` appelé seulement si ratio < 10% | `execute_reversal()` appelé pour tout statut non reconnu (y compris `WALLS_ON_CORRECT_SIDE` ou `NONE`) | **Bug fix** : si la caméra est éblouie ou voit les 2 murs, l'ancien code restait bloqué moteur hurlant |
| **U-turn direction** | `reversing_direction()` utilise LiDAR gauche/droite pour choisir le sens | `reversing_direction(ratio_r, ratio_g)` utilise les **ratios caméra** pour déduire le mur dominant | Plus fiable : le LiDAR peut être perturbé par des obstacles, la caméra identifie correctement les murs |
| **U-turn en 2 phases** | Phase 1 : recul, Phase 2 : avance sans vérification | Phase 1 : recul (ultrason), Phase 2 : avance avec **vérification frontale LiDAR** | Empêche d'avancer dans un mur après le recul |
| **Sens du delta (avoid_corner)** | `l_angle > r_angle → delta = -scale` (gauche) | `l_angle > r_angle → delta = +scale` (gauche) | **Bug fix** : le signe était inversé, corrigeait dans la mauvaise direction |
| **Valeurs ultrason** | `ultrasonic_read != -1.0` | `ultrasonic_read > 0.0` | Plus robuste : filtre aussi les 0.0 et autres valeurs aberrantes |
| **Statut caméra** | `DetectionStatus.ONLY_RED` / `ONLY_GREEN` | `DetectionStatus.LEFT_WALL_VISIBLE` / `RIGHT_WALL_VISIBLE` | **Sémantique améliorée** : le statut est indépendant de la couleur (configurable via `left_wall_color`) |
| **`run_step()` bloquant** | `input("Press ENTER...")` + `print(raw_lidar)` | Supprimé, affichage terminal non-bloquant `\r` | L'ancien code **bloquait** la boucle de contrôle — dangereux en fonctionnement réel |
| **Return values** | `compute_steer_from_lidar()` retourne `(steer, target)` | Retourne `(steer, target, filtered_dist, filtered_angles)` | Permet la visualisation temps-réel des données filtrées |
| **Cleanup** | Aucun | `cleanup()` arrête moteur, direction, LiDAR | Arrêt propre du hardware |
| **Override caméra/LiDAR** | Aucun | Override si LiDAR et caméra sont en désaccord | **Sécurité** : si un seul mur visible et que le LiDAR veut tourner vers ce mur, la caméra corrige |
| **Distance frontale** | `sum(front_data) / len(front_data)` (moyenne) | `min(front_data)` (minimum) | La moyenne **surestime** la distance réelle au mur le plus proche — dangereux |
| **Distance proximale config** | Hardcodé `min_front_lidar = 0.30` | `self.config.safety.stop_distance` (configurable) | Ajustable sans toucher au code |
| **Affichage terminal** | Aucun retour visuel en temps réel | `\r[ETAT VOITURE]` avec statut en temps réel | Monitoring en fonctionnement |

#### `voiture_algorithm_vision.py` ⭐ — Nouveau fichier

| Aspect | Description |
|---|---|
| **Héritage** | `VoitureAlgorithmVision(VoitureAlgorithm)` — **aucun fichier existant modifié** |
| **Surcharge** | `run_step()` étendu avec étape de détection de véhicules |
| **Intégration** | Via `VehicleDetector`, wrapper léger autour de `car_tracker.py` |
| **Dégradation** | Si modèle YOLOv8 introuvable → désactivation silencieuse, fallback sur algorithme standard |
| **Facteur vitesse** | `speed_factor ∈ [0.0, 1.0]` : 0.0 = freinage urgent, 1.0 = normal |

#### `vehicle_detector_vision.py` ⭐ — Nouveau fichier

| Aspect | Description |
|---|---|
| **Rôle** | Adapter entre `code/algorithm/` et `nn_vision_code/car_tracker.py` |
| **Skip frames** | Inférence configurable (1/N frames) pour la performance sur Raspberry Pi |
| **Filtrage spatial** | Ne réagit qu'aux véhicules dans le cône de trajectoire (±10°) et à < 3m |
| **Fallback NCNN→PyTorch** | Si fichiers NCNN absents, utilise PyTorch automatiquement |

---

### 2.2 Fonctionnement Actuel — `voiture_algorithm.py`

#### Classe `VoitureAlgorithm`

##### `__init__(...)`
- Stocke les interfaces matérielles (LiDAR, caméra, moteur, direction, ultrason, vitesse, batterie).
- Charge la configuration (`ConfigLoader` injecté ou `get_config()` par défaut).
- Effectue une première capture caméra pour initialiser `last_camera_results`.

##### `run_step()` — Boucle de contrôle
1. **Lecture capteurs** : LiDAR, ultrason, vitesse, batterie.
2. **Collision** : `detect_wheel_stopped_collision()` — si roues bloquées > 500ms → manœuvre.
3. **Caméra** : `extract_info()` → statut de détection couleur.
4. **U-turn** : Si `WALLS_ON_WRONG_SIDE` → `reversing_direction()`.
5. **Direction** : `shrink_space()` → `compute_steer_from_lidar()` → angle cible.
6. **Vitesse** : `compute_speed()` → vitesse cible.
7. **Override caméra** : Si un seul mur visible et LiDAR en désaccord → correction.
8. **Proximité mur** : `check_proximity_to_wall()` → recul si < `stop_distance`.
9. **Application** : Envoie angle + vitesse aux actionneurs.
10. **Affichage** : Log + statut terminal temps réel.

##### `execute_reverse_maneuver()`
Manœuvre de recul après collision en 2 phases :
1. **Recul** avec vérification ultrason arrière.
2. **Avance** avec vérification LiDAR frontale (contrairement à l'ancien code).

Le sens dépend du mur visible : mur droit → recule à gauche, mur gauche → recule à droite. Fallback : recul tout droit.

##### `reversing_direction(ratio_r, ratio_g)`
U-turn complet en 2 phases avec vérification sécurité dans chaque phase.

##### `check_proximity_to_wall()`
Vérifie la distance frontale (minimum, pas moyenne) et recule si trop proche.

---

### 2.3 Fonctionnement Actuel — `voiture_algorithm_vision.py` ⭐

Hérite de `VoitureAlgorithm`, surcharge uniquement `run_step()` :

```
Étapes 1-7 : Identiques au parent
Étape 8 (NOUVEAU) :
    VehicleDetector.update(frame, lidar, target_angle) → speed_factor
    speed_factor == 0.0 → freinage d'urgence
    speed_factor < 1.0  → ralentissement proportionnel
    speed_factor == 1.0 → aucune action
Étape 9 : Application finale
```

---

### 2.4 Améliorations Proposées

| # | Amélioration | Priorité | Description |
|---|---|---|---|
| **A1** | **Monitor de collision asynchrone** | 🔴 Haute | Le TODO dans le code le dit : `detect_wheel_stopped_collision()` devrait tourner dans une thread séparée, pas bloquer `run_step()`. Actuellement, si la collision se produit entre deux cycles, elle n'est détectée qu'au cycle suivant. |
| **A2** | **Machine à états explicite** | 🟡 Moyenne | Le `run_step()` est une séquence de `if/return` implicite. Un `enum State { DRIVING, COLLISION_RECOVERY, U_TURN, WALL_PROXIMITY }` avec transitions explicites rendrait le code plus lisible et testable. |
| **A3** | **Réactiver les vérifications d'interface en mode production** | 🟡 Moyenne | Les `isinstance()` sont commentés (lignes 48-68). En mode production, ils devraient être activés (via un flag `--strict` ou `DEBUG=False`) pour attraper les erreurs d'intégration tôt. |
| **A4** | **Manœuvres non-bloquantes** | 🟡 Moyenne | Les manœuvres de recul utilisent des `time.sleep(0.1)` dans des boucles. Pendant ce temps, aucun capteur n'est lu. Une approche par machine à états non-bloquante permettrait de continuer à surveiller les capteurs pendant la manœuvre. |
| **A5** | **Paramètres de manœuvre configurables** | 🟢 Basse | Les angles (30°) et vitesses (-1.5, -2.0, 0.7, 1.5) des manœuvres sont hardcodés. devraient être dans `new-config.json`. |
| **A6** | **Historique de collision** | 🟢 Basse | Logger le nombre et la fréquence des collisions pour détecter un comportement anormal (boucle de collision). |

---

## 3. Pôle 2 : Traitement Caméra (Détection Couleur)

**Fichiers :** `code/algorithm/control_camera.py`

---

### 3.1 Rapport des Modifications

#### `control_camera.py` — Ancien vs Actuel

| Aspect | Ancien Code | Code Actuel | Pourquoi |
|---|---|---|---|
| **Seuils HSV** | Hardcodés dans le fichier (`red_brighter_lower = np.array([0, 100, 100])`) | Chargés depuis `new-config.json` via `get_config()` | Ajustable sans recompilation, calibration sur piste |
| **Enum `DetectionStatus`** | `RED_LEFT_GREEN_RIGHT`, `ONLY_RED`, etc. — lié à la couleur physique | `WALLS_ON_CORRECT_SIDE`, `LEFT_WALL_VISIBLE`, etc. — **sémantique indépendante de la couleur** | Permet de changer la couleur du mur gauche dans la config sans modifier le code |
| **Enum `ColorDetectionStatus`** | N'existait pas | Nouveau : représente ce que la caméra voit physiquement | Séparation claire entre détection physique et interprétation sémantique |
| **Conversion statut** | Directe dans `determine_detection_status()` | `color_to_detection_status()` utilise `left_wall_color` de la config | Un seul endroit pour la logique de mapping |
| **`offcenter`** | Variable globale `offcenter = 0.2` | Paramètre de la config `camera.offcenter` | Configurable |
| **`min_ratio`** | Hardcodé `min_ratio=12` | Configurable via `camera.color_min_ratio` | Ajustable selon les conditions d'éclairage |
| **`determine_detection_status` logique** | Cas redondants et mal ordonnés (ex: cas `RED_LEFT_GREEN_RIGHT` après `ONLY_RED`) | Logique simplifiée : 2 couleurs → vérifie position, 1 couleur → déduit via offcenter | L'ancien code avait des branches inaccessibles à cause de l'ordre des `elif` |
| **`create_overlay_visualization`** | Utilise `mask_r_3d` avec checks de dimensions complexes | Plus simple : overlay direct sur les channels | Code plus propre |
| **`extract_info`** | Retourne 5 valeurs | Retourne 6 valeurs avec `processing_results` (dictionnaire) | Permet la visualisation temps-réel de tous les résultats intermédiaires |

---

### 3.2 Fonctionnement Actuel

```
Frame RGB
  → convert_to_hsv()
  → create_color_masks()        (cv2.inRange, 2 plages rouge + 1 verte)
  → calculate_color_positions() (position X moyenne)
  → calculate_color_ratios()    (% pixels rouges/verts)
  → determine_detection_status()
      → si 2 couleurs : vérifie si elles sont du bon côté
      → si 1 couleur  : déduit la position via offcenter
      → si 0 couleur  : NONE
  → color_to_detection_status() (mapping couleur → sémantique)
  → Retourne (avg_r, avg_g, ratio_r, ratio_g, DetectionStatus, results)
```

---

### 3.3 Améliorations Proposées

| # | Amélioration | Priorité | Description |
|---|---|---|---|
| **B1** | **Calibration HSV dynamique** | 🟡 Moyenne | Les seuils HSV sont fixes. Un mode calibration (slider OpenCV) permettrait d'ajuster en temps réel sur la piste. Le fichier `code/calibrate_camera.py` existe déjà mais n'est pas intégré au pipeline. |
| **B2** | **Robustesse à l'éclairage** | 🟡 Moyenne | Les seuils HSV fixes sont sensibles aux changements de luminosité. Une normalisation automatique (white balance ou histogram equalization) améliorerait la robustesse. |
| **B3** | **Ratio minimum adaptatif** | 🟢 Basse | Le `min_ratio` fixe (12%) ne s'adapte pas à la distance. Plus on est loin, plus le ratio est faible. Un seuil adaptatif basé sur la distance LiDAR améliorerait la détection. |

---

## 4. Pôle 3 : Calcul de Direction (LiDAR)

**Fichiers :** `code/algorithm/control_direction.py`, `code/algorithm/control_speed.py`, `code/algorithm/constants.py`

---

### 4.1 Rapport des Modifications

#### `control_direction.py` — Ancien vs Actuel

| Aspect | Ancien Code | Code Actuel | Pourquoi |
|---|---|---|---|
| **Noyau de convolution** | `np.ones(K) / K` (uniforme) via `convolution_filter2()` | Noyau **gaussien symétrique** `exp(-0.5*(x/sigma)²)` | **Correction critique** : le noyau uniforme n'avait pas de préférence de direction mais souffrait d'artéfacts aux bords. Le noyau gaussien pondère le centre plus fortement → moins de bruit dans la sélection d'angle. |
| **`convolution_filter`** | Appelle `convolution_filter2` (noyau uniforme) comme wrapper | Implémente directement le gaussien | Suppression de l'indirection inutile |
| **`shrink_space`** | Pas de clamp des valeurs négatives | `np.clip(shrink_space_lidar, 0.0, None)` | Les distances négatives (obstacle dans la hitbox) causaient des artéfacts dans la convolution. Le clamp les élimine proprement. |
| **Cache hitbox** | Variable globale `hitbox = calculate_hitbox_polar(...)` recalculée à chaque import | Cache avec `_cached_hitbox_config` : ne recalcule que si les paramètres changent | Performance : évite de recalculer 360 intersections rayon-rectangle à chaque cycle |
| **Signature `shrink_space`** | `shrink_space(raw_lidar)` | `shrink_space(raw_lidar, config=None)` | Permet d'injecter une config de test |
| **Signature `compute_steer_from_lidar`** | `(raw_lidar) → (steer, target)` | `(shrinked_lidar, raw_lidar=None, config=None) → (steer, target, filtered_dist, filtered_angles)` | Accepte les données brutes pour `avoid_corner` ET les données shrinkées pour la convolution. Retourne plus d'info pour la visualisation. |
| **Paramètres** | Tous lus depuis `constants.py` (globales) | Tous lus depuis `config_loader` | Centralisation de la configuration |
| **Sens du delta** | Inversé (cf. Pôle 1) | Corrigé | Bug de direction |
| **Avoid corner** | `AVOID_CORNER_*` depuis `constants.py` | `config.navigation.avoid_corner_*` | Configurable |

#### `constants.py` — Ancien vs Actuel

| Aspect | Ancien | Actuel |
|---|---|---|
| | Variables globales définies manuellement | Chargées depuis `new-config.json` via `load_constants()` |
| | Pas de fonction de rechargement | `load_constants(new_filepath)` permet de recharger |

#### `control_speed.py`

Pas de changement majeur identifié dans l'ancien code fourni — le fichier actuel est identique en logique.

---

### 4.2 Fonctionnement Actuel

#### Pipeline de direction

```
raw_lidar (360 distances)
  → shrink_space()                    # Soustrait la hitbox polaire
  → convolution_filter()              # Gaussien symétrique + restriction FOV
  → compute_angle()                   # argmax + avoid_corner (delta)
  → compute_steer()                   # lerp sur table steer_factor
  → steer (consigne PWM)
```

#### Pipeline de vitesse

```
shrinked_lidar + target_angle
  → Vitesse de base : interpolation sur table (angle → vitesse)
  → Ajustement frontal : si distance frontale < seuil → ralentit/arrête
  → target_speed (m/s)
```

---

### 4.3 Améliorations Proposées

| # | Amélioration | Priorité | Description |
|---|---|---|---|
| **C1** | **Noyau de convolution calibré** | 🟡 Moyenne | Le noyau gaussien actuel est correct mais le sigma est fixe (`K/6`). Le script `lidar_calibration_sim.py` montre que la détectabilité dépend de la taille/Distance de l'obstacle. Un sigma adaptatif ou un noyau paramétrique optimisé améliorerait la détection. |
| **C2** | **Évitement de coins amélioré** | 🟡 Moyenne | `avoid_corner` utilise un balayage linéaire. Une approche par gradient (dérivée des distances brutes) détecterait les coins plus tôt et plus précisément. Attention aux imperfections LIDAR|
| **C3** | **Champ de vision configurable dynamiquement** | 🟢 Basse | Le FOV est fixé à 180°. En ligne droite, un FOV plus étroit (filtrer le bruit latéral) serait préférable. En virage serré, un FOV plus large permet de voir les sorties. |
| **C4** | **Prédiction de trajectoire** | 🟢 Basse | Actuellement réactif (argmax du scan actuel). Une prédiction basée sur les N derniers scans (filtre de Kalman ou simple moyenne glissante) lisserait la direction et éviterait les oscillations. |
| **C5** | **Supprimer `constants.py`** | 🟢 Basse | Redondant avec `config_loader.py`. Ne sert qu'au backward compatibility. Migrer entièrement vers `ConfigLoader`. |

---

## 5. Pôle 4 : Détection de Véhicules (Vision) ⭐

**Fichiers :** `code/algorithm/vehicle_detector_vision.py`, `code/algorithm/voiture_algorithm_vision.py`, `nn_vision_code/car_tracker.py`, `nn_vision_code/sensor_fusion.py`

---

### 5.1 Rapport des Modifications

Ce pôle est **entièrement nouveau**. Il n'existait pas dans l'ancien code.

| Composant | Description |
|---|---|
| `vehicle_detector_vision.py` | Wrapper qui intègre le tracker dans le pipeline `algorithm/` sans modifier les fichiers existants |
| `voiture_algorithm_vision.py` | Extension par héritage de `VoitureAlgorithm` avec étape de détection |
| `car_tracker.py` | Tracker complet : YOLOv8 (NCNN/PyTorch) + ByteTrack + fusion LiDAR |
| `sensor_fusion.py` | Module de fusion multi-capteurs (classification d'obstacles) |

**Pourquoi cette architecture :**
- **Zéro modification du code existant** — tout se fait par héritage et composition.
- **Dégradation gracieuse** — si le modèle n'est pas trouvé, la voiture fonctionne comme avant.
- **Performance** — skip frames configurable, NCNN optimisé pour Raspberry Pi.

---

### 5.2 Fonctionnement Actuel

#### `VehicleDetector`

```
Frame caméra + LiDAR + target_angle
  → Skip frames (1/N) ? → retourne cache
  → CarTracker.detect_and_track()
      → YOLOv8 (classes: car, motorcycle, bus, truck)
      → ByteTrack / IoU / Centroid tracking
      → Estimation distance (LiDAR preferred, visual fallback)
  → Filtrage spatial :
      distance ≤ 3m ET |angle - target_angle| ≤ 10°
  → Véhicule le plus proche → speed_factor
      dist ≤ stop_distance  → 0.0 (arrêt)
      stop < dist < slow    → linéaire [0.2, 1.0]
      dist ≥ slow_distance  → 1.0 (normal)
```

#### `CarTracker`

```
Frame + LiDAR
  → YOLOv8 detection (NCNN ou PyTorch)
  → Filtrage classes véhicules (COCO: 2,3,5,7)
  → Tracking (ByteTrack > Centroid > IoU)
  → Distance estimation :
      1. Fusion LiDAR : map bbox → angle LiDAR → médiane
      2. Fallback visuel : distance = K / bbox_height
  → Mise à jour historique (deque 15 observations)
  → Estimation vitesse (variation distance ou bbox)
  → Retourne List[TrackedCar]
```

#### `SensorFusion` 

Code à retester!

```
Detections caméra + LiDAR data
  → pixel_to_lidar_angle() : conversion coordonnées
  → fuse_car_detection()   : fusion bbox + LiDAR
  → fuse_color_detection() : fusion couleur + LiDAR
  → classify_lidar_obstacles() : classification par secteurs 10°
  → Retourne List[FusedObstacle]
```

---

### 5.3 Améliorations Proposées

| # | Amélioration | Priorité | Description |
|---|---|---|---|
| **D1** | **Intégrer `sensor_fusion.py` dans le pipeline principal** | 🔴 Haute | `sensor_fusion.py` existe mais n'est **pas utilisé** par `vehicle_detector_vision.py`. La fusion est faite manuellement dans `car_tracker.py`. L'intégration permettrait la classification complète d'obstacles (murs vs véhicules vs obstacles inconnus). |
| **D2** | **Optimisation NCNN sur Raspberry Pi** | 🟡 Moyenne | Réaliser un benchmark de l'inférence NCNN et voir si ça ne bloque pas la boucle principale. En utilisant ce résultat, vérifier si il est possible de diminuer le nombre d'images que l'on ignore dans la boucle principale ou s'il est possible de mettre le processus de vision sur un autre thread. Sinon, explorer l'accélération hardware (Qt pour NCNN). |
| **D3** | **Estimation de distance améliorée** | 🟡 Moyenne | Le fallback visuel `K / bbox_height` est très approximatif. Un modèle de régression simple (hauteur bbox + largeur → distance) calibré sur les données réelles serait plus précis. |
| **D4** | **ByteTrack complet** | 🟢 Basse | Actuellement, `bytetrack_ncnn.py` existe mais le suivi par IoU/centroïde est utilisé par défaut. Intégrer complètement ByteTrack améliorerait la robustesse du suivi dans les occlusions. |
| **D5** | **Filtrage temporel du speed_factor** | 🟡 Moyenne | Le `speed_factor` est recalculé à chaque frame active. Un filtre de Kalman ou une moyenne glissante sur les N derniers factors éviterait les à-coups de freinage. |
| **D6** | **Modèle entraîné sur le circuit** | 🟢 Basse | YOLOv8n (COCO) est généraliste. Un fine-tuning sur des images du circuit réel (véhicules adverses spécifiques) améliorerait la détection et réduirait les faux positifs. |
| **D7** | **Modèle de segmentation** | 🟢 Basse | Peut-être envisager de tester un modèle de segmenation pour avoir une démarcation plus fine des obstacles et objets, mais attention aux pertes de performances.|


---

## 6. Pôle 5 : Interfaces Matérielles

**Fichiers :** `code/interface_lidar.py`, `code/interface_camera.py`, `code/interface_motor.py`, `code/interface_steer.py`, `code/interface_serial.py`, `code/interface_decl.py`, `code/algorithm/interfaces.py`

---

### 6.1 Rapport des Modifications

Ces fichiers ont pour la plupart juste été adaptés pour le système de configuration ou de logging :

| Interface | Architecture clé |
|---|---|
| **LiDAR** | `multiprocessing.Process` daemon + mémoire partagée `RawArray`. Le processus fils gère la connexion RPLidar, le filtrage, la propagation des zéros et le timeout. Reconnexion automatique en cas d'erreur buffer. |
| **Caméra** | `Picamera2` sur Raspberry Pi, fallback `FakeCamera` sur PC. Rotation configurable (0/90/180/270°). |
| **Moteur** | PWM via `raspberry_pwm.py`. ESC Maverick msc-30BR-WP avec séquence de recul spéciale (brake → neutral → reverse). |
| **Direction** | Servo PWM. Conversion angle → duty cycle via `variation_rate` et `center` de la config. |
| **Série** | Thread daemon + mémoire partagée pour Arduino. Format : `ticks/ultrasonic_cm/battery_V\n`. Reconnexion automatique. |
| **Mocks** | Classes `Mock*` dans `interfaces.py` pour la simulation complète. |

---

### 6.2 Améliorations Proposées

| # | Amélioration | Priorité | Description |
|---|---|---|---|
| **E1** | **Interface LiDAR non-bloquante améliorée** | 🟡 Moyenne | Le processus fils est un daemon qui peut se bloquer sur `rplidar.RPLidar`. Un heartbeat (watchdog) permettrait de détecter un gel et forcer le redémarrage. |
| **E2** | **Contrôle moteur en boucle fermée** | 🟡 Moyenne | `RealMotorInterface.set_speed()` est en boucle ouverte (consigne PWM → pas de vérification). Un asservissement PID basé sur la vitesse réelle (ticks/s) améliorerait la précision. |
| **E3** | **Watchdog batterie** | 🟢 Basse | La tension batterie est lue mais pas exploitée dans l'algorithme. Un seuil de coupure pourrait arrêter la voiture proprement si la batterie est trop basse. |
| **E4** | **Interface unifiée** | 🟢 Basse | `interface_decl.py` et `algorithm/interfaces.py` définissent des interfaces similaires. Les fusionner éviterait la confusion. |

---

## 7. Pôle 6 : Configuration et Logs

**Fichiers :** `code/config_loader.py`, `code/algorithm/voiture_logger.py`, `code/algorithm/constants.py`

---

### 7.1 Rapport des Modifications

| Aspect | Ancien | Actuel | Pourquoi |
|---|---|---|---|
| **Configuration** | Variables globales dans `constants.py` | Dataclasses typées dans `ConfigLoader` + fichier JSON | Sécurité de type, validation, hot-reload |
| **Logs** | `print()` et `get_logger()` basique | `CentralLogger` Singleton avec fichier par capteur + sauvegarde config | Traçabilité complète : chaque session a son dossier avec tous les logs |
| **Constantes** | Directement dans le code | `new-config.json` lu au démarrage | Ajustable sans recompilation |

---

### 7.2 Améliorations Proposées

| # | Amélioration | Priorité | Description |
|---|---|---|---|
| **F1** | **Validation de config** | 🟡 Moyenne | `ConfigLoader` charge le JSON mais ne valide pas les plages (ex: `stop_distance` > 0, `convolution_size` impair). Ajouter un schéma de validation. |
| **F2** | **Supprimer `constants.py`** | 🟢 Basse | Double emploi avec `config_loader.py`. Migrer les derniers usages et supprimer. |
| **F3** | **Log structuré (JSON)** | 🟢 Basse | Les logs sont en texte libre. Un format JSON structuré faciliterait le parsing automatique pour l'analyse post-session. |

---

## 8. Pôle 7 : Analyse et Calibration (Logs)

**Fichiers :** `logs/lidar_analysis.py`, `logs/lidar_calibration_sim.py`, `logs/lidar_log_analysis.py`

---

### 8.1 Organisation

Ces scripts sont des outils **hors-ligne** pour analyser les données LiDAR enregistrées :

| Script | Rôle | Entrée |
|---|---|---|
| `lidar_analysis.py` | Visualiseur interactif avancé (pipeline production répliqué) | CSV |
| `lidar_calibration_sim.py` | Simulateur de calibration (obstacles synthétiques) | Aucune |
| `lidar_log_analysis.py` | Visualiseur simple (scatter cartésien) | `.log` brut |

#### `lidar_analysis.py`

- Ce fichier est celui qui est compatible avec le système de logs actuel qui fournit des fichiers `.csv` pour la convolution.
- Réplique exacte du pipeline production : `calculate_hitbox_polar` → `shrink_space` → `convolution_filter`.
- Analyse de clustering automatique (plus grand gap, obstacle le plus proche).
- Contrôles clavier : frame par frame + taille noyau ajustable en temps réel.

#### `lidar_calibration_sim.py`

- Simule des scans LiDAR avec obstacles de taille/distance variables.
- Table de calibration : empan angulaire et nombre de points pour chaque combinaison.
- Règle : `K ≤ 2×n_pts` → détectable, `K > 4×n_pts` → non détectable.

#### `lidar_log_analysis.py`

- Parse les `.log` bruts avec regex.
- Scatter plot cartésien simple avec contrôles frame par frame.

---

### 8.2 Améliorations Proposées

| # | Amélioration | Priorité | Description |
|---|---|---|---|
| **G1** | **Replay complet (LiDAR + Caméra + PWM)** | 🟡 Moyenne | Actuellement seul le LiDAR est replayable. Un outil qui synchronise LiDAR + caméra + commandes PWM permettrait de rejouer et déboguer des sessions complètes. |
| **G2** | **Export automatique de métriques** | 🟢 Basse | Calculer automatiquement des métriques par session : temps moyen entre collisions, distance minimale au mur, nombre de U-turns, etc. |
| **G3** | **Intégration dans le pipeline CI** | 🟢 Basse | Les scripts de calibration pourraient tourner automatiquement sur des données de référence pour vérifier que les changements de noyau n'introduisent pas de régression. |

---

## 9. Synthèse des Améliorations Proposées

### Par priorité

#### 🔴 Haute Priorité

| ID | Pôle | Amélioration |
|---|---|---|
| **A1** | Algorithme | Monitor de collision asynchrone (thread séparée) |
| **D1** | Vision | Intégrer `sensor_fusion.py` dans le pipeline principal |

#### 🟡 Moyenne Priorité

| ID | Pôle | Amélioration |
|---|---|---|
| **A2** | Algorithme | Machine à états explicite pour `run_step()` |
| **A3** | Algorithme | Réactiver vérifications interfaces en production |
| **A4** | Algorithme | Manœuvres non-bloquantes (pas de `time.sleep`) |
| **B1** | Caméra | Calibration HSV dynamique (slider OpenCV) |
| **B2** | Caméra | Robustesse à l'éclairage (normalisation) |
| **C1** | Direction | Noyau de convolution calibré (sigma adaptatif) |
| **C2** | Direction | Évitement de coins par gradient |
| **D2** | Vision | Optimisation NCNN sur Raspberry Pi |
| **D3** | Vision | Estimation de distance améliorée |
| **D5** | Vision | Filtrage temporel du speed_factor |
| **E1** | Interfaces | Watchdog processus LiDAR |
| **E2** | Interfaces | Contrôle moteur en boucle fermée (PID) |
| **F1** | Config | Validation des plages de configuration |
| **G1** | Logs | Replay complet multi-capteurs |

#### 🟢 Basse Priorité

| ID | Pôle | Amélioration |
|---|---|---|
| **A5** | Algorithme | Paramètres de manœuvre configurables |
| **A6** | Algorithme | Historique de collision |
| **B3** | Caméra | Ratio minimum adaptatif |
| **C3** | Direction | FOV dynamique |
| **C4** | Direction | Prédiction de trajectoire |
| **C5** | Direction | Supprimer `constants.py` |
| **D4** | Vision | Intégration complète ByteTrack |
| **D6** | Vision | Fine-tuning YOLOv8 sur circuit |
| **D7** | Vision | Modèle de segmentation |
| **E3** | Interfaces | Watchdog batterie |
| **E4** | Interfaces | Fusionner `interface_decl.py` et `interfaces.py` |
| **F2** | Config | Supprimer `constants.py` (redondant) |
| **F3** | Config | Logs structurés JSON |
| **G2** | Logs | Export automatique de métriques |
| **G3** | Logs | Calibration dans CI |

---

### Par dépendance

```
A2 (Machine à états)
 ├── A4 (Manœuvres non-bloquantes) — nécessite la machine à états
 ├── A1 (Collision async) — s'intègre dans la machine à états
 └── A5 (Params configurables) — naturel avec la machine à états

D1 (Intégrer sensor_fusion)
 ├── D5 (Filtrage temporel) — le fusion fournit plus de données à filtrer
 └── D3 (Distance améliorée) — le fusion valide les distances

C1 (Noyau calibré)
 └── C2 (Avoid corner par gradient) — les deux améliorent la direction
```

Il faudrait sûrement commencer par **A2** (la machine à états) qui débloque plusieurs autres améliorations, puis **D1** (intégration sensor_fusion) qui est la pièce manquante du pipeline vision.