# Résumé des Modifications du Code

Ce document détaille toutes les modifications effectuées jusqu'à présent (notamment dans `code/main.py`, `code/interface_lidar.py` et `code/interface_serial.py`) pour rendre le système robuste, compatible avec le Raspberry Pi, et fonctionnel en mode simulation sur un PC.

## 1. Correction des Imports (Chemins et Noms)

- **Fichier modifié :** `code/main.py`
- **Fonction/Section :** En-tête du fichier (Déclarations `import`)
- **Modification :** Retrait du préfixe `code.` et du sous-dossier inexistant `Interfaces.` (par exemple, passage de `from code.Interfaces.interface_serial` à `from interface_serial`).
- **Utilité :** Lorsque vous exécutez le code depuis le répertoire `code/` (`python main.py`), Python ne trouve pas de module nommé `code.`. L'ancien chemin provoquait un plantage immédiat (`ModuleNotFoundError`).
- **Pourquoi cela ne casse rien :** Cela aligne simplement le code avec la véritable architecture de votre système de fichiers.

## 2. Instanciation Sécurisée du LiDAR (Retrait de la fonction fictive)

- **Fichier modifié :** `code/main.py`
- **Fonction/Section :** Fonction `main()`
- **Modification :** Remplacement de l'appel à la fonction inexistante `create_lidar_interface()` par des appels directs à `MockLiDarInterface()` (si simulation) et `RPLidarReader()` (si matériel réel).
- **Utilité :** `create_lidar_interface` n'existait nulle part dans le code, ce qui causait une erreur "Undefined function".
- **Pourquoi cela ne casse rien :** `MockLiDarInterface` et `RPLidarReader` implémentent toutes les deux l'interface abstraite globale `LiDarInterface`. L'algorithme principal ne voit aucune différence.

## 3. Ajout de l'Interface Console

- **Fichier modifié :** `code/main.py`
- **Fonction/Section :** Fonction `main()` (paramètres de `VoitureAlgorithm`)
- **Modification :** Remplacement de `console=None` par `console=ColorConsoleInterface()`.
- **Utilité :** L'algorithme (`voiture_algorithm.py`) appelle très souvent `self.console.print_to_console()`. S'il reçoit `None`, le code s'arrête instantanément avec une `AttributeError`.
- **Pourquoi cela ne casse rien :** Cela respecte la signature stricte exigée par `VoitureAlgorithm.__init__`.

## 4. Formatage du Dictionnaire pour la Visualisation Caméra

- **Fichier modifié :** `code/main.py`
- **Fonction/Section :** Boucle infinie `while(True)` de la fonction `main()`
- **Modification :** Remplacement de `viz_mgr.update_camera(I_Camera.get_camera_frame())` par `viz_mgr.update_camera({'frame': I_Camera.get_camera_frame()})`.
- **Utilité :** La classe `CameraVisualizer` dans `visualization_manager.py` exige spécifiquement un dictionnaire contenant une clé `'frame'`. Passer un simple array NumPy brut (l'image) faisait planter Matplotlib.
- **Pourquoi cela ne casse rien :** Cela alimente l'API de visualisation exactement avec la structure de données attendue.

## 5. Abstraction Matérielle (Mocks) via `--simulation`

- **Fichier modifié :** `code/main.py`
- **Fonction/Section :** Fonction `main()`, bloc d'initialisation des interfaces matérielles
- **Modification :** Détection de l'argument `--simulation`. Si actif, instancie `MockSteerInterface()`, `MockMotorInterface()`, etc. Sinon, instancie les vrais composants matériels (`RealSteerInterface`, `RealMotorInterface`).
- **Utilité :** Permet de lancer et tester entièrement le script sur votre propre PC (Windows/Linux) sans que le code ne plante en cherchant les broches matérielles I2C (pour la direction) ou PWM (pour le moteur) exclusives au Raspberry Pi.
- **Pourquoi cela ne casse rien :** L'emboîtement se fait uniquement si `is_simulation == True`. En temps normal sur le Pi (`is_simulation == False`), ce chemin est totalement ignoré et on initie les vrais moteurs.

## 6. Prévention des Plantages de Bureau Sans Tête (Raspberry Pi SSH)

- **Fichier modifié :** `code/main.py`
- **Fonction/Section :** Instanciation de `VisualizationManager` et exécution de `viz_mgr.show_all()`
- **Modification :** L'initialisation des fenêtres `matplotlib.pyplot` et l'appel de `.show_all()` ont été cachés derrière la variable `if is_simulation:`.
- **Utilité :** Lorsqu'on lance Python en SSH sur le Raspberry Pi (sans écran branché en HDMI directe), tenter de dessiner une interface graphique fait planter le script avec une erreur `$DISPLAY` introuvable. Cette condition permet aux capteurs de tourner sur le vrai Pi sans s'interrompre, tout en gardant une interface visuelle pour débugger au chaud depuis son PC de bureau.
- **Pourquoi cela ne casse rien :** Le `VisualizationManager` est optionnel pour l'algorithme de la voiture autonome et sert purement d'affichage pour les développeurs. S'il n'est pas instancié en mode matériel, la voiture roule quand même parfaitement sans perte de vitesse de calcul !

## 7. Délégation de la Vue Locale LiDAR au VizManager

- **Fichier modifié :** `code/interface_lidar.py`
- **Fonction/Section :** Fonctions `_plot_process_function`, `start_live_plot` et l'import `algorithm_visualizer`.
- **Modification :** Désactivation de la fonction de plot isolée (mise en commentaires). L'outil ne tente plus de dessiner son propre plot Maptlotlib indépendamment.
- **Utilité :** Cette logique redondante posait des soucis de collision et risquait de faire planter l'exécution pure (Headless) sur Raspberry Pi à cause des restrictions d'affichage `$DISPLAY`.
- **Pourquoi cela ne casse rien :** La visualisation en temps réel reste garantie : elle est maintenant de la responsabilité centrale du `VisualizationManager` depuis le `main.py`. Les données LiDAR partagées continuent d'être lues par l'algorithme de manière tout aussi performante.

## 8. Robustesse de la Connexion Série (Auto-Reconnexion)

- **Fichier modifié :** `code/interface_serial.py`
- **Fonction/Section :** Fonction `_run_serial_monitor` et classes interfaces de données.
- **Modification :** Refonte de la fonction de lecture série via une boucle `while True` parent avec détection des exceptions `serial.SerialException`. Ajout d'une pause de 2 secondes avant chaque tentative de reconnexion au port. Création d'une sous fonction `_parse_and_store` pour la propreté. 
- **Utilité :** Prévient le crash brutal et l'arrêt du processus Python principal en cas de déconnexion temporaire du câble USB Arduino, d'un appel mal structuré, d'un reset intempestif de la carte, ou suite à de fortes variabilités de puissance du moteur principal de la voiture qui causerait une chute de tension USB. La voiture continuera à rouler.
- **Pourquoi cela ne casse rien :** La signature de l'API avec le reste du projet est préservée (`start_serial_monitor` importée via le Main). Les autres fichiers consomment toujours passivement de la RAM partagée pour obtenir la vitesse `get_speed()`, sans interférer avec les actions de relance et de sécurisation internes du thread série !

## 9. Migration vers une Configuration Dynamique (`ConfigLoader`)

- **Fichier modifié :** `code/config_loader.py`
- **Fonction/Section :** Classes internes (`SteeringConfig`, `MotorConfig`, `NavigationConfig`)
- **Modification :** Ajout de propriétés dynamiques (`@property`) pour générer les matrices NumPy (ex: `steer_factor`, `speed_factor_dist`) à partir de limites configurables, en gardant toute la logique lourde isolée.
- **Utilité :** Permet d'encapsuler la création des tableaux mathématiques dans l'objet de configuration, rendant la configuration totalement paramétrable depuis un fichier JSON (`config.json`) plutôt que via des données fixes "en dur" dans le script.
- **Pourquoi cela ne casse rien :** L'objet retourné reproduit exactement le comportement formel des anciens tableaux NumPy bruts et conserve les performances, en s'appuyant sur l'architecture robuste originelle.

## 10. Refactorisation de l'Algorithme de Décision 

- **Fichiers modifiés :** `code/algorithm/control_direction.py`, `code/algorithm/control_speed.py`, `code/algorithm/voiture_algorithm.py`
- **Fonction/Section :** Implémentations d'aide mathématique (hitbox) et logique principale (`VoitureAlgorithm.run_step`, gestion des marches arrières)
- **Modification :** Remplacement total des imports statiques issus du fichier `constants.py` par l'injection de classe (`get_config()`). Mise en cache intelligente de la génération complexe de "Hitbox" polaire (`_cached_hitbox`) dans `control_direction.py`.
- **Utilité :** C'était le prérequis pour calibrer et adapter la voiture de manière programmatique à distance (et à l'aide d'interface grapique) de façon très propre, sans polluer la logique métier (business logic).
- **Pourquoi cela ne casse rien :** Le code gagne en stabilité. Les requêtes lourdes (Hitbox) ne s'exécutent jamais sauf si l'opérateur modifie volontairement ses dimensions (`w`, `h1`, `h2`) dans le fichier JSON en cours de session. 

## 11. Purification des Dépendances Matérielles / Pilotes 

- **Fichiers modifiés :** `code/interface_motor.py`, `code/interface_steer.py`, `code/interface_lidar.py`, `code/interface_serial.py`
- **Fonction/Section :** Initialisation (`__init__`) et exécution des composants physiques
- **Modification :** Retrait total de la dépendance à `algorithm.constants`. L'appel des variables nécessaires pour l'amorçage matériel passe par une lecture asynchrone sécurisée du JSON en se basant sur les attributs objets (`config.motor.neutral_dc`, `config.lidar.baudrate`...).
- **Utilité :** L'intégrité de la logique du pilote matériel ne dépend plus de structures de variables Python flottantes arbitraires. La reconnexion d'interfaces s'enrichit de bases propres.
- **Pourquoi cela ne casse rien :** Les pilotes reprennent systématiquement des comportements d'usine "de sécurité par défaut" si le parser venait à perdre un attribut ! De plus, cette approche respecte la séparation des préoccupations.

## 12. Finalisation et Complétude de la Simulation (Mocks)

- **Fichiers modifiés :** `code/algorithm/interfaces.py`, `code/main.py`
- **Fonction/Section :** Objets abstraits (`MockSteerInterface`, `MockMotorInterface`, `MockCameraInterface`) 
- **Modification :** Implémentation correcte des méthodes abstraites obligatoires vacantes comme `stop()` ou `get_resolution()` permettant de respecter enfin les stricts contrats d'interface (`Abstract Base Classes`). Dé-référencement total de l'usage statique de `load_constants()` dans `main.py`.
- **Utilité :** Rend l'exécution du mode fantôme virtuel (`python main.py --simulation`) d'une exceptionnelle robustesse (plus d'exceptions soulevées au démarrage) de manière à tester/débugger infiniment la vision logicielle ou l'évitement radar sur d'autres PC sans impliquer la quincaillerie physique de la vraie voiture !
- **Pourquoi cela ne casse rien :** Ces faux composants ne s'injectent de toute façon qu'à l'allumage avec le drapeau optionnel `--simulation` activé et servent simplement de substitution transparente.

---

## 13. Refactorisation Complète de `control_camera.py` *(2026-04-04)*

- **Fichiers modifiés :** `code/algorithm/control_camera.py`, `code/algorithm/voiture_algorithm.py`, `code/test_system_mock.py`, `code/test_control_camera.py`

### 13.1 Double Enum : séparation perception / sémantique

- **Modification :** Ajout d'un nouveau enum `ColorDetectionStatus` qui représente ce que la **caméra voit physiquement** (quelle couleur est à gauche/droite). L'enum `DetectionStatus` représente maintenant ce que ça **signifie pour l'algorithme** (quel mur est visible). Les deux sont reliés par la fonction `color_to_detection_status()`.
- **Utilité :** Avant cette séparation, la logique de mapping couleur→mur était implicite et dupliquée. Désormais, le seul endroit qui sait que « vert = mur gauche » est `color_to_detection_status()`, controlé par `config.camera.left_wall_color`.
- **Pourquoi cela ne casse rien :** L'API publique (`DetectionStatus`, `extract_info`) reste inchangée pour `voiture_algorithm.py`.

### 13.2 Nommage sémantique de `DetectionStatus`

- **Modification :** Les membres de `DetectionStatus` ont été renommés pour ne plus contenir de références aux couleurs :

  | Ancien nom              | Nouveau nom                |
  |-------------------------|----------------------------|
  | `RED_LEFT_GREEN_RIGHT`  | `WALLS_ON_CORRECT_SIDE`    |
  | `GREEN_LEFT_RED_RIGHT`  | `WALLS_ON_WRONG_SIDE`      |
  | `ONLY_RED`              | `RIGHT_WALL_VISIBLE`       |
  | `ONLY_GREEN`            | `LEFT_WALL_VISIBLE`        |

- **Utilité :** Le code de l'algorithme (`voiture_algorithm.py`) ne doit pas savoir quelle couleur correspond à quel mur. Il doit seulement savoir si le mur gauche ou le mur droit est visible.
- **Fichiers impactés :** `control_camera.py`, `voiture_algorithm.py`, `test_system_mock.py`, `test_control_camera.py`.

### 13.3 Déduction de position avec `offcenter`

- **Modification :** Quand une seule couleur est détectée, `determine_detection_status()` utilise la position horizontale (`avg_r` ou `avg_g`) et le paramètre `offcenter` (depuis la config) pour **déduire la position du deuxième mur** par inférence géométrique.
- **Utilité :** L'ancienne version retournait simplement `ONLY_RED` ou `ONLY_GREEN` sans exploiter l'information de position. La nouvelle version peut déterminer si la voiture est en train de s'approcher d'un coin même quand un seul mur est visible.
- **Signature :** `determine_detection_status(width, offcenter, avg_r, avg_g, ratio_r, ratio_g, min_ratio=None)`

### 13.4 Configuration dynamique (fin des valeurs hardcodées)

- **Modification :** Les seuils HSV (rouge/vert) et le ratio minimal de détection sont maintenant chargés depuis `get_config().camera` :
  - `red_brighter_hsv_lower/upper`
  - `red_darker_hsv_lower/upper`
  - `green_hsv_lower/upper`
  - `min_detection_ratio`
  - `offcenter`
- **Utilité :** Les paramètres peuvent être ajustés dans `new-config.json` sans toucher au code source.
- **Pourquoi cela ne casse rien :** Les valeurs par défaut dans `CameraConfig` (`config_loader.py`) reproduisent exactement les anciennes valeurs hardcodées.

### 13.5 Simplification de `create_overlay_visualization`

- **Modification :** Suppression des conversions intermédiaires inutiles vers un masque 3D. Le nouveau code utilise l'indexation booléenne NumPy directement :
  ```python
  # Avant (verbeux)
  mask_r_3d = np.zeros(vis_frame.shape, ...)
  mask_r_3d[:,:,0] = mask_r
  red_overlay[:,:,2][mask_r_3d[:,:,0] > 0] = 255

  # Après (direct)
  red_overlay[mask_r > 0] = (0, 0, 255)
  ```
- **Utilité :** Code plus lisible, légèrement plus performant.

### 13.6 Tests dédiés (`test_control_camera.py`)

- **Modification :** Création d'un fichier de test unitaire complet pour `control_camera.py` utilisant des frames RGB **synthétiques** (aucune caméra réelle nécessaire).
- **Couverture :** 48 tests couvrant les 9 fonctions publiques du module.

## 14. Système 100% Configurable et Compatibilité Raspi (2026-04-04)

- **Fichiers modifiés :** `code/main.py`, `code/config_loader.py`, `code/new-config.json`, `code/algorithm/voiture_logger.py`
- **Modification :** 
    - **Suppression des constantes hardcodées** : Toutes les variables comme `FIELD_OF_VIEW_DEG`, les ports série (`/dev/ttyUSB0`, `/dev/ttyACM0`), et les fréquences PWM sont désormais lues exclusivement depuis `new-config.json`.
    - **Uniformisation du nom de fichier** : Le système utilise maintenant `new-config.json` par défaut partout (Lidars, Moteurs, Logger).
    - **Sécurisation du démarrage** : Correction d'un crash potentiel dans `main.py` dû à une variable de FOV non définie.
- **Utilité :** Permet de changer de port USB ou de modifier l'angle de vue du Lidar sans jamais ouvrir un fichier `.py`. C'est essentiel pour le déploiement rapide sur la voiture physique.
- **Pourquoi cela ne casse rien :** Les valeurs par défaut dans le code correspondent aux branchements physiques réels de la voiture.
