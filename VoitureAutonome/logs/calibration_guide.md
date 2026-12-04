# LiDAR Calibration Guide: Passing the Qualification Test

This guide will teach you exactly how to calibrate your autonomous racing car to successfully navigate around an obstacle and resume its path during the qualification process.

Your main tool for this is the interactive [lidar_analysis.py] visualization.

## Step 1: Record Your Benchmark Run
Before you can tune the car, you need real-world data of the obstacle.
1. Place the obstacle on your track exactly as configured for the qualification.
2. Place the car on the track behind the obstacle.
3. Start the car so it records LiDAR data as it approaches the obstacle. (You can push it manually or run it with default algorithms).
4. Extract the generated `lidar_YYYY-MM-DD.csv` file and place it in your [lidar_data/] folder on your computer.
5. Update [lidar_analysis.py] to target this specific file:
   ```python
   FILE_PATH = "./lidar_data/lidar_XXX.csv"
   ```

## Step 2: Advanced Verification (The 3 Pro Checks)
Before trusting your setup, perform these three fundamental engineering checks to prove your detection is robust.

### Check 1: Earliest Detection (Early Reaction)
Don't wait until the car is 1m away. Scrub backward until the obstacle is roughly **3.0 meters** out.
- **Rule**: Your linear plot must *already* show a visible, shrinking valley where the obstacle sits.
- If the green line is completely flat at 3m, your kernel is smoothing away critical early-warning data, meaning the car will corner dangerously late.

### Check 2: Obstacle Valley Survival (Hitbox Contact)
As the car approaches the 1.0 - 1.5m reaction zone, evaluate the 'valley' forming on top of the obstacle.
- **Rule**: The green clearance curve **must dip strictly below 0 (negative)** inside the obstacle. 
- Negative clearance proves that the hitbox subtraction is mathematically penalizing the obstacle. If the curve remains positive inside the valley, the algorithm considers the space "free," and the car will steer directly into the cone.

### Check 3: Frame-by-Frame Stability (Oscillation Avoidance)
Advance checking frame by frame (`Right Arrow`) across 5 to 10 frames while approaching the obstacle.
- **Rule**: The chosen Target Angle (`Cible`) string must arc smoothly (e.g., `+32° -> +31° -> +30° -> +29°`).
- If the target angle wildly jumps (e.g., `+30° -> -20° -> +25°`), your car is suffering from oscillation. Increase the `CONVOLUTION_SIZE` (`S` or `+`) to smooth the jitter, re-checking that the obstacle valley still exists.

## Step 3: Interactive Tuning (The Goldilocks Zone)
Your goal is to tune the **Convolution Kernel (`K`)**. The kernel decides how aggressively the car smooths out tight gaps to avoid jitter.
- Use **`S` or `+`** to increase the kernel size.
- Use **`A` or `-`** to decrease the kernel size.

Look specifically at the **Linear Clearance Plot (Bottom Graph)** while adjusting `K`:

### Too Large Kernel (Obstacle Blindness)
If you blindly increase `K` to a very large number (e.g., `K=200`), the green clearance curve will completely flatten out, forming a single massive peak bridging across the obstacle.
- **Symptom**: The yellow "Plus grand gap" box says `Plage Bloquée` or shows an impossibly wide angle. The lime target dot points directly *through* the center of the obstacle.
- **Result**: The car will ignore the obstacle and crash straight into it.

### Too Small Kernel (Over-Sensitive Jitter)
If you decrease `K` too much (e.g., `K=11`), the green curve matches the noisy gray dots exactly. 
- **Symptom**: The green line looks jagged. If you advance frames to simulate driving forward, the steering angle (lime dot) violently bounces left and right between tiny local peaks. 
- **Result**: The car will steer erratically, wobble uncontrollably, and likely clip the wall or the obstacle due to instability.

### The Optimal Kernel (The Goldilocks Double-Peak)
Press `-` and `+` until you reach a state where:
1. The obstacle clearly splits the linear graph into **two distinct, rounded hills** .
2. The larger "hill" corresponds to the side with more space (the correct side of the obstacle to pass on).
3. As you press the Right arrow to step through 5-10 frames, the target lime dot consistently stays planted on the crest of the correct hill, guiding the car steadily around the obstacle.

## Step 4: Verification
Use the top polar plot to verify your chosen parameters are physically safe:
- Check the **Safe Corridor** (the dark lime shaded area). 
- Verify that this green "funnel" safely bends around the red dashed Hitbox.
- Look at the yellow info box. Check the **"Plus grand gap"**. Ensure the angular width of the gap is wide enough for your car (typically ≥ 20° is safe, 10–15° is incredibly risky).
- Look at the **"Obstacle le plus proche"** readout. Quantify exactly how large the object is in degrees to understand your car's optical limits.

## Step 5: Committing the Update
Once you've perfectly tuned the visualization over a sequence of 20 frames surrounding the obstacle and the car's virtual steering feels confident:
1. Open the configuration file on the Pi: [VoitureAutonome/code/new-config.json]
2. Update the variable to match your finely crafted parameter (inside the LIDAR section):
   ```json
   "convolution_size": <Your Optimal K>
   ```
3. Boot the car and watch it flawlessly conquer the qualification run!
