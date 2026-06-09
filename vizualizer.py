import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Import YOUR physics engine
from droneenv import Drone

# Disable Matplotlib's default keyboard shortcuts so they don't hijack the drone
plt.rcParams['keymap.save'].remove('s')
plt.rcParams['keymap.quit'].remove('q')
plt.rcParams['keymap.fullscreen'].remove('f')


def get_rotation_matrix(phi, theta, psi):
    """Calculates the 3D rotation matrix from Euler angles (Roll, Pitch, Yaw)."""
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(phi), -np.sin(phi)],
        [0, np.sin(phi), np.cos(phi)]
    ])
    Ry = np.array([
        [np.cos(theta), 0, np.sin(theta)],
        [0, 1, 0],
        [-np.sin(theta), 0, np.cos(theta)]
    ])
    Rz = np.array([
        [np.cos(psi), -np.sin(psi), 0],
        [np.sin(psi), np.cos(psi), 0],
        [0, 0, 1]
    ])
    return Rz @ Ry @ Rx


# 1. Initialize the Physics Engine
physics_dt = 0.01
drone = Drone(dt=physics_dt)
drone.state[2] = 2.0  # Start 2 meters in the air

# 2. Setup Keyboard State
keys_pressed = set()


def on_press(event):
    keys_pressed.add(event.key)


def on_release(event):
    if event.key in keys_pressed:
        keys_pressed.remove(event.key)


# 3. Setup Matplotlib 3D Figure
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
fig.canvas.mpl_connect('key_press_event', on_press)
fig.canvas.mpl_connect('key_release_event', on_release)

# Define the drone's chassis
L = drone.arm_length
arm_points_body = np.array([
    [L, -L, 0],  # Motor 1 (Front-Right)a
    [-L, L, 0],  # Motor 2 (Rear-Left)
    [L, L, 0],  # Motor 3 (Front-Left)
    [-L, -L, 0]  # Motor 4 (Rear-Right)
]).T

# Create empty plot lines for the arms
line_arm12, = ax.plot([], [], [], 'r-', lw=3, label="M1-M2 Axis (Red=Front-Right/Rear-Left)")
line_arm34, = ax.plot([], [], [], 'b-', lw=3, label="M3-M4 Axis (Blue=Front-Left/Rear-Right)")
text_telemetry = fig.text(0.05, 0.85, "", fontsize=10, family='monospace', verticalalignment='top')

# --- NEW: GLOBAL TARGET WAYPOINT ---
target_pos = np.array([0.0, 0.0, 2.0])
target_yaw = 0.0


def update(frame):
    global target_pos, target_yaw

    # --- A. READ INPUTS (Move the Waypoint) ---
    speed = 0.05  # How fast the target moves per frame

    # Z-Axis (Altitude)
    if 'up' in keys_pressed:   target_pos[2] += speed
    if 'down' in keys_pressed: target_pos[2] -= speed

    # X-Axis (Forward/Back)
    if 'w' in keys_pressed:    target_pos[0] += speed
    if 's' in keys_pressed:    target_pos[0] -= speed

    # Y-Axis (Left/Right)
    if 'a' in keys_pressed:    target_pos[1] += speed
    if 'd' in keys_pressed:    target_pos[1] -= speed

    # Yaw
    if 'q' in keys_pressed:    target_yaw += 0.1
    if 'e' in keys_pressed:    target_yaw -= 0.1

    # Don't let the target go below the floor
    if target_pos[2] < 0:
        target_pos[2] = 0.0

    # --- B. ADVANCE PHYSICS VIA CASCADE ---
    for _ in range(4):
        # 1. Ask the PID controllers what the motors should do to reach the target
        motor_forces = drone.run_cascade(target_pos, target_yaw)

        # 2. Step the physics engine forward
        drone.step(motor_forces)

        # 3. Ground collision logic
        if drone.state[2] <= 0.0:
            drone.state[2] = 0.0
            drone.state[6:12] = 0.0  # Kill velocities
            drone.state[3:5] = 0.0  # Flatten pitch/roll

    # --- C. UPDATE VISUALS ---
    x, y, z = drone.state[0:3]
    phi, theta, psi = drone.state[3:6]

    # Rotate arms based on current attitude
    R = get_rotation_matrix(phi, theta, psi)
    arms_inertial = R @ arm_points_body

    # Shift to drone's current position in space
    m1 = arms_inertial[:, 0] + [x, y, z]
    m2 = arms_inertial[:, 1] + [x, y, z]
    m3 = arms_inertial[:, 2] + [x, y, z]
    m4 = arms_inertial[:, 3] + [x, y, z]

    # Draw the cross configuration
    line_arm12.set_data([m1[0], m2[0]], [m1[1], m2[1]])
    line_arm12.set_3d_properties([m1[2], m2[2]])

    line_arm34.set_data([m3[0], m4[0]], [m3[1], m4[1]])
    line_arm34.set_3d_properties([m3[2], m4[2]])

    # Make the camera track the drone
    window = 3.0
    ax.set_xlim(x - window, x + window)
    ax.set_ylim(y - window, y + window)
    ax.set_zlim(0, max(5, z + window))

    # Update heads-up display to show both Target and Current states
    telem = (f"=== TARGET WAYPOINT ===\n"
             f"T-X:   {target_pos[0]:>6.2f} m\n"
             f"T-Y:   {target_pos[1]:>6.2f} m\n"
             f"T-Z:   {target_pos[2]:>6.2f} m\n"
             f"T-Yaw: {np.degrees(target_yaw):>6.1f} °\n\n"
             f"=== DRONE TELEMETRY ===\n"
             f"X:     {x:>6.2f} m\n"
             f"Y:     {y:>6.2f} m\n"
             f"Z:     {z:>6.2f} m\n"
             f"Roll:  {np.degrees(phi):>6.1f} °\n"
             f"Pitch: {np.degrees(theta):>6.1f} °\n"
             f"Yaw:   {np.degrees(psi):>6.1f} °")
    text_telemetry.set_text(telem)

    return line_arm12, line_arm34, text_telemetry


# Set static plot labels
ax.set_xlabel('X (meters)')
ax.set_ylabel('Y (meters)')
ax.set_zlabel('Z (Altitude)')
ax.set_title("Autonomous PID Flight Visualizer")
ax.legend(loc='lower right', fontsize=8)

# Start loop (interval=40ms targets ~25 FPS)
ani = FuncAnimation(fig, update, interval=40, blit=False, cache_frame_data=False)
plt.show()