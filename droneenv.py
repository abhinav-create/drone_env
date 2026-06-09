import numpy as np
from controller import PositionController, AttitudeController, AngularRateController # NEW

class Drone:
    def __init__(self, dt=0.01):
        # Time tracking
        self.dt = dt
        self.time = 0.0

        # Physical Constants (The Config)
        self.mass = 0.468  # Total mass in kg
        self.gravity = 9.81  # Gravity in m/s^2
        self.arm_length = 0.225  # Length from center to motor in meters

        # Moments of Inertia
        self.Ixx = 0.00441
        self.Iyy = 0.00441
        self.Izz = 0.00842

        # 12-DOF State Vector Initialization
        # Format: [x, y, z, phi, theta, psi, dx, dy, dz, dphi, dtheta, dpsi]
        self.state = np.zeros(12, dtype=np.float64)
        hover_thrust = self.mass * self.gravity
        self.pos_controller = PositionController(hover_thrust, dt)
        self.att_controller = AttitudeController()
        self.rate_controller = AngularRateController(dt)

    def inverse_mixer(self, total_thrust, tau_phi, tau_theta, tau_psi):
        """
        Algebraically inverted from the calculate_mixer matrix.
        Converts abstract forces into 4 physical motor thrust commands.
        """
        L = self.arm_length
        c_tau = 0.01  # Yaw drag coefficient

        # Solve the 4x4 matrix inverse
        f1 = 0.25 * (total_thrust + tau_phi / L + tau_theta / L + tau_psi / c_tau)
        f2 = 0.25 * (total_thrust - tau_phi / L - tau_theta / L + tau_psi / c_tau)
        f3 = 0.25 * (total_thrust - tau_phi / L + tau_theta / L - tau_psi / c_tau)
        f4 = 0.25 * (total_thrust + tau_phi / L - tau_theta / L - tau_psi / c_tau)

        # Motors cannot pull downwards (min 0) and have a max limit
        return np.clip([f1, f2, f3, f4], 0.0, 15.0)

    def run_cascade(self, target_pos, target_yaw):
        """
        Executes the 3 nested control loops and returns the physical motor commands.
        """
        # 1. Outer Loop (Position) -> Outputs desired thrust and tilt
        target_thrust, target_phi, target_theta = self.pos_controller.update(
            target_pos, self.state[0:3], self.state[5]
        )

        # 2. Middle Loop (Attitude) -> Outputs desired rotation speeds
        target_angles = (target_phi, target_theta, target_yaw)
        target_rates = self.att_controller.update(target_angles, self.state[3:6])

        # 3. Inner Loop (Rate) -> Outputs desired body torques
        tau_phi, tau_theta, tau_psi = self.rate_controller.update(
            target_rates, self.state[9:12]
        )

        # 4. Map torques to motors
        return self.inverse_mixer(target_thrust, tau_phi, tau_theta, tau_psi)



    def calculate_positional_dynamics(self, total_thrust, phi, theta, psi):
        """
        Calculates the linear accelerations (x, y, z) based on total thrust and current attitude.

        Inputs:
            total_thrust (float): The combined upward force from all 4 motors (T).
            phi (float): Roll angle in radians.
            theta (float): Pitch angle in radians.
            psi (float): Yaw angle in radians.

        Returns:
            tuple: (ddx, ddy, ddz) - The linear accelerations in m/s^2.
        """
        # Equation 1: m*ddx = T * (sin(phi)*sin(psi) + cos(phi)*sin(theta)*cos(psi))
        ddx = (total_thrust / self.mass) * (np.sin(phi) * np.sin(psi) +
                                            np.cos(phi) * np.sin(theta) * np.cos(psi))

        # Equation 2: m*ddy = T * (-sin(phi)*cos(psi) + cos(phi)*sin(theta)*sin(psi))
        ddy = (total_thrust / self.mass) * (-np.sin(phi) * np.cos(psi) +
                                            np.cos(phi) * np.sin(theta) * np.sin(psi))

        # Equation 3: m*ddz = T * (cos(phi)*cos(theta)) - m*g
        # Note: We divide the whole right side by mass, isolating ddz.
        ddz = (total_thrust / self.mass) * (np.cos(phi) * np.cos(theta)) - self.gravity

        return ddx, ddy, ddz

    def calculate_rotational_dynamics(self, tau_phi, tau_theta, tau_psi, phi, theta, psi, dphi, dtheta, dpsi):
        """
        Calculates the angular accelerations (phi, theta, psi) based on motor torques and current attitude/rates.

        Inputs:
            tau_phi, tau_theta, tau_psi: Torques from the B matrix (Roll, Pitch, Yaw).
            phi, theta, psi: Current Euler angles in radians.
            dphi, dtheta, dpsi: Current angular velocities in rad/s.

        Returns:
            tuple: (ddphi, ddtheta, ddpsi) - The angular accelerations in rad/s^2.
        """
        # 1. Pre-compute Sine (S) and Cosine (C) terms to match the slide's notation exactly
        c_phi, s_phi = np.cos(phi), np.sin(phi)
        c_theta, s_theta = np.cos(theta), np.sin(theta)

        # Pre-compute squared terms for cleaner formulas
        c_phi2, s_phi2 = c_phi ** 2, s_phi ** 2
        c_theta2, s_theta2 = c_theta ** 2, s_theta ** 2

        # Extract Inertia constants for readability
        Ixx, Iyy, Izz = self.Ixx, self.Iyy, self.Izz

        # 2. Build the Inertia Matrix (J) exactly as shown in the slide
        J = np.array([
            [Ixx, 0.0, -Ixx * s_theta],
            [0.0, Iyy * c_phi2 + Izz * s_phi2, (Iyy - Izz) * c_phi * s_phi * c_theta],
            [-Ixx * s_theta, (Iyy - Izz) * c_phi * s_phi * c_theta,
             Ixx * s_theta2 + Iyy * s_phi2 * c_theta2 + Izz * c_phi2 * c_theta2]
        ])

        # 3. Build the Coriolis Matrix (C) exactly term-by-term from the slide
        # Row 1
        C11 = 0.0
        C12 = (Iyy - Izz) * (dtheta * c_phi * s_phi + dpsi * s_phi2 * c_theta) + (
                    Izz - Iyy) * dpsi * c_phi2 * c_theta - Ixx * dpsi * c_theta
        C13 = (Izz - Iyy) * dpsi * c_phi * s_phi * c_theta2

        # Row 2
        C21 = (Izz - Iyy) * (dtheta * c_phi * s_phi + dpsi * s_phi * c_theta) + (
                    Iyy - Izz) * dpsi * c_phi2 * c_theta + Ixx * dpsi * c_theta
        C22 = (Izz - Iyy) * dphi * c_phi * s_phi
        C23 = -Ixx * dpsi * s_phi * c_theta + Iyy * dpsi * s_phi2 * s_theta * c_theta + Izz * dpsi * c_phi2 * s_theta * c_theta

        # Row 3
        C31 = (Iyy - Izz) * dpsi * c_theta2 * s_phi * c_phi - Ixx * dtheta * c_theta
        C32 = (Izz - Iyy) * (dtheta * c_phi * s_phi * s_theta + dphi * s_phi2 * c_theta) + (
                    Iyy - Izz) * dphi * c_phi2 * c_theta + Ixx * dpsi * s_theta * c_theta - Iyy * dpsi * s_phi2 * s_theta * c_theta - Izz * dpsi * c_phi2 * s_theta * c_theta
        C33 = (
                          Iyy - Izz) * dphi * c_phi * s_phi * c_theta2 - Iyy * dtheta * s_phi2 * c_theta * s_theta - Izz * dtheta * c_phi2 * c_theta * s_theta + Ixx * dtheta * c_theta * s_theta

        C_matrix = np.array([
            [C11, C12, C13],
            [C21, C22, C23],
            [C31, C32, C33]
        ])

        # 4. Solve the equation: J*dd_eta + C*d_eta = B
        # Rearranged to solve for dd_eta (double derivatives of angles): dd_eta = J^-1 * (B - C*d_eta)

        B = np.array([tau_phi, tau_theta, tau_psi])
        eta_dot = np.array([dphi, dtheta, dpsi])

        # Calculate the right side of the rearranged equation
        rotational_forces = B - np.dot(C_matrix, eta_dot)

        # Use NumPy's linear algebra solver to find the angular accelerations (faster and safer than manual inverse)
        ddeta = np.linalg.solve(J, rotational_forces)

        # Return dd_phi, dd_theta, dd_psi
        return ddeta[0], ddeta[1], ddeta[2]

    def calculate_mixer(self, motor_thrusts):
        """
        Converts 4 individual motor thrusts into total thrust and body torques.
        Assumes a standard X-configuration quadcopter.

        Inputs:
            motor_thrusts: [f1, f2, f3, f4] in Newtons.
                           Index 0 (f1) = Front-Right (Clockwise)
                           Index 1 (f2) = Rear-Left   (Clockwise)
                           Index 2 (f3) = Front-Left  (Counter-Clockwise)
                           Index 3 (f4) = Rear-Right  (Counter-Clockwise)
        """
        f1, f2, f3, f4 = motor_thrusts

        # 1. Total Thrust (Z-axis lift)
        total_thrust = f1 + f2 + f3 + f4

        # 2. Roll Torque (tau_phi) -> Tilts Left/Right
        # Right motors (f1, f4) vs Left motors (f2, f3)
        tau_phi = self.arm_length * (f1 - f2 - f3 + f4)

        # 3. Pitch Torque (tau_theta) -> Tilts Front/Back
        # Front motors (f1, f3) vs Rear motors (f2, f4)
        tau_theta = self.arm_length * (f1 - f2 + f3 - f4)

        # 4. Yaw Torque (tau_psi) -> Spins on Z-axis
        # Clockwise diagonal (f1, f2) vs Counter-Clockwise diagonal (f3, f4)
        tau_psi = 0.01 * (f1 + f2 - f3 - f4)

        return total_thrust, tau_phi, tau_theta, tau_psi

    def step(self, motor_thrusts):
        """
        Advances the simulation by one timestep.

        Inputs:
            motor_thrusts: array or list of 4 motor thrusts in Newtons [f1, f2, f3, f4]

        Returns:
            numpy array: A copy of the new 12-DOF state vector.
        """
        # 1. Unpack current state
        # Positions: x, y, z
        # Angles: phi, theta, psi
        phi, theta, psi = self.state[3], self.state[4], self.state[5]

        # Angular velocities: dphi, dtheta, dpsi
        dphi, dtheta, dpsi = self.state[9], self.state[10], self.state[11]

        # 2. The Mixer
        # Convert the 4 individual motor thrusts into total thrust and 3-axis torques
        total_thrust, tau_phi, tau_theta, tau_psi = self.calculate_mixer(motor_thrusts)

        # 3. Calculate Accelerations (The Black Boxes)
        # Call the positional dynamics function
        ddx, ddy, ddz = self.calculate_positional_dynamics(total_thrust, phi, theta, psi)

        # Call the rotational dynamics function
        ddphi, ddtheta, ddpsi = self.calculate_rotational_dynamics(
            tau_phi, tau_theta, tau_psi, phi, theta, psi, dphi, dtheta, dpsi
        )

        # Pack accelerations into arrays for clean math
        linear_accel = np.array([ddx, ddy, ddz])
        angular_accel = np.array([ddphi, ddtheta, ddpsi])

        # 4. Numerical Integration (Euler Method)
        # Update velocities first (v_new = v_old + a * dt)
        self.state[6:9] += linear_accel * self.dt
        self.state[9:12] += angular_accel * self.dt

        # Update positions using the NEW velocities (p_new = p_old + v_new * dt)
        self.state[0:3] += self.state[6:9] * self.dt
        self.state[3:6] += self.state[9:12] * self.dt

        # 5. Advance the simulation clock
        self.time += self.dt

        return self.state.copy()


if __name__ == "__main__":
    # Initialize the drone at 2.0 meters altitude so it has room to maneuver
    drone = Drone(dt=0.01)
    drone.state[2] = 2.0

    # Calculate exact force per motor to fight gravity
    hover = (drone.mass * drone.gravity) / 4.0

    print("--- ROTATIONAL TO TRANSLATIONAL COUPLING TEST ---")
    print(
        f"Start -> Alt: {drone.state[2]:.2f}m | Pitch: 0.0° | X-Pos: {drone.state[0]:.2f}m | X-Vel: {drone.state[6]:.2f}m/s")

    # Apply Unbalanced Forces: Pitch Forward
    # Decrease Front motors (f1, f2), Increase Rear motors (f3, f4)
    # Total thrust remains exactly equal to gravity (hover * 4)
    # Apply Unbalanced Forces: Pitch Forward
    # Decrease Front motors (f1, f3), Increase Rear motors (f2, f4)
    # Array order: [f1, f2, f3, f4]
    pitch_forward_forces = [hover - 0.2, hover + 0.2, hover - 0.2, hover + 0.2]

    print("\nApplying forward pitch command for 0.5 seconds...")
    for step in range(1, 51):
        current_state = drone.step(pitch_forward_forces)

        # Print telemetry every 10 steps (0.1 seconds)
        if step % 10 == 0:
            z_alt = current_state[2]
            pitch_deg = np.degrees(current_state[4])  # Convert theta to degrees
            x_pos = current_state[0]
            x_vel = current_state[6]
            time = step * 0.01
            print(
                f"T={time:.1f}s -> Alt: {z_alt:.4f}m | Pitch: {pitch_deg:>6.2f}° | X-Pos: {x_pos:.4f}m | X-Vel: {x_vel:.4f}m/s")