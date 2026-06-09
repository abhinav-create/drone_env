import numpy as np


class PIDController:
    """
    A generic discrete-time PID controller with integral anti-windup.
    """

    def __init__(self, Kp, Ki, Kd, limit_i, dt):
        self.Kp = float(Kp)
        self.Ki = float(Ki)
        self.Kd = float(Kd)
        self.limit_i = float(limit_i)
        self.dt = float(dt)

        # Memory states for discrete time integration and derivation
        self.integral_error = 0.0
        self.previous_error = 0.0

    def update(self, setpoint, current_value):
        """
        Calculates the PID output for the current timestep.
        """
        # 1. The Error
        error = setpoint - current_value

        # 2. Proportional (P) - The Spring
        P = self.Kp * error

        # 3. Integral (I) - The Memory
        self.integral_error += error * self.dt

        # ANTI-WINDUP: Clamp the accumulated error memory
        self.integral_error = np.clip(self.integral_error, -self.limit_i, self.limit_i)
        I = self.Ki * self.integral_error

        # 4. Derivative (D) - The Damper
        # Rate of change of the error
        derivative = (error - self.previous_error) / self.dt
        D = self.Kd * derivative

        # Store current error for the next loop's D-term
        self.previous_error = error

        # 5. Final Output
        return P + I + D


class AngularRateController:
    """
    The Inner Loop: Stabilizes the drone's rotational speeds.
    Outputs the desired rotational torques.
    """

    def __init__(self, dt):
        # Initialize three separate PID controllers for the three axes.
        # Note: These Kp, Ki, Kd values are placeholder tuning parameters.
        # We will likely need to adjust these once we hook them into the physics engine.

        # Roll and Pitch are symmetrical on a standard X-quadcopter, so they share tuning.
        self.roll_pid = PIDController(Kp=0.39970, Ki=0.0, Kd=0.00041, limit_i=2.0, dt=dt)
        self.pitch_pid = PIDController(Kp=0.39970, Ki=0.0, Kd=0.00041, limit_i=2.0, dt=dt)

        # Yaw usually requires more aggressive tuning because it relies on aerodynamic drag,
        # not direct downward thrust vectoring.
        self.yaw_pid = PIDController(Kp=0.39970, Ki=0.0, Kd=0.00041, limit_i=2.0, dt=dt)

    def update(self, target_rates, current_rates):
        """
        Inputs:
            target_rates: tuple/list (p_target, q_target, r_target) in rad/s
            current_rates: tuple/list (dphi, dtheta, dpsi) from the gyroscope in rad/s

        Returns:
            tuple: (tau_phi, tau_theta, tau_psi) - The desired rotational torques
        """
        target_roll_rate, target_pitch_rate, target_yaw_rate = target_rates
        current_roll_rate, current_pitch_rate, current_yaw_rate = current_rates

        # Calculate the required torque to achieve the target rotation speed
        tau_phi = self.roll_pid.update(target_roll_rate, current_roll_rate)
        tau_theta = self.pitch_pid.update(target_pitch_rate, current_pitch_rate)
        tau_psi = self.yaw_pid.update(target_yaw_rate, current_yaw_rate)

        return tau_phi, tau_theta, tau_psi


class AttitudeController:
    """
    The Middle Loop: Stabilizes the drone's tilt angles.
    Converts a desired angle into a target rotation speed for the Inner Loop.
    """

    def __init__(self):
        # Proportional gains (Kp).
        # A value of 4.0 means: For every 1 radian of angle error, command 4 rad/s of rotation speed.
        self.Kp_roll = 1.0
        self.Kp_pitch = 1.0
        self.Kp_yaw = 1.0


        # Safety limit: Maximum allowed rotation speed (rad/s)
        # Prevents the manager from asking the worker to do an impossible 1000 deg/s flip
        self.max_rate = 2.0  # ~114 degrees per second

    def update(self, target_angles, current_angles):
        """
        Inputs:
            target_angles: tuple/list (phi_target, theta_target, psi_target) in radians
            current_angles: tuple/list (phi, theta, psi) in radians

        Returns:
            tuple: (target_dphi, target_dtheta, target_dpsi) - Desired angular velocities in rad/s
        """
        target_phi, target_theta, target_psi = target_angles
        current_phi, current_theta, current_psi = current_angles

        # 1. Calculate Angular Error
        error_phi = target_phi - current_phi
        error_theta = target_theta - current_theta

        # 2. Yaw Error Wrap-Around Math
        # Yaw is circular. If target is 359 deg and current is 1 deg, the math says error is +358 deg.
        # This makes the drone spin almost a full circle the wrong way to correct it!
        # This modulo math forces the error to take the shortest path (e.g., -2 deg).
        error_psi = target_psi - current_psi
        error_psi = (error_psi + np.pi) % (2 * np.pi) - np.pi

        # 3. Proportional Control (Angle Error -> Target Rotation Rate)
        target_dphi = self.Kp_roll * error_phi
        target_dtheta = self.Kp_pitch * error_theta
        target_dpsi = self.Kp_yaw * error_psi

        # 4. Limit (Clamp) the outputs so we don't request violent aerodynamic maneuvers
        target_dphi = np.clip(target_dphi, -self.max_rate, self.max_rate)
        target_dtheta = np.clip(target_dtheta, -self.max_rate, self.max_rate)
        target_dpsi = np.clip(target_dpsi, -self.max_rate, self.max_rate)

        return target_dphi, target_dtheta, target_dpsi


class PositionController:
    """
    The Outer Loop: Navigates to 3D spatial coordinates.
    Outputs the Target Thrust (for altitude) and Target Angles (for X/Y movement).
    """

    def __init__(self, hover_thrust, dt):
        self.dt = float(dt)
        self.hover_thrust = hover_thrust

        # Z-Axis (Altitude) Tuning
        self.Kp_z = 2.5
        self.Kd_z = 1.5

        # WAKE UP THE CEO
        # X/Y-Axis (Horizontal) Tuning
        # Start with very gentle acceleration (Kp) and strong brakes (Kd)
        self.Kp_xy = 0.2
        self.Kd_xy = 0.6

        self.max_tilt = 0.52

        self.prev_error_x = 0.0
        self.prev_error_y = 0.0
        self.prev_error_z = 0.0
    def update(self, target_pos, current_pos, current_yaw):
        """
        Inputs:
            target_pos: tuple (x, y, z) in meters
            current_pos: tuple (x, y, z) in meters
            current_yaw: psi angle in radians (CRITICAL for global-to-local mapping)

        Returns:
            tuple: (total_thrust, target_phi, target_theta)
        """
        # --- 1. Z-AXIS (ALTITUDE) ---
        err_z = target_pos[2] - current_pos[2]
        d_err_z = (err_z - self.prev_error_z) / self.dt

        # Base thrust + correction
        target_thrust = self.hover_thrust + (self.Kp_z * err_z) + (self.Kd_z * d_err_z)

        # --- 2. X/Y-AXIS (GLOBAL ACCELERATION) ---
        err_x = target_pos[0] - current_pos[0]
        d_err_x = (err_x - self.prev_error_x) / self.dt
        acc_x_global = (self.Kp_xy * err_x) + (self.Kd_xy * d_err_x)

        err_y = target_pos[1] - current_pos[1]
        d_err_y = (err_y - self.prev_error_y) / self.dt
        acc_y_global = (self.Kp_xy * err_y) + (self.Kd_xy * d_err_y)

        # --- 3. THE YAW PROBLEM (GLOBAL TO LOCAL FRAME) ---
        # If the drone is facing sideways, pushing "forward" physically moves it left/right globally.
        # We must rotate the global target vectors into the drone's local point of view using a 2D rotation matrix.
        acc_x_local = acc_x_global * np.cos(current_yaw) + acc_y_global * np.sin(current_yaw)
        acc_y_local = -acc_x_global * np.sin(current_yaw) + acc_y_global * np.cos(current_yaw)

        # --- 4. MAP LOCAL ACCELERATION TO TILT ANGLES ---
        # Based on the positional dynamics equations you provided earlier:
        # Positive Pitch (theta) pushes the drone in +X
        target_theta = np.clip(acc_x_local, -self.max_tilt, self.max_tilt)

        # Positive Roll (phi) pushes the drone in -Y
        target_phi = np.clip(-acc_y_local, -self.max_tilt, self.max_tilt)

        # Store errors for the next loop
        self.prev_error_x = err_x
        self.prev_error_y = err_y
        self.prev_error_z = err_z

        return target_thrust, target_phi, target_theta