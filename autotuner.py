import numpy as np
from droneenv import Drone


class AutoTuner:
    def __init__(self):
        # The parameters we want to optimize: [Kp, Kd] for the Pitch Rate Controller
        self.params = [0.05, 0.01]

        # How much to adjust the parameters by during the search
        self.dp = [0.02, 0.01]

        # The target rotation speed we want the drone to lock onto
        self.target_pitch_rate = 2.0

        # Optimization settings
        self.tolerance = 0.0001
        self.max_epochs = 100

    def evaluate_cost(self, params):
        """
        Runs a headless 1-second simulation with the given parameters and returns the total error.
        """
        Kp, Kd = params

        # Initialize a fresh drone
        drone = Drone(dt=0.01)
        drone.state[2] = 2.0  # Start at 2m altitude

        # Overwrite the drone's inner loop parameters with our test parameters
        drone.rate_controller.pitch_pid.Kp = Kp
        drone.rate_controller.pitch_pid.Kd = Kd
        # Force Ki to 0 for this test
        drone.rate_controller.pitch_pid.Ki = 0.0

        total_error = 0.0

        # Run the simulation for 100 steps (1 second)
        for _ in range(100):
            # Target rates: [Roll, Pitch, Yaw]
            target_rates = np.array([0.0, self.target_pitch_rate, 0.0])

            # --- VIRTUAL GIMBAL LOGIC ---
            # We bypass the outer loops and ask the rate controller directly
            tau_phi, tau_theta, tau_psi = drone.rate_controller.update(
                target_rates, drone.state[9:12]
            )

            # Map to motors and step physics
            target_thrust = drone.mass * drone.gravity
            motor_forces = drone.inverse_mixer(target_thrust, tau_phi, tau_theta, tau_psi)
            drone.step(motor_forces)

            # Lock position so it doesn't fly away
            drone.state[0:3] = [0.0, 0.0, 2.0]
            drone.state[6:9] = [0.0, 0.0, 0.0]

            # Calculate Loss (Sum of Squared Errors)
            actual_pitch_rate = drone.state[10]
            error = self.target_pitch_rate - actual_pitch_rate

            # Massive penalty if the drone crashes or math explodes
            if abs(actual_pitch_rate) > 50.0 or np.isnan(actual_pitch_rate):
                return float('inf')

            total_error += error ** 2

        return total_error

    def twiddle(self):
        """
        The Coordinate Descent Optimization Algorithm.
        """
        best_err = self.evaluate_cost(self.params)
        print(f"Initial Cost: {best_err:.4f} with params: Kp={self.params[0]:.4f}, Kd={self.params[1]:.4f}")

        epoch = 0
        while sum(self.dp) > self.tolerance and epoch < self.max_epochs:
            for i in range(len(self.params)):
                # Try increasing the parameter
                self.params[i] += self.dp[i]
                err = self.evaluate_cost(self.params)

                if err < best_err:
                    best_err = err
                    self.dp[i] *= 1.1  # If it worked, keep stepping larger in this direction
                else:
                    # Try decreasing the parameter
                    self.params[i] -= 2 * self.dp[i]
                    err = self.evaluate_cost(self.params)

                    if err < best_err:
                        best_err = err
                        self.dp[i] *= 1.1
                    else:
                        # Revert and reduce the step size to hone in
                        self.params[i] += self.dp[i]
                        self.dp[i] *= 0.9

            epoch += 1
            print(f"Epoch {epoch} | Cost: {best_err:.4f} | Kp: {self.params[0]:.4f}, Kd: {self.params[1]:.4f}")

        return self.params


if __name__ == "__main__":
    print("Starting PID Auto-Calibration...")
    tuner = AutoTuner()
    best_params = tuner.twiddle()
    print("\n--- CALIBRATION COMPLETE ---")
    print(f"Optimal Pitch Kp: {best_params[0]:.5f}")
    print(f"Optimal Pitch Kd: {best_params[1]:.5f}")