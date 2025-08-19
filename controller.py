import requests
import base64
from PIL import Image
import io
import numpy as np
import cv2
import time
import math
import matplotlib.pyplot as plt

BASE_URL = "http://localhost:5000"

def clamp(v, lo, hi): return max(lo, min(hi, v))
def ang_diff(a, b):
    d = (a - b + 180) % 360 - 180
    return d

class RobotController:
    def __init__(self):
        self.session = requests.Session()
        self.robot_position = {'x': 0.0, 'y': 0.0, 'z': 0.0}
        self.robot_rotation_y = 0.0
        self.last_collision_count = 0
        self.path_history = []   # 👈 stores robot positions for plotting

        # VFH-lite knobs
        self.N_BINS = 21
        self.CLEAR_THRESHOLD = 0.03
        self.GOAL_WEIGHT = 1.0
        self.CLEARANCE_WEIGHT = 1.7
        self.SMOOTHING = 0.6
        self.current_heading = 0.0

        # Motion knobs
        self.BASE_STEP = 3.0
        self.MAX_STEP  = 6.0
        self.MIN_STEP  = 1.2
        self.MAX_TURN_PER_CMD = 35.0
        self.BACKOFF_DIST = 2.0
        self.BACKOFF_TURN = 45.0

    # ------------- HTTP helpers -------------
    def reset_simulation(self):
        self.robot_rotation_y = 0.0
        self.last_collision_count = 0
        self.path_history = []   # reset path
        self.session.post(f"{BASE_URL}/reset")
        time.sleep(0.15)

    def get_collisions(self):
        try:
            return self.session.get(f"{BASE_URL}/collisions").json().get('count', 0)
        except Exception:
            return 0

    def set_goal(self, corner):
        return self.session.post(f"{BASE_URL}/goal", json={"corner": corner}).json()

    def move_relative(self, turn_angle, distance):
        self.robot_rotation_y = turn_angle
        payload = {"command": "move_relative", "turn": self.robot_rotation_y, "distance": float(distance)}
        return self.session.post(f"{BASE_URL}/move_rel", json=payload).json()

    def capture_and_get_data(self):
        self.session.post(f"{BASE_URL}/capture")
        time.sleep(0.06)
        response = self.session.get(f"{BASE_URL}/latest_image")
        if response.status_code == 200:
            data = response.json()
            if data and data.get('position'):
                self.robot_position = data['position']
                # record path
                self.path_history.append((self.robot_position['x'], self.robot_position['z']))
            if data and data.get("image"):
                return data.get("image").split(',')[1]
        return None

    def check_goal_status(self):
        try:
            response = self.session.get(f"{BASE_URL}/goal_status")
            return response.json().get('goal_reached', False)
        except Exception:
            return False

    # ------------- Vision & planning -------------
    def _mask_green(self, frame_rgb):
        hsv = cv2.cvtColor(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2HSV)
        lower1 = np.array([35, 40, 40]); upper1 = np.array([85, 255, 255])
        mask = cv2.inRange(hsv, lower1, upper1)
        h, w = mask.shape
        roi = mask[int(h*0.25):, :]
        return roi, h, w

    def _vfh_select_heading(self, frame_b64, goal_angle_deg):
        if not frame_b64: return goal_angle_deg
        try:
            img = np.array(Image.open(io.BytesIO(base64.b64decode(frame_b64))))
        except Exception:
            return goal_angle_deg

        roi, h, w = self._mask_green(img)
        h2, w2 = roi.shape

        col_counts = (roi > 0).sum(axis=0).astype(np.float32)
        col_ratio = col_counts / float(h2 + 1e-6)

        bins = self.N_BINS
        bin_w = w2 // bins
        densities = []
        for i in range(bins):
            s = i*bin_w
            e = w2 if i == bins-1 else (i+1)*bin_w
            densities.append(col_ratio[s:e].mean() if e > s else 0.0)
        densities = np.array(densities)

        fov = 120.0
        bin_angles = np.linspace(-fov/2, fov/2, bins)

        cam_rel_goal = ang_diff(goal_angle_deg, self.robot_rotation_y)

        norm_clear = 1.0 - np.clip(densities / self.CLEAR_THRESHOLD, 0.0, 1.0)
        clearance_score = 1.0 - norm_clear

        goal_cost = np.array([abs(ang_diff(cam_rel_goal, a)) for a in bin_angles]) / (fov/2)
        goal_score = 1.0 - np.clip(goal_cost, 0.0, 1.0)

        total = self.CLEARANCE_WEIGHT*clearance_score + self.GOAL_WEIGHT*goal_score
        blocked = densities >= self.CLEAR_THRESHOLD
        total[blocked] = -1e3

        best_idx = int(np.argmax(total))
        chosen_cam_angle = float(bin_angles[best_idx])

        desired_world = self.robot_rotation_y + chosen_cam_angle
        desired_world = (desired_world + 540) % 360 - 180
        self.current_heading = (self.SMOOTHING*self.current_heading +
                                (1.0 - self.SMOOTHING)*desired_world)
        return self.current_heading

    def _step_distance(self, densities_max):
        if densities_max < self.CLEAR_THRESHOLD*0.3:
            return self.MAX_STEP
        if densities_max < self.CLEAR_THRESHOLD*0.7:
            return (self.MAX_STEP + self.BASE_STEP) / 2.0
        return self.BASE_STEP

    def run_single_trial(self, corner, max_steps=700):
        self.reset_simulation()
        goal_pos = self.set_goal(corner).get('goal')
        time.sleep(0.15)

        for step in range(max_steps):
            if self.check_goal_status():
                print("🎉 Goal Reached!")
                break

            frame_b64 = self.capture_and_get_data()
            if not frame_b64:
                time.sleep(0.05)
                continue

            dx = goal_pos['x'] - self.robot_position['x']
            dz = goal_pos['z'] - self.robot_position['z']
            goal_angle = math.degrees(math.atan2(dx, dz))

            heading = self._vfh_select_heading(frame_b64, goal_angle)

            yaw_cmd = self.robot_rotation_y + clamp(ang_diff(heading, self.robot_rotation_y),
                                                    -self.MAX_TURN_PER_CMD, self.MAX_TURN_PER_CMD)
            try:
                img = np.array(Image.open(io.BytesIO(base64.b64decode(frame_b64))))
                roi, h, w = self._mask_green(img)
                dens_max = (roi > 0).sum() / float(roi.size)
            except Exception:
                dens_max = 0.0

            dist = self._step_distance(dens_max)
            self.move_relative(yaw_cmd, dist)

            collisions = self.get_collisions()
            if collisions > self.last_collision_count:
                self.last_collision_count = collisions
                self.move_relative(self.robot_rotation_y + self.BACKOFF_TURN, 0.0)
                self.move_relative(self.robot_rotation_y, -self.BACKOFF_DIST)

            time.sleep(0.10)

        # After trial ends -> plot path
        self.plot_path(goal_pos)
        return self.get_collisions()

    # ------------- Path Plotting -------------
    def plot_path(self, goal_pos):
        if not self.path_history:
            return
        path = np.array(self.path_history)
        plt.figure(figsize=(6,6))
        plt.plot(path[:,0], path[:,1], 'b-', linewidth=2, label="Path")
        plt.scatter(path[0,0], path[0,1], c="green", s=200, label="Start")
        plt.scatter(goal_pos['x'], goal_pos['z'], c="red", marker="*", s=300, label="Goal (Flag)")
        plt.title("Robot Path with Goal Flag")
        plt.xlabel("X")
        plt.ylabel("Z")
        plt.legend()
        plt.grid(True)
        plt.savefig("robot_path.png")
        plt.show()

def plot_results(results):
    speeds = sorted(results.keys())
    avg_collisions = [results[s] for s in speeds]
    plt.figure(figsize=(10, 6))
    plt.plot(speeds, avg_collisions, marker='o')
    plt.title('Robot Performance vs. Obstacle Speed')
    plt.xlabel('Obstacle Speed (0.0 = Static)')
    plt.ylabel('Average Number of Collisions')
    plt.grid(True)
    plt.savefig('speed_vs_collisions_graph.png')
    plt.show()

if __name__ == "__main__":
    controller = RobotController()
    obstacle_speeds = [0.0, 0.05, 0.10, 0.15]
    corners = ["NE", "SW", "NW", "SE"]
    results = {}

    for speed in obstacle_speeds:
        print(f"\n--- TESTING SPEED: {speed if speed > 0 else 'Static'} ---")
        controller.session.post(f"{BASE_URL}/obstacles/motion",
                                json={"command": "set_obstacle_motion",
                                      "enabled": (speed > 0), "speed": speed})
        total = 0
        for c in corners:
            print(f"  -> Trial corner {c}")
            total += controller.run_single_trial(c)
        results[speed] = total / len(corners)
        print(f"--- AVG COLLISIONS FOR SPEED {speed}: {results[speed]:.2f} ---")

    controller.session.post(f"{BASE_URL}/obstacles/motion",
                            json={"command": "set_obstacle_motion", "enabled": False})
    plot_results(results)
