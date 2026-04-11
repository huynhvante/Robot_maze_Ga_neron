#!/usr/bin/env python3
"""
GA MAZE SOLVER — Mecanum 4-Wheel Robot
Phiên bản: throttle + steering, ưu tiên tiến về đích
"""

import os, sys, math, time, signal, random, pickle, collections
import threading, subprocess
import numpy as np

# ═══════════════════════════════════════════════════════════════
# CẤU HÌNH MÔI TRƯỜNG
# ═══════════════════════════════════════════════════════════════
WORLD_NAME      = "maze"
N_ROBOTS        = 10
START_X         = 0.0
START_Y         = 1.25
START_YAW       = -1.57          # hướng xuống dưới (trục Y âm)
Z               = 0.05
SPACING         = 0.0
SPAWN_DELAY     = 2.0

GOAL_X          = 4.5
GOAL_Y          = -2.5
GOAL_RADIUS     = 0.40

WHEEL_RADIUS    = 0.025
WHEEL_BASE      = 0.160
WHEEL_SEP       = 0.145
MAX_WHEEL_SPEED = 12.0           # rad/s
MAX_VX          = MAX_WHEEL_SPEED * WHEEL_RADIUS   # ~0.3 m/s
MAX_WZ          = 2.0            # rad/s

LIDAR_SAMPLES   = 360
LIDAR_MAX       = 4.0

NEAR_WALL_DIST  = 0.35
STUCK_DIST_THR  = 0.04
STUCK_WINDOW    = 25
SPIN_THRESH     = math.pi / 5
EPISODE_TIMEOUT = 60
NO_PROGRESS_LIMIT = 50            # số bước không di chuyển → phạt

WEIGHTS_FILE    = "ga_best_weights.pkl"
COST_LOG_FILE   = "ga_cost_history.pkl"

# ═══════════════════════════════════════════════════════════════
# KIẾN TRÚC MẠNG NƠRON (đầu ra: throttle, steering)
# ═══════════════════════════════════════════════════════════════
NN_INPUT  = 11
NN_H1     = 16
NN_H2     = 8
NN_OUTPUT = 2   # throttle (0..1), steering (-1..1)

# ═══════════════════════════════════════════════════════════════
# THUẬT TOÁN DI TRUYỀN (GA)
# ═══════════════════════════════════════════════════════════════
GA_POP_SIZE      = N_ROBOTS
GA_ELITE_K       = 2
GA_MUTATION_RATE = 0.05
GA_MUTATION_STD  = 0.25
GA_CROSSOVER_P   = 0.80
GA_TOURNAMENT_K  = 3
GA_GENERATIONS   = 100000
PATIENCE         = 20             # số thế hệ không cải thiện thì dừng

# ═══════════════════════════════════════════════════════════════
# HÀM CHI PHÍ (tối thiểu hóa)
# ═══════════════════════════════════════════════════════════════
COST_DIST_FINAL  = 1.0            # phạt nhẹ khoảng cách cuối
COST_RETREAT     = 10.0           # phạt mỗi mét lùi xa đích
COST_SPIN        = 0.5            # phạt mỗi lần xoay >36°
COST_STUCK       = 8.0            # phạt mỗi lần kẹt
COST_DEAD_END    = 0.5            # phạt mỗi bước trong ngõ cụt
COST_TIMEOUT     = 10.0
COST_NO_PROGRESS = 30.0           # phạt nếu đứng yên quá lâu
BONUS_PROGRESS   = 15.0           # thưởng mỗi mét tiến gần đích
BONUS_ESCAPE     = 100.0

_shutdown_event = threading.Event()

def robot_bitmask(index):
    return 1 << (index % 16)

# ═══════════════════════════════════════════════════════════════
# ĐỘNG HỌC MECANUM (từ vx, wz → 4 bánh)
# ═══════════════════════════════════════════════════════════════
def compute_wheel_speeds(vx, wz):
    r = WHEEL_RADIUS
    lx = WHEEL_SEP / 2.0
    ly = WHEEL_BASE / 2.0
    w_fl = (vx - wz * (lx + ly)) / r
    w_fr = (vx + wz * (lx + ly)) / r
    w_rl = (vx - wz * (lx + ly)) / r
    w_rr = (vx + wz * (lx + ly)) / r
    clip = lambda w: float(np.clip(w, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))
    return clip(w_fl), clip(w_fr), clip(w_rl), clip(w_rr)

# ═══════════════════════════════════════════════════════════════
# MẠNG NƠRON
# ═══════════════════════════════════════════════════════════════
class NeuralNet:
    SHAPES = [("W1", (NN_H1, NN_INPUT)), ("b1", (NN_H1,)),
              ("W2", (NN_H2, NN_H1)),    ("b2", (NN_H2,)),
              ("W3", (NN_OUTPUT, NN_H2)),("b3", (NN_OUTPUT,))]
    def __init__(self, weights=None):
        if weights:
            self.W = {k: v.copy() for k, v in weights.items()}
        else:
            self.W = {}
            for key, shape in self.SHAPES:
                if key.startswith("W"):
                    fan_in = shape[1]
                    self.W[key] = np.random.randn(*shape) * math.sqrt(2.0/fan_in)
                else:
                    self.W[key] = np.zeros(shape)
            # Khởi tạo bias lớp cuối: throttle dương, steering = 0
            self.W["b3"] = np.array([2.0, 0.0], dtype=np.float32)
    def forward(self, x11):
        x = np.asarray(x11, dtype=np.float32)
        h1 = np.maximum(0.0, self.W["W1"] @ x + self.W["b1"])
        h2 = np.maximum(0.0, self.W["W2"] @ h1 + self.W["b2"])
        out = self.W["W3"] @ h2 + self.W["b3"]
        throttle = 1.0 / (1.0 + np.exp(-out[0]))   # sigmoid
        steering = np.tanh(out[1])                 # tanh
        vx = throttle * MAX_VX
        wz = steering * MAX_WZ
        return vx, wz
    def to_flat(self):
        return np.concatenate([self.W[k].ravel() for k, _ in self.SHAPES])
    @classmethod
    def from_flat(cls, flat):
        net = cls.__new__(cls)
        net.W = {}
        idx = 0
        for key, shape in cls.SHAPES:
            n = int(np.prod(shape))
            net.W[key] = flat[idx:idx+n].reshape(shape).copy()
            idx += n
        return net
    @staticmethod
    def flat_size():
        return sum(int(np.prod(s)) for _, s in NeuralNet.SHAPES)
    def save(self, path=WEIGHTS_FILE):
        with open(path, "wb") as f: pickle.dump(self.W, f)
        print(f"  💾 Saved weights to {path}")
    @classmethod
    def load(cls, path=WEIGHTS_FILE):
        with open(path, "rb") as f: return cls(pickle.load(f))

# ═══════════════════════════════════════════════════════════════
# HÀM TIỆN ÍCH LIDAR
# ═══════════════════════════════════════════════════════════════
def sector_min(ranges, center_deg, half=15):
    n = len(ranges)
    vals = []
    for d in range(-half, half+1):
        idx = int(round(center_deg + d)) % n
        r = ranges[idx]
        if math.isfinite(r) and r > 0.02:
            vals.append(r)
    return min(vals) if vals else LIDAR_MAX

def build_nn_input(ranges, odom):
    angles_deg = [0, 45, 90, 135, 180, 225, 270, 315]
    lidar8 = [min(sector_min(ranges, a, 15), LIDAR_MAX) / LIDAR_MAX for a in angles_deg]
    if odom:
        x, y, yaw = odom
        dx = GOAL_X - x
        dy = GOAL_Y - y
        angle_goal = math.atan2(dy, dx)
        rel = math.atan2(math.sin(angle_goal - yaw), math.cos(angle_goal - yaw))
        dist = min(math.hypot(dx, dy), LIDAR_MAX * 2) / (LIDAR_MAX * 2)
        sin_rel, cos_rel = math.sin(rel), math.cos(rel)
    else:
        sin_rel, cos_rel, dist = 0.0, 1.0, 1.0
    return lidar8 + [sin_rel, cos_rel, dist]

def is_dead_end(ranges):
    dirs = [0, 90, 180, 270]
    open_cnt = sum(1 for d in dirs if sector_min(ranges, d, 20) > NEAR_WALL_DIST)
    return open_cnt <= 1

def check_stuck(pos_history):
    if len(pos_history) < STUCK_WINDOW:
        return False
    x0, y0 = pos_history[0]
    x1, y1 = pos_history[-1]
    return math.hypot(x1 - x0, y1 - y0) < STUCK_DIST_THR

# ═══════════════════════════════════════════════════════════════
# ROBOT NODE (ROS2)
# ═══════════════════════════════════════════════════════════════
class RobotNode:
    def __init__(self, robot_name, node_obj):
        from sensor_msgs.msg import LaserScan
        from geometry_msgs.msg import PoseArray
        from std_msgs.msg import Float64

        self.name = robot_name
        self._node = node_obj
        self._lock = threading.Lock()
        self._scan = None
        self._pose = None

        self._pub_fl = node_obj.create_publisher(Float64, f"/model/{robot_name}/wheel/fl/cmd", 10)
        self._pub_fr = node_obj.create_publisher(Float64, f"/model/{robot_name}/wheel/fr/cmd", 10)
        self._pub_rl = node_obj.create_publisher(Float64, f"/model/{robot_name}/wheel/rl/cmd", 10)
        self._pub_rr = node_obj.create_publisher(Float64, f"/model/{robot_name}/wheel/rr/cmd", 10)

        node_obj.create_subscription(LaserScan, f"/{robot_name}/scan", self._cb_scan, 10)
        node_obj.create_subscription(PoseArray, f"/model/{robot_name}/pose", self._cb_pose, 10)

    def _cb_scan(self, msg):
        with self._lock:
            self._scan = list(msg.ranges)

    def _cb_pose(self, msg):
        if not msg.poses:
            return
        with self._lock:
            p = msg.poses[0].position
            q = msg.poses[0].orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y**2 + q.z**2))
            self._pose = (p.x, p.y, yaw)

    def get_scan(self):
        with self._lock:
            return list(self._scan) if self._scan else None

    def get_odom(self):
        with self._lock:
            return self._pose

    def cmd(self, w_fl, w_fr, w_rl, w_rr):
        from std_msgs.msg import Float64
        clip = lambda w: float(np.clip(w, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))
        self._pub_fl.publish(Float64(data=clip(w_fl)))
        self._pub_fr.publish(Float64(data=clip(w_fr)))
        self._pub_rl.publish(Float64(data=clip(w_rl)))
        self._pub_rr.publish(Float64(data=clip(w_rr)))

    def stop(self):
        self.cmd(0.0, 0.0, 0.0, 0.0)

    def wait_scan(self, timeout=10.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.get_scan() is not None:
                return True
            time.sleep(0.1)
        return False

# ═══════════════════════════════════════════════════════════════
# SDF ROBOT (đầy đủ bánh xe, joint controller)
# ═══════════════════════════════════════════════════════════════
def make_robot_sdf(robot_name, index):
    scan_topic = f"/{robot_name}/scan"
    palette = [
        "0.2 0.8 0.2 1", "0.2 0.4 0.9 1", "0.9 0.8 0.1 1",
        "0.9 0.2 0.8 1", "0.1 0.9 0.9 1", "0.9 0.5 0.1 1"
    ]
    color = palette[index % len(palette)]
    t_fl = f"/model/{robot_name}/wheel/fl/cmd"
    t_fr = f"/model/{robot_name}/wheel/fr/cmd"
    t_rl = f"/model/{robot_name}/wheel/rl/cmd"
    t_rr = f"/model/{robot_name}/wheel/rr/cmd"
    bitmask = hex(robot_bitmask(index))
    return f"""<?xml version="1.0" ?>
<sdf version="1.6">
<model name="{robot_name}" xmlns:gz="http://gazebosim.org/schema">
    <pose>0 0 0.05 0 0 0</pose>
    <link name="chassis">
    <pose>0 0 0.025 0 0 0</pose>
    <inertial><mass>0.25</mass>
        <inertia><ixx>0.0003776</ixx><ixy>0</ixy><ixz>0</ixz>
                <iyy>0.0013542</iyy><iyz>0</iyz><izz>0.0016276</izz></inertia>
    </inertial>
    <visual name="visual">
        <geometry><box><size>0.25 0.125 0.05</size></box></geometry>
        <material><ambient>{color}</ambient><diffuse>{color}</diffuse>
        <specular>0.3 0.3 0.3 1</specular></material>
    </visual>
    <!-- bitmask={bitmask}: robot_i & robot_j=0 → xuyên qua; & 0xFFFF(tường)≠0 → va tường -->
    <collision name="collision">
        <geometry><box><size>0.25 0.125 0.05</size></box></geometry>
        <surface>
            <friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction>
            <contact>
                <collide_bitmask>{bitmask}</collide_bitmask>
                <ode><kp>100000</kp><kd>1</kd><min_depth>0.001</min_depth></ode>
            </contact>
        </surface>
    </collision>
    </link>

    <link name="lidar_link">
    <pose>0.10 0 0.06 0 0 0</pose>
    <inertial><mass>0.02</mass>
        <inertia><ixx>0.00001</ixx><ixy>0</ixy><ixz>0</ixz>
                <iyy>0.00001</iyy><iyz>0</iyz><izz>0.00001</izz></inertia>
    </inertial>
    <visual name="lidar_vis">
        <geometry><cylinder><radius>0.015</radius><length>0.02</length></cylinder></geometry>
        <material><ambient>0.1 0.1 0.1 1</ambient></material>
    </visual>
    <sensor name="lidar" type="gpu_lidar">
        <pose>0 0 0.015 0 0 0</pose>
        <always_on>true</always_on>
        <visualize>true</visualize>
        <update_rate>10</update_rate>
        <topic>{scan_topic}</topic>
        <gz_frame_id>{robot_name}/lidar_link</gz_frame_id>
        <lidar>
        <scan>
            <horizontal>
            <samples>{LIDAR_SAMPLES}</samples><resolution>1</resolution>
            <min_angle>0</min_angle><max_angle>6.28319</max_angle>
            </horizontal>
        </scan>
        <range><min>0.05</min><max>12.0</max><resolution>0.01</resolution></range>
        <noise><type>gaussian</type><mean>0.0</mean><stddev>0.005</stddev></noise>
        </lidar>
    </sensor>
    </link>

    <joint name="lidar_joint" type="fixed">
    <parent>chassis</parent><child>lidar_link</child>
    </joint>

    <!-- ═══ BÁNH TRƯỚC TRÁI ═══ -->
    <link name="front_left_wheel">
    <pose>0.08 0.0725 -0.025 -1.5708 0 0</pose>
    <inertial><mass>0.04</mass>
        <inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
                <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia>
    </inertial>
    <visual name="visual"><pose>0 0 0 1.5708 0 0</pose>
        <geometry><mesh>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_left.STL</uri>
        <scale>0.0005 0.0005 0.0005</scale>
        </mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material>
    </visual>
    <collision name="col">
        <geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2>
        <fdir1 gz:expressed_in="chassis">1 -1 0</fdir1>
        </ode></friction>
        <contact><collide_bitmask>{bitmask}</collide_bitmask></contact>
        </surface>
    </collision>
    </link>

    <!-- ═══ BÁNH SAU TRÁI ═══ -->
    <link name="rear_left_wheel">
    <pose>-0.08 0.0725 -0.025 -1.5708 0 0</pose>
    <inertial><mass>0.04</mass>
        <inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
                <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia>
    </inertial>
    <visual name="visual"><pose>0 0 0 1.5708 0 0</pose>
        <geometry><mesh>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_right.STL</uri>
        <scale>0.0005 0.0005 0.0005</scale>
        </mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material>
    </visual>
    <collision name="col">
        <geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2>
        <fdir1 gz:expressed_in="chassis">1 1 0</fdir1>
        </ode></friction>
        <contact><collide_bitmask>{bitmask}</collide_bitmask></contact>
        </surface>
    </collision>
    </link>

    <!-- ═══ BÁNH TRƯỚC PHẢI ═══ -->
    <link name="front_right_wheel">
    <pose>0.08 -0.0725 -0.025 -1.5708 0 0</pose>
    <inertial><mass>0.04</mass>
        <inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
                <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia>
    </inertial>
    <visual name="visual"><pose>0 0 0 1.5708 0 0</pose>
        <geometry><mesh>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_right.STL</uri>
        <scale>0.0005 0.0005 0.0005</scale>
        </mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material>
    </visual>
    <collision name="col">
        <geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2>
        <fdir1 gz:expressed_in="chassis">1 1 0</fdir1>
        </ode></friction>
        <contact><collide_bitmask>{bitmask}</collide_bitmask></contact>
        </surface>
    </collision>
    </link>

    <!-- ═══ BÁNH SAU PHẢI ═══ -->
    <link name="rear_right_wheel">
    <pose>-0.08 -0.0725 -0.025 -1.5708 0 0</pose>
    <inertial><mass>0.04</mass>
        <inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
                <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia>
    </inertial>
    <visual name="visual"><pose>0 0 0 1.5708 0 0</pose>
        <geometry><mesh>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_left.STL</uri>
        <scale>0.0005 0.0005 0.0005</scale>
        </mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material>
    </visual>
    <collision name="col">
        <geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2>
        <fdir1 gz:expressed_in="chassis">1 -1 0</fdir1>
        </ode></friction>
        <contact><collide_bitmask>{bitmask}</collide_bitmask></contact>
        </surface>
    </collision>
    </link>

    <!-- ═══ KHỚP NỐI BÁNH (revolute) ═══ -->
    <joint name="front_left_wheel_joint"  type="revolute">
    <parent>chassis</parent><child>front_left_wheel</child>
    <axis><xyz>0 0 1</xyz>
        <limit><lower>-1.79769e+308</lower><upper>1.79769e+308</upper></limit></axis>
    </joint>
    <joint name="front_right_wheel_joint" type="revolute">
    <parent>chassis</parent><child>front_right_wheel</child>
    <axis><xyz>0 0 1</xyz>
        <limit><lower>-1.79769e+308</lower><upper>1.79769e+308</upper></limit></axis>
    </joint>
    <joint name="rear_left_wheel_joint"   type="revolute">
    <parent>chassis</parent><child>rear_left_wheel</child>
    <axis><xyz>0 0 1</xyz>
        <limit><lower>-1.79769e+308</lower><upper>1.79769e+308</upper></limit></axis>
    </joint>
    <joint name="rear_right_wheel_joint"  type="revolute">
    <parent>chassis</parent><child>rear_right_wheel</child>
    <axis><xyz>0 0 1</xyz>
        <limit><lower>-1.79769e+308</lower><upper>1.79769e+308</upper></limit></axis>
    </joint>

    <!--
    ═══════════════════════════════════════════════════════════
     ĐIỀU KHIỂN 4 BÁNH TRỰC TIẾP (thay thế MecanumDrive)
     Mỗi bánh có 1 JointController riêng nhận tốc độ góc (rad/s)
     qua topic Float64 — KHÔNG dùng vận tốc góc tổng (wz)
    ═══════════════════════════════════════════════════════════ -->
    <plugin filename="gz-sim-joint-controller-system"
            name="gz::sim::systems::JointController">
        <joint_name>front_left_wheel_joint</joint_name>
        <use_force_commands>false</use_force_commands>
        <topic>{t_fl}</topic>
    </plugin>
    <plugin filename="gz-sim-joint-controller-system"
            name="gz::sim::systems::JointController">
        <joint_name>front_right_wheel_joint</joint_name>
        <use_force_commands>false</use_force_commands>
        <topic>{t_fr}</topic>
    </plugin>
    <plugin filename="gz-sim-joint-controller-system"
            name="gz::sim::systems::JointController">
        <joint_name>rear_left_wheel_joint</joint_name>
        <use_force_commands>false</use_force_commands>
        <topic>{t_rl}</topic>
    </plugin>
    <plugin filename="gz-sim-joint-controller-system"
            name="gz::sim::systems::JointController">
        <joint_name>rear_right_wheel_joint</joint_name>
        <use_force_commands>false</use_force_commands>
        <topic>{t_rr}</topic>
    </plugin>

    <!-- Odometry để đo vị trí robot (pose_publisher) -->
    <plugin filename="gz-sim-pose-publisher-system"
            name="gz::sim::systems::PosePublisher">
        <publish_link_pose>false</publish_link_pose>
        <publish_nested_model_pose>false</publish_nested_model_pose>
        <publish_model_pose>true</publish_model_pose>
        <update_frequency>10</update_frequency>
    </plugin>

</model>
</sdf>
"""
# ═══════════════════════════════════════════════════════════════
# SPAWN, BRIDGE, TF
# ═══════════════════════════════════════════════════════════════
def spawn_robot(name, index, x, y, z, yaw):
    sdf = make_robot_sdf(name, index)
    path = f"/tmp/{name}_model.sdf"
    with open(path, 'w') as f:
        f.write(sdf)
    os.sync() if hasattr(os, 'sync') else None
    result = subprocess.run(
        ["ros2", "run", "ros_gz_sim", "create",
         "-world", WORLD_NAME, "-file", path,
         "-name", name, "-x", str(x), "-y", str(y), "-z", str(z), "-Y", str(yaw)],
        capture_output=True, text=True, timeout=15)
    if result.returncode != 0:
        print(f"  [ERR] {name}: {result.stderr.strip()[:120]}")
        return False
    time.sleep(1.5)
    print(f"  [OK] spawn {name} @ ({x:.2f}, {y:.2f})")
    return True

def start_bridge(name, include_tf=False):
    topics = []
    if include_tf:
        topics.append("/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V")
    topics.append(f"/{name}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan")
    for w in ["fl", "fr", "rl", "rr"]:
        topics.append(f"/model/{name}/wheel/{w}/cmd@std_msgs/msg/Float64]gz.msgs.Double")
    topics.append(f"/model/{name}/pose@geometry_msgs/msg/PoseArray[gz.msgs.Pose_V")
    proc = subprocess.Popen(
        ["ros2", "run", "ros_gz_bridge", "parameter_bridge"] + topics,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"  [BRIDGE] {name} PID={proc.pid}")
    return proc

def start_static_tfs(spawned):
    procs = []
    def pub(x, y, z, parent, child):
        p = subprocess.Popen(
            ["ros2", "run", "tf2_ros", "static_transform_publisher",
             str(x), str(y), str(z), "0", "0", "0", parent, child],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p)
        print(f"  [TF] {parent} -> {child}")
    pub(0.0, 0.0, 0.0, WORLD_NAME, "odom")
    for name in spawned:
        pub(0.10, 0.0, 0.06, f"{name}/chassis", f"{name}/lidar_link")
    return procs

def wait_for_topic(topic_name, timeout=10.0):
    start = time.time()
    while time.time() - start < timeout:
        res = subprocess.run(["ros2", "topic", "list"], capture_output=True, text=True)
        if topic_name in res.stdout:
            return True
        time.sleep(0.5)
    return False

# ═══════════════════════════════════════════════════════════════
# EPISODE ĐÁNH GIÁ (có phạt khi không tiến)
# ═══════════════════════════════════════════════════════════════
def run_episode(rnode, net, gen, idx, verbose=False):
    if not rnode.wait_scan(10.0):
        print(f"  [WARN] {rnode.name} no scan")
        return float("inf")

    # Lấy odom ban đầu
    odom = rnode.get_odom()
    if odom is None:
        for _ in range(30):
            time.sleep(0.1)
            odom = rnode.get_odom()
            if odom: break
    start_xy = (odom[0], odom[1]) if odom else (START_X, START_Y)

    # Các bộ đếm
    progress = 0.0
    retreat = 0.0
    n_spin = 0
    n_stuck = 0
    n_dead_end = 0
    no_progress_count = 0
    escaped = False
    timed_out = False
    steps = 0

    prev_odom = odom
    prev_yaw = odom[2] if odom else 0.0
    pos_history = collections.deque(maxlen=STUCK_WINDOW)
    if odom:
        pos_history.append((odom[0], odom[1]))

    last_pos = (odom[0], odom[1]) if odom else (START_X, START_Y)
    t_start = time.time()

    while not _shutdown_event.is_set():
        elapsed = time.time() - t_start
        if elapsed > EPISODE_TIMEOUT:
            timed_out = True
            break

        ranges = rnode.get_scan()
        if ranges is None:
            time.sleep(0.05)
            continue

        odom = rnode.get_odom()

        # Kiểm tra thoát maze
        if odom:
            d_goal = math.hypot(odom[0] - GOAL_X, odom[1] - GOAL_Y)
            if d_goal < GOAL_RADIUS:
                escaped = True
                rnode.stop()
                break

        # Đếm dead end
        if is_dead_end(ranges):
            n_dead_end += 1

        # Tính progress / retreat
        if odom and prev_odom:
            d_prev = math.hypot(prev_odom[0] - GOAL_X, prev_odom[1] - GOAL_Y)
            d_cur  = math.hypot(odom[0] - GOAL_X, odom[1] - GOAL_Y)
            delta = d_prev - d_cur
            if delta > 0:
                progress += delta
            else:
                retreat += abs(delta)

            # Đếm spin (xoay quá nhiều)
            if prev_yaw is not None:
                dyaw = abs(math.atan2(math.sin(odom[2] - prev_yaw), math.cos(odom[2] - prev_yaw)))
                if dyaw > SPIN_THRESH:
                    n_spin += 1
            prev_yaw = odom[2]

        # Phát hiện kẹt (stuck)
        if odom:
            pos_history.append((odom[0], odom[1]))
            if check_stuck(pos_history):
                n_stuck += 1
                # Escape: xoay tại chỗ 90 độ
                for _ in range(2):
                    w_fl, w_fr, w_rl, w_rr = compute_wheel_speeds(0.0, MAX_WZ)
                    rnode.cmd(w_fl, w_fr, w_rl, w_rr)
                    time.sleep(0.3)
                rnode.stop()
                pos_history.clear()
                prev_odom = rnode.get_odom()
                if prev_odom:
                    pos_history.append((prev_odom[0], prev_odom[1]))
                time.sleep(0.1)
                continue

        # Phát hiện không tiến (no progress)
        if odom:
            moved = math.hypot(odom[0] - last_pos[0], odom[1] - last_pos[1])
            if moved < 0.01:
                no_progress_count += 1
            else:
                no_progress_count = 0
            last_pos = (odom[0], odom[1])
            if no_progress_count > NO_PROGRESS_LIMIT:
                # Kết thúc sớm, phạt nặng
                timed_out = True
                break

        # Forward pass mạng neural
        nn_in = build_nn_input(ranges, odom)
        vx, wz = net.forward(nn_in)
        w_fl, w_fr, w_rl, w_rr = compute_wheel_speeds(vx, wz)

        # Gửi lệnh
        rnode.cmd(w_fl, w_fr, w_rl, w_rr)

        prev_odom = odom
        steps += 1
        time.sleep(0.1)

    rnode.stop()
    odom_f = rnode.get_odom()
    final_xy = (odom_f[0], odom_f[1]) if odom_f else start_xy
    dist_final = math.hypot(final_xy[0] - GOAL_X, final_xy[1] - GOAL_Y)

    # Tính cost
    c_dist = COST_DIST_FINAL * dist_final
    c_retreat = COST_RETREAT * retreat
    c_spin = COST_SPIN * n_spin
    c_stuck = COST_STUCK * n_stuck
    c_dead_end = COST_DEAD_END * n_dead_end
    c_timeout = COST_TIMEOUT if timed_out else 0.0
    c_no_progress = COST_NO_PROGRESS if no_progress_count > NO_PROGRESS_LIMIT else 0.0
    b_progress = BONUS_PROGRESS * progress
    b_escape = BONUS_ESCAPE if escaped else 0.0

    cost = (c_dist + c_retreat + c_spin + c_stuck + c_dead_end
            + c_timeout + c_no_progress - b_progress - b_escape)

    if verbose:
        print(f"Gen {gen:03d} [{idx:02d}] {rnode.name} | cost={cost:+.3f}  {'🎉' if escaped else ''}")
        print(f"  dist={dist_final:.3f}  progress={progress:.3f}  retreat={retreat:.3f}  spin={n_spin}  stuck={n_stuck}  dead={n_dead_end}  no_prog={no_progress_count}")
    return cost

# ═══════════════════════════════════════════════════════════════
# THUẬT TOÁN DI TRUYỀN (GA)
# ═══════════════════════════════════════════════════════════════
class GeneticAlgorithm:
    FLAT = NeuralNet.flat_size()
    def __init__(self):
        if os.path.exists(WEIGHTS_FILE):
            print(f"  [GA] Loading previous weights from {WEIGHTS_FILE}")
            try:
                base = NeuralNet.load().to_flat()
                if len(base) != self.FLAT:
                    raise ValueError("size mismatch")
                pop = [base.copy()]
                while len(pop) < GA_POP_SIZE:
                    child = base.copy()
                    mask = np.random.rand(self.FLAT) < 0.20
                    child[mask] += np.random.normal(0, GA_MUTATION_STD*2, mask.sum())
                    pop.append(child)
                self.population = pop
                print(f"  [GA] Initialized from old weights, pop={GA_POP_SIZE}")
            except Exception as e:
                print(f"  [WARN] {e}, random init")
                self.population = [NeuralNet().to_flat() for _ in range(GA_POP_SIZE)]
        else:
            self.population = [NeuralNet().to_flat() for _ in range(GA_POP_SIZE)]
            print(f"  [GA] Random init {GA_POP_SIZE} individuals")
        self.costs = [None] * GA_POP_SIZE
        self.gen = 0
        self.best_flat = None
        self.best_cost = float("inf")
        self.history = []
        self.no_improve = 0
        if os.path.exists(COST_LOG_FILE):
            try:
                with open(COST_LOG_FILE, "rb") as f:
                    self.history = pickle.load(f)
                print(f"  [GA] Loaded history, {len(self.history)} gens")
            except: pass

    def _save_log(self):
        try:
            with open(COST_LOG_FILE, "wb") as f:
                pickle.dump(self.history, f)
        except Exception as e:
            print(f"  [WARN] cannot save log: {e}")

    def evolve(self):
        costs = self.costs
        pop = self.population
        best_i = int(np.argmin(costs))
        if costs[best_i] < self.best_cost:
            self.best_cost = costs[best_i]
            self.best_flat = pop[best_i].copy()
            NeuralNet.from_flat(self.best_flat).save()
            self.no_improve = 0
            print(f"\n  ✅ New best cost = {self.best_cost:.3f}")
        else:
            self.no_improve += 1

        avg_cost = float(np.mean([c for c in costs if c != float("inf")]))
        self.history.append((self.gen, self.best_cost, avg_cost))
        self._save_log()
        self._print_ranking(costs)

        # Chọn lọc
        ranked = sorted(range(len(pop)), key=lambda i: costs[i])
        new_pop = [pop[i].copy() for i in ranked[:GA_ELITE_K]]
        def tournament():
            idx = random.sample(range(len(pop)), GA_TOURNAMENT_K)
            return pop[min(idx, key=lambda i: costs[i])].copy()
        mut_rate = GA_MUTATION_RATE
        while len(new_pop) < GA_POP_SIZE:
            if random.random() < GA_CROSSOVER_P:
                p1, p2 = tournament(), tournament()
                mask = np.random.rand(self.FLAT) < 0.5
                child = np.where(mask, p1, p2)
            else:
                child = tournament()
            if np.random.rand() < mut_rate:
                child += np.random.normal(0, GA_MUTATION_STD, self.FLAT)
            new_pop.append(child)
        self.population = new_pop
        self.costs = [None] * GA_POP_SIZE
        self.gen += 1

    def _print_ranking(self, costs):
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"  📉 Gen {self.gen:03d} | Best cost = {self.best_cost:+.3f} (lower is better)")
        print(f"  {'Rank':<4} {'Robot':<8} {'Cost':>10}  Notes")
        ranked = sorted(enumerate(costs), key=lambda x: x[1])
        for r, (i, c) in enumerate(ranked[:5]):
            medal = ["🥇", "🥈", "🥉"][r] if r < 3 else f"{r+1}."
            note = "⭐ BEST" if c <= self.best_cost + 1e-6 else ("🎉 ESCAPED" if c < -BONUS_ESCAPE * 0.5 else "")
            print(f"  {medal:<4} robot_{i:<8} {c:>+10.3f}  {note}")
        avg = np.mean([c for c in costs if c != float("inf")])
        print(f"  Avg={avg:+.3f}  Min={min(costs):+.3f}  Max={max(costs):+.3f}")
        print(f"  No improve: {self.no_improve}/{PATIENCE}")
        print(sep)

    def should_stop(self):
        return self.no_improve >= PATIENCE

# ═══════════════════════════════════════════════════════════════
# VÒNG LẶP GA CHÍNH
# ═══════════════════════════════════════════════════════════════
def run_ga_loop(rnodes, ga, spawn_positions):
    solved = False
    for gen in range(GA_GENERATIONS):
        if _shutdown_event.is_set() or ga.should_stop():
            break
        print(f"\n{'#'*70}")
        print(f"🚀 GENERATION {gen:03d} | Best cost = {ga.best_cost:.3f}")
        print(f"{'#'*70}")

        nets = [NeuralNet.from_flat(flat) for flat in ga.population]

        # Respawn robots
        for i, rn in enumerate(rnodes):
            sx, sy, syaw = spawn_positions[i]
            qz = math.sin(syaw / 2.0)
            qw = math.cos(syaw / 2.0)
            subprocess.run(
                ["gz", "service", "-s", f"/world/{WORLD_NAME}/set_pose",
                 "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
                 "--timeout", "3000", "--req",
                 f'name: "{rn.name}", position: {{x: {sx}, y: {sy}, z: {Z}}}, orientation: {{z: {qz:.6f}, w: {qw:.6f}}}'],
                capture_output=True)
        time.sleep(2.5)

        # Chạy các episode song song
        cost_results = [None] * len(rnodes)
        def worker(idx, rn, net):
            cost_results[idx] = run_episode(rn, net, gen, idx, verbose=(idx < 3))
        threads = []
        for i, (rn, net) in enumerate(zip(rnodes, nets)):
            t = threading.Thread(target=worker, args=(i, rn, net), daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()

        ga.costs = cost_results

        # Kiểm tra nếu có robot thoát maze
        for i, c in enumerate(cost_results):
            if c is not None and c < -BONUS_ESCAPE * 0.5:
                print(f"\n🎉🎉🎉 robot_{i} ESCAPED the maze! cost={c:.3f} at gen {gen}")
                solved = True
                break

        ga.evolve()
        if solved:
            break
    return solved

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  GA MAZE SOLVER — Mecanum 4-Wheel (throttle + steering)")
    print(f"  World: {WORLD_NAME} | Goal: ({GOAL_X}, {GOAL_Y}) radius {GOAL_RADIUS}")
    print(f"{sep}\n")

    all_procs = []
    spawned = []
    spawn_pos = []

    print("[1/3] Spawning robots and bridges...")
    for i in range(N_ROBOTS):
        name = f"robot_{i}"
        x = START_X
        y = START_Y + i * SPACING
        yaw = START_YAW
        if not spawn_robot(name, i, x, y, Z, yaw):
            print(f"  [SKIP] {name} spawn failed")
            continue
        spawned.append(name)
        spawn_pos.append((x, y, yaw))
        include_tf = (len(spawned) == 1)
        proc = start_bridge(name, include_tf)
        all_procs.append(proc)
        time.sleep(SPAWN_DELAY)

    if not spawned:
        print("[ERROR] No robot spawned!")
        sys.exit(1)

    print(f"\n  ✅ Spawned {len(spawned)} robots")

    print("\n[2/3] Static TF...")
    all_procs += start_static_tfs(spawned)
    time.sleep(1.0)

    print("\n[3/3] Initializing ROS2 and GA...")
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import MultiThreadedExecutor

    rclpy.init()
    executor = MultiThreadedExecutor(num_threads=len(spawned) + 2)
    master_node = Node("ga_maze_master")
    rnodes = [RobotNode(name, master_node) for name in spawned]
    executor.add_node(master_node)

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    time.sleep(1.5)

    print("\n  Waiting for scan topics...")
    for rn in rnodes:
        ok = wait_for_topic(f"/{rn.name}/scan", 15.0)
        print(f"  {'[OK]' if ok else '[WARN]'} {rn.name} scan topic ready")

    ga = GeneticAlgorithm()

    def shutdown(sig=None, frame=None):
        print("\n[INFO] Shutting down...")
        _shutdown_event.set()
        for rn in rnodes:
            try:
                rn.stop()
            except:
                pass
        try:
            executor.shutdown()
            rclpy.shutdown()
        except:
            pass
        for p in all_procs:
            try:
                p.terminate()
            except:
                pass
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        solved = run_ga_loop(rnodes, ga, spawn_pos)
    except Exception as e:
        print(f"[ERR] GA exception: {e}")
        import traceback
        traceback.print_exc()
        solved = False

    if solved:
        print(f"\n{'★'*70}")
        print(f"  ✅ MAZE SOLVED! Best cost = {ga.best_cost:.3f}")
        print(f"  Weights saved to {WEIGHTS_FILE}")
        print(f"{'★'*70}")
    else:
        print(f"\n  GA finished after {ga.gen} generations.")
        print(f"  Best cost = {ga.best_cost:.3f}")

    shutdown()

if __name__ == "__main__":
    main()