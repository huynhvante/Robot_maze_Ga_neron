#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════╗
║       MAZE SOLVER — Hybrid GA + Q-Learning                       ║
║       Robot: Mecanum wheel  |  World: maze                       ║
║       Cảm biến: LiDAR 16 tia  |  Platform: ROS2 + Gazebo        ║
╠══════════════════════════════════════════════════════════════════╣
║  FIX so với version cũ:                                          ║
║  [1] rclpy.init() gọi 1 lần duy nhất trong main()               ║
║  [2] MultiThreadedExecutor spin trong 1 thread nền riêng         ║
║  [3] get_scan() chỉ đọc buffer, KHÔNG gọi spin_once             ║
║  [4] LiDAR 16 tia (22.5°/tia) thay vì 360 tia                   ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os, sys, math, time, signal, random
import threading, subprocess, tempfile, pickle
import numpy as np

# ═══════════════════════════════════════════════════════════════════
#  CẤU HÌNH CHUNG
# ═══════════════════════════════════════════════════════════════════

WORLD_NAME   = "maze"
N_ROBOTS     = 4
START_X      = 0
START_Y      = 1.5
Z            = 0.05
SPACING      = 0
SPAWN_DELAY  = 0.1

LINEAR_SPEED = 0.20
TURN_SPEED   = 0.55
SIDE_SPEED   = 0.15

DIST_CLOSE   = 0.18
DIST_MED     = 0.35

# LiDAR 16 tia — mỗi tia cách nhau 22.5°
LIDAR_RAYS   = 16
RAY_STEP     = 360.0 / LIDAR_RAYS   # 22.5°

# Q-Learning
ALPHA         = 0.25
GAMMA         = 0.85
EPSILON_START = 0.90
EPSILON_MIN   = 0.05
EPSILON_DECAY = 0.995

R_FORWARD   =  1.0
R_TURN      =  0.3
R_COLLISION = -15.0
R_EXPLORE   =  0.5
R_STUCK     = -2.0

# GA
GA_POP_SIZE      = 12
GA_GENERATIONS   = 8
GA_EPISODE_STEPS = 150
GA_ELITE_K       = 2
GA_MUTATION_RATE = 0.15
GA_MUTATION_STD  = 0.3
GA_CROSSOVER     = 0.75

QTABLE_SAVE = "qtable_best.pkl"

# ═══════════════════════════════════════════════════════════════════
#  STATE / ACTION
#  16 tia LiDAR — đọc 5 hướng chính → 3^5 = 243 states
#
#  Mapping góc → chỉ số tia (16 tia, 0°=idx0, tăng ngược kim đồng hồ)
#    0°  → idx  0  (front)
#   45°  → idx  2  (front-left)
#   90°  → idx  4  (left)
#  180°  → idx  8  (back)
#  270°  → idx 12  (right)
#  315°  → idx 14  (front-right)
# ═══════════════════════════════════════════════════════════════════

N_STATES  = 3 ** 5   # 243
N_ACTIONS = 5


def _ray_idx(deg: float) -> int:
    return int(round(deg / RAY_STEP)) % LIDAR_RAYS


def _sector(ranges, center_deg: float, hw: int = 1) -> float:
    """Min khoảng cách trong ±hw tia quanh center_deg."""
    ci = _ray_idx(center_deg)
    n  = len(ranges)
    vals = [ranges[(ci + d) % n]
            for d in range(-hw, hw + 1)
            if math.isfinite(ranges[(ci + d) % n])
            and ranges[(ci + d) % n] > 0.02]
    return min(vals) if vals else 4.0


def discretize(d: float) -> int:
    if d <= DIST_CLOSE: return 0
    if d <= DIST_MED:   return 1
    return 2


def state_from_scan(ranges) -> int:
    f  = discretize(_sector(ranges,   0))
    fl = discretize(_sector(ranges,  45))
    fr = discretize(_sector(ranges, 315))
    l  = discretize(_sector(ranges,  90))
    r  = discretize(_sector(ranges, 270))
    return f * 81 + fl * 27 + fr * 9 + l * 3 + r


def raw_distances(ranges) -> dict:
    return {
        "front": _sector(ranges,   0),
        "fl"   : _sector(ranges,  45),
        "fr"   : _sector(ranges, 315),
        "left" : _sector(ranges,  90),
        "right": _sector(ranges, 270),
        "back" : _sector(ranges, 180),
    }


def action_to_cmd(a: int):
    if   a == 0: return  LINEAR_SPEED,  0.0,        0.0
    elif a == 1: return  0.0,           TURN_SPEED, 0.0
    elif a == 2: return  0.0,          -TURN_SPEED, 0.0
    elif a == 3: return  0.0,           0.0,        SIDE_SPEED
    elif a == 4: return  0.0,           0.0,       -SIDE_SPEED
    return 0.0, 0.0, 0.0


def compute_reward(dist, action, already_visited, collision) -> float:
    if collision: return R_COLLISION
    r = 0.0
    if   action == 0 and dist["front"] > DIST_MED: r += R_FORWARD
    elif action in (1, 2):                          r += R_TURN * 0.5
    elif action in (3, 4):                          r += R_TURN * 0.3
    if dist["front"] < DIST_CLOSE:                  r -= 3.0
    if dist["left"]  < DIST_CLOSE or \
       dist["right"] < DIST_CLOSE:                  r -= 1.0
    if not already_visited:                         r += R_EXPLORE
    return r


# ═══════════════════════════════════════════════════════════════════
#  Q-AGENT
# ═══════════════════════════════════════════════════════════════════

class QAgent:
    def __init__(self, qtable=None):
        self.Q        = qtable.copy() if qtable is not None \
                        else np.zeros((N_STATES, N_ACTIONS))
        self.epsilon  = EPSILON_START
        self.steps    = 0
        self.episodes = 0

    def choose_action(self, state, explore=True):
        if explore and random.random() < self.epsilon:
            return random.randint(0, N_ACTIONS - 1)
        return int(np.argmax(self.Q[state]))

    def update(self, s, a, r, s2, done=False):
        target = r if done else r + GAMMA * np.max(self.Q[s2])
        self.Q[s, a] += ALPHA * (target - self.Q[s, a])
        self.steps += 1

    def decay_epsilon(self):
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)
        self.episodes += 1

    def save(self, path=QTABLE_SAVE):
        with open(path, "wb") as f:
            pickle.dump({"Q": self.Q, "epsilon": self.epsilon,
                         "episodes": self.episodes}, f)
        print(f"  [Q] Saved → {path}  eps={self.epsilon:.3f}")

    @classmethod
    def load(cls, path=QTABLE_SAVE):
        with open(path, "rb") as f:
            d = pickle.load(f)
        ag = cls(d["Q"])
        ag.epsilon = d["epsilon"]; ag.episodes = d["episodes"]
        print(f"  [Q] Loaded ← {path}  eps={ag.epsilon:.3f}")
        return ag


# ═══════════════════════════════════════════════════════════════════
#  GENETIC ALGORITHM
# ═══════════════════════════════════════════════════════════════════

class GeneticAlgorithm:
    def __init__(self):
        self.population     = [np.random.uniform(-1, 1, (N_STATES, N_ACTIONS))
                                for _ in range(GA_POP_SIZE)]
        self.fitness_scores = [0.0] * GA_POP_SIZE
        self.generation     = 0
        self.best_qtable    = None
        self.best_fitness   = -np.inf
        self.history        = []

    def evaluate(self, qtable, scan_fn, cmd_fn) -> float:
        agent = QAgent(qtable); agent.epsilon = 0.10
        total = 0.0; visited = set(); stuck = 0; last_s = -1

        for _ in range(GA_EPISODE_STEPS):
            ranges = scan_fn()
            if ranges is None: time.sleep(0.1); continue

            dist   = raw_distances(ranges)
            state  = state_from_scan(ranges)
            action = agent.choose_action(state)
            vx, wz, vy = action_to_cmd(action)

            reward = compute_reward(dist, action,
                                    state in visited,
                                    dist["front"] < DIST_CLOSE)
            if state == last_s: stuck += 1
            else:               stuck  = 0
            if stuck > 8: reward += R_STUCK

            visited.add(state); last_s = state
            total += reward
            cmd_fn(vx, wz, vy)
            time.sleep(0.10)

            if dist["front"] < 0.08:
                total += R_COLLISION * 2; break

        cmd_fn(0, 0, 0); time.sleep(0.3)
        return total

    def evolve(self):
        s = self.fitness_scores; p = self.population
        bi = int(np.argmax(s))
        if s[bi] > self.best_fitness:
            self.best_fitness = s[bi]; self.best_qtable = p[bi].copy()
        avg = float(np.mean(s))
        self.history.append((self.generation, self.best_fitness, avg))
        print(f"  [GA] Gen{self.generation:02d} best={self.best_fitness:.1f} "
              f"avg={avg:.1f} worst={min(s):.1f}")

        def tourney(k=3):
            idx = random.sample(range(len(p)), k)
            return p[max(idx, key=lambda i: s[i])].copy()

        si = sorted(range(len(p)), key=lambda i: s[i], reverse=True)
        new = [p[i].copy() for i in si[:GA_ELITE_K]]
        while len(new) < GA_POP_SIZE:
            c = np.where(np.random.rand(*p[0].shape) < 0.5,
                         tourney(), tourney()) \
                if random.random() < GA_CROSSOVER else tourney()
            m = np.random.rand(*c.shape) < GA_MUTATION_RATE
            c[m] += np.random.normal(0, GA_MUTATION_STD, m.sum())
            new.append(np.clip(c, -10, 10))

        self.population = new
        self.fitness_scores = [0.0] * GA_POP_SIZE
        self.generation += 1

    def print_stats(self):
        print(f"\n{'─'*46}\n  GA SUMMARY")
        for g, b, a in self.history:
            print(f"  Gen{g:02d}  best={b:+8.1f}  avg={a:+8.1f}")
        print(f"{'─'*46}\n")


# ═══════════════════════════════════════════════════════════════════
#  SDF — LiDAR 16 tia
# ═══════════════════════════════════════════════════════════════════

def make_robot_sdf(robot_name, index):
    scan_topic = f"/{robot_name}/scan"
    palette = ["0.2 0.8 0.2 1","0.2 0.4 0.9 1","0.9 0.8 0.1 1",
               "0.9 0.2 0.8 1","0.1 0.9 0.9 1","0.9 0.5 0.1 1"]
    color = palette[index % len(palette)]
    return f"""<?xml version="1.0" ?>
<sdf version="1.6">
    <physics name="default_physics" type="ode">
    <max_step_size>0.01</max_step_size>
    <real_time_update_rate>30</real_time_update_rate>
    </physics>
  <model name="{robot_name}" xmlns:gz="http://gazebosim.org/schema">
    <pose>0 0 0.05 0 0 0</pose>
    <link name="chassis">
      <pose>0 0 0.025 0 0 0</pose>
      <inertial><mass>0.25</mass>
        <inertia><ixx>3.776e-4</ixx><ixy>0</ixy><ixz>0</ixz>
                 <iyy>1.3542e-3</iyy><iyz>0</iyz><izz>1.6276e-3</izz></inertia>
      </inertial>
      <visual name="visual">
        <geometry><box><size>0.25 0.125 0.05</size></box></geometry>
        <material><ambient>{color}</ambient><diffuse>{color}</diffuse>
          <specular>0.3 0.3 0.3 1</specular></material>
      </visual>
        <collision name="collision">
        <geometry>
            <box><size>0.25 0.125 0.05</size></box>
        </geometry>

        <surface>
            <contact>
            <category_bitmask>0x02</category_bitmask>
            <collide_bitmask>0x01</collide_bitmask>
            </contact>
        </surface>
        </collision>
    </link>

    <link name="lidar_link">
      <pose>0.10 0 0.06 0 0 0</pose>
      <inertial><mass>0.02</mass>
        <inertia><ixx>1e-5</ixx><ixy>0</ixy><ixz>0</ixz>
                 <iyy>1e-5</iyy><iyz>0</iyz><izz>1e-5</izz></inertia>
      </inertial>
      <collision name="c">
        <geometry><cylinder><radius>0.015</radius><length>0.02</length></cylinder></geometry>
      </collision>
      <visual name="v">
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
              <samples>16</samples>
              <resolution>1</resolution>
              <min_angle>0</min_angle>
              <max_angle>6.28319</max_angle>
            </horizontal>
          </scan>
          <range><min>0.05</min><max>12.0</max><resolution>0.01</resolution></range>
          <noise><type>gaussian</type><mean>0</mean><stddev>0.005</stddev></noise>
        </lidar>
      </sensor>
    </link>

    <joint name="lidar_joint" type="fixed">
      <parent>chassis</parent><child>lidar_link</child>
    </joint>

    <link name="front_left_wheel">
      <pose>0.08 0.0725 -0.025 -1.5708 0 0</pose>
      <inertial><mass>0.04</mass>
        <inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
                 <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia>
      </inertial>
      <visual name="v"><pose>0 0 0 1.5708 0 0</pose>
        <geometry><mesh>
          <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_left.STL</uri>
          <scale>0.0005 0.0005 0.0005</scale>
        </mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material>
      </visual>
      <collision name="c"><geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>0</mu2>
          <fdir1 gz:expressed_in="chassis">1 -1 0</fdir1>
        </ode></friction></surface>
      </collision>
    </link>
    <link name="rear_left_wheel">
      <pose>-0.08 0.0725 -0.025 -1.5708 0 0</pose>
      <inertial><mass>0.04</mass>
        <inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
                 <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia>
      </inertial>
      <visual name="v"><pose>0 0 0 1.5708 0 0</pose>
        <geometry><mesh>
          <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_right.STL</uri>
          <scale>0.0005 0.0005 0.0005</scale>
        </mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material>
      </visual>
      <collision name="c"><geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>0</mu2>
          <fdir1 gz:expressed_in="chassis">1 1 0</fdir1>
        </ode></friction></surface>
      </collision>
    </link>
    <link name="front_right_wheel">
      <pose>0.08 -0.0725 -0.025 -1.5708 0 0</pose>
      <inertial><mass>0.04</mass>
        <inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
                 <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia>
      </inertial>
      <visual name="v"><pose>0 0 0 1.5708 0 0</pose>
        <geometry><mesh>
          <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_right.STL</uri>
          <scale>0.0005 0.0005 0.0005</scale>
        </mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material>
      </visual>
      <collision name="c"><geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>0</mu2>
          <fdir1 gz:expressed_in="chassis">1 1 0</fdir1>
        </ode></friction></surface>
      </collision>
    </link>
    <link name="rear_right_wheel">
      <pose>-0.08 -0.0725 -0.025 -1.5708 0 0</pose>
      <inertial><mass>0.04</mass>
        <inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
                 <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia>
      </inertial>
      <visual name="v"><pose>0 0 0 1.5708 0 0</pose>
        <geometry><mesh>
          <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_left.STL</uri>
          <scale>0.0005 0.0005 0.0005</scale>
        </mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material>
      </visual>
      <collision name="c"><geometry><sphere><radius>0.025</radius></sphere></geometry>
        <surface><friction><ode><mu>1.0</mu><mu2>0</mu2>
          <fdir1 gz:expressed_in="chassis">1 -1 0</fdir1>
        </ode></friction></surface>
      </collision>
    </link>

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

    <plugin filename="gz-sim-mecanum-drive-system"
            name="gz::sim::systems::MecanumDrive">
      <front_left_joint>front_left_wheel_joint</front_left_joint>
      <front_right_joint>front_right_wheel_joint</front_right_joint>
      <back_left_joint>rear_left_wheel_joint</back_left_joint>
      <back_right_joint>rear_right_wheel_joint</back_right_joint>
      <wheel_separation>0.145</wheel_separation>
      <wheelbase>0.160</wheelbase>
      <wheel_radius>0.025</wheel_radius>
      <min_acceleration>-5</min_acceleration>
      <max_acceleration>5</max_acceleration>
      <topic>/model/{robot_name}/cmd_vel</topic>
      <odom_topic>/model/{robot_name}/odometry</odom_topic>
      <tf_topic>/tf</tf_topic>
      <frame_id>odom</frame_id>
      <child_frame_id>{robot_name}/chassis</child_frame_id>
    </plugin>
  </model>
</sdf>
"""


# ═══════════════════════════════════════════════════════════════════
#  SPAWN / BRIDGE / TF
# ═══════════════════════════════════════════════════════════════════

def spawn_robot(name, index, x, y, z):
    sdf = make_robot_sdf(name, index)
    tmp = tempfile.NamedTemporaryFile(
        mode='w', suffix='.sdf', delete=False, prefix=f"{name}_")
    tmp.write(sdf); tmp.close()
    res = subprocess.run(
        ["ros2", "run", "ros_gz_sim", "create",
         "-world", WORLD_NAME, "-file", tmp.name,
         "-name", name,
         "-x", str(x), "-y", str(y), "-z", str(z),
         "-Y", "-1.5708"],       # xoay -90° quanh trục Z
        capture_output=True, text=True)
    os.unlink(tmp.name)
    if res.returncode != 0:
        print(f"  [ERR] {name}: {res.stderr.strip()}"); return False
    print(f"  [OK]  spawn {name} @ ({x:.2f},{y:.2f}) yaw=-90°")
    return True


def start_bridge(spawned):
    topics = ["/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V"]
    for n in spawned:
        topics += [
            f"/{n}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            f"/model/{n}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            f"/model/{n}/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        ]
    proc = subprocess.Popen(
        ["ros2", "run", "ros_gz_bridge", "parameter_bridge"] + topics,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"  [OK]  bridge PID={proc.pid} ({len(topics)} topics)")
    return proc


def start_static_tfs(spawned):
    procs = []
    def pub(x, y, z, parent, child):
        p = subprocess.Popen(
            ["ros2", "run", "tf2_ros", "static_transform_publisher",
             str(x), str(y), str(z), "0","0","0", parent, child],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p)
        print(f"  [TF]  {parent} → {child}")
    pub(0,0,0, WORLD_NAME, "odom")
    for n in spawned:
        pub(0.10, 0, 0.06, f"{n}/chassis", f"{n}/lidar_link")
    return procs


# ═══════════════════════════════════════════════════════════════════
#  ROBOT NODE WRAPPER
#  - Tạo node ROS2 và đăng ký vào executor chung
#  - get_scan() chỉ đọc buffer, KHÔNG gọi spin_once
# ═══════════════════════════════════════════════════════════════════

class RobotNode:
    def __init__(self, robot_name: str, executor):
        from rclpy.node import Node
        from sensor_msgs.msg import LaserScan
        from geometry_msgs.msg import Twist

        self.name  = robot_name
        self._lock = threading.Lock()
        self._scan = None

        self._node = Node(f"ga_qlearn_{robot_name.replace('-','_')}")
        self._pub  = self._node.create_publisher(
            Twist, f"/model/{robot_name}/cmd_vel", 10)
        self._node.create_subscription(
            LaserScan, f"/{robot_name}/scan", self._cb, 10)

        executor.add_node(self._node)   # đăng ký vào executor chung
        print(f"  [NODE] {self._node.get_name()} added to executor")

    def _cb(self, msg):
        with self._lock:
            self._scan = list(msg.ranges)

    def get_scan(self, timeout=3.0):
        """Đọc buffer scan — KHÔNG spin, executor lo riêng."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                if self._scan is not None:
                    return list(self._scan)
            time.sleep(0.02)
        return None

    def cmd(self, vx=0.0, wz=0.0, vy=0.0):
        from geometry_msgs.msg import Twist
        m = Twist()
        m.linear.x = float(vx); m.linear.y = float(vy)
        m.angular.z = float(wz)
        self._pub.publish(m)

    def stop(self):
        self.cmd()

    def log(self):
        return self._node.get_logger()


# ═══════════════════════════════════════════════════════════════════
#  SOLVER (chạy trong thread riêng cho mỗi robot)
# ═══════════════════════════════════════════════════════════════════

def run_solver(rnode: RobotNode):
    name = rnode.name
    log  = rnode.log()

    # Chờ LiDAR
    log.info(f"[{name}] Đợi LiDAR {LIDAR_RAYS} tia...")
    scan = None
    while scan is None:
        scan = rnode.get_scan(); time.sleep(0.2)
    log.info(f"[{name}] LiDAR OK — {len(scan)} tia, mỗi tia {RAY_STEP}°")

    # Nạp Q-table hoặc chạy GA
    if os.path.exists(QTABLE_SAVE):
        agent = QAgent.load(QTABLE_SAVE)
        log.info(f"[{name}] Dùng Q-table cũ, bỏ qua GA")
    else:
        log.info(f"[{name}] GA bắt đầu — {GA_GENERATIONS} thế hệ × "
                 f"{GA_POP_SIZE} cá thể...")
        ga = GeneticAlgorithm()
        for gen in range(GA_GENERATIONS):
            print(f"\n  [GA/{name}] Thế hệ {gen+1}/{GA_GENERATIONS}")
            for idx, qt in enumerate(ga.population):
                print(f"    cá thể {idx+1:02d}...", end=" ", flush=True)
                f = ga.evaluate(qt, rnode.get_scan, rnode.cmd)
                ga.fitness_scores[idx] = f
                print(f"fitness={f:+.1f}")
            ga.evolve()
        ga.print_stats()
        agent = QAgent(ga.best_qtable)
        agent.epsilon = EPSILON_START * 0.5
        agent.save()
        log.info(f"[{name}] GA xong! best_fitness={ga.best_fitness:.1f}")

    # Q-Learning online
    log.info(f"[{name}] Q-Learning online  ε={agent.epsilon:.3f}")
    episode    = 0
    ep_rewards = []

    while True:
        episode += 1
        ep_r = 0.0; ep_steps = 0
        visited = set(); stuck = 0; last_s = -1

        while True:
            ranges = rnode.get_scan()
            if ranges is None: time.sleep(0.05); continue

            dist   = raw_distances(ranges)
            state  = state_from_scan(ranges)
            action = agent.choose_action(state)
            vx, wz, vy = action_to_cmd(action)

            if state == last_s: stuck += 1
            else:               stuck  = 0
            last_s = state

            collision = dist["front"] < DIST_CLOSE * 0.7
            reward    = compute_reward(dist, action,
                                       state in visited, collision)
            if stuck > 10: reward += R_STUCK
            visited.add(state)

            rnode.cmd(vx, wz, vy)
            time.sleep(0.10)

            r2 = rnode.get_scan() or ranges
            s2 = state_from_scan(r2)
            agent.update(state, action, reward, s2, done=collision)

            ep_r += reward; ep_steps += 1

            if collision:
                rnode.stop(); time.sleep(0.4); break
            if ep_steps >= 300:
                break

        agent.decay_epsilon()
        ep_rewards.append(ep_r)

        if episode % 5 == 0:
            avg = float(np.mean(ep_rewards[-10:])) \
                  if len(ep_rewards) >= 10 else float(np.mean(ep_rewards))
            log.info(f"[{name}] Ep={episode:4d} R={ep_r:+6.1f} "
                     f"avg10={avg:+6.1f} ε={agent.epsilon:.3f} "
                     f"steps={ep_steps}")

        if episode % 20 == 0:
            agent.save()


# ═══════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    print(f"\n{'═'*64}")
    print(f"  GA + Q-Learning Maze Solver  |  LiDAR {LIDAR_RAYS} tia")
    print(f"  World={WORLD_NAME}  N_robots={N_ROBOTS}")
    print(f"{'═'*64}\n")

    all_procs = []

    # 1. Spawn
    print("[ 1/4 ] Spawning robots...")
    spawned = []
    for i in range(N_ROBOTS):
        name = f"robot_{i}"
        if spawn_robot(name, i, START_X, START_Y + i * SPACING, Z):
            spawned.append(name)
        time.sleep(SPAWN_DELAY)
    if not spawned:
        print("[ERR] Không spawn được!"); sys.exit(1)

    # 2. Bridge
    print("\n[ 2/4 ] Bridge...")
    bridge = start_bridge(spawned)
    all_procs.append(bridge)
    time.sleep(2)

    # 3. TF
    print("\n[ 3/4 ] Static TF...")
    all_procs += start_static_tfs(spawned)
    time.sleep(1)

    # 4. ROS2: init 1 lần + executor chung
    print("\n[ 4/4 ] ROS2 init + nodes + solvers...")
    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    rclpy.init()                                      # ← CHỈ GỌI 1 LẦN
    executor = MultiThreadedExecutor(num_threads=len(spawned) + 2)

    rnodes = [RobotNode(n, executor) for n in spawned]

    # Executor spin trong 1 thread nền duy nhất
    threading.Thread(target=executor.spin, daemon=True,
                     name="ros_executor").start()
    print(f"  [OK]  executor spinning ({len(spawned)} nodes)")
    time.sleep(1.0)

    # Solver thread cho từng robot
    for rn in rnodes:
        threading.Thread(target=run_solver, args=(rn,),
                         daemon=True, name=f"solver_{rn.name}").start()
        print(f"  [OK]  solver → {rn.name}")

    # Banner
    sep = "═" * 64
    print(f"\n{sep}")
    print(f"  LiDAR   : {LIDAR_RAYS} tia × {RAY_STEP:.1f}° | "
          f"states={N_STATES} | actions={N_ACTIONS}")
    print(f"  GA      : {GA_POP_SIZE} pop × {GA_GENERATIONS} gen × "
          f"{GA_EPISODE_STEPS} steps/eval")
    print(f"  Q-Learn : α={ALPHA} γ={GAMMA} ε {EPSILON_START}→{EPSILON_MIN}")
    print(f"  Q-table : {QTABLE_SAVE}  (xóa để train lại GA)")
    print(f"  Tia LiDAR: front=0° fl=45° left=90° back=180° "
          f"right=270° fr=315°")
    print(f"{sep}\n  Ctrl+C để dừng\n{sep}\n")

    # Cleanup
    def shutdown(sig, frame):
        print("\n[INFO] Dừng...")
        for rn in rnodes:
            try: rn.stop()
            except: pass
        try: executor.shutdown(); rclpy.shutdown()
        except: pass
        for p in all_procs:
            try: p.terminate()
            except: pass
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    while True:
        time.sleep(1)
        if bridge.poll() is not None:
            print("[WARN] Bridge chết!"); shutdown(None, None)


if __name__ == "__main__":
    main()