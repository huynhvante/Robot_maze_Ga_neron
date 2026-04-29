import os, sys, math, time, signal, random, pickle, collections
import threading, subprocess
import numpy as np

# CẤU HÌNH MÔI TRƯỜNG
WORLD_NAME      = "maze"
N_ROBOTS        = 10
START_X         = 0.0
START_Y         = 0.85           # [FIX-7] Spawn sâu vào trong mê cung, tránh robot
                                 # lùi ra cửa vào rồi đi vòng ngoài đến goal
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
MAX_WHEEL_SPEED = 9.0           # rad/s
MAX_VX          = MAX_WHEEL_SPEED * WHEEL_RADIUS   # ~0.3 m/s
MAX_WZ          = 1.0            # rad/s

LIDAR_SAMPLES   = 360
LIDAR_MAX       = 4.0

NEAR_WALL_DIST  = 0.30
WALL_CRASH_DIST = 0.08           # coi như đã chạm tường: dừng episode ngay
STUCK_DIST_THR  = 0.06           # [FIX-12] Tăng từ 0.04→0.06: phát hiện stuck sớm hơn
STUCK_WINDOW    = 20             # [FIX-12] Giảm từ 25→20: window ngắn hơn
SPIN_THRESH     = math.pi / 6   # [FIX-12] Nhạy hơn: pi/6 thay vì pi/5 (~30°/bước)
EPISODE_TIMEOUT = 180
CONTROL_DT       = 0.1
NO_PROGRESS_LIMIT = 45           # cho robot đủ thời gian quay/chỉnh hướng trước khi bị loại
NO_PROGRESS_MIN_MOVE = 0.003     # ngưỡng dịch chuyển tối thiểu mỗi bước điều khiển
NO_PROGRESS_MOVE_RATIO = 0.30    # so với quãng đường dự kiến từ lệnh trước
NO_PROGRESS_TURN_WZ = 0.30       # nếu đang quay để tìm hướng thì nới kiểm tra no-progress
SAFETY_SLOW_DIST = 0.45          # bớt bóp ga quá sớm ngay tại vị trí spawn
SAFETY_STOP_DIST = 0.18          # vẫn dừng khi rất sát tường
SAFETY_FRONT_HALF = 18           # nửa góc quét cho vùng phía trước
SAFETY_TURN_GAIN = 0.85          # độ mạnh của bias quay tránh tường
SAFETY_SIDE_GAIN = 0.35          # bias nhẹ để bớt ôm tường
SAFETY_MIN_TURN = 0.35           # rad/s, tốc độ quay tối thiểu khi phía trước bị chặn

WEIGHTS_FILE    = "ga_best_weights.pkl"
COST_LOG_FILE   = "ga_cost_history.pkl"
CHECKPOINT_FILE = "ga_checkpoint.pkl"
CHECKPOINT_VERSION = 1

# KIẾN TRÚC MẠNG NƠRON (đầu ra: throttle, steering)
NN_INPUT  = 12   # [FIX-12] Tăng từ 11→12: thêm feature min_lidar (khoảng cách gần tường nhất)
NN_H1     = 16
NN_H2     = 8
NN_OUTPUT = 2   # throttle (0..1), steering (-1..1)

# THUẬT TOÁN DI TRUYỀN (GA)
GA_POP_SIZE      = N_ROBOTS
GA_ELITE_K       = 2
GA_MUTATION_RATE = 0.05          # xác suất đột biến MỖI GENE (per-gene)
GA_MUTATION_STD  = 0.25
GA_BOOTSTRAP_CLONES = 3          # giữ vài bản sao nguyên vẹn của checkpoint tốt nhất
GA_BOOTSTRAP_MUTATION_RATE = 0.08
GA_BOOTSTRAP_MUTATION_STD  = 0.10
GA_BOOTSTRAP_RANDOM = 2          # thêm vài cá thể random để thoát checkpoint xấu
GA_KEEP_BEST_CLONES = 1          # luôn giữ cá thể tốt nhất từng thấy sang thế hệ sau
GA_CROSSOVER_P   = 0.80
GA_TOURNAMENT_K  = 3
GA_GENERATIONS   = 100000
PATIENCE         = 100000        # số thế hệ không cải thiện thì dừng

# HÀM CHI PHÍ (tối thiểu hóa, chuẩn hoá theo tỷ lệ)
COST_DIST_FINAL    = 120.0       # trọng số cho remaining_ratio
COST_RETREAT       = 50.0        # trọng số cho retreat_ratio
COST_SPIN          = 18.0        # trọng số cho spin_rate
COST_STUCK         = 22.0        # phạt mỗi lần kích hoạt stuck recovery
COST_DEAD_END      = 18.0        # trọng số cho dead_end_rate
COST_NEAR_WALL     = 30.0        # trọng số cho wall_clearance_rate
COST_CRASH         = 160.0       # chạm tường là thất bại nặng
COST_TIMEOUT       = 35.0
COST_NO_PROGRESS   = 55.0
COST_TIME          = 8.0         # trọng số cho time_ratio
COST_UNSAFE_FWD    = 45.0        # phạt ý định lao thẳng vào vùng bị chặn
BONUS_PROGRESS     = 80.0        # thưởng theo progress_ratio
BONUS_EFFICIENCY   = 30.0        # thưởng theo path_efficiency
BONUS_ESCAPE       = 260.0
BONUS_FAST_ESCAPE  = 80.0        # thưởng thêm nếu thoát sớm

_shutdown_event = threading.Event()

def robot_bitmask(index):
    return 1 << (index % 16)

# [FIX-2] ĐỘNG HỌC MECANUM ĐÚNG (vx, vy=0, wz → 4 bánh)
#
# Công thức Mecanum đầy đủ:
#   w_fl = (vx - vy - wz*(lx+ly)) / r
#   w_fr = (vx + vy + wz*(lx+ly)) / r
#   w_rl = (vx + vy - wz*(lx+ly)) / r   ← dấu vy đảo so với w_fl
#   w_rr = (vx - vy + wz*(lx+ly)) / r   ← dấu vy đảo so với w_fr
#
# Vì NN không xuất vy nên vy=0 ở đây, nhưng công thức đúng để
# mở rộng sau này và tránh nhầm lẫn w_fl=w_rl.
def compute_wheel_speeds(vx, wz, vy=0.0):
    r  = WHEEL_RADIUS
    lx = WHEEL_SEP  / 2.0
    ly = WHEEL_BASE / 2.0
    k  = lx + ly
    w_fl = (vx - vy - wz * k) / r
    w_fr = (vx + vy + wz * k) / r
    w_rl = (vx + vy - wz * k) / r   # [FIX-2] dấu vy đảo, khác w_fl
    w_rr = (vx - vy + wz * k) / r   # [FIX-2] dấu vy đảo, khác w_fr
    clip = lambda w: float(np.clip(w, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))
    return clip(w_fl), clip(w_fr), clip(w_rl), clip(w_rr)

# MẠNG NƠRON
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
                    self.W[key] = np.random.randn(*shape) * math.sqrt(2.0 / fan_in)
                else:
                    self.W[key] = np.zeros(shape)
            # Bias tiến vừa phải ban đầu để giảm xu hướng lao thẳng vào tường.
            self.W["b3"] = np.array([0.5, 0.0], dtype=np.float32)

    def forward(self, x11):
        x  = np.asarray(x11, dtype=np.float32)
        h1 = np.maximum(0.0, self.W["W1"] @ x  + self.W["b1"])
        h2 = np.maximum(0.0, self.W["W2"] @ h1 + self.W["b2"])
        out = self.W["W3"] @ h2 + self.W["b3"]
        throttle = 1.0 / (1.0 + np.exp(-out[0]))   # sigmoid → [0,1]
        steering = np.tanh(out[1])                  # tanh   → [-1,1]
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
            net.W[key] = flat[idx:idx + n].reshape(shape).copy()
            idx += n
        return net

    @staticmethod
    def flat_size():
        return sum(int(np.prod(s)) for _, s in NeuralNet.SHAPES)

    def save(self, path=WEIGHTS_FILE):
        with open(path, "wb") as f:
            pickle.dump(self.W, f)
        print(f"  💾 Saved weights → {path}")

    @classmethod
    def load(cls, path=WEIGHTS_FILE):
        with open(path, "rb") as f:
            return cls(pickle.load(f))

# HÀM TIỆN ÍCH LIDAR
def sector_min(ranges, center_deg, half=15):
    n = len(ranges)
    vals = []
    for d in range(-half, half + 1):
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
    # [FIX-12] Feature thứ 12: khoảng cách tường gần nhất (normalized)
    # Giúp NN nhận biết đang áp sát tường để giảm throttle / đổi hướng
    min_lidar = min((r for r in ranges if math.isfinite(r) and r > 0.02),
                    default=LIDAR_MAX) / LIDAR_MAX
    return lidar8 + [sin_rel, cos_rel, dist, min_lidar]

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

def clamp01(x):
    return float(np.clip(x, 0.0, 1.0))

def choose_open_turn_direction(ranges):
    left_open = (sector_min(ranges, 45, 18) +
                 sector_min(ranges, 90, 20) +
                 0.5 * sector_min(ranges, 135, 18))
    right_open = (sector_min(ranges, 315, 18) +
                  sector_min(ranges, 270, 20) +
                  0.5 * sector_min(ranges, 225, 18))
    return 1.0 if left_open >= right_open else -1.0

def apply_safety_controller(ranges, vx_cmd, wz_cmd):
    front = sector_min(ranges, 0, SAFETY_FRONT_HALF)
    front_left = sector_min(ranges, 35, 16)
    front_right = sector_min(ranges, 325, 16)
    left = sector_min(ranges, 90, 18)
    right = sector_min(ranges, 270, 18)

    front_ratio = clamp01(
        (front - SAFETY_STOP_DIST) / max(SAFETY_SLOW_DIST - SAFETY_STOP_DIST, 1e-6)
    )
    turn_dir = choose_open_turn_direction(ranges)

    # Bias quay tránh phía hẹp hơn, đồng thời đẩy nhẹ khỏi tường bên.
    avoid_turn = SAFETY_TURN_GAIN * np.clip(
        (front_left - front_right) / max(SAFETY_SLOW_DIST, 1e-6), -1.0, 1.0
    )
    avoid_turn += SAFETY_SIDE_GAIN * np.clip(
        (left - right) / max(LIDAR_MAX, 1e-6), -1.0, 1.0
    )

    safe_vx = vx_cmd
    if vx_cmd > 0.0:
        safe_vx *= front_ratio

    safe_wz = float(np.clip(wz_cmd + avoid_turn * MAX_WZ, -MAX_WZ, MAX_WZ))

    if front < SAFETY_STOP_DIST:
        safe_vx = min(safe_vx, 0.0)
        min_turn = SAFETY_MIN_TURN * turn_dir
        if safe_wz * turn_dir < SAFETY_MIN_TURN:
            safe_wz = min_turn

    metrics = {
        "front": front,
        "front_left": front_left,
        "front_right": front_right,
        "front_ratio": front_ratio,
        "turn_dir": turn_dir,
        "avoid_turn": avoid_turn,
    }
    return safe_vx, safe_wz, metrics

def expected_move_threshold(vx_cmd):
    expected_move = abs(vx_cmd) * CONTROL_DT
    return max(NO_PROGRESS_MIN_MOVE, expected_move * NO_PROGRESS_MOVE_RATIO)

def compute_episode_cost(dist_start, dist_final, retreat, n_spin, n_stuck,
                         n_dead_end, wall_clearance_debt, unsafe_forward_debt,
                         path_length, steps, elapsed_total, escaped, crashed,
                         timed_out, no_progress_exit):
    # Chỉ cần tiến vào GOAL_RADIUS là đủ; không ép robot chạm đúng tâm goal.
    start_gap = max(0.0, dist_start - GOAL_RADIUS)
    final_gap = max(0.0, dist_final - GOAL_RADIUS)
    gap_scale = max(start_gap, GOAL_RADIUS, 1e-6)
    step_scale = max(steps, 1)

    net_progress        = max(0.0, start_gap - final_gap)
    progress_ratio      = clamp01(net_progress / gap_scale)
    remaining_ratio     = max(0.0, final_gap / gap_scale)
    retreat_ratio       = max(0.0, retreat / gap_scale)
    spin_rate           = n_spin / step_scale
    dead_end_rate       = n_dead_end / step_scale
    wall_clearance_rate = wall_clearance_debt / step_scale
    unsafe_forward_rate = unsafe_forward_debt / step_scale
    path_efficiency     = clamp01(net_progress / max(path_length, 1e-6))
    time_ratio          = clamp01(elapsed_total / EPISODE_TIMEOUT)

    c_dist        = COST_DIST_FINAL  * remaining_ratio
    c_retreat     = COST_RETREAT     * retreat_ratio
    c_spin        = COST_SPIN        * spin_rate
    c_stuck       = COST_STUCK       * n_stuck
    c_dead_end    = COST_DEAD_END    * dead_end_rate
    c_near_wall   = COST_NEAR_WALL   * wall_clearance_rate
    c_crash       = COST_CRASH       if crashed else 0.0
    c_unsafe_fwd  = COST_UNSAFE_FWD  * unsafe_forward_rate
    c_timeout     = COST_TIMEOUT     if timed_out        else 0.0
    c_no_progress = COST_NO_PROGRESS if no_progress_exit else 0.0
    c_time        = COST_TIME        * time_ratio

    b_progress    = BONUS_PROGRESS    * progress_ratio
    b_efficiency  = BONUS_EFFICIENCY  * path_efficiency
    b_escape      = BONUS_ESCAPE      if escaped else 0.0
    b_fast_escape = BONUS_FAST_ESCAPE * (1.0 - time_ratio) if escaped else 0.0

    cost = (c_dist + c_retreat + c_spin + c_stuck + c_dead_end
            + c_near_wall + c_crash + c_unsafe_fwd + c_timeout + c_no_progress + c_time
            - b_progress - b_efficiency - b_escape - b_fast_escape)

    metrics = {
        "net_progress": net_progress,
        "progress_ratio": progress_ratio,
        "remaining_ratio": remaining_ratio,
        "retreat_ratio": retreat_ratio,
        "spin_rate": spin_rate,
        "dead_end_rate": dead_end_rate,
        "wall_clearance_rate": wall_clearance_rate,
        "unsafe_forward_rate": unsafe_forward_rate,
        "path_efficiency": path_efficiency,
        "time_ratio": time_ratio,
    }
    return cost, metrics

# ROBOT NODE (ROS2)
class RobotNode:
    def __init__(self, robot_name, node_obj):
        from sensor_msgs.msg import LaserScan
        from geometry_msgs.msg import PoseArray
        from std_msgs.msg import Float64

        self.name  = robot_name
        self._node = node_obj
        self._lock = threading.Lock()
        self._scan = None
        self._pose = None

        self._pub_fl = node_obj.create_publisher(Float64, f"/model/{robot_name}/wheel/fl/cmd", 10)
        self._pub_fr = node_obj.create_publisher(Float64, f"/model/{robot_name}/wheel/fr/cmd", 10)
        self._pub_rl = node_obj.create_publisher(Float64, f"/model/{robot_name}/wheel/rl/cmd", 10)
        self._pub_rr = node_obj.create_publisher(Float64, f"/model/{robot_name}/wheel/rr/cmd", 10)

        node_obj.create_subscription(LaserScan, f"/{robot_name}/scan",         self._cb_scan, 10)
        node_obj.create_subscription(PoseArray,  f"/model/{robot_name}/pose",  self._cb_pose, 10)

    def _cb_scan(self, msg):
        with self._lock:
            self._scan = list(msg.ranges)

    def _cb_pose(self, msg):
        if not msg.poses:
            return
        with self._lock:
            p = msg.poses[0].position
            q = msg.poses[0].orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                             1.0 - 2.0 * (q.y ** 2 + q.z ** 2))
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

# SDF ROBOT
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

# SPAWN, BRIDGE, TF
def spawn_robot(name, index, x, y, z, yaw):
    sdf  = make_robot_sdf(name, index)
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

# EPISODE ĐÁNH GIÁ
# EPISODE CHẠY MỘT CÁ THỂ
# [FIX-9]  Trả về tuple (cost, escaped) thay vì chỉ float
# [FIX-10] Dùng net_progress (khoảng cách thực sự cải thiện so với
#           điểm xuất phát) thay vì tổng tích lũy — tránh "farming"
#           oscillate qua lại để kiếm bonus
# [FIX-11] Chuẩn hoá cost theo thời gian thực để so sánh công bằng
#           giữa các episode kết thúc sớm hay muộn
def run_episode(rnode, net, gen, idx, verbose=False):
    if not rnode.wait_scan(10.0):
        print(f"  [WARN] {rnode.name} no scan")
        return float("inf"), False  # [FIX-9] trả tuple

    odom = rnode.get_odom()
    if odom is None:
        for _ in range(30):
            time.sleep(0.1)
            odom = rnode.get_odom()
            if odom:
                break
    start_xy = (odom[0], odom[1]) if odom else (START_X, START_Y)

    # [FIX-10] Khoảng cách xuất phát đến goal — dùng để tính net_progress cuối episode
    dist_start = math.hypot(start_xy[0] - GOAL_X, start_xy[1] - GOAL_Y)

    retreat            = 0.0
    path_length        = 0.0
    wall_clearance_debt = 0.0
    unsafe_forward_debt = 0.0
    n_spin             = 0
    n_stuck            = 0
    n_dead_end         = 0
    n_near_wall        = 0          # giữ lại để debug/log
    no_progress_count = 0
    escaped          = False
    crashed          = False
    timed_out        = False
    no_progress_exit = False
    steps            = 0

    prev_odom    = odom
    prev_yaw     = odom[2] if odom else 0.0
    pos_history  = collections.deque(maxlen=STUCK_WINDOW)
    if odom:
        pos_history.append((odom[0], odom[1]))

    last_pos = (odom[0], odom[1]) if odom else (START_X, START_Y)
    last_cmd_vx = None
    last_cmd_wz = 0.0
    t_start  = time.time()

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

        if is_dead_end(ranges):
            n_dead_end += 1

        # [FIX-13] Soft wall penalty: càng áp sát tường càng bị phạt mạnh
        min_r = min((r for r in ranges if math.isfinite(r) and r > 0.02), default=LIDAR_MAX)
        if min_r <= WALL_CRASH_DIST:
            crashed = True
            rnode.stop()
            break
        clearance_deficit = max(0.0, (NEAR_WALL_DIST - min_r) / max(NEAR_WALL_DIST, 1e-6))
        wall_clearance_debt += clearance_deficit
        if clearance_deficit > 0.0:
            n_near_wall += 1

        if odom and prev_odom:
            path_length += math.hypot(odom[0] - prev_odom[0], odom[1] - prev_odom[1])
            d_prev = math.hypot(prev_odom[0] - GOAL_X, prev_odom[1] - GOAL_Y)
            d_cur  = math.hypot(odom[0]      - GOAL_X, odom[1]      - GOAL_Y)
            delta  = d_prev - d_cur
            # [FIX-10] Chỉ tính retreat (không cần tích lũy progress thô nữa)
            if delta < 0:
                retreat += abs(delta)

            if prev_yaw is not None:
                dyaw = abs(math.atan2(math.sin(odom[2] - prev_yaw),
                                      math.cos(odom[2] - prev_yaw)))
                if dyaw > SPIN_THRESH:
                    n_spin += 1
            prev_yaw = odom[2]

        if odom:
            pos_history.append((odom[0], odom[1]))
            if check_stuck(pos_history):
                n_stuck += 1
                # [FIX-12] Stuck recovery: lùi ra khỏi tường TRƯỚC, rồi mới quay
                # Bước 1: lùi thẳng (vx âm) để tạo khoảng cách với tường
                for _ in range(4):
                    w_fl, w_fr, w_rl, w_rr = compute_wheel_speeds(-MAX_VX * 0.8, 0.0)
                    rnode.cmd(w_fl, w_fr, w_rl, w_rr)
                    time.sleep(0.15)
                # Bước 2: quay về phía đang mở hơn thay vì ngẫu nhiên.
                turn_dir = choose_open_turn_direction(ranges)
                for _ in range(3):
                    w_fl, w_fr, w_rl, w_rr = compute_wheel_speeds(0.0, MAX_WZ * turn_dir)
                    rnode.cmd(w_fl, w_fr, w_rl, w_rr)
                    time.sleep(0.25)
                rnode.stop()
                pos_history.clear()
                recovered_odom = rnode.get_odom()
                if odom and recovered_odom:
                    path_length += math.hypot(recovered_odom[0] - odom[0],
                                              recovered_odom[1] - odom[1])
                prev_odom = recovered_odom
                if prev_odom:
                    pos_history.append((prev_odom[0], prev_odom[1]))
                time.sleep(0.1)
                continue

        if odom:
            moved = math.hypot(odom[0] - last_pos[0], odom[1] - last_pos[1])
            if last_cmd_vx is None:
                no_progress_count = 0
            else:
                move_thr = expected_move_threshold(last_cmd_vx)
                turning_search = abs(last_cmd_wz) >= NO_PROGRESS_TURN_WZ
                if moved >= move_thr:
                    no_progress_count = 0
                elif turning_search:
                    no_progress_count = max(0, no_progress_count - 1)
                else:
                    no_progress_count += 1
            last_pos = (odom[0], odom[1])
            if no_progress_count > NO_PROGRESS_LIMIT:
                no_progress_exit = True
                break

        nn_in = build_nn_input(ranges, odom)
        vx_raw, wz_raw = net.forward(nn_in)
        vx, wz, safety = apply_safety_controller(ranges, vx_raw, wz_raw)

        # Phạt ý định tiến thẳng vào vùng phía trước đã bị chặn, kể cả khi safety layer đã cứu.
        if vx_raw > 0.0:
            blocked_ratio = 1.0 - safety["front_ratio"]
            unsafe_forward_debt += blocked_ratio * (vx_raw / max(MAX_VX, 1e-6))

        w_fl, w_fr, w_rl, w_rr = compute_wheel_speeds(vx, wz)
        last_cmd_vx = vx
        last_cmd_wz = wz
        rnode.cmd(w_fl, w_fr, w_rl, w_rr)

        prev_odom = odom
        steps    += 1
        time.sleep(CONTROL_DT)

    rnode.stop()
    elapsed_total = max(time.time() - t_start, 0.1)

    odom_f   = rnode.get_odom()
    final_xy = (odom_f[0], odom_f[1]) if odom_f else start_xy
    dist_final = math.hypot(final_xy[0] - GOAL_X, final_xy[1] - GOAL_Y)

    cost, metrics = compute_episode_cost(
        dist_start=dist_start,
        dist_final=dist_final,
        retreat=retreat,
        n_spin=n_spin,
        n_stuck=n_stuck,
        n_dead_end=n_dead_end,
        wall_clearance_debt=wall_clearance_debt,
        unsafe_forward_debt=unsafe_forward_debt,
        path_length=path_length,
        steps=steps,
        elapsed_total=elapsed_total,
        escaped=escaped,
        crashed=crashed,
        timed_out=timed_out,
        no_progress_exit=no_progress_exit,
    )

    if verbose:
        status = ("🎉 ESCAPED" if escaped else
                  "💥 WALL" if crashed else
                  "⏳ TIMEOUT" if timed_out else
                  "🚫 NO_PROG" if no_progress_exit else "▶ RUNNING")
        print(f"Gen {gen:03d} [{idx:02d}] {rnode.name} | cost={cost:+.3f}  {status}")
        print(f"  dist_start={dist_start:.3f}  dist_final={dist_final:.3f}"
              f"  net_progress={metrics['net_progress']:.3f}  path={path_length:.3f}"
              f"  retreat={retreat:.3f}")
        print(f"  spin={n_spin}  stuck={n_stuck}  dead={n_dead_end}"
              f"  near_wall={n_near_wall}  no_prog={no_progress_count}  time={elapsed_total:.1f}s")
        print(f"  ratios: remain={metrics['remaining_ratio']:.3f}"
              f"  progress={metrics['progress_ratio']:.3f}"
              f"  efficiency={metrics['path_efficiency']:.3f}"
              f"  spin_rate={metrics['spin_rate']:.3f}"
              f"  wall={metrics['wall_clearance_rate']:.3f}"
              f"  unsafe_fwd={metrics['unsafe_forward_rate']:.3f}")

    return cost, escaped  # [FIX-9] trả tuple

# THUẬT TOÁN DI TRUYỀN (GA)
class GeneticAlgorithm:
    FLAT = NeuralNet.flat_size()

    def __init__(self):
        self.costs      = [float("inf")] * GA_POP_SIZE
        self.gen        = 0
        self.best_flat  = None
        self.best_cost  = float("inf")
        self.history    = []
        self.no_improve = 0
        self.population = None

        if self._load_checkpoint():
            return

        loaded_best_flat = None
        if os.path.exists(WEIGHTS_FILE):
            print(f"  [GA] Loading previous weights from {WEIGHTS_FILE}")
            try:
                base = NeuralNet.load().to_flat()
                if len(base) != self.FLAT:
                    # [FIX-12] NN_INPUT thay đổi (11→12) nên weights cũ không dùng được
                    raise ValueError(f"size mismatch: got {len(base)}, expected {self.FLAT}. "
                                     f"Xóa {WEIGHTS_FILE} để khởi tạo lại.")
                loaded_best_flat = base.copy()
                pop = [base.copy() for _ in range(min(GA_BOOTSTRAP_CLONES, GA_POP_SIZE))]
                mutate_target = max(0, GA_POP_SIZE - GA_BOOTSTRAP_RANDOM)
                while len(pop) < mutate_target:
                    child = base.copy()
                    mask  = np.random.rand(self.FLAT) < GA_BOOTSTRAP_MUTATION_RATE
                    if mask.any():
                        child[mask] += np.random.normal(0, GA_BOOTSTRAP_MUTATION_STD, mask.sum())
                    pop.append(child)
                while len(pop) < GA_POP_SIZE:
                    pop.append(NeuralNet().to_flat())
                self.population = pop
                self.best_flat = loaded_best_flat
                print(f"  [GA] Initialized from old weights, pop={GA_POP_SIZE}")
            except Exception as e:
                print(f"  [WARN] {e}, random init")
                self.population = [NeuralNet().to_flat() for _ in range(GA_POP_SIZE)]
        else:
            self.population = [NeuralNet().to_flat() for _ in range(GA_POP_SIZE)]
            print(f"  [GA] Random init {GA_POP_SIZE} individuals")

        if os.path.exists(COST_LOG_FILE):
            try:
                with open(COST_LOG_FILE, "rb") as f:
                    self.history = pickle.load(f)
                print(f"  [GA] Loaded history, {len(self.history)} gens")
                if self.history:
                    last_gen, last_best, *_ = self.history[-1]
                    self.gen = int(last_gen) + 1
                    if math.isfinite(last_best):
                        self.best_cost = float(last_best)
            except Exception:
                pass

    def _load_checkpoint(self):
        if not os.path.exists(CHECKPOINT_FILE):
            return False
        try:
            with open(CHECKPOINT_FILE, "rb") as f:
                ckpt = pickle.load(f)

            version = ckpt.get("version")
            flat_size = ckpt.get("flat_size")
            population = ckpt.get("population")
            if version != CHECKPOINT_VERSION:
                raise ValueError(f"checkpoint version {version} != {CHECKPOINT_VERSION}")
            if flat_size != self.FLAT:
                raise ValueError(f"checkpoint flat_size {flat_size} != {self.FLAT}")
            if not isinstance(population, list) or len(population) != GA_POP_SIZE:
                raise ValueError(f"checkpoint population invalid: expected {GA_POP_SIZE}")

            self.population = [np.asarray(p, dtype=np.float64).copy() for p in population]
            self.costs = [float("inf")] * GA_POP_SIZE
            self.gen = int(ckpt.get("gen", 0))
            best_flat = ckpt.get("best_flat")
            self.best_flat = None if best_flat is None else np.asarray(best_flat, dtype=np.float64).copy()
            self.best_cost = float(ckpt.get("best_cost", float("inf")))
            self.history = list(ckpt.get("history", []))
            self.no_improve = int(ckpt.get("no_improve", 0))

            py_random_state = ckpt.get("py_random_state")
            np_random_state = ckpt.get("np_random_state")
            if py_random_state is not None:
                random.setstate(py_random_state)
            if np_random_state is not None:
                np.random.set_state(np_random_state)

            print(f"  [GA] Resumed checkpoint {CHECKPOINT_FILE} at gen {self.gen}")
            return True
        except Exception as e:
            print(f"  [WARN] cannot load checkpoint {CHECKPOINT_FILE}: {e}")
            return False

    def save_progress(self, reason="progress"):
        if self.population is None:
            return
        ckpt = {
            "version": CHECKPOINT_VERSION,
            "flat_size": self.FLAT,
            "population": [np.asarray(p, dtype=np.float64).copy() for p in self.population],
            "gen": int(self.gen),
            "best_flat": None if self.best_flat is None else np.asarray(self.best_flat, dtype=np.float64).copy(),
            "best_cost": float(self.best_cost),
            "history": list(self.history),
            "no_improve": int(self.no_improve),
            "py_random_state": random.getstate(),
            "np_random_state": np.random.get_state(),
            "reason": reason,
        }
        try:
            with open(CHECKPOINT_FILE, "wb") as f:
                pickle.dump(ckpt, f)
            print(f"  💾 Saved checkpoint → {CHECKPOINT_FILE} ({reason})")
        except Exception as e:
            print(f"  [WARN] cannot save checkpoint {CHECKPOINT_FILE}: {e}")

    def _save_log(self):
        try:
            with open(COST_LOG_FILE, "wb") as f:
                pickle.dump(self.history, f)
        except Exception as e:
            print(f"  [WARN] cannot save log: {e}")

    def evolve(self):
        # [FIX-6] Đảm bảo không có None trước khi xử lý
        costs = [c if c is not None else float("inf") for c in self.costs]
        pop   = self.population

        best_i = int(np.argmin(costs))
        if costs[best_i] < self.best_cost:
            self.best_cost = costs[best_i]
            self.best_flat = pop[best_i].copy()
            NeuralNet.from_flat(self.best_flat).save()
            self.no_improve = 0
            print(f"\n  ✅ New best cost = {self.best_cost:.3f}")
        else:
            self.no_improve += 1

        valid_costs = [c for c in costs if math.isfinite(c)]
        avg_cost    = float(np.mean(valid_costs)) if valid_costs else float("inf")
        self.history.append((self.gen, self.best_cost, avg_cost))
        self._save_log()
        self._print_ranking(costs)

        # Chọn lọc tinh hoa
        ranked  = sorted(range(len(pop)), key=lambda i: costs[i])
        new_pop = []
        if self.best_flat is not None:
            keep_n = min(GA_KEEP_BEST_CLONES, GA_POP_SIZE)
            new_pop.extend(self.best_flat.copy() for _ in range(keep_n))
        elite_target = min(GA_POP_SIZE, len(new_pop) + GA_ELITE_K)
        for i in ranked:
            if len(new_pop) >= elite_target:
                break
            new_pop.append(pop[i].copy())

        def tournament():
            idx = random.sample(range(len(pop)), GA_TOURNAMENT_K)
            return pop[min(idx, key=lambda i: costs[i])].copy()

        while len(new_pop) < GA_POP_SIZE:
            if random.random() < GA_CROSSOVER_P:
                p1, p2 = tournament(), tournament()
                mask   = np.random.rand(self.FLAT) < 0.5
                child  = np.where(mask, p1, p2)
            else:
                child  = tournament()

            # [FIX-4] Per-gene mutation: mỗi gene có xác suất GA_MUTATION_RATE độc lập
            gene_mask = np.random.rand(self.FLAT) < GA_MUTATION_RATE
            if gene_mask.any():
                child[gene_mask] += np.random.normal(0, GA_MUTATION_STD, gene_mask.sum())

            new_pop.append(child)

        self.population = new_pop
        self.costs      = [float("inf")] * GA_POP_SIZE
        self.gen       += 1
        self.save_progress(reason="generation")

    def _print_ranking(self, costs):
        # [FIX-6] Lọc None và inf trước khi tính thống kê
        valid = [c for c in costs if c is not None and math.isfinite(c)]
        current_best = min(valid) if valid else float("inf")
        sep   = "=" * 70
        print(f"\n{sep}")
        print(f"  📉 Gen {self.gen:03d} | Global best = {self.best_cost:+.3f} | Current best = {current_best:+.3f}")
        print(f"  {'Rank':<4} {'Robot':<8} {'Cost':>10}  Notes")
        ranked = sorted(enumerate(costs), key=lambda x: (x[1] is None, x[1] if x[1] is not None else float("inf")))
        for r, (i, c) in enumerate(ranked[:5]):
            medal = ["🥇", "🥈", "🥉"][r] if r < 3 else f"{r+1}."
            c_str = f"{c:>+10.3f}" if c is not None else "       None"
            note  = ("⭐ BEST"    if c is not None and c <= self.best_cost + 1e-6 else
                     "🎉 ESCAPED" if c is not None and c < -BONUS_ESCAPE * 0.5   else "")
            print(f"  {medal:<4} robot_{i:<8} {c_str}  {note}")
        if valid:
            print(f"  Avg={np.mean(valid):+.3f}  Min={min(valid):+.3f}  Max={max(valid):+.3f}")
        print(f"  No improve: {self.no_improve}/{PATIENCE}")
        print(sep)

    def should_stop(self):
        return self.no_improve >= PATIENCE

# VÒNG LẶP GA CHÍNH
def run_ga_loop(rnodes, ga, spawn_positions):
    solved = False
    while ga.gen < GA_GENERATIONS:
        if _shutdown_event.is_set() or ga.should_stop():
            break
        gen = ga.gen

        print(f"\n{'#'*70}")
        print(f"🚀 GENERATION {gen:03d} | Global best = {ga.best_cost:.3f}")
        print(f"{'#'*70}")

        nets = [NeuralNet.from_flat(flat) for flat in ga.population]

        # Respawn robots về vị trí ban đầu
        for i, rn in enumerate(rnodes):
            sx, sy, syaw = spawn_positions[i]
            qz = math.sin(syaw / 2.0)
            qw = math.cos(syaw / 2.0)
            subprocess.run(
                ["gz", "service", "-s", f"/world/{WORLD_NAME}/set_pose",
                 "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
                 "--timeout", "3000", "--req",
                 f'name: "{rn.name}", position: {{x: {sx}, y: {sy}, z: {Z}}},'
                 f' orientation: {{z: {qz:.6f}, w: {qw:.6f}}}'],
                capture_output=True)
        time.sleep(2.5)

        # Chạy các episode song song
        cost_results  = [None] * len(rnodes)
        # [FIX-9] escaped_flags lấy trực tiếp từ run_episode, không suy diễn qua cost
        escaped_flags = [False] * len(rnodes)

        def worker(idx, rn, net):
            try:
                cost, esc = run_episode(rn, net, gen, idx, verbose=(idx < 3))  # [FIX-9]
                cost_results[idx]  = cost
                escaped_flags[idx] = esc   # [FIX-9] flag chính xác từ episode
            except Exception as e:
                print(f"  [ERR] worker {idx}: {e}")
                cost_results[idx]  = float("inf")
                escaped_flags[idx] = False

        threads = []
        for i, (rn, net) in enumerate(zip(rnodes, nets)):
            t = threading.Thread(target=worker, args=(i, rn, net), daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join()

        ga.costs = cost_results

        # [FIX-9] Kiểm tra solved bằng flag thực từ run_episode
        for i, flag in enumerate(escaped_flags):
            if flag:
                print(f"\n🎉🎉🎉 robot_{i} ESCAPED the maze! "
                      f"cost={cost_results[i]:.3f} at gen {gen}")
                solved = True
                break

        ga.evolve()
        if solved:
            break

    return solved

# MAIN
def main():
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  GA MAZE SOLVER — Mecanum 4-Wheel (throttle + steering) [FIXED]")
    print(f"  World: {WORLD_NAME} | Goal: ({GOAL_X}, {GOAL_Y}) radius {GOAL_RADIUS}")
    print(f"{sep}\n")

    all_procs = []
    spawned   = []
    spawn_pos = []

    print("[1/3] Spawning robots and bridges...")
    for i in range(N_ROBOTS):
        name = f"robot_{i}"
        x    = START_X
        y    = START_Y + i * SPACING
        yaw  = START_YAW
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
    executor    = MultiThreadedExecutor(num_threads=len(spawned) + 2)
    master_node = Node("ga_maze_master")
    rnodes      = [RobotNode(name, master_node) for name in spawned]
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
        try:
            ga.save_progress(reason="shutdown")
        except Exception as e:
            print(f"  [WARN] cannot save progress on shutdown: {e}")
        for rn in rnodes:
            try:
                rn.stop()
            except Exception:
                pass
        try:
            executor.shutdown()
            rclpy.shutdown()
        except Exception:
            pass
        for p in all_procs:
            try:
                p.terminate()
            except Exception:
                pass
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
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
