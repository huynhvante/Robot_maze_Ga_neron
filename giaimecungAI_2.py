import os, sys, math, time, signal, random, pickle, collections
import threading, subprocess, dataclasses, hashlib, json as _json
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np

#  CẤU HÌNH MÔI TRƯỜNG
WORLD_NAME      = "maze"
N_ROBOTS        = 8
START_X         = 0.0
START_Y         = 0.85
START_YAW       = -1.57
Z               = 0.05
SPACING         = 0.0
SPAWN_DELAY     = 2.0

GOAL_X          = 0
GOAL_Y          = -1.3
GOAL_RADIUS     = 0.40

WHEEL_RADIUS    = 0.025
WHEEL_BASE      = 0.160
WHEEL_SEP       = 0.145
MAX_WHEEL_SPEED = 9.0

LIDAR_SAMPLES   = 360
LIDAR_MAX       = 4.0

NEAR_WALL_DIST  = 0.1
WALL_CRASH_DIST = 0.08
STUCK_DIST_THR  = 0.06
STUCK_WINDOW    = 20
SPIN_THRESH     = math.pi / 6
EPISODE_TIMEOUT = 180.0

CONTROL_DT            = 0.1
NO_PROGRESS_LIMIT     = 45
NO_PROGRESS_MIN_MOVE  = 0.003
NO_PROGRESS_MOVE_RATIO= 0.30
NO_PROGRESS_TURN_WZ   = 0.30

# ─── Safety layer ───────────────────────────────────────────────────
SAFETY_SLOW_DIST      = 0.45
SAFETY_STOP_DIST      = 0.20
SAFETY_FRONT_HALF     = 18
SAFETY_TURN_GAIN      = 0.45
SAFETY_SIDE_GAIN      = 0.15
SAFETY_MIN_TURN       = 0.35
SAFETY_AVOID_SCALE    = 2.5

SPAWN_GRACE_STEPS     = 15

# ─── Luôn tiến tới (không lùi, không đứng yên) ─────────────────────
FORWARD_MIN           = 0.20 * MAX_WHEEL_SPEED   # 1.8 m/s tối thiểu
STOPPED_VEL_THR       = 0.5                      # vận tốc tịnh tiến (m/s) dưới ngưỡng này là đứng yên
STOPPED_WINDOW        = 10                       # số bước liên tiếp được phép đứng yên
COST_STOPPED          = 800.0                   # phạt nếu đứng yên quá lâu

# ─── Downward bias (chống đi lên) ──────────────────────────────────
DOWN_BIAS_STRENGTH    = 0.5
DOWN_BIAS_DECAY_Y     = 0.3
DOWN_BIAS_MIN         = 0.1

# ─── Ranh giới mê cung & chống đi lên ──────────────────────────────
OUT_OF_MAZE_Y         = START_Y + 0.05
MAZE_BOUND_X          = 2.0
CLIMB_PENALTY_THR     = 0.05
COST_CLIMB_STEP       = 500.0
COST_CLIMB_TOTAL      = 1500.0

WRONG_ZONE_Y_THR      = START_Y - 0.05
WRONG_ZONE_MAX_STEPS  = 12
COST_WRONG_ZONE       = 700.0
COST_WRONG_ZONE_STEP  = 20.0

# ─── Pha khởi động ─────────────────────────────────────────────────
DIRECT_START_STEPS      = 35
DIRECT_START_FWD_RATIO  = 0.75
DIRECT_START_TURN_GAIN  = 1.2
DIRECT_START_TURN_CLAMP = 0.60
DIRECT_START_ALIGN_THR  = 0.35

# ─── Va tường ──────────────────────────────────────────────────────
WALL_COLLISION_MAX       = 1
COLLISION_INFLATE_RADIUS = 4

# ─── Wavefront planning ───────────────────────────────────────────
MAP_RESOLUTION  = 0.10
MAP_X_MIN       = -4.0
MAP_X_MAX       = 10.0
MAP_Y_MIN       = -5.0
MAP_Y_MAX       = 3.0
MAP_INFLATE     = 2
REPLAN_INTERVAL = 20
WAYPOINT_DIST   = 0.5

WEIGHTS_FILE    = "ga_best_weights.pkl"
COST_LOG_FILE   = "ga_cost_history.pkl"
CHECKPOINT_FILE = "ga_checkpoint.pkl"

#  KIẾN TRÚC MẠNG NƠRON
NN_INPUT  = 12
NN_H1     = 24
NN_H2     = 12
NN_OUTPUT = 4

#  THUẬT TOÁN DI TRUYỀN (GA)
GA_POP_SIZE             = N_ROBOTS
GA_ELITE_K              = 2
GA_MUTATION_RATE        = 0.05
GA_MUTATION_STD         = 0.30
GA_BOOTSTRAP_CLONES     = 3
GA_BOOTSTRAP_MUTATION_RATE = 0.08
GA_BOOTSTRAP_MUTATION_STD  = 0.10
GA_BOOTSTRAP_RANDOM     = 3
GA_KEEP_BEST_CLONES     = 1
GA_CROSSOVER_P          = 0.80
GA_TOURNAMENT_K         = 3
GA_GENERATIONS          = 100000
PATIENCE                = 100000

#  HÀM CHI PHÍ
SPIN_RATE_HARD_LIMIT  = 0.30
COST_SPIN_OVERLOAD    = 60.0
COST_DIST_FINAL       = 80.0
COST_RETREAT          = 600.0
COST_RETREAT_STEP     = 4.0
COST_BACKWARD         = 200.0      # tăng lên
COST_SPIN             = 45.0
COST_STUCK            = 22.0
COST_DEAD_END         = 18.0
COST_NEAR_WALL        = 80.0
COST_CRASH            = 600.0
COST_CRASH_EARLY      = 800.0
COST_EXIT_BOUNDARY    = 10000.0
COST_TIMEOUT          = 20.0
COST_NO_PROGRESS      = 55.0
COST_TIME             = 8.0
COST_UNSAFE_FWD       = 120.0
COST_NO_PATH          = 30.0
COST_COLLISION        = 0.0
COST_BEHIND_START     = 600.0
COST_BEHIND_DIST      = 200.0

BONUS_PROGRESS        = 200.0
BONUS_EFFICIENCY      = 30.0
BONUS_ESCAPE          = 400.0
BONUS_FAST_ESCAPE     = 150.0
BONUS_FORWARD_STEP    = 80.0

ESCAPE_REVERSE_MAX = 0.0          # không cho phép reverse nữa

#  CHECKPOINT VERSION
_CKPT_KEYS = {k: globals()[k] for k in [
    "NN_INPUT", "NN_H1", "NN_H2", "NN_OUTPUT",
    "GA_POP_SIZE", "WALL_COLLISION_MAX",
    "COST_CRASH", "COST_CRASH_EARLY", "COST_BEHIND_START", "COST_RETREAT",
    "COST_EXIT_BOUNDARY", "COST_RETREAT_STEP",
    "BONUS_ESCAPE", "BONUS_PROGRESS", "BONUS_FORWARD_STEP",
    "OUT_OF_MAZE_Y", "WRONG_ZONE_Y_THR", "WRONG_ZONE_MAX_STEPS",
    "COST_WRONG_ZONE", "COST_WRONG_ZONE_STEP",
    "COST_CLIMB_STEP", "COST_CLIMB_TOTAL", "DOWN_BIAS_STRENGTH",
    "FORWARD_MIN", "COST_STOPPED",
]}
CHECKPOINT_VERSION = hashlib.md5(
    _json.dumps(_CKPT_KEYS, sort_keys=True).encode()
).hexdigest()[:8]

_shutdown_event = threading.Event()


def robot_bitmask(index):
    return 1 << (index % 16)


#  EPISODESTATS DATACLASS (thêm stopped_steps)
@dataclasses.dataclass
class EpisodeStats:
    dist_start:           float = 0.0
    dist_final:           float = 0.0
    retreat:              float = 0.0
    retreat_steps:        int   = 0
    forward_progress:     float = 0.0
    wrong_zone_steps:     int   = 0
    climb_steps:          int   = 0
    lowest_y:             float = 1e9
    n_spin:               int   = 0
    n_stuck:              int   = 0
    n_dead_end:           int   = 0
    wall_clearance_debt:  float = 0.0
    unsafe_forward_debt:  float = 0.0
    path_length:          float = 0.0
    steps:                int   = 0
    elapsed_total:        float = 0.1
    escaped:              bool  = False
    crashed:              bool  = False
    exit_boundary:        bool  = False
    wrong_zone_exit:      bool  = False
    timed_out:            bool  = False
    no_progress_exit:     bool  = False
    stopped_exit:         bool  = False     # thoát do đứng yên quá lâu
    n_backward:           int   = 0
    early_crash:          bool  = False
    n_no_path:            int   = 0
    n_collisions:         int   = 0
    ended_behind_start:   bool  = False
    behind_dist:          float = 0.0


#  BẢN ĐỒ CHIẾM DỤNG + WAVEFRONT (giữ nguyên)
class OccupancyMap:
    _DIRS8 = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]

    def __init__(self):
        self.res  = MAP_RESOLUTION
        cols = int((MAP_X_MAX - MAP_X_MIN) / self.res) + 2
        rows = int((MAP_Y_MAX - MAP_Y_MIN) / self.res) + 2
        self.grid = np.zeros((rows, cols), dtype=np.uint8)
        self.rows = rows
        self.cols = cols
        y_world = MAP_Y_MIN + np.arange(rows) * self.res
        for r in range(rows):
            if y_world[r] > OUT_OF_MAZE_Y:
                self.grid[r, :] = 1

    def _w2c(self, x, y):
        c = int((x - MAP_X_MIN) / self.res)
        r = int((y - MAP_Y_MIN) / self.res)
        return r, c

    def _c2w(self, r, c):
        x = MAP_X_MIN + (c + 0.5) * self.res
        y = MAP_Y_MIN + (r + 0.5) * self.res
        return x, y

    def _ok(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols

    def update_from_lidar(self, robot_x, robot_y, robot_yaw, ranges):
        r_arr = np.asarray(ranges, dtype=np.float32)
        valid = np.isfinite(r_arr) & (r_arr > 0.05) & (r_arr < LIDAR_MAX - 0.05)
        if not valid.any():
            return
        idx_arr = np.where(valid)[0]
        angles  = robot_yaw + np.deg2rad(idx_arr.astype(np.float32))
        ox = robot_x + r_arr[valid] * np.cos(angles)
        oy = robot_y + r_arr[valid] * np.sin(angles)
        bc = np.clip(((ox - MAP_X_MIN) / self.res).astype(int), 0, self.cols - 1)
        br = np.clip(((oy - MAP_Y_MIN) / self.res).astype(int), 0, self.rows - 1)
        for dr in range(-MAP_INFLATE, MAP_INFLATE + 1):
            for dc in range(-MAP_INFLATE, MAP_INFLATE + 1):
                nr = np.clip(br + dr, 0, self.rows - 1)
                nc = np.clip(bc + dc, 0, self.cols - 1)
                self.grid[nr, nc] = 1

    def inflate_at(self, x, y, radius=COLLISION_INFLATE_RADIUS):
        br, bc = self._w2c(x, y)
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                nr, nc = br + dr, bc + dc
                if self._ok(nr, nc):
                    self.grid[nr, nc] = 1

    def _nearest_free(self, r, c, max_search=6):
        if self._ok(r, c) and self.grid[r, c] == 0:
            return r, c
        for d in range(1, max_search + 1):
            for dr in range(-d, d + 1):
                for dc in range(-d, d + 1):
                    nr, nc = r + dr, c + dc
                    if self._ok(nr, nc) and self.grid[nr, nc] == 0:
                        return nr, nc
        return None

    def compute_wavefront(self, goal_xy):
        gr, gc = self._w2c(*goal_xy)
        if not self._ok(gr, gc) or self.grid[gr, gc] == 1:
            nearest = self._nearest_free(gr, gc)
            if nearest is None:
                return None, None
            gr, gc = nearest

        INF = 1e9
        dist = np.full((self.rows, self.cols), INF, dtype=np.float32)
        dist[gr, gc] = 0.0
        queue = collections.deque([(gr, gc)])

        while queue:
            r, c = queue.popleft()
            d = dist[r, c]
            for dr, dc in self._DIRS8:
                nr, nc = r + dr, c + dc
                if self._ok(nr, nc) and self.grid[nr, nc] == 0 and dist[nr, nc] > d + 1:
                    dist[nr, nc] = d + 1
                    queue.append((nr, nc))
        return dist, (gr, gc)

    def get_wavefront_direction(self, robot_xy, goal_xy, wavefront=None):
        if wavefront is None:
            wavefront, _ = self.compute_wavefront(goal_xy)
            if wavefront is None:
                return None
        rr, rc = self._w2c(*robot_xy)
        if not self._ok(rr, rc) or self.grid[rr, rc] == 1:
            free = self._nearest_free(rr, rc)
            if free is None:
                return None
            rr, rc = free
        best_val = wavefront[rr, rc]
        best_r, best_c = rr, rc
        for dr, dc in self._DIRS8:
            nr, nc = rr + dr, rc + dc
            if self._ok(nr, nc) and wavefront[nr, nc] < best_val:
                best_val = wavefront[nr, nc]
                best_r, best_c = nr, nc
        if (best_r, best_c) == (rr, rc):
            return None
        wx, wy = self._c2w(best_r, best_c)
        dx, dy = wx - robot_xy[0], wy - robot_xy[1]
        return math.atan2(dy, dx)


#  MẠNG NƠRON (giữ nguyên)
class NeuralNet:
    SHAPES = [
        ("W1", (NN_H1, NN_INPUT)), ("b1", (NN_H1,)),
        ("W2", (NN_H2, NN_H1)),    ("b2", (NN_H2,)),
        ("W3", (NN_OUTPUT, NN_H2)),("b3", (NN_OUTPUT,))
    ]

    def __init__(self, weights=None):
        if weights:
            self.W = {k: v.copy() for k, v in weights.items()}
        else:
            self.W = {}
            for key, shape in self.SHAPES:
                if key.startswith("W"):
                    self.W[key] = np.random.randn(*shape) * math.sqrt(2.0 / shape[1])
                else:
                    self.W[key] = np.zeros(shape, dtype=np.float32)

    def forward(self, x):
        x   = np.asarray(x, dtype=np.float32)
        h1  = np.maximum(0.0, self.W["W1"] @ x  + self.W["b1"])
        h2  = np.maximum(0.0, self.W["W2"] @ h1 + self.W["b2"])
        out = self.W["W3"] @ h2 + self.W["b3"]
        fwd    = float(np.clip(out[0], 0.0, 1.0))
        rot    = float(np.tanh(out[1]))
        strafe = float(np.tanh(out[2]))
        spd = MAX_WHEEL_SPEED
        w_fl = (fwd - rot - strafe) * spd
        w_fr = (fwd + rot + strafe) * spd
        w_rl = (fwd - rot + strafe) * spd
        w_rr = (fwd + rot - strafe) * spd
        return float(w_fl), float(w_fr), float(w_rl), float(w_rr)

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


#  HÀM TIỆN ÍCH LIDAR & SAFETY (có sửa)
def sector_min(ranges, center_deg, half=15):
    n = len(ranges)
    vals = []
    for d in range(-half, half + 1):
        idx = int(round(center_deg + d)) % n
        r = ranges[idx]
        if math.isfinite(r) and r > 0.02:
            vals.append(r)
    return min(vals) if vals else LIDAR_MAX


def build_nn_input(ranges, odom, waypoint):
    angles_deg = [0, 45, 90, 135, 180, 225, 270, 315]
    lidar8 = [min(sector_min(ranges, a, 15), LIDAR_MAX) / LIDAR_MAX for a in angles_deg]
    if odom and waypoint:
        x, y, yaw = odom
        dx = waypoint[0] - x
        dy = waypoint[1] - y
        angle_wp = math.atan2(dy, dx)
        rel      = math.atan2(math.sin(angle_wp - yaw), math.cos(angle_wp - yaw))
        dist     = min(math.hypot(dx, dy), LIDAR_MAX * 2) / (LIDAR_MAX * 2)
        sin_r, cos_r = math.sin(rel), math.cos(rel)
    else:
        sin_r, cos_r, dist = 0.0, 1.0, 1.0
    min_lidar = min((r for r in ranges if math.isfinite(r) and r > 0.02),
                    default=LIDAR_MAX) / LIDAR_MAX
    return lidar8 + [sin_r, cos_r, dist, min_lidar]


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
    left_open  = (sector_min(ranges, 45, 18) + sector_min(ranges, 90, 20)
                  + 0.5 * sector_min(ranges, 135, 18))
    right_open = (sector_min(ranges, 315, 18) + sector_min(ranges, 270, 20)
                  + 0.5 * sector_min(ranges, 225, 18))
    return 1.0 if left_open >= right_open else -1.0


def apply_safety_to_wheels(ranges, w_fl, w_fr, w_rl, w_rr):
    front       = sector_min(ranges, 0,   SAFETY_FRONT_HALF)
    front_left  = sector_min(ranges, 35,  16)
    front_right = sector_min(ranges, 325, 16)
    left        = sector_min(ranges, 90,  18)
    right       = sector_min(ranges, 270, 18)

    front_ratio = clamp01(
        (front - SAFETY_STOP_DIST) / max(SAFETY_SLOW_DIST - SAFETY_STOP_DIST, 1e-6)
    )
    net_forward = w_fl + w_fr + w_rl + w_rr

    if front < SAFETY_SLOW_DIST:
        avoid_turn = SAFETY_TURN_GAIN * np.clip(
            (front_left - front_right) / max(SAFETY_SLOW_DIST, 1e-6), -1.0, 1.0)
    else:
        avoid_turn = 0.0

    min_side = min(left, right)
    side_bias = (SAFETY_SIDE_GAIN * np.clip(
        (left - right) / max(LIDAR_MAX, 1e-6), -1.0, 1.0)
        if min_side < 0.25 else 0.0)

    if net_forward > 0.0:
        w_fl *= front_ratio; w_fr *= front_ratio
        w_rl *= front_ratio; w_rr *= front_ratio

    # KHÔNG CHO PHÉP REVERSE
    if front < SAFETY_STOP_DIST:
        t = SAFETY_MIN_TURN * choose_open_turn_direction(ranges)
        # Thay vì lùi, ta chỉ xoay và giữ forward tối thiểu
        w_fl = FORWARD_MIN - t
        w_fr = FORWARD_MIN + t
        w_rl = FORWARD_MIN - t
        w_rr = FORWARD_MIN + t
    elif avoid_turn != 0.0 or side_bias != 0.0:
        delta_turn = (avoid_turn + side_bias) * SAFETY_AVOID_SCALE
        w_fl += -delta_turn
        w_fr +=  delta_turn
        w_rl += -delta_turn
        w_rr +=  delta_turn

    clip = lambda w: float(np.clip(w, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))
    w_fl, w_fr, w_rl, w_rr = clip(w_fl), clip(w_fr), clip(w_rl), clip(w_rr)
    return w_fl, w_fr, w_rl, w_rr, {
        "front": front, "front_ratio": front_ratio,
        "net_forward": net_forward,
        "avoid_turn": avoid_turn, "side_bias": side_bias,
        "allow_reverse": False,
    }


def clamp_no_backward(w_fl, w_fr, w_rl, w_rr, allow_reverse=False):
    fwd    = ( w_fl + w_fr + w_rl + w_rr) / 4.0
    rot    = (-w_fl + w_fr - w_rl + w_rr) / 4.0
    strafe = (-w_fl + w_fr + w_rl - w_rr) / 4.0
    # Không bao giờ cho lùi
    if fwd < FORWARD_MIN:
        fwd = FORWARD_MIN
    w_fl = fwd - rot - strafe
    w_fr = fwd + rot + strafe
    w_rl = fwd - rot + strafe
    w_rr = fwd + rot - strafe
    clip = lambda w: float(np.clip(w, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED))
    return clip(w_fl), clip(w_fr), clip(w_rl), clip(w_rr)


def expected_move_threshold(net_forward):
    fs = abs(net_forward) / max(4.0 * MAX_WHEEL_SPEED, 1e-6)
    return max(NO_PROGRESS_MIN_MOVE, fs * MAX_WHEEL_SPEED * CONTROL_DT * NO_PROGRESS_MOVE_RATIO)


def _check_boundary(odom):
    if odom is None:
        return False, False
    return (odom[1] > OUT_OF_MAZE_Y), (abs(odom[0] - START_X) > MAZE_BOUND_X)


def _direct_start_step(odom, ranges):
    if not (sector_min(ranges, 0, SAFETY_FRONT_HALF) > SAFETY_SLOW_DIST):
        return None
    dx = GOAL_X - odom[0]
    dy = GOAL_Y - odom[1]
    yaw_err = math.atan2(math.sin(math.atan2(dy, dx) - odom[2]),
                         math.cos(math.atan2(dy, dx) - odom[2]))
    turn = float(np.clip(DIRECT_START_TURN_GAIN * yaw_err,
                         -DIRECT_START_TURN_CLAMP, DIRECT_START_TURN_CLAMP))
    fwd  = DIRECT_START_FWD_RATIO if abs(yaw_err) <= DIRECT_START_ALIGN_THR else FORWARD_MIN
    spd  = MAX_WHEEL_SPEED
    w_fl, w_fr = (fwd - turn) * spd, (fwd + turn) * spd
    w_rl, w_rr = (fwd - turn) * spd, (fwd + turn) * spd
    w_fl, w_fr, w_rl, w_rr, safety = apply_safety_to_wheels(ranges, w_fl, w_fr, w_rl, w_rr)
    w_fl, w_fr, w_rl, w_rr = clamp_no_backward(w_fl, w_fr, w_rl, w_rr, allow_reverse=False)
    unsafe_delta = (1.0 - safety["front_ratio"]) * fwd if fwd > 0.0 else 0.0
    return w_fl, w_fr, w_rl, w_rr, safety, unsafe_delta


def _nn_step(net, ranges, odom, waypoint):
    nn_in = build_nn_input(ranges, odom, waypoint)
    w_fl_r, w_fr_r, w_rl_r, w_rr_r = net.forward(nn_in)
    w_fl, w_fr, w_rl, w_rr, safety  = apply_safety_to_wheels(
        ranges, w_fl_r, w_fr_r, w_rl_r, w_rr_r)
    net_fwd_raw = w_fl_r + w_fr_r + w_rl_r + w_rr_r
    w_fl, w_fr, w_rl, w_rr = clamp_no_backward(w_fl, w_fr, w_rl, w_rr, allow_reverse=False)
    unsafe_delta = 0.0
    if net_fwd_raw > 0.5:
        unsafe_delta = ((1.0 - safety["front_ratio"]) *
                        (net_fwd_raw / max(4.0 * MAX_WHEEL_SPEED, 1e-6)))
    return w_fl, w_fr, w_rl, w_rr, safety, net_fwd_raw, unsafe_delta


def _handle_stuck_recovery(rnode, ranges):
    # Thay vì lùi, ta chỉ xoay tại chỗ với forward tối thiểu
    spd = FORWARD_MIN
    td = choose_open_turn_direction(ranges)
    for _ in range(15):
        rnode.cmd(spd - td * spd, spd + td * spd, spd - td * spd, spd + td * spd)
        time.sleep(0.1)
        cur = rnode.get_odom()
        if cur:
            out_y, out_x = _check_boundary(cur)
            if out_y or out_x:
                rnode.stop()
                print(f"  [DEAD] {rnode.name} stuck-recovery ra ngoài ranh giới")
                return True, cur, True
        cr = rnode.get_scan()
        if cr and sector_min(cr, 0, SAFETY_FRONT_HALF) > SAFETY_SLOW_DIST:
            break
    rnode.stop()
    return False, rnode.get_odom(), False


#  COMPUTE EPISODE COST (thêm stopped penalty)
def compute_episode_cost(st: EpisodeStats):
    start_gap  = max(0.0, st.dist_start - GOAL_RADIUS)
    final_gap  = max(0.0, st.dist_final - GOAL_RADIUS)
    gap_scale  = max(start_gap, GOAL_RADIUS, 1e-6)
    step_scale = max(st.steps, 1)

    net_progress        = max(0.0, start_gap - final_gap)
    progress_ratio      = clamp01(net_progress / gap_scale)
    remaining_ratio     = clamp01(final_gap / gap_scale)
    retreat_ratio       = max(0.0, st.retreat / gap_scale)
    spin_rate           = st.n_spin / step_scale
    dead_end_rate       = st.n_dead_end / step_scale
    wall_clearance_rate = st.wall_clearance_debt / step_scale
    unsafe_forward_rate = st.unsafe_forward_debt / step_scale
    path_efficiency     = clamp01(net_progress / max(st.path_length, 1e-6))
    time_ratio          = clamp01(st.elapsed_total / EPISODE_TIMEOUT)

    c_dist         = COST_DIST_FINAL    * remaining_ratio
    c_retreat      = COST_RETREAT       * (retreat_ratio ** 1.5)
    c_retreat_step = COST_RETREAT_STEP  * (st.retreat_steps / step_scale)
    c_backward     = COST_BACKWARD      * (st.n_backward / step_scale)
    c_spin         = COST_SPIN          * spin_rate
    c_spin_ol      = COST_SPIN_OVERLOAD if spin_rate > SPIN_RATE_HARD_LIMIT else 0.0
    c_stuck        = COST_STUCK         * st.n_stuck
    c_dead_end     = COST_DEAD_END      * dead_end_rate
    c_near_wall    = COST_NEAR_WALL     * wall_clearance_rate
    c_unsafe_fwd   = COST_UNSAFE_FWD   * unsafe_forward_rate
    c_timeout      = COST_TIMEOUT      if st.timed_out        else 0.0
    c_no_progress  = COST_NO_PROGRESS  if st.no_progress_exit else 0.0
    c_stopped      = COST_STOPPED      if st.stopped_exit     else 0.0
    c_time         = COST_TIME         * time_ratio
    c_no_path      = COST_NO_PATH      * (st.n_no_path / step_scale)
    c_collision    = COST_COLLISION    * (st.n_collisions / step_scale)

    if st.crashed:
        if st.exit_boundary:
            c_crash = COST_EXIT_BOUNDARY
        elif st.early_crash:
            c_crash = COST_CRASH_EARLY
        else:
            c_crash = COST_CRASH
    else:
        c_crash = 0.0

    c_behind_start = 0.0
    if st.ended_behind_start and not st.escaped:
        c_behind_start = (COST_BEHIND_START
                          + COST_BEHIND_DIST * clamp01(st.behind_dist / 0.30))

    climb_ratio = min(1.0, st.climb_steps / max(step_scale, 1))
    c_climb_step = COST_CLIMB_STEP * climb_ratio
    c_climb_total = COST_CLIMB_TOTAL if (climb_ratio > 0.2 and not st.escaped) else 0.0

    c_wrong_zone      = COST_WRONG_ZONE      if st.wrong_zone_exit else 0.0
    c_wrong_zone_step = COST_WRONG_ZONE_STEP * (st.wrong_zone_steps / step_scale)

    b_progress    = BONUS_PROGRESS    * progress_ratio
    b_efficiency  = BONUS_EFFICIENCY  * path_efficiency
    b_escape      = BONUS_ESCAPE      if st.escaped else 0.0
    b_fast_escape = BONUS_FAST_ESCAPE * (1.0 - time_ratio) if st.escaped else 0.0
    forward_ratio = clamp01(st.forward_progress / max(gap_scale, 1e-6))
    b_forward     = BONUS_FORWARD_STEP * forward_ratio

    cost = (c_dist + c_retreat + c_retreat_step + c_backward + c_spin + c_spin_ol
            + c_stuck + c_dead_end + c_near_wall + c_crash + c_unsafe_fwd
            + c_timeout + c_no_progress + c_stopped + c_time + c_no_path
            + c_collision + c_behind_start + c_wrong_zone + c_wrong_zone_step
            + c_climb_step + c_climb_total
            - b_progress - b_efficiency - b_escape - b_fast_escape - b_forward)

    metrics = {
        "net_progress":        net_progress,
        "progress_ratio":      progress_ratio,
        "remaining_ratio":     remaining_ratio,
        "retreat_ratio":       retreat_ratio,
        "spin_rate":           spin_rate,
        "dead_end_rate":       dead_end_rate,
        "wall_clearance_rate": wall_clearance_rate,
        "unsafe_forward_rate": unsafe_forward_rate,
        "path_efficiency":     path_efficiency,
        "time_ratio":          time_ratio,
        "n_collisions":        st.n_collisions,
        "ended_behind_start":  st.ended_behind_start,
        "retreat_steps":       st.retreat_steps,
        "forward_progress":    st.forward_progress,
        "wrong_zone_steps":    st.wrong_zone_steps,
        "climb_steps":         st.climb_steps,
        "c_wrong_zone":        c_wrong_zone,
        "c_wrong_zone_step":   c_wrong_zone_step,
        "c_climb_step":        c_climb_step,
        "c_climb_total":       c_climb_total,
        "c_retreat":           c_retreat,
        "c_behind_start":      c_behind_start,
        "b_forward":           b_forward,
    }
    return cost, metrics


#  ROBOT NODE (ROS2) (giữ nguyên)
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

        node_obj.create_subscription(LaserScan, f"/{robot_name}/scan",       self._cb_scan, 10)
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
            yaw = math.atan2(2.0*(q.w*q.z + q.x*q.y),
                             1.0 - 2.0*(q.y**2 + q.z**2))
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


#  SDF ROBOT (giữ nguyên, không thay đổi)
def make_robot_sdf(robot_name, index):
    scan_topic = f"/{robot_name}/scan"
    palette = ["0.2 0.8 0.2 1","0.2 0.4 0.9 1","0.9 0.8 0.1 1",
               "0.9 0.2 0.8 1","0.1 0.9 0.9 1","0.9 0.5 0.1 1"]
    color   = palette[index % len(palette)]
    t_fl    = f"/model/{robot_name}/wheel/fl/cmd"
    t_fr    = f"/model/{robot_name}/wheel/fr/cmd"
    t_rl    = f"/model/{robot_name}/wheel/rl/cmd"
    t_rr    = f"/model/{robot_name}/wheel/rr/cmd"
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
    <collision name="collision">
        <geometry><box><size>0.25 0.125 0.05</size></box></geometry>
        <surface>
            <friction><ode><mu>0.8</mu><mu2>0.8</mu2></ode></friction>
            <contact><collide_bitmask>{bitmask}</collide_bitmask>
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
        <always_on>true</always_on><visualize>true</visualize>
        <update_rate>10</update_rate>
        <topic>{scan_topic}</topic>
        <gz_frame_id>{robot_name}/lidar_link</gz_frame_id>
        <lidar><scan><horizontal>
            <samples>{LIDAR_SAMPLES}</samples><resolution>1</resolution>
            <min_angle>0</min_angle><max_angle>6.28319</max_angle>
        </horizontal></scan>
        <range><min>0.05</min><max>12.0</max><resolution>0.01</resolution></range>
        <noise><type>gaussian</type><mean>0.0</mean><stddev>0.005</stddev></noise>
        </lidar>
    </sensor>
    </link>
    <joint name="lidar_joint" type="fixed">
    <parent>chassis</parent><child>lidar_link</child></joint>
    <link name="front_left_wheel"><pose>0.08 0.0725 -0.025 -1.5708 0 0</pose>
    <inertial><mass>0.04</mass><inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
        <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia></inertial>
    <visual name="visual"><pose>0 0 0 1.5708 0 0</pose><geometry><mesh>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_left.STL</uri>
        <scale>0.0005 0.0005 0.0005</scale></mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material></visual>
    <collision name="col"><geometry><sphere><radius>0.025</radius></sphere></geometry>
    <surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2>
        <fdir1 gz:expressed_in="chassis">1 -1 0</fdir1></ode></friction>
        <contact><collide_bitmask>{bitmask}</collide_bitmask></contact></surface>
    </collision></link>
    <link name="rear_left_wheel"><pose>-0.08 0.0725 -0.025 -1.5708 0 0</pose>
    <inertial><mass>0.04</mass><inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
        <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia></inertial>
    <visual name="visual"><pose>0 0 0 1.5708 0 0</pose><geometry><mesh>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_right.STL</uri>
        <scale>0.0005 0.0005 0.0005</scale></mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material></visual>
    <collision name="col"><geometry><sphere><radius>0.025</radius></sphere></geometry>
    <surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2>
        <fdir1 gz:expressed_in="chassis">1 1 0</fdir1></ode></friction>
        <contact><collide_bitmask>{bitmask}</collide_bitmask></contact></surface>
    </collision></link>
    <link name="front_right_wheel"><pose>0.08 -0.0725 -0.025 -1.5708 0 0</pose>
    <inertial><mass>0.04</mass><inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
        <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia></inertial>
    <visual name="visual"><pose>0 0 0 1.5708 0 0</pose><geometry><mesh>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_right.STL</uri>
        <scale>0.0005 0.0005 0.0005</scale></mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material></visual>
    <collision name="col"><geometry><sphere><radius>0.025</radius></sphere></geometry>
    <surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2>
        <fdir1 gz:expressed_in="chassis">1 1 0</fdir1></ode></friction>
        <contact><collide_bitmask>{bitmask}</collide_bitmask></contact></surface>
    </collision></link>
    <link name="rear_right_wheel"><pose>-0.08 -0.0725 -0.025 -1.5708 0 0</pose>
    <inertial><mass>0.04</mass><inertia><ixx>7.58e-6</ixx><ixy>0</ixy><ixz>0</ixz>
        <iyy>7.58e-6</iyy><iyz>0</iyz><izz>1.25e-5</izz></inertia></inertial>
    <visual name="visual"><pose>0 0 0 1.5708 0 0</pose><geometry><mesh>
        <uri>https://fuel.gazebosim.org/1.0/OpenRobotics/models/Mecanum lift/tip/files/meshes/mecanum_wheel_left.STL</uri>
        <scale>0.0005 0.0005 0.0005</scale></mesh></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient></material></visual>
    <collision name="col"><geometry><sphere><radius>0.025</radius></sphere></geometry>
    <surface><friction><ode><mu>1.0</mu><mu2>0.0</mu2>
        <fdir1 gz:expressed_in="chassis">1 -1 0</fdir1></ode></friction>
        <contact><collide_bitmask>{bitmask}</collide_bitmask></contact></surface>
    </collision></link>
    <joint name="front_left_wheel_joint"  type="revolute">
    <parent>chassis</parent><child>front_left_wheel</child>
    <axis><xyz>0 0 1</xyz><limit><lower>-1.79769e+308</lower><upper>1.79769e+308</upper></limit></axis></joint>
    <joint name="front_right_wheel_joint" type="revolute">
    <parent>chassis</parent><child>front_right_wheel</child>
    <axis><xyz>0 0 1</xyz><limit><lower>-1.79769e+308</lower><upper>1.79769e+308</upper></limit></axis></joint>
    <joint name="rear_left_wheel_joint"   type="revolute">
    <parent>chassis</parent><child>rear_left_wheel</child>
    <axis><xyz>0 0 1</xyz><limit><lower>-1.79769e+308</lower><upper>1.79769e+308</upper></limit></axis></joint>
    <joint name="rear_right_wheel_joint"  type="revolute">
    <parent>chassis</parent><child>rear_right_wheel</child>
    <axis><xyz>0 0 1</xyz><limit><lower>-1.79769e+308</lower><upper>1.79769e+308</upper></limit></axis></joint>
    <plugin filename="gz-sim-joint-controller-system"
            name="gz::sim::systems::JointController">
        <joint_name>front_left_wheel_joint</joint_name>
        <use_force_commands>false</use_force_commands><topic>{t_fl}</topic></plugin>
    <plugin filename="gz-sim-joint-controller-system"
            name="gz::sim::systems::JointController">
        <joint_name>front_right_wheel_joint</joint_name>
        <use_force_commands>false</use_force_commands><topic>{t_fr}</topic></plugin>
    <plugin filename="gz-sim-joint-controller-system"
            name="gz::sim::systems::JointController">
        <joint_name>rear_left_wheel_joint</joint_name>
        <use_force_commands>false</use_force_commands><topic>{t_rl}</topic></plugin>
    <plugin filename="gz-sim-joint-controller-system"
            name="gz::sim::systems::JointController">
        <joint_name>rear_right_wheel_joint</joint_name>
        <use_force_commands>false</use_force_commands><topic>{t_rr}</topic></plugin>
    <plugin filename="gz-sim-pose-publisher-system"
            name="gz::sim::systems::PosePublisher">
        <publish_link_pose>false</publish_link_pose>
        <publish_nested_model_pose>false</publish_nested_model_pose>
        <publish_model_pose>true</publish_model_pose>
        <update_frequency>10</update_frequency></plugin>
</model>
</sdf>
"""


#  SPAWN / BRIDGE / TF (giữ nguyên)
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
    print(f"  [OK] spawn {name} @ ({x:.2f},{y:.2f})")
    return True


def start_bridge(name, include_tf=False):
    topics = []
    if include_tf:
        topics.append("/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V")
    topics.append(f"/{name}/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan")
    for w in ["fl","fr","rl","rr"]:
        topics.append(f"/model/{name}/wheel/{w}/cmd@std_msgs/msg/Float64]gz.msgs.Double")
    topics.append(f"/model/{name}/pose@geometry_msgs/msg/PoseArray[gz.msgs.Pose_V")
    proc = subprocess.Popen(
        ["ros2","run","ros_gz_bridge","parameter_bridge"] + topics,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"  [BRIDGE] {name} PID={proc.pid}")
    return proc


def start_static_tfs(spawned):
    procs = []
    def pub(x, y, z, parent, child):
        p = subprocess.Popen(
            ["ros2","run","tf2_ros","static_transform_publisher",
             str(x),str(y),str(z),"0","0","0",parent,child],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p)
        print(f"  [TF] {parent} -> {child}")
    pub(0, 0, 0, WORLD_NAME, "odom")
    for name in spawned:
        pub(0.10, 0, 0.06, f"{name}/chassis", f"{name}/lidar_link")
    return procs


def wait_for_topic(topic_name, timeout=10.0):
    start = time.time()
    while time.time() - start < timeout:
        res = subprocess.run(["ros2","topic","list"], capture_output=True, text=True)
        if topic_name in res.stdout:
            return True
        time.sleep(0.5)
    return False


def reset_robot_pose(name, sx, sy, syaw, retries=2):
    qz = math.sin(syaw / 2.0)
    qw = math.cos(syaw / 2.0)
    req_str = (f'name:"{name}",'
               f'position:{{x:{sx},y:{sy},z:{Z}}},'
               f'orientation:{{z:{qz:.6f},w:{qw:.6f}}}')
    for attempt in range(retries + 1):
        result = subprocess.run(
            ["gz", "service", "-s", f"/world/{WORLD_NAME}/set_pose",
             "--reqtype", "gz.msgs.Pose", "--reptype", "gz.msgs.Boolean",
             "--timeout", "1500", "--req", req_str],
            capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            return True
        if attempt < retries:
            time.sleep(0.3)
    return False


#  EPISODE CHÍNH (thêm kiểm tra đứng yên)
def run_episode(rnode, net, gen, idx, verbose=False):
    if not rnode.wait_scan(10.0):
        print(f"  [WARN] {rnode.name} no scan")
        return float("inf"), False

    odom = rnode.get_odom()
    if odom is None:
        for _ in range(30):
            time.sleep(0.1)
            odom = rnode.get_odom()
            if odom:
                break

    ranges_init = rnode.get_scan()
    if ranges_init:
        min_r_spawn = min((r for r in ranges_init if math.isfinite(r) and r > 0.02),
                          default=LIDAR_MAX)
        if min_r_spawn <= WALL_CRASH_DIST:
            print(f"  [WARN] {rnode.name} spawned in wall ({min_r_spawn:.3f}m), skip")
            return float("inf"), False
        if min_r_spawn < 0.20:
            spd = FORWARD_MIN
            for _ in range(10):
                rnode.cmd(spd, spd, spd, spd)
                time.sleep(0.1)
            rnode.stop()
            time.sleep(0.3)
            odom = rnode.get_odom()

    start_xy   = (odom[0], odom[1]) if odom else (START_X, START_Y)
    st         = EpisodeStats(dist_start=math.hypot(start_xy[0]-GOAL_X, start_xy[1]-GOAL_Y))
    st.lowest_y = start_xy[1]
    omap       = OccupancyMap()
    goal_xy    = (GOAL_X, GOAL_Y)

    wavefront, goal_rc = omap.compute_wavefront(goal_xy)
    steps_since_replan = 0

    if verbose:
        print(f"  [MAP] Wavefront + Downward Bias (strength={DOWN_BIAS_STRENGTH})")

    no_progress_count    = 0
    steps                = 0
    direct_mode          = True
    prev_odom            = odom
    prev_yaw             = odom[2] if odom else 0.0
    pos_history          = collections.deque(maxlen=STUCK_WINDOW)
    consecutive_wrong    = 0
    stopped_steps        = 0                    # đếm số bước đứng yên liên tiếp
    if odom:
        pos_history.append((odom[0], odom[1]))
    last_pos         = (odom[0], odom[1]) if odom else (START_X, START_Y)
    last_cmd_forward = None
    last_cmd_turn    = 0.0
    t_start          = time.time()

    while not _shutdown_event.is_set():
        elapsed = time.time() - t_start
        if elapsed > EPISODE_TIMEOUT:
            st.timed_out = True
            break

        ranges = rnode.get_scan()
        if ranges is None:
            time.sleep(0.05)
            continue

        odom = rnode.get_odom()

        # ── Kiểm tra mục tiêu + ranh giới ────────────────────────────
        if odom:
            if math.hypot(odom[0]-GOAL_X, odom[1]-GOAL_Y) < GOAL_RADIUS:
                st.escaped = True
                rnode.stop()
                break
            out_y, out_x = _check_boundary(odom)
            if out_y or out_x:
                reason = f"y={odom[1]:.2f}" if out_y else f"x={odom[0]:.2f}"
                print(f"  [DEAD] {rnode.name} ra ngoài ranh giới ({reason})")
                st.crashed       = True
                st.exit_boundary = True
                rnode.stop()
                break

            # Cập nhật mức Y thấp nhất và đếm climb_steps
            if odom[1] < st.lowest_y:
                st.lowest_y = odom[1]
            if odom[1] > st.lowest_y + CLIMB_PENALTY_THR:
                st.climb_steps += 1

            if steps >= SPAWN_GRACE_STEPS:
                if odom[1] > WRONG_ZONE_Y_THR:
                    consecutive_wrong += 1
                    st.wrong_zone_steps += 1
                    if consecutive_wrong >= WRONG_ZONE_MAX_STEPS:
                        print(f"  [DEAD] {rnode.name} ở vùng sai {consecutive_wrong} bước "
                              f"(Y={odom[1]:.3f} > {WRONG_ZONE_Y_THR:.3f})")
                        st.wrong_zone_exit = True
                        rnode.stop()
                        break
                else:
                    consecutive_wrong = 0

        if odom:
            omap.update_from_lidar(odom[0], odom[1], odom[2], ranges)

        min_r = min((r for r in ranges if math.isfinite(r) and r > 0.02), default=LIDAR_MAX)

        # ── Va tường ─────────────────────────────────────────────────
        if min_r <= WALL_CRASH_DIST and steps >= SPAWN_GRACE_STEPS:
            st.n_collisions += 1
            st.early_crash   = (steps < 30)
            print(f"  [DEAD] {rnode.name} chạm tường step {steps} min_r={min_r:.3f}m")
            st.crashed = True
            rnode.stop()
            break

        # ── Đo metrics ───────────────────────────────────────────────
        if is_dead_end(ranges):
            st.n_dead_end += 1

        clearance_deficit = max(0.0, (NEAR_WALL_DIST - min_r) / max(NEAR_WALL_DIST, 1e-6))
        st.wall_clearance_debt += clearance_deficit ** 2

        if odom and prev_odom:
            st.path_length += math.hypot(odom[0]-prev_odom[0], odom[1]-prev_odom[1])
            d_prev = math.hypot(prev_odom[0]-GOAL_X, prev_odom[1]-GOAL_Y)
            d_cur  = math.hypot(odom[0]-GOAL_X,      odom[1]-GOAL_Y)
            delta  = d_prev - d_cur
            if delta > 0:
                st.forward_progress += delta
            else:
                st.retreat += abs(delta)
            if odom[1] > prev_odom[1] + 0.003:
                st.retreat_steps += 1
            if prev_yaw is not None:
                dyaw = abs(math.atan2(math.sin(odom[2]-prev_yaw),
                                      math.cos(odom[2]-prev_yaw)))
                if dyaw > SPIN_THRESH:
                    st.n_spin += 1
            prev_yaw = odom[2]

        # ── Wavefront replan ─────────────────────────────────────────
        if steps_since_replan >= REPLAN_INTERVAL and odom:
            wavefront, _ = omap.compute_wavefront(goal_xy)
            steps_since_replan = 0
        else:
            steps_since_replan += 1

        # ── Lấy waypoint từ wavefront + downward bias ────────────────
        waypoint = None
        if wavefront is not None and odom:
            target_angle = omap.get_wavefront_direction((odom[0], odom[1]), goal_xy, wavefront)
            if target_angle is not None:
                dx_goal = GOAL_X - odom[0]
                dy_goal = GOAL_Y - odom[1]
                angle_to_goal = math.atan2(dy_goal, dx_goal)
                y_rel = max(0.0, (odom[1] - GOAL_Y) / (START_Y - GOAL_Y))
                bias = DOWN_BIAS_STRENGTH * y_rel
                bias = max(DOWN_BIAS_MIN, bias)
                down_angle = -math.pi / 2.0
                blended_angle = (1.0 - bias) * target_angle + bias * down_angle
                blended_angle = math.atan2(math.sin(blended_angle), math.cos(blended_angle))

                wp_x = odom[0] + WAYPOINT_DIST * math.cos(blended_angle)
                wp_y = odom[1] + WAYPOINT_DIST * math.sin(blended_angle)
                waypoint = (wp_x, wp_y)
                if verbose and steps % 20 == 0:
                    print(f"  [WP] bias={bias:.2f} angle={math.degrees(blended_angle):.1f}°")
            else:
                st.n_no_path += 1
                waypoint = goal_xy
        else:
            waypoint = goal_xy

        # ── Stuck detection + recovery ───────────────────────────────
        if odom:
            pos_history.append((odom[0], odom[1]))
            if check_stuck(pos_history):
                st.n_stuck += 1
                crashed, recovered_odom, is_exit = _handle_stuck_recovery(rnode, ranges)
                if crashed:
                    st.crashed       = True
                    st.exit_boundary = is_exit
                    break
                if odom and recovered_odom:
                    st.path_length += math.hypot(
                        recovered_odom[0]-odom[0], recovered_odom[1]-odom[1])
                prev_odom = recovered_odom
                if prev_odom:
                    pos_history.clear()
                    pos_history.append((prev_odom[0], prev_odom[1]))
                    if prev_odom[1] <= WRONG_ZONE_Y_THR:
                        consecutive_wrong = 0
                time.sleep(0.1)

        # ── No-progress và kiểm tra đứng yên ───────────────────────────
        if odom:
            moved = math.hypot(odom[0]-last_pos[0], odom[1]-last_pos[1])
            # Tính vận tốc tịnh tiến ước lượng
            vel_est = moved / CONTROL_DT if CONTROL_DT > 0 else 0.0
            if vel_est < STOPPED_VEL_THR:
                stopped_steps += 1
            else:
                stopped_steps = 0

            if stopped_steps > STOPPED_WINDOW:
                print(f"  [DEAD] {rnode.name} đứng yên quá lâu ({stopped_steps} steps, vel={vel_est:.2f}m/s)")
                st.stopped_exit = True
                rnode.stop()
                break

            if last_cmd_forward is None:
                no_progress_count = 0
            else:
                move_thr       = expected_move_threshold(last_cmd_forward)
                turning_search = abs(last_cmd_turn) >= NO_PROGRESS_TURN_WZ * MAX_WHEEL_SPEED
                if moved >= move_thr:
                    no_progress_count = 0
                elif turning_search:
                    no_progress_count = max(0, no_progress_count - 1)
                else:
                    no_progress_count += 1
            last_pos = (odom[0], odom[1])
            if no_progress_count > NO_PROGRESS_LIMIT:
                st.no_progress_exit = True
                break

        # ── Direct start phase ───────────────────────────────────────
        if direct_mode and odom and steps < DIRECT_START_STEPS:
            result = _direct_start_step(odom, ranges)
            if result is not None:
                w_fl, w_fr, w_rl, w_rr, _, unsafe_delta = result
                st.unsafe_forward_debt += unsafe_delta
                last_cmd_forward = w_fl + w_fr + w_rl + w_rr
                last_cmd_turn    = -w_fl - w_rl + w_fr + w_rr
                rnode.cmd(w_fl, w_fr, w_rl, w_rr)
                prev_odom = odom
                steps += 1
                time.sleep(CONTROL_DT)
                continue
            direct_mode = False
        elif steps >= DIRECT_START_STEPS:
            direct_mode = False

        # ── NN inference ──────────────────────────────────────────────
        w_fl, w_fr, w_rl, w_rr, _, net_fwd_raw, unsafe_delta = _nn_step(
            net, ranges, odom, waypoint)
        if net_fwd_raw < -0.5:
            st.n_backward += 1
        st.unsafe_forward_debt += unsafe_delta
        last_cmd_forward = w_fl + w_fr + w_rl + w_rr
        last_cmd_turn    = -w_fl - w_rl + w_fr + w_rr
        rnode.cmd(w_fl, w_fr, w_rl, w_rr)
        prev_odom = odom
        steps += 1
        time.sleep(CONTROL_DT)

    rnode.stop()
    st.elapsed_total = max(time.time() - t_start, 0.1)
    st.steps         = steps

    odom_f   = rnode.get_odom()
    final_xy = (odom_f[0], odom_f[1]) if odom_f else start_xy
    st.dist_final         = math.hypot(final_xy[0]-GOAL_X, final_xy[1]-GOAL_Y)
    st.ended_behind_start = (final_xy[1] > START_Y) and not st.escaped
    st.behind_dist        = max(0.0, final_xy[1] - START_Y) if st.ended_behind_start else 0.0

    cost, metrics = compute_episode_cost(st)

    if verbose:
        status = ("🎉 ESCAPED"    if st.escaped          else
                  "🚪 EXIT_MAP"   if st.exit_boundary    else
                  "⛔ WRONG_ZONE" if st.wrong_zone_exit  else
                  "💥 WALL"       if st.crashed           else
                  "⏳ TIMEOUT"    if st.timed_out         else
                  "🚫 NO_PROG"    if st.no_progress_exit  else
                  "🛑 STOPPED"    if st.stopped_exit      else "▶ END")
        print(f"Gen {gen:03d} [{idx:02d}] {rnode.name} | cost={cost:+.3f}  {status}")
        print(f"  dist={st.dist_start:.2f}→{st.dist_final:.2f}"
              f"  fwd_prog={st.forward_progress:.3f}  retreat={st.retreat:.3f}"
              f"  climb={st.climb_steps}  lowest_y={st.lowest_y:.2f}"
              f"  time={st.elapsed_total:.1f}s")
        print(f"  spin={st.n_spin}  stuck={st.n_stuck}  collisions={st.n_collisions}"
              f"  behind={st.ended_behind_start}({st.behind_dist:.2f}m)")
        print(f"  c_climb={metrics['c_climb_step']:.1f}+{metrics['c_climb_total']:.0f}"
              f"  c_retreat={metrics['c_retreat']:.1f}"
              f"  b_forward={metrics['b_forward']:.1f}")

    return cost, st.escaped


#  THUẬT TOÁN DI TRUYỀN (GA) (giữ nguyên)
class GeneticAlgorithm:
    FLAT = NeuralNet.flat_size()

    def __init__(self, fresh=False):
        self.costs      = [float("inf")] * GA_POP_SIZE
        self.gen        = 0
        self.best_flat  = None
        self.best_cost  = float("inf")
        self.history    = []
        self.no_improve = 0
        self.population = None

        if fresh:
            print("  [GA] Fresh mode: ignoring old weights/checkpoint")
            for f in [CHECKPOINT_FILE, WEIGHTS_FILE, COST_LOG_FILE]:
                if os.path.exists(f):
                    os.rename(f, f + ".bak")
                    print(f"  [GA] Backed up {f} → {f}.bak")

        if not fresh and self._load_checkpoint():
            return

        if not fresh and os.path.exists(WEIGHTS_FILE):
            print(f"  [GA] Loading previous weights from {WEIGHTS_FILE}")
            try:
                base = NeuralNet.load().to_flat()
                if len(base) != self.FLAT:
                    raise ValueError(f"size mismatch {len(base)} != {self.FLAT}")
                pop = [base.copy() for _ in range(min(GA_BOOTSTRAP_CLONES, GA_POP_SIZE))]
                while len(pop) < max(0, GA_POP_SIZE - GA_BOOTSTRAP_RANDOM):
                    child = base.copy()
                    mask  = np.random.rand(self.FLAT) < GA_BOOTSTRAP_MUTATION_RATE
                    if mask.any():
                        child[mask] += np.random.normal(0, GA_BOOTSTRAP_MUTATION_STD, mask.sum())
                    pop.append(child)
                while len(pop) < GA_POP_SIZE:
                    pop.append(NeuralNet().to_flat())
                self.population = pop
                self.best_flat  = base.copy()
                print(f"  [GA] Bootstrapped from old weights, pop={GA_POP_SIZE}")
            except Exception as e:
                print(f"  [WARN] {e}, random init")
                self.population = [NeuralNet().to_flat() for _ in range(GA_POP_SIZE)]
        else:
            self.population = [NeuralNet().to_flat() for _ in range(GA_POP_SIZE)]
            print(f"  [GA] Random init {GA_POP_SIZE} individuals")

        if not fresh and os.path.exists(COST_LOG_FILE):
            try:
                with open(COST_LOG_FILE, "rb") as f:
                    self.history = pickle.load(f)
                if self.history:
                    last_gen, last_best, *_ = self.history[-1]
                    self.gen = int(last_gen) + 1
                    if math.isfinite(last_best):
                        self.best_cost = float(last_best)
                print(f"  [GA] Loaded history {len(self.history)} gens")
            except Exception:
                pass

    def _load_checkpoint(self):
        if not os.path.exists(CHECKPOINT_FILE):
            return False
        try:
            with open(CHECKPOINT_FILE, "rb") as f:
                ckpt = pickle.load(f)
            if ckpt.get("version") != CHECKPOINT_VERSION:
                raise ValueError(f"version mismatch {ckpt.get('version')} != {CHECKPOINT_VERSION}")
            if ckpt.get("flat_size") != self.FLAT:
                raise ValueError("flat_size mismatch")
            pop = ckpt.get("population")
            if not isinstance(pop, list) or len(pop) != GA_POP_SIZE:
                raise ValueError("population invalid")
            self.population = [np.asarray(p, dtype=np.float64).copy() for p in pop]
            self.costs      = [float("inf")] * GA_POP_SIZE
            self.gen        = int(ckpt.get("gen", 0))
            bf = ckpt.get("best_flat")
            self.best_flat  = None if bf is None else np.asarray(bf, dtype=np.float64).copy()
            self.best_cost  = float(ckpt.get("best_cost", float("inf")))
            self.history    = list(ckpt.get("history", []))
            self.no_improve = int(ckpt.get("no_improve", 0))
            prs = ckpt.get("py_random_state")
            nrs = ckpt.get("np_random_state")
            if prs: random.setstate(prs)
            if nrs: np.random.set_state(nrs)
            print(f"  [GA] Resumed checkpoint gen={self.gen}")
            return True
        except Exception as e:
            print(f"  [WARN] cannot load checkpoint: {e}")
            return False

    def save_progress(self, reason="progress"):
        if self.population is None:
            return
        ckpt = {
            "version":         CHECKPOINT_VERSION,
            "flat_size":       self.FLAT,
            "population":      [np.asarray(p, dtype=np.float64).copy() for p in self.population],
            "gen":             int(self.gen),
            "best_flat":       None if self.best_flat is None
                               else np.asarray(self.best_flat, dtype=np.float64).copy(),
            "best_cost":       float(self.best_cost),
            "history":         list(self.history),
            "no_improve":      int(self.no_improve),
            "py_random_state": random.getstate(),
            "np_random_state": np.random.get_state(),
            "reason":          reason,
        }
        try:
            with open(CHECKPOINT_FILE, "wb") as f:
                pickle.dump(ckpt, f)
            print(f"  💾 Saved checkpoint → {CHECKPOINT_FILE} ({reason})")
        except Exception as e:
            print(f"  [WARN] cannot save checkpoint: {e}")

    def _save_log(self):
        try:
            with open(COST_LOG_FILE, "wb") as f:
                pickle.dump(self.history, f)
        except Exception:
            pass

    def evolve(self):
        costs = [c if c is not None else float("inf") for c in self.costs]
        pop   = self.population

        valid_costs = [c for c in costs if math.isfinite(c)]
        if valid_costs:
            cost_std      = np.std(valid_costs)
            diversity_thr = max(5.0, 0.05 * np.mean(np.abs(valid_costs)))
            if len(valid_costs) >= max(1, int(GA_POP_SIZE * 0.7)) and cost_std < diversity_thr:
                print(f"  [GA] low diversity (std={cost_std:.2f} < {diversity_thr:.2f}), fitness sharing")
                density = []
                for c in costs:
                    if not math.isfinite(c):
                        density.append(0.0); continue
                    nb = sum(1 for c2 in valid_costs if abs(c2-c) < diversity_thr * 0.1)
                    density.append(2.0 * nb / max(len(valid_costs), 1))
                costs = [c + p for c, p in zip(costs, density)]

        best_i = int(np.argmin(costs))
        if costs[best_i] < self.best_cost:
            self.best_cost = costs[best_i]
            self.best_flat = pop[best_i].copy()
            NeuralNet.from_flat(self.best_flat).save()
            self.no_improve = 0
            print(f"\n  ✅ New best cost = {self.best_cost:.3f}")
        else:
            self.no_improve += 1

        avg = float(np.mean(valid_costs)) if valid_costs else float("inf")
        self.history.append((self.gen, self.best_cost, avg))
        self._save_log()
        self._print_ranking(costs)

        ranked  = sorted(range(len(pop)), key=lambda i: costs[i])
        new_pop = []
        if self.best_flat is not None:
            new_pop.extend(self.best_flat.copy()
                           for _ in range(min(GA_KEEP_BEST_CLONES, GA_POP_SIZE)))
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
                child = tournament()
            gm = np.random.rand(self.FLAT) < GA_MUTATION_RATE
            if gm.any():
                child[gm] += np.random.normal(0, GA_MUTATION_STD, gm.sum())
            new_pop.append(child)

        if self.no_improve > 20:
            n_inject = max(1, self.no_improve // 30)
            n_inject = min(n_inject, GA_POP_SIZE // 4)
            print(f"  [GA] injecting {n_inject} random individual(s) (no_improve={self.no_improve})")
            for j in range(1, n_inject + 1):
                if j <= len(new_pop):
                    new_pop[-j] = NeuralNet().to_flat()

        self.population = new_pop
        self.costs      = [float("inf")] * GA_POP_SIZE
        self.gen       += 1
        self.save_progress(reason="generation")

    def _print_ranking(self, costs):
        valid        = [c for c in costs if c is not None and math.isfinite(c)]
        current_best = min(valid) if valid else float("inf")
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"  📉 Gen {self.gen:03d} | Global best={self.best_cost:+.3f} | Current={current_best:+.3f}")
        ranked = sorted(enumerate(costs),
                        key=lambda x: (x[1] is None, x[1] if x[1] is not None else float('inf')))
        for r, (i, c) in enumerate(ranked[:5]):
            medal = ["🥇","🥈","🥉"][r] if r < 3 else f"{r+1}."
            c_str = f"{c:>+10.3f}" if c is not None and math.isfinite(c) else "       None"
            note  = ("⭐BEST"    if c is not None and math.isfinite(c) and c <= self.best_cost+1e-6 else
                     "🎉ESCAPED" if c is not None and math.isfinite(c) and c < -BONUS_ESCAPE*0.5  else "")
            print(f"  {medal:<4} robot_{i:<4} {c_str}  {note}")
        if valid:
            print(f"  Avg={np.mean(valid):+.3f}  Min={min(valid):+.3f}  Max={max(valid):+.3f}")
        print(f"  No improve: {self.no_improve}/{PATIENCE}")
        print(sep)

    def should_stop(self):
        return self.no_improve >= PATIENCE


#  VÒNG LẶP GA CHÍNH (giữ nguyên)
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

        for i, rn in enumerate(rnodes):
            sx, sy, syaw = spawn_positions[i]
            ok = reset_robot_pose(rn.name, sx, sy, syaw)
            if not ok:
                print(f"  [WARN] reset pose {rn.name} failed (ignored)")
            time.sleep(0.25)
        time.sleep(2.0)

        cost_results  = [float("inf")] * len(rnodes)
        escaped_flags = [False]        * len(rnodes)

        def worker_fn(idx, rn, net):
            return run_episode(rn, net, gen, idx, verbose=(idx == 0))

        with ThreadPoolExecutor(max_workers=len(rnodes)) as pool:
            futures = {
                pool.submit(worker_fn, i, rn, net): i
                for i, (rn, net) in enumerate(zip(rnodes, nets))
            }
            for fut in as_completed(futures):
                i = futures[fut]
                try:
                    cost, esc = fut.result()
                    cost_results[i]  = cost
                    escaped_flags[i] = esc
                except Exception as e:
                    print(f"  [ERR] worker {i}: {e}")

        ga.costs = cost_results
        for i, flag in enumerate(escaped_flags):
            if flag:
                print(f"\n🎉🎉🎉 robot_{i} ESCAPED! cost={cost_results[i]:.3f} gen={gen}")
                solved = True
                break

        ga.evolve()
        if solved:
            break
    return solved


#  MAIN
def main():
    fresh = "--fresh" in sys.argv

    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  GA + NN + WAVEFRONT MAZE SOLVER  [No Backward, No Stop]")
    print(f"  Fresh mode: {fresh} (dùng --fresh để xóa weights cũ)")
    print(f"  World: {WORLD_NAME} | Goal: ({GOAL_X},{GOAL_Y}) r={GOAL_RADIUS}")
    print(f"  Forward min speed: {FORWARD_MIN:.2f} m/s, stopped threshold: {STOPPED_VEL_THR:.2f} m/s")
    print(f"  Downward bias strength: {DOWN_BIAS_STRENGTH}")
    print(f"  COST_EXIT_BOUNDARY={COST_EXIT_BOUNDARY} | COST_CLIMB_STEP={COST_CLIMB_STEP}")
    print(f"  Checkpoint version: {CHECKPOINT_VERSION}")
    print(f"{sep}\n")

    all_procs = []
    spawned   = []
    spawn_pos = []

    print("[1/3] Spawning robots and bridges...")
    for i in range(N_ROBOTS):
        name = f"robot_{i}"
        x, y, yaw = START_X, START_Y + i * SPACING, START_YAW
        if not spawn_robot(name, i, x, y, Z, yaw):
            print(f"  [SKIP] {name} failed"); continue
        spawned.append(name)
        spawn_pos.append((x, y, yaw))
        proc = start_bridge(name, include_tf=(len(spawned)==1))
        all_procs.append(proc)
        time.sleep(SPAWN_DELAY)

    if not spawned:
        print("[ERROR] No robot spawned!"); sys.exit(1)
    print(f"\n  ✅ Spawned {len(spawned)} robots")

    print("\n[2/3] Static TF...")
    all_procs += start_static_tfs(spawned)
    time.sleep(1.0)

    print("\n[3/3] Initializing ROS2 and GA...")
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import MultiThreadedExecutor

    rclpy.init()
    executor    = MultiThreadedExecutor(num_threads=len(spawned)+2)
    master_node = Node("ga_maze_master")
    rnodes      = [RobotNode(name, master_node) for name in spawned]
    executor.add_node(master_node)

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    time.sleep(1.5)

    print("\n  Waiting for scan topics...")
    for rn in rnodes:
        ok = wait_for_topic(f"/{rn.name}/scan", 15.0)
        print(f"  {'[OK]' if ok else '[WARN]'} {rn.name}")

    ga = GeneticAlgorithm(fresh=fresh)

    def shutdown(sig=None, frame=None):
        print("\n[INFO] Shutting down...")
        _shutdown_event.set()
        try:   ga.save_progress(reason="shutdown")
        except Exception as e: print(f"  [WARN] {e}")
        for rn in rnodes:
            try: rn.stop()
            except Exception: pass
        try:   executor.shutdown(); rclpy.shutdown()
        except Exception: pass
        for p in all_procs:
            try: p.terminate()
            except Exception: pass
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        solved = run_ga_loop(rnodes, ga, spawn_pos)
    except Exception as e:
        print(f"[ERR] GA exception: {e}")
        import traceback; traceback.print_exc()
        solved = False

    if solved:
        print(f"\n{'★'*70}")
        print(f"  ✅ MAZE SOLVED! Best cost = {ga.best_cost:.3f}")
        print(f"  Weights saved to {WEIGHTS_FILE}")
        print(f"{'★'*70}")
    else:
        print(f"\n  GA finished after {ga.gen} generations. Best cost={ga.best_cost:.3f}")

    shutdown()


if __name__ == "__main__":
    main()