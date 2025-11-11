# -*- coding: utf-8 -*-
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from enum import Enum
from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32, String
from cv_bridge import CvBridge
import cv2
import numpy as np
import math
import time


class OvertakeState(Enum):
    CRUISE = 0
    OVERTAKE = 1


class OvertakeNavigator(Node):
    def __init__(self):
        super().__init__('overtake_navigator')

        # ===== [ORCH] =====
        self.MY_STATE_ID = 3
        self.MY_MISSION_NAME = "overtake"
        self.active = False
        self.inactive_stop_sent = False
        self.done_published = False
        self.hold_after_done = False

        self.sub_state = self.create_subscription(Int32, '/mission/state', self.state_cb, 10)
        self.pub_done  = self.create_publisher(String, '/mission/done', 10)

        # ===== Pub/Sub =====
        self.img_sub  = self.create_subscription(Image, '/image_raw', self.image_callback, 10)
        self.lidar_sub= self.create_subscription(LaserScan, '/scan', self.scan_callback, qos_profile=qos_profile_sensor_data)
        self.pub_cmd  = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_lane = self.create_publisher(Image, '/lane_image', 10)
        self.pub_mask = self.create_publisher(Image, '/lane_mask', 10)
        self.pub_hough= self.create_publisher(Image, '/hough_lines', 10)

        self.bridge = CvBridge()
        self.twist  = Twist()

        # ===== Lane params =====
        self.lane_width_px = None
        self.Kp = 0.006
        self.PIXEL_BIAS = -20

        # ===== LIDAR =====
        self.front_deg = 5.0
        self.obstacle_check_distance = 0.6
        self.front_obstacle = False

        # ===== State machine =====
        self.state = OvertakeState.CRUISE

        # ===== Overtake timed sequence =====
        self.v_cruise  = 0.20
        self.v_search  = 0.20
        self.w_right   = -0.9
        self.w_left    =  0.9
        self.w_straight=  0.0
        self.sequence = [
            ("turn_right", 4.5, self.v_search,  self.w_right),
            ("straight",   1.5, self.v_search,  self.w_straight), #원래 0초
            ("turn_left",  3.5, self.v_search,  self.w_left),
            ("straight",   0.0, self.v_search,  self.w_straight),
            ("turn_left",  4.0, self.v_search,  self.w_left),
            ("straight",   1.0, self.v_search,  self.w_straight), #원래 0초
            ("turn_right", 4.5, self.v_search,  self.w_right),
        ]
        self.seq_idx = None
        self.seq_step_start_ts = None

        # ===== Finish line gating (mission activation +3s) =====
        self.program_start_ts = None
        self.finish_enable_delay = 3.0  # sec

        # ===== Finish sequence (NEW) =====
        # 0: stop 1s, 1: slight right forward 2s, then shutdown
        self.finish_mode = False
        self.finish_phase = 0
        self.finish_phase_ts = 0.0
        self.finish_lin = 0.15   # 전진 속도
        self.finish_ang = 0.0   # 약간 우회전
        self.finish_timer = self.create_timer(0.02, self._finish_timer_cb)

        self.get_logger().info("OvertakeNavigator started (CRUISE).")

    # ------------------- Utils -------------------
    def _is_finite_number(self, x) -> bool:
        try:
            return np.isfinite(float(x))
        except Exception:
            return False

    def _sanitize_line(self, line):
        if line is None or len(line) != 4: return None
        x1, y1, x2, y2 = line
        if not all(self._is_finite_number(v) for v in (x1, y1, x2, y2)): return None
        return (int(x1), int(y1), int(x2), int(y2))

    def _safe_draw_line(self, img, line, color=(0,255,0), thickness=3):
        line = self._sanitize_line(line)
        if line is None: return False
        x1, y1, x2, y2 = line
        try:
            cv2.line(img, (x1, y1), (x2, y2), color, thickness)
            return True
        except Exception:
            return False

    def _as_int(self, x, fallback):
        try:
            xf = float(x)
            if not np.isfinite(xf): return int(fallback)
            return int(round(xf))
        except Exception:
            return int(fallback)

    def _safe_draw_vline(self, img, x, y1, y2, color=(0,0,255), thickness=2):
        xi  = self._as_int(x, img.shape[1]//2)
        y1i = self._as_int(y1, 0)
        y2i = self._as_int(y2, img.shape[0]-1)
        h, w = img.shape[:2]
        xi  = max(0, min(w-1, xi))
        y1i = max(0, min(h-1, y1i))
        y2i = max(0, min(h-1, y2i))
        cv2.line(img, (xi, y1i), (xi, y2i), color, thickness)

    # ------------------- [ORCH] -------------------
    def state_cb(self, msg: Int32):
        should_active = (msg.data == self.MY_STATE_ID)

        if should_active and not self.active:
            self.active = True
            self.done_published = False
            self.inactive_stop_sent = False
            self.hold_after_done = False
            self.program_start_ts = time.time()  # ← 활성화 시점 기록
            # reset normal sequence
            self.state = OvertakeState.CRUISE
            self.seq_idx = None
            self.seq_step_start_ts = None
            self.get_logger().info(f"[OVERTAKE] Activated (state={msg.data})")

        elif (not should_active) and self.active:
            self.active = False
            self.send_stop_once()
            self.program_start_ts = None
            self.get_logger().info(f"[OVERTAKE] Deactivated (state={msg.data})")

    def send_stop_once(self):
        self.twist.linear.x = 0.0
        self.twist.angular.z = 0.0
        self.pub_cmd.publish(self.twist)
        self.inactive_stop_sent = True

    # ------------------- Finish line detection -------------------
    def detect_white_finishline(self, white_mask, roi_poly, h, w, top_y, bottom_y):
        FINISH_BAND_RATIO   = 0.20
        FINISH_DY_THRESH_PX = 2
        FINISH_MIN_LEN_PX   = 50
        FINISH_WHITE_MIN    = 300

        roi_mask = np.zeros_like(white_mask)
        cv2.fillPoly(roi_mask, roi_poly, 255)
        w_roi = cv2.bitwise_and(white_mask, roi_mask)

        band_top = int(top_y + (bottom_y - top_y) * (1.0 - FINISH_BAND_RATIO))
        band_mask = np.zeros_like(w_roi)
        cv2.rectangle(band_mask, (0, band_top), (w, bottom_y), 255, -1)
        w_band = cv2.bitwise_and(w_roi, band_mask)

        x_left, x_right = int(w*0.20), int(w*0.80)
        c_mask = np.zeros_like(w_band)
        cv2.rectangle(c_mask, (x_left, 0), (x_right, h), 255, -1)
        w_band_center = cv2.bitwise_and(w_band, c_mask)

        if cv2.countNonZero(w_band_center) < FINISH_WHITE_MIN:
            return False

        edges = cv2.Canny(w_band_center, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20,
                                minLineLength=FINISH_MIN_LEN_PX, maxLineGap=20)
        if lines is None:
            return False

        for (x1, y1, x2, y2) in lines[:, 0, :]:
            if abs(y2 - y1) <= FINISH_DY_THRESH_PX and y1 >= band_top and y2 >= band_top:
                return True
        return False

    # ------------------- LIDAR -------------------
    def scan_callback(self, msg: LaserScan):
        # 종료 시퀀스 중에는 다른 명령 금지
        if self.finish_mode or (not self.active) or self.hold_after_done:
            return

        ranges = np.array(msg.ranges, dtype=np.float32)
        ranges[~np.isfinite(ranges)] = msg.range_max
        ranges[ranges < msg.range_min] = msg.range_max

        samples = int(round(math.radians(self.front_deg) / msg.angle_increment))
        samples = max(1, min(samples, len(ranges)//2))
        front_slice = np.concatenate((ranges[-samples:], ranges[:samples]))
        front_min = float(np.min(front_slice))
        self.front_obstacle = (front_min < self.obstacle_check_distance)

        if self.state == OvertakeState.CRUISE and self.front_obstacle:
            self._start_overtake_sequence(front_min)

    def _start_overtake_sequence(self, front_min):
        self.state = OvertakeState.OVERTAKE
        self.seq_idx = 0
        self.seq_step_start_ts = time.time()
        self.get_logger().info(
            f"[OVERTAKE] Obstacle {front_min:.2f}m < {self.obstacle_check_distance:.2f}m → Start timed sequence"
        )

    # ------------------- Lane helpers -------------------
    def fit_line(self, points, y_top, y_bottom):
        if len(points) < 2:
            return None
        np_points = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
        vx, vy, x0, y0 = cv2.fitLine(np_points, cv2.DIST_L1, 0, 0.01, 0.01).flatten()
        if not (np.isfinite(vx) and np.isfinite(vy) and np.isfinite(x0) and np.isfinite(y0)):
            return None
        if abs(vy) < 1e-9:
            return None
        t_b = (y_bottom - y0) / vy
        t_t = (y_top    - y0) / vy
        x_b = x0 + t_b * vx
        x_t = x0 + t_t * vx
        if not (np.isfinite(x_b) and np.isfinite(x_t)):
            return None
        return (int(x_b), int(y_bottom), int(x_t), int(y_top))

    # ------------------- IMAGE -------------------
    def image_callback(self, msg: Image):
        # 종료 시퀀스 중에는 다른 명령 금지
        if self.finish_mode:
            return

        if not self.active:
            return

        if self.hold_after_done:
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0
            self.pub_cmd.publish(self.twist)
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f"cv_bridge: {e}")
            return

        h, w, _ = frame.shape

        # 색상 마스크
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_yellow, upper_yellow = np.array([20, 100, 100]), np.array([35, 255, 255])
        lower_white,  upper_white  = np.array([0, 0, 200]),   np.array([180, 25, 255])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        white_mask  = cv2.inRange(hsv, lower_white,  upper_white)
        mask = cv2.bitwise_or(yellow_mask, white_mask)

        # ROI
        top_y = int(h * 0.3)
        bottom_y = h
        top_x_left  = int(w//2 - w*0.30)
        top_x_right = int(w//2 + w*0.30)
        bottom_x_left, bottom_x_right = 0, w
        roi_poly = np.array([[
            (bottom_x_left, bottom_y),
            (top_x_left,    top_y),
            (top_x_right,   top_y),
            (bottom_x_right,bottom_y)
        ]], dtype=np.int32)

        roi_mask = np.zeros_like(mask)
        cv2.fillPoly(roi_mask, roi_poly, 255)
        masked = cv2.bitwise_and(mask, roi_mask)
        self.pub_mask.publish(self.bridge.cv2_to_imgmsg(masked, "mono8"))

        # ===== Finish line gating: 활성화 3초 이후에만 허용 =====
        now = time.time()
        finish_enabled = (self.program_start_ts is not None) and \
                         ((now - self.program_start_ts) >= self.finish_enable_delay)

        if (self.state == OvertakeState.CRUISE) and (not self.done_published) and finish_enabled:
            if self.detect_white_finishline(white_mask, roi_poly, h, w, top_y, bottom_y):
                # >>> NEW: 종료 시퀀스 시작 <<<
                self.finish_mode = True
                self.finish_phase = 0  # 0: 정지 1초
                self.finish_phase_ts = time.time()
                self.get_logger().info("[OVERTAKE] White finish line detected → finish sequence start (stop 1s → right 2s → exit)")
                return

        # ===== 차선 검출(P제어) =====
        blurred = cv2.GaussianBlur(masked, (5,5), 0)
        edges   = cv2.Canny(blurred, 50, 150)
        lines   = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, minLineLength=20, maxLineGap=40)

        vis = frame.copy()
        vis_h = np.zeros_like(frame)
        left_pts, right_pts = [], []
        if lines is not None:
            cx = w // 2
            for ln in lines:
                x1,y1,x2,y2 = ln[0]
                cv2.line(vis_h, (x1,y1),(x2,y2),(0,255,0),2)
                dx, dy = (x2-x1), (y2-y1)
                if abs(dy) < 3:
                    continue
                mid_x = (x1+x2)//2
                if mid_x < cx: left_pts  += [(x1,y1),(x2,y2)]
                else:          right_pts += [(x1,y1),(x2,y2)]

        left_line  = self.fit_line(left_pts,  top_y, bottom_y)
        right_line = self.fit_line(right_pts, top_y, bottom_y)

        lane_center = w // 2
        if left_line is not None and right_line is not None:
            lx_t, rx_t = left_line[2], right_line[2]
            lane_center = (lx_t + rx_t)//2
            cur_width = abs(rx_t - lx_t)
            if cur_width > 10:
                self.lane_width_px = cur_width if self.lane_width_px is None else 0.9*self.lane_width_px + 0.1*cur_width
            self._safe_draw_line(vis, left_line)
            self._safe_draw_line(vis, right_line)
        elif left_line is not None:
            lx_t = left_line[2]
            off  = int(self.lane_width_px/2) if self.lane_width_px is not None else int(w*0.16)
            lane_center = lx_t + off
            self._safe_draw_line(vis, left_line)
        elif right_line is not None:
            rx_t = right_line[2]
            off  = int(self.lane_width_px/2) if self.lane_width_px is not None else int(w*0.16)
            lane_center = rx_t - off
            self._safe_draw_line(vis, right_line)

        lane_center = self._as_int(lane_center, w//2)
        cv2.polylines(vis, [roi_poly], True, (255,255,0), 2)
        self._safe_draw_vline(vis, lane_center, top_y, bottom_y, (0,0,255), 2)
        self._safe_draw_vline(vis, w//2,       top_y, bottom_y, (255,0,0), 2)

        # ===== 상태 머신 =====
        v_cmd = 0.0
        w_cmd = 0.0
        if self.state == OvertakeState.CRUISE:
            err = (lane_center - (w//2 + self.PIXEL_BIAS))
            w_cmd = -float(err) * self.Kp
            v_cmd = self.v_cruise
        elif self.state == OvertakeState.OVERTAKE:
            if self.seq_idx is None or self.seq_idx >= len(self.sequence):
                self.state = OvertakeState.CRUISE
                self.seq_idx = None
                self.seq_step_start_ts = None
            else:
                name, duration, v_set, w_set = self.sequence[self.seq_idx]
                v_cmd, w_cmd = v_set, w_set
                if (now - self.seq_step_start_ts) >= duration:
                    self.seq_idx += 1
                    if self.seq_idx < len(self.sequence):
                        self.seq_step_start_ts = now
                        n2, d2, _, _ = self.sequence[self.seq_idx]
                        self.get_logger().info(f"[OVERTAKE] step → {self.seq_idx} ({n2}, {d2:.1f}s)")
                    else:
                        self.state = OvertakeState.CRUISE
                        self.seq_idx = None
                        self.seq_step_start_ts = None
                        self.get_logger().info("[OVERTAKE] sequence complete → CRUISE")

        # 최종 명령 발행
        self.twist.linear.x  = float(v_cmd)
        self.twist.angular.z = float(w_cmd)
        self.pub_cmd.publish(self.twist)

        # 디버그 이미지
        self.pub_lane.publish(self.bridge.cv2_to_imgmsg(vis, "bgr8"))
        self.pub_hough.publish(self.bridge.cv2_to_imgmsg(vis_h, "bgr8"))

    def publish_done_once(self):
        if not self.done_published:
            # 안전 정지 1회 (큐에 stop를 먼저 밀어 넣음)
            self.send_stop_once()
            # DONE 발행
            self.pub_done.publish(String(data=self.MY_MISSION_NAME))
            self.done_published = True
            self.get_logger().info(f"[OVERTAKE] DONE('{self.MY_MISSION_NAME}') published")

    # ------------------- Finish timer (NEW) -------------------
    def _finish_timer_cb(self):
        """흰 수평선 감지 후: 1초 정지 → 2초 약우회전 전진 → 종료"""
        if not self.finish_mode:
            return

        now = time.time()

        if self.finish_phase == 0:
            # 1) 정지 1초
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0
            self.pub_cmd.publish(self.twist)
            if (now - self.finish_phase_ts) >= 1.0:
                self.finish_phase = 1
                self.finish_phase_ts = now
                self.get_logger().info("[FINISH] Phase 0 done → Phase 1 (right & forward 2s)")

        elif self.finish_phase == 1:
            # 2) 약간 우회전하며 2초 전진
            self.twist.linear.x = self.finish_lin
            self.twist.angular.z = self.finish_ang
            self.pub_cmd.publish(self.twist)
            if (now - self.finish_phase_ts) >= 2.0:
                # 3) 종료
                self.publish_done_once() 
                self.get_logger().info("[FINISH] Phase 1 done → stopping and shutting down.")
                # 안전 정지 1회
                self.twist.linear.x = 0.0
                self.twist.angular.z = 0.0
                self.pub_cmd.publish(self.twist)

                time.sleep(0.15)

                try:
                    self.destroy_node()
                except Exception:
                    pass


def main(args=None):
    rclpy.init(args=args)
    node = OvertakeNavigator()
    rclpy.spin(node)
    # destroy_node는 타이머에서 호출될 수 있음
    if rclpy.ok():
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
