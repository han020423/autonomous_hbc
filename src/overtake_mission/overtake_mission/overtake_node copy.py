import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from enum import Enum
from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import numpy as np
import math
import time

class OvertakeState(Enum):
    CRUISE = 0               # 기본 중앙 차선 주행
    CHANGE_RIGHT_STEER = 1   # 오른쪽으로 조향하며 노란선(오른쪽 ROI) 탐색
    HOLD_RIGHT = 2           # 오른쪽 차선에서 2초 유지(정상 차선주행)
    RETURN_LEFT_STEER = 3    # 왼쪽으로 조향하며 복귀(좌회전 유지 → 좌회전 유지 2초(감지 무시) → 감지 대기)

class OvertakeNavigator(Node):
    def __init__(self):
        super().__init__('overtake_navigator')

        # Pub/Sub
        self.img_sub = self.create_subscription(Image, '/image_raw', self.image_callback, 10)
        self.lidar_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback,
                                                  qos_profile=qos_profile_sensor_data)
        self.pub_cmd  = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_lane = self.create_publisher(Image, '/lane_image', 10)
        self.pub_mask = self.create_publisher(Image, '/lane_mask', 10)
        self.pub_hough= self.create_publisher(Image, '/hough_lines', 10)

        self.bridge = CvBridge()
        self.twist  = Twist()

        # Lane params
        self.lane_width_px = None
        self.Kp = 0.006

        # LIDAR front detection (wrap)
        self.front_deg = 15.0
        self.obstacle_check_distance = 0.7  # m
        self.front_obstacle = False

        # State machine
        self.state = OvertakeState.CRUISE
        self.hold_start_ts = None

        # 복귀 서브 페이즈: 'steer' → 'straight' → 'detect'
        self.return_phase = None
        self.return_phase_ts = None
        self.RETURN_STEER_TIME = 0.8   # 왼쪽 조향 유지 시간(초)
        self.RETURN_STRAIGHT_TIME = 2.0 # 감지 무시 시간(초) - 여기서도 계속 좌회전(요청사항)

        # Speeds (원하면 조정)
        self.v_cruise = 0.20
        self.v_search = 0.18
        self.w_right  = -0.9  # 오른쪽 조향(음수)
        self.w_left   =  0.9  # 왼쪽 조향(양수)

        self.get_logger().info("OvertakeNavigator started (CRUISE).")

    # ---------- LIDAR: 전방 감지 ----------
    def scan_callback(self, msg: LaserScan):
        ranges = np.array(msg.ranges, dtype=np.float32)
        ranges[~np.isfinite(ranges)] = msg.range_max
        ranges[ranges < msg.range_min] = msg.range_max

        samples = int(round(math.radians(self.front_deg) / msg.angle_increment))
        samples = max(1, min(samples, len(ranges)//2))
        front_slice = np.concatenate((ranges[-samples:], ranges[:samples]))
        front_min = float(np.min(front_slice))
        self.front_obstacle = (front_min < self.obstacle_check_distance)

        # CRUISE에서만 차선 변경 트리거
        if self.state == OvertakeState.CRUISE and self.front_obstacle:
            self.state = OvertakeState.CHANGE_RIGHT_STEER
            self.get_logger().info(
                f"[LIDAR] Obstacle {front_min:.2f}m < {self.obstacle_check_distance:.2f}m → CHANGE_RIGHT_STEER"
            )

    # ---------- Lane helpers ----------
    def fit_line(self, points, y_top, y_bottom):
        if len(points) < 2:
            return None
        np_points = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
        vx, vy, x0, y0 = cv2.fitLine(np_points, cv2.DIST_L1, 0, 0.01, 0.01).flatten()
        if vy == 0:
            return None
        t_b = (y_bottom - y0) / vy
        x_b = x0 + t_b * vx
        t_t = (y_top - y0) / vy
        x_t = x0 + t_t * vx
        return (int(x_b), int(y_bottom), int(x_t), int(y_top))

    def any_pixels(self, mask_roi, min_count=200):
        return int(cv2.countNonZero(mask_roi)) >= min_count

    # ---------- IMAGE: 차선 검출 + 상태 머신 ----------
    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f"cv_bridge: {e}")
            return

        h, w, _ = frame.shape

        # 1) 컬러 마스크
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_yellow, upper_yellow = np.array([20, 100, 100]), np.array([35, 255, 255])
        lower_white,  upper_white  = np.array([0, 0, 200]),   np.array([180, 25, 255])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        white_mask  = cv2.inRange(hsv, lower_white,  upper_white)
        mask = cv2.bitwise_or(yellow_mask, white_mask)

        # 2) ROI(사다리꼴)
        top_y = int(h * 0.55)
        bottom_y = h
        top_x_left  = int(w//2 - w*0.30)
        top_x_right = int(w//2 + w*0.30)
        bottom_x_left, bottom_x_right = 0, w
        roi_poly = np.array([[(bottom_x_left, bottom_y), (top_x_left, top_y),
                              (top_x_right, top_y), (bottom_x_right, bottom_y)]], dtype=np.int32)

        roi_mask = np.zeros_like(mask)
        cv2.fillPoly(roi_mask, roi_poly, 255)
        masked = cv2.bitwise_and(mask, roi_mask)

        # 좌/우 복귀 감지용 ROI
        left_roi_mask = np.zeros_like(mask)
        right_roi_mask= np.zeros_like(mask)
        left_poly  = np.array([[(bottom_x_left, bottom_y), (top_x_left, top_y),
                                (w//2, top_y), (w//2, bottom_y)]], dtype=np.int32)
        right_poly = np.array([[(w//2, bottom_y), (w//2, top_y),
                                (top_x_right, top_y), (bottom_x_right, bottom_y)]], dtype=np.int32)
        cv2.fillPoly(left_roi_mask,  left_poly,  255)
        cv2.fillPoly(right_roi_mask, right_poly, 255)

        yellow_right_roi = cv2.bitwise_and(yellow_mask, right_roi_mask)
        white_left_roi   = cv2.bitwise_and(white_mask,  left_roi_mask)

        # 3) 에지 + 허프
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
                if abs(dy) < 3:   # 수평 노이즈 제거
                    continue
                mid_x = (x1+x2)//2
                if mid_x < cx:
                    left_pts  += [(x1,y1),(x2,y2)]
                else:
                    right_pts += [(x1,y1),(x2,y2)]

        left_line  = self.fit_line(left_pts,  top_y, bottom_y)
        right_line = self.fit_line(right_pts, top_y, bottom_y)

        # 중앙 기준 lane_center 계산 (CRUISE용)
        lane_center = w // 2
        if left_line is not None and right_line is not None:
            lx_t, rx_t = left_line[2], right_line[2]
            lane_center = (lx_t + rx_t)//2
            cur_width = abs(rx_t - lx_t)
            if cur_width > 10:
                self.lane_width_px = cur_width if self.lane_width_px is None else 0.9*self.lane_width_px + 0.1*cur_width
            cv2.line(vis, (left_line[0], left_line[1]), (left_line[2], left_line[3]), (0,255,0),3)
            cv2.line(vis, (right_line[0],right_line[1]),(right_line[2],right_line[3]),(0,255,0),3)
        elif left_line is not None:
            lx_t = left_line[2]
            off  = int(self.lane_width_px/2) if self.lane_width_px is not None else int(w*0.16)
            lane_center = lx_t + off
            cv2.line(vis, (left_line[0], left_line[1]), (left_line[2], left_line[3]), (0,255,0),3)
        elif right_line is not None:
            rx_t = right_line[2]
            off  = int(self.lane_width_px/2) if self.lane_width_px is not None else int(w*0.16)
            lane_center = rx_t - off
            cv2.line(vis, (right_line[0], right_line[1]), (right_line[2], right_line[3]), (0,255,0),3)

        # 시각화
        cv2.polylines(vis, [roi_poly], True, (255,255,0), 2)
        cv2.line(vis, (lane_center, top_y), (lane_center, bottom_y), (0,0,255), 2)
        cv2.line(vis, (w//2, top_y), (w//2, bottom_y), (255,0,0), 2)

        # ---------- 상태머신 ----------
        v_cmd = 0.0
        w_cmd = 0.0

        if self.state == OvertakeState.CRUISE:
            err = lane_center - (w//2)
            w_cmd = -float(err) * self.Kp
            v_cmd = self.v_cruise

        elif self.state == OvertakeState.CHANGE_RIGHT_STEER:
            # 오른쪽으로 조향하며 전진 → 오른쪽 ROI 노란선 감지 대기
            v_cmd = self.v_search
            w_cmd = self.w_right
            if self.any_pixels(yellow_right_roi, min_count=600):
                self.state = OvertakeState.HOLD_RIGHT
                self.hold_start_ts = time.time()
                self.get_logger().info("[OVERTAKE] Yellow detected on RIGHT ROI → HOLD_RIGHT 5s")

        elif self.state == OvertakeState.HOLD_RIGHT:
            # 정상 차선주행으로 2초 유지
            err = lane_center - (w//2)
            w_cmd = -float(err) * self.Kp
            v_cmd = self.v_cruise
            if self.hold_start_ts is not None and (time.time() - self.hold_start_ts) >= 5.0:
                self.state = OvertakeState.RETURN_LEFT_STEER
                self.return_phase = 'steer'          # ① 좌조향 유지
                self.return_phase_ts = time.time()
                self.get_logger().info("[OVERTAKE] Hold done → RETURN_LEFT_STEER (phase=STEER)")

        elif self.state == OvertakeState.RETURN_LEFT_STEER:
            now = time.time()

            if self.return_phase == 'steer':
                # ① 좌회전 유지 (요청사항 반영)
                v_cmd = self.v_search
                w_cmd = self.w_left
                if (now - self.return_phase_ts) >= self.RETURN_STEER_TIME:
                    # ② 감지 무시 구간(2초) - 여기서도 계속 좌회전 (요청)
                    self.return_phase = 'straight'
                    self.return_phase_ts = now
                    self.get_logger().info("[OVERTAKE] phase → STRAIGHT (but keep LEFT steer)")

            elif self.return_phase == 'straight':
                # ② 감지 무시 2초 동안도 계속 좌회전
                v_cmd = self.v_search
                w_cmd = self.w_left   # 핵심: 0.0(직진) 대신 좌회전 유지
                if (now - self.return_phase_ts) >= self.RETURN_STRAIGHT_TIME:
                    # ③ 감지 대기 페이즈
                    self.return_phase = 'detect'
                    self.return_phase_ts = now
                    self.get_logger().info("[OVERTAKE] phase → DETECT (wait LEFT white)")

            elif self.return_phase == 'detect':
                # ③ 좌회전을 유지하거나(아래처럼), 필요시 미세조정 원하면 0.0로 바꿔도 됨
                v_cmd = self.v_search
                w_cmd = 0.0
                if self.any_pixels(white_left_roi, min_count=300):
                    self.state = OvertakeState.CRUISE
                    self.return_phase = None
                    self.return_phase_ts = None
                    self.get_logger().info("[OVERTAKE] LEFT white detected → CRUISE")

        # 최종 명령 발행
        self.twist.linear.x  = float(v_cmd)
        self.twist.angular.z = float(w_cmd)
        self.pub_cmd.publish(self.twist)

        # 디버그 이미지 발행
        self.pub_lane.publish(self.bridge.cv2_to_imgmsg(vis, "bgr8"))
        self.pub_hough.publish(self.bridge.cv2_to_imgmsg(vis_h, "bgr8"))
        self.pub_mask.publish(self.bridge.cv2_to_imgmsg(masked, "mono8"))

def main(args=None):
    rclpy.init(args=args)
    node = OvertakeNavigator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
