import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan  # LaserScan 추가
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data  # 라이다 QoS 프로파일
import cv2
import numpy as np
import math  # math 모듈 추가

class RotaryNavigator(Node):
    def __init__(self):
        super().__init__('rotary_navigator')

        # === 기존 LaneDetector 와 유사한 설정 ===
        self.publisher_lane = self.create_publisher(Image, '/lane_image', 10)
        self.publisher_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        # 디버깅용 마스크/허프 이미지 발행 (선택 사항)
        self.publisher_mask = self.create_publisher(Image, '/rotary_mask', 10)
        self.publisher_hough = self.create_publisher(Image, '/rotary_hough', 10)

        self.bridge = CvBridge()
        self.twist_msg = Twist()
        self.lane_width_px = None  # 최근 추정 차선 폭

        # === 라이다 관련 설정 추가 ===
        self.obstacle_detected = False  # 전방 장애물 감지 플래그
        self.lidar_min_angle = math.radians(-15)  # (legacy) 기존 방식 파라미터
        self.lidar_max_angle = math.radians(15)   # (legacy) 기존 방식 파라미터
        self.obstacle_check_distance = 1.5        # 장애물 감지 거리 (m)

        self.front_deg = 15.0  # [FIX-FRONT] 전방 섹터 각도(±front_deg)

        # [LATCH] 초기 진입 시 1회만 방향을 결정하는 래치 상태
        self.route_fixed = False          # 방향 고정 여부
        self.route_side = None            # 'left' or 'right'
        self.decision_start = self.get_clock().now()
        self.decision_window_sec = 0.8    # 결정 관찰창 (0.5~1.0s 권장)
        self.forward_min_buffer = []      # 결정창 동안의 전방 최단거리 기록

        # [AUTO-EXIT] 종료 타이머 핸들
        self.exit_timer = None            # 종료 타이머 (한 번만 생성)

        # === 구독자 설정 ===
        self.image_subscription = self.create_subscription(
            Image,
            '/image_raw',
            self.image_callback,
            10)

        self.lidar_subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.scan_callback,
            qos_profile=qos_profile_sensor_data)  # 센서 데이터용 QoS

    # --- 라이다 콜백 함수 (전방 = 배열 경계 방식 + LATCH) ---
    def scan_callback(self, msg):

        # [FIX-FRONT] ranges 정리
        ranges = np.array(msg.ranges, dtype=np.float32)
        ranges[~np.isfinite(ranges)] = msg.range_max
        ranges[ranges < msg.range_min] = msg.range_max

        # [FIX-FRONT] 전방 섹터 샘플 개수 (±front_deg)
        samples = int(round(math.radians(self.front_deg) / msg.angle_increment))
        samples = max(1, min(samples, len(ranges)//2))

        # [FIX-FRONT] 전방 = 배열 경계(끝↔처음) 합치기
        front_slice = np.concatenate((ranges[-samples:], ranges[:samples]))
        front_dist = float(np.min(front_slice))

        # [LATCH] 결정창 동안 전방 거리 기록
        if not self.route_fixed:
            self.forward_min_buffer.append(front_dist)
            if len(self.forward_min_buffer) > 120:
                self.forward_min_buffer.pop(0)

            elapsed = (self.get_clock().now() - self.decision_start).nanoseconds / 1e9
            if elapsed >= self.decision_window_sec:
                dmin = min(self.forward_min_buffer) if self.forward_min_buffer else front_dist
                # 전방 1m 이내 물체 있으면 → 오른쪽 차선, 아니면 → 왼쪽 차선
                self.route_side = 'right' if dmin < self.obstacle_check_distance else 'left'
                self.route_fixed = True
                self.get_logger().info(f"[LATCH] route fixed: {self.route_side.upper()} (min {dmin:.2f} m)")

                # [AUTO-EXIT] 방향 확정 시, 한 번만 종료 타이머 세팅
                if self.exit_timer is None:
                    duration = 30.0 if self.route_side == 'right' else 45.0
                    self.get_logger().info(f"[AUTO-EXIT] Program will exit in {duration:.0f}s.")
                    self.exit_timer = self.create_timer(duration, self._stop_and_exit)  # one-shot처럼 사용
        else:
            pass

        # (참고) 필요 시 계속 상태 모니터링
        self.obstacle_detected = (front_dist < self.obstacle_check_distance)

    # [AUTO-EXIT] 종료 타이머 콜백: 정지 후 종료
    def _stop_and_exit(self):
        # 타이머 재발동 방지 (create_timer는 주기 타이머라 한 번만 쓰려면 즉시 cancel)
        if self.exit_timer is not None:
            self.exit_timer.cancel()
            self.exit_timer = None

        # 로봇 정지 명령
        self.twist_msg.linear.x = 0.0
        self.twist_msg.angular.z = 0.0
        self.publisher_cmd.publish(self.twist_msg)

        self.get_logger().info("[AUTO-EXIT] Stopping robot and shutting down rclpy.")
        # 노드 내부에서 종료를 호출하면 spin이 빠져나옴
        rclpy.shutdown()

    # --- fit_line 함수 (기존과 동일) ---
    def fit_line(self, points, y_top, y_bottom):
        if len(points) < 2:
            return None
        np_points = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
        line_params = cv2.fitLine(np_points, cv2.DIST_L1, 0, 0.01, 0.01)
        vx, vy, x0, y0 = line_params.flatten()
        if vy == 0:
            return None
        t_bottom = (y_bottom - y0) / vy
        x_bottom = x0 + t_bottom * vx
        t_top = (y_top - y0) / vy
        x_top = x0 + t_top * vx
        return (int(x_bottom), int(y_bottom), int(x_top), int(y_top))

    # --- 이미지 콜백 함수 (목표 차선 선택에 LATCH 적용) ---
    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            height, width, _ = cv_image.shape
        except Exception as e:
            self.get_logger().error(f'Image conversion failed: {e}')
            return

        # (생략) === 기존 색상필터/ROI/Canny/Hough ===
        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([35, 255, 255])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 25, 255])
        white_mask = cv2.inRange(hsv, lower_white, upper_white)
        mask = cv2.bitwise_or(yellow_mask, white_mask)

        roi_mask = np.zeros_like(mask)
        top_y = int(height * 0.7)
        bottom_y = height
        top_x_left = int(width // 2 - width * 0.3)
        top_x_right = int(width // 2 + width * 0.3)
        bottom_x_left = int(width * 0.0)
        bottom_x_right = int(width * 1.0)
        roi_vertices = np.array([[(bottom_x_left, bottom_y), (top_x_left, top_y),
                                  (top_x_right, top_y), (bottom_x_right, bottom_y)]], dtype=np.int32)
        cv2.fillPoly(roi_mask, roi_vertices, 255)
        masked_image = cv2.bitwise_and(mask, roi_mask)
        mask_msg = self.bridge.cv2_to_imgmsg(masked_image, encoding='mono8')
        self.publisher_mask.publish(mask_msg)

        blurred_image = cv2.GaussianBlur(masked_image, (5, 5), 0)
        edges = cv2.Canny(blurred_image, 50, 150)

        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, minLineLength=20, maxLineGap=40)
        lane_visualization = cv_image.copy()
        hough_visualization = np.zeros_like(cv_image)

        left_points, right_points = [], []
        if lines is not None:
            center_x = width // 2
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(hough_visualization, (x1, y1), (x2, y2), (0, 255, 0), 2)
                dx = (x2 - x1)
                dy = (y2 - y1)
                if abs(dy) < 4:
                    continue
                mid_x = (x1 + x2) // 2
                if mid_x < center_x:
                    left_points.append((x1, y1)); left_points.append((x2, y2))
                else:
                    right_points.append((x1, y1)); right_points.append((x2, y2))

        hough_msg = self.bridge.cv2_to_imgmsg(hough_visualization, "bgr8")
        self.publisher_hough.publish(hough_msg)

        left_lane = self.fit_line(left_points, top_y, bottom_y)
        right_lane = self.fit_line(right_points, top_y, bottom_y)

        target_lane = None
        lane_center = int(width // 2)  # 기본값(약간 왼쪽으로 치우친 기본)

        if self.route_fixed:
            if self.route_side == 'left':
                if left_lane is not None:
                    target_lane = left_lane; lane_side = 'left'
                elif right_lane is not None:
                    target_lane = right_lane; lane_side = 'right'
            else:
                if right_lane is not None:
                    target_lane = right_lane; lane_side = 'right'
                elif left_lane is not None:
                    target_lane = left_lane; lane_side = 'left'
        else:
            if self.obstacle_detected and right_lane is not None:
                target_lane = right_lane; lane_side = 'right'
            elif (not self.obstacle_detected) and left_lane is not None:
                target_lane = left_lane; lane_side = 'left'
            elif left_lane is not None:
                target_lane = left_lane; lane_side = 'left'
            elif right_lane is not None:
                target_lane = right_lane; lane_side = 'right'

        if target_lane is not None:
            x_bottom, y_bottom, x_top, y_top = target_lane
            target_x_top = x_top
            cv2.line(lane_visualization, (x_bottom, y_bottom), (x_top, y_top), (0, 255, 0), 3)
            if self.lane_width_px is not None:
                offset = self.lane_width_px / 2
            else:
                offset = width * 0.18
            if 'lane_side' in locals() and lane_side == 'left':
                lane_center = int(target_x_top + offset)
            elif 'lane_side' in locals() and lane_side == 'right':
                lane_center = int(target_x_top - offset)

        cv2.line(lane_visualization, (lane_center, top_y), (lane_center, bottom_y), (0, 0, 255), 2)
        cv2.line(lane_visualization, (width // 2, top_y), (width // 2, bottom_y), (255, 0, 0), 2)
        cv2.polylines(lane_visualization, [roi_vertices], isClosed=True, color=(255, 255, 0), thickness=2)

        error = lane_center - (width // 2)
        Kp = 0.006
        self.twist_msg.angular.z = -float(error) * Kp

        base_v = 0.15 if not self.route_fixed else 0.20
        self.twist_msg.linear.x = base_v if target_lane is not None else 0.0
        if target_lane is None:
            self.twist_msg.angular.z = 0.0

        self.publisher_cmd.publish(self.twist_msg)

        processed_msg = self.bridge.cv2_to_imgmsg(lane_visualization, "bgr8")
        self.publisher_lane.publish(processed_msg)


def main(args=None):
    rclpy.init(args=args)
    rotary_node = RotaryNavigator()
    try:
        rclpy.spin(rotary_node)
    finally:
        # 종료 타이머에 의한 rclpy.shutdown() 이후 여기로 빠져나옴
        try:
            rotary_node.destroy_node()
        except Exception:
            pass
        # rclpy.shutdown()은 타이머 콜백에서 이미 호출됨(중복 호출 안전)
