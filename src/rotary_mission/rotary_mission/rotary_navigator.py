# -*- coding: utf-8 -*-
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan  # LaserScan 추가
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32, String        # <-- [ADD] 오케스트레이션 토픽
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data  # 라이다 QoS 프로파일
import cv2
import numpy as np
import math  # math 모듈 추가

class RotaryNavigator(Node):
    def __init__(self):
        super().__init__('rotary_navigator')

        # ===== [ADD] 오케스트레이션 연동 =====
        self.MY_STATE_ID = 1           # rotary 단계 ID
        self.MY_MISSION_NAME = "rotary"
        self.active = False
        self.inactive_stop_sent = False
        self.done_published = False

        self.sub_state = self.create_subscription(
            Int32, '/mission/state', self.state_cb, 10
        )
        self.pub_done = self.create_publisher(String, '/mission/done', 10)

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
        self.obstacle_check_distance = 1.8        # 장애물 감지 거리 (m)

        self.front_deg = 15.0  # [FIX-FRONT] 전방 섹터 각도(±front_deg)

        # [LATCH] 초기 진입 시 1회만 방향을 결정하는 래치 상태
        self.route_fixed = False          # 방향 고정 여부
        self.route_side = None            # 'left' or 'right'
        self.decision_start = self.get_clock().now()
        self.decision_window_sec = 0.8    # 결정 관찰창 (0.5~1.0s 권장)
        self.forward_min_buffer = []      # 결정창 동안의 전방 최단거리 기록

        self.last_valid_lane = None
        self.lost_count = 0
        self.LOST_GRACE_FRAMES = 6  # 30fps 기준 ~0.2s 유예
        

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

    # ================= Orchestrator state handler =================
    def state_cb(self, msg: Int32):
        should_active = (msg.data == self.MY_STATE_ID)

        if should_active and not self.active:
            # 활성화 진입
            self.active = True
            self.done_published = False
            self.inactive_stop_sent = False
            self.get_logger().info(f"[ROTARY] Activated (state={msg.data})")

        elif (not should_active) and self.active:
            # 비활성화 전환: 0,0 정지 1회 + 이후 침묵
            self.active = False
            self.send_stop_once()
            self.get_logger().info(f"[ROTARY] Deactivated (state={msg.data})")

        elif (not should_active) and (not self.inactive_stop_sent):
            # 이미 비활성 상태인데 첫 진입 시 0,0 보장
            self.send_stop_once()

    def send_stop_once(self):
        self.twist_msg.linear.x = 0.0
        self.twist_msg.angular.z = 0.0
        self.publisher_cmd.publish(self.twist_msg)
        self.inactive_stop_sent = True

    def publish_done_once(self):
        if not self.done_published:
            # 전환 매끄럽게: done 직전에 정지 1회
            self.send_stop_once()
            self.pub_done.publish(String(data=self.MY_MISSION_NAME))
            self.done_published = True
            self.get_logger().info(f"[ROTARY] DONE('{self.MY_MISSION_NAME}') published")

    # --- 라이다 콜백 함수 (전방 = 배열 경계 방식 + LATCH) ---
    def scan_callback(self, msg):
        # [GATE] 비활성 시 완전 침묵
        if not self.active:
            return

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
                    duration = 33.0 if self.route_side == 'right' else 52.0   #3초 늘림
                    self.get_logger().info(f"[AUTO-EXIT] Program will exit in {duration:.0f}s.")
                    self.exit_timer = self.create_timer(duration, self._stop_and_exit)  # one-shot처럼 사용
        else:
            pass

        # (참고) 필요 시 계속 상태 모니터링
        self.obstacle_detected = (front_dist < self.obstacle_check_distance)

    # [AUTO-EXIT] 종료 타이머 콜백: 정지 후 종료
    def _stop_and_exit(self):
        # [GATE] 비활성 시엔 아무것도 하지 않음
        if not self.active:
            if self.exit_timer is not None:
                self.exit_timer.cancel()
                self.exit_timer = None
            return

        # 타이머 재발동 방지
        if self.exit_timer is not None:
            self.exit_timer.cancel()
            self.exit_timer = None

        # 로봇 정지 + DONE 원샷 (오케스트레이터에게 완료 알림)
        self.publish_done_once()

        self.get_logger().info("[AUTO-EXIT] Stopping robot and shutting down rclpy.")
        # 기존 로직 유지: 이 노드 프로세스 종료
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
        # [GATE] 비활성 시 완전 침묵
        if not self.active:
            return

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
        mask = yellow_mask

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
        lane_center = int(width // 2)  # 기본값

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

        
        draw_this_frame = False

        if target_lane is not None:
            x_bottom, y_bottom, x_top, y_top = target_lane

            # --- 좌표 정상화: finite 체크, 정수 캐스팅, 이미지 경계 클리핑 ---
            vals = [x_bottom, y_bottom, x_top, y_top]
            invalid = any([not np.isfinite(v) for v in [x_bottom, y_bottom, x_top, y_top]])
            if invalid:
                # 조향/속도 on/off 토글 방지: 이번 프레임은 그리기만 스킵하고,
                # target_lane은 직전 유효값을 1) 유지하거나 2) 없으면 None
                self.get_logger().warn("[ROTARY] invalid line endpoints (NaN/Inf) -> draw skip, keep last lane if any")
                target_lane = self.last_valid_lane
                draw_this_frame = False
            else:
                x_bottom = int(np.clip(int(round(x_bottom)), 0, width - 1))
                y_bottom = int(np.clip(int(round(y_bottom)), 0, height - 1))
                x_top    = int(np.clip(int(round(x_top)),    0, width - 1))
                y_top    = int(np.clip(int(round(y_top)),    0, height - 1))
                target_lane = (x_bottom, y_bottom, x_top, y_top)
                draw_this_frame = True

        # [3] 유예(그레이스): 이번 프레임에 target_lane이 없으면 잠깐 마지막 유효값을 재사용
        if target_lane is not None:
            self.last_valid_lane = target_lane
            self.lost_count = 0
        else:
            if self.last_valid_lane is not None and self.lost_count < self.LOST_GRACE_FRAMES:
                target_lane = self.last_valid_lane
                self.lost_count += 1
                # draw_this_frame는 False 유지(그림은 최신만 그린다). 조향은 계속 유지됨

        if target_lane is not None:
            x_bottom, y_bottom, x_top, y_top = target_lane
            # [4] 정상 좌표가 나온 프레임에서만 그리기 (유예/재사용 프레임은 조향만 유지)
            if draw_this_frame:
                cv2.line(lane_visualization, (x_bottom, y_bottom), (x_top, y_top), (0, 255, 0), 3)
            # 중앙선 계산 로직은 기존대로
            target_x_top = x_top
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

        error = lane_center - (width // 2 -20)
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
        try:
            rotary_node.destroy_node()
        except Exception:
            pass
