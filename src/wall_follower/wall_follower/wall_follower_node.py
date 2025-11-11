# -*- coding: utf-8 -*-
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, Image
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32, String
from rclpy.QoS import qos_profile_sensor_data  # if ROS2 Jazzy uses rclpy.qos import, keep the original line below
from rclpy.qos import qos_profile_sensor_data  # (your original import, kept)
from cv_bridge import CvBridge
import cv2
import numpy as np
import math
import time

class WallFollower(Node):
    """
    라이다 데이터를 구독하여 복도(벽) 중앙을 주행하는 노드
    - 기존 라이다 기반 주행/정지 로직은 그대로 유지
    - 추가: 카메라 영상에서 좌/우 ROI에 '노란색 차선'이 동시에 감지되면 정지 + /mission/done + 종료
    - 추가: 오케스트레이션 게이트(활성/비활성/완료 원샷)
    """
    def __init__(self):
        super().__init__('wall_follower')

        # =========================
        # 오케스트레이션 (핵심 3개)
        # =========================
        self.MY_STATE_ID = 6                # TODO: 오케스트레이터의 "벽 주행" 단계 ID로 맞추세요
        self.MY_MISSION_NAME = "wall"       # /mission/done 에 보낼 이름

        self.active = False                 # 활성/비활성 게이트
        self.inactive_stop_sent = False     # 비활성 전환 시 stop을 1회만 보장
        self.done_published = False         # 완료 신호 원샷 플래그

        self.sub_state = self.create_subscription(
            Int32, '/mission/state', self.state_cb, 10
        )
        self.pub_done = self.create_publisher(String, '/mission/done', 10)

        # =========================
        # 기존 Pub/Sub (라이다)
        # =========================
        self.subscription = self.create_subscription(
            LaserScan,
            '/scan',  # <--- 라이다 토픽
            self.scan_callback,
            qos_profile=qos_profile_sensor_data
        )

        # =========================
        # 추가: 카메라 구독(노란선 감지)
        # =========================
        self.image_sub = self.create_subscription(
            Image, '/image_raw', self.image_callback, 10
        )
        self.bridge = CvBridge()

        # 주행 명령 퍼블리셔
        self.publisher_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.twist_msg = Twist()

        # ==================================================================
        # 제어 상수 (기존 값 유지)
        # ==================================================================
        self.Kp = 3.0               # P-제어기 비례 상수 (조향 민감도)
        self.TARGET_DISTANCE = 0.3  # 벽과 유지하려는 목표 거리 (m)
        self.STOP_DISTANCE = 0.2    # 전방 장애물 정지 거리 (m)
        self.FORWARD_SPEED = 0.2    # 로봇의 기본 전진 속도 (m/s)

        # =========================
        # (추가) 노란선 감지 파라미터
        # =========================
        self.lower_yellow = np.array([20, 100, 100], dtype=np.uint8)
        self.upper_yellow = np.array([35, 255, 255], dtype=np.uint8)
        self.yellow_min_count = 180   # ROI 내 노란 픽셀 최소 개수(튜닝 지점)

        # (선택) 감지 후 바로 재감지되는 플리커 방지용 블록 타이머
        self.white_block_until = 0.0  # now < white_block_until이면 감지 무시
        self.block_after_stop_s = 0.5 # 정지 후 0.5초 동안 재감지 차단

        self.get_logger().info("[WALL] Node initialized with orchestration & yellow-line stop+done.")

    # =========================
    # 오케스트레이션 핸들러
    # =========================
    def state_cb(self, msg: Int32):
        should_active = (msg.data == self.MY_STATE_ID)

        if should_active and not self.active:
            # 활성화 진입
            self.active = True
            self.done_published = False
            self.inactive_stop_sent = False
            self.white_block_until = 0.0
            self.get_logger().info(f"[WALL] Activated (state={msg.data})")

        elif (not should_active) and self.active:
            # 비활성 전환: stop 1회 보내고 이후 침묵
            self.active = False
            self.send_stop_once()
            self.get_logger().info(f"[WALL] Deactivated (state={msg.data})")

        elif (not should_active) and (not self.inactive_stop_sent):
            # 이미 비활성인데 첫 진입 직후라면 stop 보장
            self.send_stop_once()

    def send_stop_once(self):
        self.twist_msg.linear.x = 0.0
        self.twist_msg.angular.z = 0.0
        self.publisher_cmd.publish(self.twist_msg)
        self.inactive_stop_sent = True

    def publish_done_once_and_exit(self):
        if not self.done_published:
            # 전환 매끄럽게: 먼저 0,0 한 번
            self.send_stop_once()
            # DONE 원샷
            self.pub_done.publish(String(data=self.MY_MISSION_NAME))
            self.done_published = True
            self.get_logger().info(f"[WALL] DONE('{self.MY_MISSION_NAME}') published. Shutting down node.")
            # 프로그램 종료(요청사항)
            rclpy.shutdown()

    # =========================
    # (추가) 카메라 콜백: 노란선 좌/우 동시 감지 → 정지 + DONE + 종료
    # =========================
    def image_callback(self, msg: Image):
        # 오케스트레이션 게이트: 비활성/완료 후에는 침묵
        if not self.active or self.done_published:
            return

        # 정지 직후 재감지 블록
        now = time.time()
        if now < self.white_block_until:
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f"[WALL] cv_bridge error: {e}")
            return

        h, w, _ = frame.shape
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        yellow_mask = cv2.inRange(hsv, self.lower_yellow, self.upper_yellow)

        # LaneDetector와 유사한 사다리꼴 ROI
        top_y = int(h * 0.70)   # (라인팔로워 최근 값과 맞춤)
        bottom_y = h
        top_x_left  = int(w // 2 - w * 0.30)
        top_x_right = int(w // 2 + w * 0.30)
        roi_poly = np.array([[(0, bottom_y), (top_x_left, top_y),
                              (top_x_right, top_y), (w, bottom_y)]], dtype=np.int32)

        roi_mask = np.zeros_like(yellow_mask)
        cv2.fillPoly(roi_mask, roi_poly, 255)
        masked = cv2.bitwise_and(yellow_mask, roi_mask)

        # 좌/우 ROI 분할
        mid_x = w // 2
        left_roi  = masked[:, :mid_x]
        right_roi = masked[:, mid_x:]

        left_count  = cv2.countNonZero(left_roi)
        right_count = cv2.countNonZero(right_roi)

        # 좌/우 모두 노란선 충분 → 정지 + DONE + 종료
        if (left_count >= self.yellow_min_count) and (right_count >= self.yellow_min_count):
            self.get_logger().info(f"[WALL] Yellow lines BOTH detected (L={left_count}, R={right_count}) → STOP & DONE")
            # 정지
            self.twist_msg.linear.x = 0.0
            self.twist_msg.angular.z = 0.0
            self.publisher_cmd.publish(self.twist_msg)
            # 재감지 블록(안전)
            self.white_block_until = time.time() + self.block_after_stop_s
            # DONE + 종료
            self.publish_done_once_and_exit()
            return

        # (노란선 조건 불만족 시 아무것도 하지 않고 벽 주행은 라이다 콜백에서 계속 수행)

    # =========================
    # (기존) 라이다 콜백: 벽 주행 로직 (그대로 유지)
    # =========================
    def scan_callback(self, msg: LaserScan):
        """
        /scan 토픽이 수신될 때마다 호출되는 콜백 함수
        """
        # 오케스트레이션 게이트: 비활성/완료 후에는 침묵
        if not self.active or self.done_published:
            return

        # 1. 라이다 데이터(ranges)에서 좌/우/전방 거리 추출
        ranges = np.array(msg.ranges)
        ranges[ranges < msg.range_min] = msg.range_max # 데드존 값 제외
        ranges[np.isinf(ranges)] = msg.range_max
        ranges[np.isnan(ranges)] = msg.range_max

        # 전방 (0도) : 배열 경계 합치기
        # (기존 15샘플 근방 유지 — device/scan의 angle_increment에 따라 실제 각도는 달라질 수 있음)
        front_slice = np.concatenate((ranges[-15:], ranges[:15]))
        front_dist = np.nanmin(front_slice)

        # 우측 (예: 285° ±5°) — 너의 기존 인덱스 그대로 유지
        right_slice = ranges[840:870]
        right_dist = np.nanmin(right_slice)

        # 좌측 (예: 60° ±5°) — 너의 기존 인덱스 그대로 유지
        left_slice = ranges[165:195]
        left_dist = np.nanmin(left_slice)

        # 2. 안전 정지 로직 (기존 유지)
        if front_dist < self.STOP_DISTANCE:
            self.twist_msg.linear.x = 0.0
            self.twist_msg.angular.z = 0.0
            self.publisher_cmd.publish(self.twist_msg)
            self.get_logger().info(f"!!! STOPPING !!! Front distance: {front_dist:.2f}m")
            # 정지 후 즉시 노란선 감지 차단(옵션) - 급반복 방지
            self.white_block_until = time.time() + self.block_after_stop_s
            return

        # 3. 주행 로직 (기존 P-제어 유지)
        self.twist_msg.linear.x = self.FORWARD_SPEED
        error = 0.0 # error 변수 초기화

        if left_dist < (msg.range_max * 0.9) and right_dist < (msg.range_max * 0.9):
            # 양쪽 벽 모두 감지 (복도 주행)
            error = left_dist - right_dist

        elif left_dist < (msg.range_max * 0.9):
            # 왼쪽 벽만 감지 (왼쪽 벽 추종)
            error = left_dist - self.TARGET_DISTANCE

        elif right_dist < (msg.range_max * 0.9):
            # 오른쪽 벽만 감지 (오른쪽 벽 추종)
            error = self.TARGET_DISTANCE - right_dist

        else:
            # 양쪽 벽 모두 감지 안 됨 (넓은 공간)
            error = 0.0 # 직진

        # 4. 조향각 계산 (기존)
        turn = self.Kp * error
        self.twist_msg.angular.z = turn

        # 상태 로그 (기존)
        self.get_logger().info(
            f"Dist (L/F/R): {left_dist:.2f}m / {front_dist:.2f}m / {right_dist:.2f}m | "
            f"Error: {error:.3f} | Turn: {turn:.3f}"
        )

        # 5. 최종 주행 명령 발행 (기존)
        self.publisher_cmd.publish(self.twist_msg)

def main(args=None):
    rclpy.init(args=args)
    node = WallFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        # Ctrl+C로 종료 시 로봇 정지
        node.twist_msg.linear.x = 0.0
        node.twist_msg.angular.z = 0.0
        node.publisher_cmd.publish(node.twist_msg)
        print("Node stopped gracefully.")
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        rclpy.shutdown()

if __name__ == '__main__':
    main()
