# -*- coding: utf-8 -*-
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Int32, String

from sensor_msgs.msg import LaserScan, Image
from geometry_msgs.msg import Twist

from cv_bridge import CvBridge
import cv2
import numpy as np
import math

class CupFollower(Node):
    """
    라이다로 컵(벽) 중앙 주행 + 카메라로 노란 좌/우 차선 동시 감지 시 종료(DONE)
    기존 라이다 주행 로직은 절대 변경하지 않고, 오케스트레이션 게이트/완료 원샷/정지만 추가.
    """
    def __init__(self):
        super().__init__('cup_follower')

        # ===== [ORCH] 오케스트레이션 (핵심 3개) =====
        self.MY_STATE_ID = 4                 # ★ 실제 orchestrator의 cup 단계 ID로 변경 가능
        self.MY_MISSION_NAME = "cup"
        self.active = False
        self.inactive_stop_sent = False
        self.done_published = False
        self.hold_after_done = False

        self.sub_state = self.create_subscription(
            Int32, '/mission/state', self.state_cb, 10
        )
        self.pub_done = self.create_publisher(String, '/mission/done', 10)

        # ===== 기존 Pub/Sub (라이다 주행 로직 유지) =====
        self.subscription = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, qos_profile=qos_profile_sensor_data
        )
        self.publisher_cmd = self.create_publisher(Twist, '/cmd_vel', 10)

        # ===== 추가: 종료 감지를 위한 카메라 구독(라인팔로워와 동일 로직 기반) =====
        self.img_sub = self.create_subscription(Image, '/image_raw', self.image_callback, 10)
        self.bridge = CvBridge()

        # (디버깅 영상 퍼블리시: 선택)
        self.pub_mask = self.create_publisher(Image, '/cup_mask', 10)
        self.pub_hough= self.create_publisher(Image, '/cup_hough', 10)

        self.twist_msg = Twist()

        # ===== 기존 제어 상수 (원본 그대로) =====
        self.Kp = 4.5               # P-제어기 비례 상수 (조향 민감도)
        self.TARGET_DISTANCE = 0.25  # 벽과 유지하려는 목표 거리 (m)
        self.STOP_DISTANCE = 0.2     # 전방 장애물 정지 거리 (m)
        self.FORWARD_SPEED = 0.25    # 기본 전진 속도 (m/s)

    # ---------------- Orchestrator Gate ----------------
    def state_cb(self, msg: Int32):
        should_active = (msg.data == self.MY_STATE_ID)

        if should_active and not self.active:
            self.active = True
            self.done_published = False
            self.inactive_stop_sent = False
            self.hold_after_done = False
            self.get_logger().info(f"[CUP] Activated (state={msg.data})")

        elif (not should_active) and self.active:
            self.active = False
            self.send_stop_once()
            self.get_logger().info(f"[CUP] Deactivated (state={msg.data})")

        elif (not should_active) and (not self.inactive_stop_sent):
            self.send_stop_once()

    def send_stop_once(self):
        self.twist_msg.linear.x = 0.0
        self.twist_msg.angular.z = 0.0
        self.publisher_cmd.publish(self.twist_msg)
        self.inactive_stop_sent = True

    def publish_done_once(self):
        if not self.done_published:
            # 전환 매끄럽게: DONE 직전에 stop 1회
            self.send_stop_once()
            self.pub_done.publish(String(data=self.MY_MISSION_NAME))
            self.done_published = True
            self.get_logger().info(f"[CUP] DONE('{self.MY_MISSION_NAME}') published")

    # ---------------- LaserScan 주행 (원본 로직 유지) ----------------
    def scan_callback(self, msg: LaserScan):
        # [GATE] 비활성/완료후에는 침묵 혹은 정지 유지
        if not self.active:
            return
        if self.hold_after_done:
            self.twist_msg.linear.x = 0.0
            self.twist_msg.angular.z = 0.0
            self.publisher_cmd.publish(self.twist_msg)
            return

        # ====== 원본 로직 시작 ======
        ranges = np.array(msg.ranges)
        ranges[ranges < msg.range_min] = msg.range_max
        ranges[np.isinf(ranges)] = msg.range_max
        ranges[np.isnan(ranges)] = msg.range_max

        front_slice = np.concatenate((ranges[-15:], ranges[:15]))
        front_dist = np.nanmin(front_slice)

        # 오른쪽(대략 270°), 왼쪽(대략 90°) 슬라이스 — 원본 인덱스 유지
        right_slice = ranges[750:870]   # 270° 근처
        left_slice  = ranges[210:330]   # 90° 근처

        def farthest_under_1m(arr):
            valid = arr[(arr < 0.6) & np.isfinite(arr)]
            if valid.size > 0:
                return float(np.max(valid))
            else:
                return float(msg.range_max)

        left_dist  = farthest_under_1m(left_slice)
        right_dist = farthest_under_1m(right_slice)

        if front_dist < self.STOP_DISTANCE:
            self.twist_msg.linear.x = 0.0
            self.twist_msg.angular.z = 0.0
            self.get_logger().info(f"!!! STOPPING !!! Front distance: {front_dist:.2f}m")
        else:
            self.twist_msg.linear.x = self.FORWARD_SPEED
            error = 0.0

            if left_dist < 1.0 and right_dist < 1.0:
                error = left_dist - right_dist
            elif left_dist < 1.0:
                error = left_dist - self.TARGET_DISTANCE
            elif right_dist < 1.0:
                error = self.TARGET_DISTANCE - right_dist
            else:
                error = 0.0

            turn = self.Kp * error
            self.twist_msg.angular.z = turn

            self.get_logger().info(
                f"Dist (<1m max) L/R: {left_dist:.2f} / {right_dist:.2f} m | "
                f"Front(min): {front_dist:.2f} m | Error: {error:.3f} | Turn: {turn:.3f}"
            )

        self.publisher_cmd.publish(self.twist_msg)
        # ====== 원본 로직 끝 ======

    # ---------------- 카메라: 노란 좌/우 차선 동시 감지 → 종료 ----------------
    def image_callback(self, msg: Image):
        # [GATE]
        if not self.active:
            return
        if self.hold_after_done:
            # 완료 후에는 계속 정지(간섭 방지)
            self.twist_msg.linear.x = 0.0
            self.twist_msg.angular.z = 0.0
            self.publisher_cmd.publish(self.twist_msg)
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f"cv_bridge: {e}")
            return

        h, w, _ = frame.shape

        # 라인팔로워와 동일한 방식의 노란색 마스크 + ROI + 허프 + 좌/우 분류
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([35, 255, 255])
        yellow_mask  = cv2.inRange(hsv, lower_yellow, upper_yellow)

        top_y = int(h * 0.7)  #원래 0.55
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

        roi_mask = np.zeros_like(yellow_mask)
        cv2.fillPoly(roi_mask, roi_poly, 255)
        masked = cv2.bitwise_and(yellow_mask, roi_mask)

        # 디버그 마스크
        self.pub_mask.publish(self.bridge.cv2_to_imgmsg(masked, "mono8"))

        blurred = cv2.GaussianBlur(masked, (5,5), 0)
        edges   = cv2.Canny(blurred, 50, 150)
        lines   = cv2.HoughLinesP(edges, 1, np.pi/180,
                                  threshold=20, minLineLength=20, maxLineGap=40)

        vis_h = np.zeros_like(frame)
        have_left_yellow = False
        have_right_yellow = False
        if lines is not None:
            cx = w // 2
            for ln in lines:
                x1, y1, x2, y2 = ln[0]
                cv2.line(vis_h, (x1,y1), (x2,y2), (0,255,0), 2)
                dx = (x2 - x1)
                if dx == 0:
                    continue
                slope = (y2 - y1) / dx
                mid_x = (x1 + x2) // 2

                # 라인팔로워 분류 규칙과 동일(유사): 좌(음의 기울기 & 좌측), 우(양의 기울기 & 우측)
                if slope < -0.3 and mid_x < cx:
                    have_left_yellow = True
                elif slope > 0.3 and mid_x > cx:
                    have_right_yellow = True

        # 디버그 허프
        self.pub_hough.publish(self.bridge.cv2_to_imgmsg(vis_h, "bgr8"))

        # ===== 종료 조건: 노란 좌/우 동시 감지 → stop + DONE 원샷 + hold =====
        if have_left_yellow and have_right_yellow and (not self.done_published):
            self.get_logger().info("[CUP] Yellow lanes detected on both LEFT and RIGHT → DONE('cup')")
            self.publish_done_once()     # (stop 1회 포함)
            self.hold_after_done = True  # 이후 정지 유지
            return


def main(args=None):
    rclpy.init(args=args)
    node = CupFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.twist_msg.linear.x = 0.0
        node.twist_msg.angular.z = 0.0
        node.publisher_cmd.publish(node.twist_msg)
        print("Node stopped gracefully.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
