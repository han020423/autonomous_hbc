# -*- coding: utf-8 -*-
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Int32, String   # [ADD]
import numpy as np
import math
import time
from enum import Enum

class Phase(Enum):
    SCAN_DECIDE = 0
    FORWARD_1S = 1
    TURN_FWD_8S = 2
    STOPPED = 3

class IntersectionNavigator(Node):
    def __init__(self):
        super().__init__('intersection_navigator')

        # =========================
        # [ADD] 오케스트레이션 스니펫
        # =========================
        self.MY_STATE_ID = 8                 # TODO: 오케스트레이터의 교차로 미션 ID로 맞춰주세요
        self.MY_MISSION_NAME = "intersection"
        self.active = False
        self.inactive_stop_sent = False
        self.done_published = False

        self.sub_state = self.create_subscription(
            Int32, '/mission/state', self.state_cb, 10
        )
        self.pub_done = self.create_publisher(String, '/mission/done', 10)

        # --- ROS I/O (기존) ---
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, qos_profile=qos_profile_sensor_data
        )
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.twist = Twist()

        # --- FSM (기존) ---
        self.phase = Phase.SCAN_DECIDE
        self.phase_ts = time.time()

        # --- Params (기존) ---
        self.FORWARD_SPEED = 0.21   # 1초 직진 속도 & 회전 중 전진 속도
        self.TURN_SPEED = 0.9       # 회전 각속도 (좌 +, 우 -)
        self.FWD_1S_DURATION = 1.0
        self.TURN_FWD_DURATION = 8.0

        # --- Safety stop (TURN_FWD_8S 에서만 적용, 기존) ---
        self.STOP_DISTANCE = 0.21
        self.SAFETY_DEBOUNCE = 3
        self._safety_hits = 0

        # --- Latest scan cache (기존) ---
        self._last_left = None
        self._last_right = None
        self._last_front = None
        self._turn_dir = 0.0   # +1: left, -1: right

        self.get_logger().info("IntersectionNavigator started: SCAN_DECIDE → FORWARD_1S → TURN_FWD_8S → STOPPED")

    # =========================
    # [ADD] 오케스트레이션 핸들러
    # =========================
    def state_cb(self, msg: Int32):
        should_active = (msg.data == self.MY_STATE_ID)

        if should_active and not self.active:
            self.active = True
            self.done_published = False
            self.inactive_stop_sent = False
            self.get_logger().info(f"[{self.MY_MISSION_NAME}] Activated (state={msg.data})")

        elif (not should_active) and self.active:
            self.active = False
            self.send_stop_once()
            self.get_logger().info(f"[{self.MY_MISSION_NAME}] Deactivated (state={msg.data})")

        elif (not should_active) and (not self.inactive_stop_sent):
            self.send_stop_once()

    def send_stop_once(self):
        self.twist.linear.x = 0.0
        self.twist.angular.z = 0.0
        self.cmd_pub.publish(self.twist)
        self.inactive_stop_sent = True

    def publish_done_once(self):
        if not self.done_published:
            # 전환을 매끄럽게: done 직전에 정지 1회
            self.send_stop_once()
            self.pub_done.publish(String(data=self.MY_MISSION_NAME))
            self.done_published = True
            self.get_logger().info(f"[{self.MY_MISSION_NAME}] DONE published")

    # ----------------- Lidar measure (기존 로직 그대로) -----------------
    def _measure(self, msg):
        ranges = np.array(msg.ranges)
        # 데드존/inf/nan 처리 (네 로직 그대로)
        ranges[ranges < msg.range_min] = msg.range_max
        ranges[np.isinf(ranges)] = msg.range_max
        ranges[np.isnan(ranges)] = msg.range_max

        # 전방 (0도)
        front_slice = np.concatenate((ranges[-15:], ranges[:15]))
        front_dist = np.nanmin(front_slice)

        # 우측 (285도 ±5도) 840:870  ← 주석은 참고용, 실제 인덱스는 장치 별도
        right_slice = ranges[945:1077]
        right_dist = np.nanmin(right_slice)

        # 좌측 (60도 ±5도) 165:195  ← 주석은 참고용, 실제 인덱스는 장치 별도
        left_slice = ranges[0:135]
        left_dist = np.nanmin(left_slice)

        return left_dist, front_dist, right_dist

    # ----------------- Phase helpers (기존) -----------------
    def _enter_phase(self, new_phase: Phase):
        self.phase = new_phase
        self.phase_ts = time.time()
        self.get_logger().info(f"[PHASE] -> {new_phase.name}")

        # [ADD] 완료 원샷 훅: STOPPED 진입 시 DONE 1회 퍼블리시
        if new_phase == Phase.STOPPED:
            self.publish_done_once()

    def _elapsed(self):
        return time.time() - self.phase_ts

    def _publish_stop(self):
        self.twist.linear.x = 0.0
        self.twist.angular.z = 0.0
        self.cmd_pub.publish(self.twist)

    # ----------------- Main callback (기존 FSM, 게이트만 추가) -----------------
    def scan_callback(self, msg: LaserScan):
        # [ADD] 오케스트레이션 게이트: 비활성 시 완전 침묵 (단, 비활성 진입 시 stop 1회는 state_cb에서 보장됨)
        if not self.active:
            return
        # 완료 후에도 더 이상의 간섭 방지
        if self.done_published:
            return

        # 1) 측정 (그대로)
        left_dist, front_dist, right_dist = self._measure(msg)
        self._last_left, self._last_front, self._last_right = left_dist, front_dist, right_dist

        # 2) FSM (그대로)
        if self.phase == Phase.SCAN_DECIDE:
            # 더 먼 쪽으로 회전 방향 결정
            if left_dist > right_dist:
                self._turn_dir = +1.0   # 좌회전
                turn_txt = "LEFT"
            else:
                self._turn_dir = -1.0   # 우회전
                turn_txt = "RIGHT"

            self.get_logger().info(
                f"[DECIDE] L/F/R = {left_dist:.2f}/{front_dist:.2f}/{right_dist:.2f} m → Turn {turn_txt}"
            )
            self._enter_phase(Phase.FORWARD_1S)

            # 바로 1초 직진 시작
            self.twist.linear.x = self.FORWARD_SPEED
            self.twist.angular.z = 0.0
            self.cmd_pub.publish(self.twist)
            return

        if self.phase == Phase.FORWARD_1S:
            # 1초 직진 유지
            if self._elapsed() >= self.FWD_1S_DURATION:
                self._enter_phase(Phase.TURN_FWD_8S)
            else:
                self.twist.linear.x = self.FORWARD_SPEED
                self.twist.angular.z = 0.0
                self.cmd_pub.publish(self.twist)
                return

        if self.phase == Phase.TURN_FWD_8S:
            # 안전정지 (전방 너무 가까울 때만, 디바운스)
            if front_dist < self.STOP_DISTANCE:
                self._safety_hits += 1
            else:
                self._safety_hits = 0

            if self._safety_hits >= self.SAFETY_DEBOUNCE:
                self.get_logger().warn(f"[SAFETY STOP] Front={front_dist:.2f}m < {self.STOP_DISTANCE:.2f}m")
                self._enter_phase(Phase.STOPPED)
                self._publish_stop()
                return

            # 8초간 전진 + 회전
            if self._elapsed() < self.TURN_FWD_DURATION:
                self.twist.linear.x = self.FORWARD_SPEED
                self.twist.angular.z = self.TURN_SPEED * self._turn_dir
                self.cmd_pub.publish(self.twist)
                return
            else:
                self._enter_phase(Phase.STOPPED)
                self._publish_stop()
                return

        if self.phase == Phase.STOPPED:
            self._publish_stop()
            return

def main(args=None):
    rclpy.init(args=args)
    node = IntersectionNavigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("KeyboardInterrupt → STOP")
    finally:
        # 정지 명령 후 종료
        node.twist.linear.x = 0.0
        node.twist.angular.z = 0.0
        node.cmd_pub.publish(node.twist)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
