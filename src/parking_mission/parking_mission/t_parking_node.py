# -*- coding: utf-8 -*-
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from std_msgs.msg import Int32, String
from cv_bridge import CvBridge
from enum import Enum
import cv2
import numpy as np
import time

# ====== 미션 단계 (요구 시퀀스 반영) ======
class MissionStage(Enum):
    RIGHT_PRE = 0    # (1) 흰선 나올 때까지 오른쪽 차선 주행 → 정지1초
    BOTH_PRE  = 1    # (2) 흰선 나올 때까지 양쪽 차선 주행 → 정지1초
    PARKING   = 2    # (3) T-자 주차 로직 수행
    LEFT_TURN = 3    # (4) 왼쪽으로 8초간 직진 회전
    BOTH_POST = 4    # (5) 흰선 나올 때까지 양쪽 차선 주행 → 정지1초
    RIGHT_POST= 5    # (6) 흰선 나올 때까지 오른쪽 차선 주행 → 프로그램 종료
    DONE      = 6

class ParkingState(Enum):
    IDLE = 0
    DRIVING_PAST = 1
    REVERSING_TURN_1 = 2
    STRAIGHTENING = 3
    REVERSING_TURN_2 = 4
    FINAL_REVERSE = 5
    FINISHED = 6

class T3MissionNode(Node):
    def __init__(self):
        super().__init__('t3_mission_node')

        # ===== 오케스트레이션 게이트 & DONE =====
        self.MY_STATE_ID = 5                 # 오케스트레이터의 주차 미션 ID로 맞춰주세요
        self.MY_MISSION_NAME = "t_parking"   # /mission/done 에 보낼 이름
        self.active = False
        self.inactive_stop_sent = False
        self.done_published = False

        self.sub_state = self.create_subscription(Int32, '/mission/state', self.state_cb, 10)
        self.pub_done  = self.create_publisher(String, '/mission/done', 10)

        # ===== Pub/Sub =====
        self.img_sub = self.create_subscription(Image, '/image_raw', self.image_cb, 10)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_lane = self.create_publisher(Image, '/lane_image', 10)
        self.pub_mask = self.create_publisher(Image, '/lane_mask', 10)
        self.pub_hough = self.create_publisher(Image, '/hough_lines', 10)

        self.bridge = CvBridge()
        self.twist  = Twist()

        # ===== 파라미터 =====
        self.Kp = 0.006
        self.v_cruise = 0.20
        self.v_slow   = 0.20
        self.lane_width_px = None  # EMA

        # ===== 시퀀스 단계/시간 =====
        self.stage = MissionStage.RIGHT_PRE
        self.stop_hold_until = 0.0      # now < stop_hold_until 이면 0,0 유지 (정지 1초)
        self.white_block_until = 0.0    # 정지 해제 후 1초간 흰선 감지 비활성화
        self.stage_ts = time.time()

        # ===== 주차 FSM ===== (네 값 유지)
        self.parking_state = ParkingState.IDLE
        self.parking_state_ts = 0.0

        self.DRIVE_PAST_DURATION = 1.0
        self.TURN_1_DURATION = 8.0
        self.STRAIGHTEN_DURATION = 0.0
        self.TURN_2_DURATION = 0.0
        self.FINAL_REVERSE_DURATION = 3.0

        self.FORWARD_SPEED = 0.21
        self.REVERSE_SPEED = -0.21
        self.TURN_ANGULAR_SPEED = -0.9  # 우측 턴(음수)

        # LEFT_TURN 단계 파라미터 (8초간 전진 좌회전)
        self.LEFT_TURN_DURATION = 8.0
        self.LEFT_TURN_LINEAR   = 0.21
        self.LEFT_TURN_ANGULAR  = +0.9
        self.left_turn_ts = 0.0

        # 주차는 주기적으로 동작
        self.parking_timer = self.create_timer(0.1, self.parking_tick)

        self.get_logger().info("T3 mission: RIGHT_PRE → BOTH_PRE → PARKING → LEFT_TURN(8s) → BOTH_POST → RIGHT_POST → DONE")

    # ===================== 오케스트레이션 게이트 =====================
    def state_cb(self, msg: Int32):
        should_active = (msg.data == self.MY_STATE_ID)
        if should_active and not self.active:
            self.active = True
            self.done_published = False
            self.inactive_stop_sent = False
            self.get_logger().info(f"[{self.MY_MISSION_NAME}] Activated (state={msg.data})")

            # 미션 진입 시 내부 상태 리셋
            self.stage = MissionStage.RIGHT_PRE
            self.stage_ts = time.time()
            self.stop_hold_until = 0.0
            self.white_block_until = 0.0
            self.parking_state = ParkingState.IDLE
            self.parking_state_ts = 0.0

        elif (not should_active) and self.active:
            self.active = False
            self.send_stop_once()
            self.get_logger().info(f"[{self.MY_MISSION_NAME}] Deactivated (state={msg.data})")

        elif (not should_active) and (not self.inactive_stop_sent):
            self.send_stop_once()

    def send_stop_once(self):
        self.twist.linear.x = 0.0
        self.twist.angular.z = 0.0
        self.pub_cmd.publish(self.twist)
        self.inactive_stop_sent = True

    def publish_done_once(self):
        if not self.done_published:
            self.send_stop_once()  # 전환 매끄럽게
            self.pub_done.publish(String(data=self.MY_MISSION_NAME))
            self.done_published = True
            self.get_logger().info(f"[{self.MY_MISSION_NAME}] DONE published")

    # ===================== 유틸: 라인 피팅 =====================
    def fit_line(self, points, y_top, y_bottom):
        if len(points) < 2:
            return None
        np_points = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
        vx, vy, x0, y0 = cv2.fitLine(np_points, cv2.DIST_L1, 0, 0.01, 0.01).flatten()
        if abs(vy) < 1e-9:
            return None
        t_b = (y_bottom - y0) / vy
        x_b = x0 + t_b * vx
        t_t = (y_top - y0) / vy
        x_t = x0 + t_t * vx
        if not (np.isfinite(x_b) and np.isfinite(x_t)):
            return None
        return (int(x_b), int(y_bottom), int(x_t), int(y_top))

    # ===================== 유틸: 흰 수평선 감지 =====================
    def detect_white_finishline(self, white_mask, roi_poly, h, w, top_y, bottom_y,
                                band_ratio=0.30, dy_thresh=2, min_len=50, min_count=300):
        roi_mask = np.zeros_like(white_mask)
        cv2.fillPoly(roi_mask, roi_poly, 255)
        w_roi = cv2.bitwise_and(white_mask, roi_mask)

        band_top = int(top_y + (bottom_y - top_y) * (1.0 - band_ratio))
        band_mask = np.zeros_like(w_roi)
        cv2.rectangle(band_mask, (0, band_top), (w, bottom_y), 255, -1)
        w_band = cv2.bitwise_and(w_roi, band_mask)

        # 중앙 60% 사용
        x_left, x_right = int(w * 0.20), int(w * 0.80)
        c_mask = np.zeros_like(w_band)
        cv2.rectangle(c_mask, (x_left, 0), (x_right, h), 255, -1)
        w_band_center = cv2.bitwise_and(w_band, c_mask)

        if cv2.countNonZero(w_band_center) < min_count:
            return False

        edges = cv2.Canny(w_band_center, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180,
                                threshold=20, minLineLength=min_len, maxLineGap=20)
        if lines is None:
            return False

        for (x1, y1, x2, y2) in lines[:, 0, :]:
            if abs(y2 - y1) <= dy_thresh and y1 >= band_top and y2 >= band_top:
                return True
        return False

    # ===================== 메인 이미지 콜백 =====================
    def image_cb(self, msg: Image):
        # 오케스트레이션 게이트
        if not self.active:
            return

        now = time.time()

        # 정지 유지(1초)
        if now < self.stop_hold_until:
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0
            self.pub_cmd.publish(self.twist)
            return

        # LEFT_TURN 단계는 카메라 대신 고정 명령
        if self.stage == MissionStage.LEFT_TURN:
            if self.left_turn_ts == 0.0:
                self.left_turn_ts = now
                self.get_logger().info("[LEFT_TURN] Start 8s forward-left turn")
            elapsed = now - self.left_turn_ts
            if elapsed < self.LEFT_TURN_DURATION:
                self.twist.linear.x = self.LEFT_TURN_LINEAR
                self.twist.angular.z = self.LEFT_TURN_ANGULAR
                self.pub_cmd.publish(self.twist)
                return
            else:
                # 8초 끝 → BOTH_POST 로 전환, 정지 없이 바로 주행
                self.stage = MissionStage.BOTH_POST
                self.stage_ts = now
                self.left_turn_ts = 0.0
                # 감지 비활성 1초 (주행 재개 후 바로 재감지 방지)
                self.white_block_until = now + 1.0
                self.get_logger().info("[LEFT_TURN] Done → BOTH_POST")
                # 계속 아래 주행 로직 수행

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f"cv_bridge error: {e}")
            return

        h, w, _ = frame.shape

        # 색상 마스크
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_yellow, upper_yellow = np.array([20,100,100]), np.array([35,255,255])
        lower_white,  upper_white  = np.array([0,0,200]),   np.array([180,25,255])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        white_mask  = cv2.inRange(hsv, lower_white,  upper_white)

        # ROI (단계별 top_y)
        top_y = int(h * (0.70 if self.stage in (MissionStage.RIGHT_PRE, MissionStage.RIGHT_POST) else 0.55))
        bottom_y = h
        top_x_left  = int(w//2 - w*0.30)
        top_x_right = int(w//2 + w*0.30)
        roi_poly = np.array([[(0, bottom_y), (top_x_left, top_y),
                              (top_x_right, top_y), (w, bottom_y)]], dtype=np.int32)

        # 디버그용 마스크 (차선용: 노랑/하양 OR)
        mask_for_lane = cv2.bitwise_or(yellow_mask, white_mask)
        roi_mask = np.zeros_like(mask_for_lane)
        cv2.fillPoly(roi_mask, roi_poly, 255)
        masked = cv2.bitwise_and(mask_for_lane, roi_mask)
        self.pub_mask.publish(self.bridge.cv2_to_imgmsg(masked, "mono8"))

        # ===== 단계별 흰선 감지 → 정지/전이 =====
        white_enabled = (now >= self.white_block_until)

        if white_enabled:
            if self.stage == MissionStage.RIGHT_PRE:
                # 흰선 나오면 1초 정지 → BOTH_PRE
                if self.detect_white_finishline(white_mask, roi_poly, h, w, top_y, bottom_y):
                    self.get_logger().info("[RIGHT_PRE] White line → stop 1s then BOTH_PRE")
                    self.stop_hold_until = now + 1.0
                    self.stage = MissionStage.BOTH_PRE
                    # 재주행 후 1초동안 감지 끔
                    self.white_block_until = self.stop_hold_until + 1.0
                    return

            elif self.stage == MissionStage.BOTH_PRE:
                # 흰선 나오면 1초 정지 → PARKING
                if self.detect_white_finishline(white_mask, roi_poly, h, w, top_y, bottom_y):
                    self.get_logger().info("[BOTH_PRE] White line → stop 1s then PARKING")
                    self.stop_hold_until = now + 1.0
                    # 감지 OFF 1초 (정지 해제 후)
                    self.white_block_until = self.stop_hold_until + 1.0
                    # 주차 진입
                    self.stage = MissionStage.PARKING
                    self.start_parking()
                    return

            elif self.stage == MissionStage.BOTH_POST:
                # 흰선 나오면 1초 정지 → RIGHT_POST
                if self.detect_white_finishline(white_mask, roi_poly, h, w, top_y, bottom_y):
                    self.get_logger().info("[BOTH_POST] White line → stop 1s then RIGHT_POST")
                    self.stop_hold_until = now + 1.0
                    self.stage = MissionStage.RIGHT_POST
                    self.white_block_until = self.stop_hold_until + 1.0
                    return

            elif self.stage == MissionStage.RIGHT_POST:
                # 흰선 나오면 프로그램 종료(DONE)
                if self.detect_white_finishline(white_mask, roi_poly, h, w, top_y, bottom_y):
                    self.get_logger().info("[RIGHT_POST] White line → DONE")
                    self.publish_done_once()
                    self.stage = MissionStage.DONE
                    return

        # ===== 3) 에지 + 허프 (차선 포인트 모으기) =====
        blurred = cv2.GaussianBlur(masked, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, minLineLength=20, maxLineGap=40)

        vis = frame.copy()
        vis_h = np.zeros_like(frame)
        left_pts, right_pts = [], []
        if lines is not None:
            cx = w // 2
            for ln in lines:
                x1, y1, x2, y2 = ln[0]
                cv2.line(vis_h, (x1, y1), (x2, y2), (0, 255, 0), 2)
                dx, dy = (x2 - x1), (y2 - y1)
                if abs(dy) < 10:  # 수평 노이즈 제거
                    continue
                mid_x = (x1 + x2) // 2
                if mid_x < cx:
                    left_pts += [(x1, y1), (x2, y2)]
                else:
                    right_pts += [(x1, y1), (x2, y2)]

        left_line  = self.fit_line(left_pts,  top_y, bottom_y)
        right_line = self.fit_line(right_pts, top_y, bottom_y)

        # ===== 차선 중심 계산 =====
        lane_center = w // 2
        if self.stage in (MissionStage.RIGHT_PRE, MissionStage.RIGHT_POST):
            # 오른쪽 라인 우선
            if right_line is not None:
                rx_t = right_line[2]
                off  = int(self.lane_width_px/2) if self.lane_width_px is not None else int(w * 0.18)
                lane_center = rx_t - off
                cv2.line(vis, (right_line[0], right_line[1]), (right_line[2], right_line[3]), (0,255,0),3)
            elif left_line is not None:
                lx_t = left_line[2]
                off  = int(self.lane_width_px/2) if self.lane_width_px is not None else int(w * 0.18)
                lane_center = lx_t + off
                cv2.line(vis, (left_line[0], left_line[1]), (left_line[2], left_line[3]), (0,255,0),3)
        else:
            # 양쪽 라인
            if left_line is not None and right_line is not None:
                lx_t, rx_t = left_line[2], right_line[2]
                lane_center = (lx_t + rx_t) // 2
                cur_width = abs(rx_t - lx_t)
                if cur_width > 10:
                    self.lane_width_px = cur_width if self.lane_width_px is None else 0.9*self.lane_width_px + 0.1*cur_width
                cv2.line(vis, (left_line[0],left_line[1]),(left_line[2],left_line[3]),(0,255,0),3)
                cv2.line(vis, (right_line[0],right_line[1]),(right_line[2],right_line[3]),(0,255,0),3)
            elif left_line is not None:
                lx_t = left_line[2]
                off  = int(self.lane_width_px/2) if self.lane_width_px is not None else int(w * 0.16)
                lane_center = lx_t + off
                cv2.line(vis, (left_line[0], left_line[1]), (left_line[2], left_line[3]), (0,255,0),3)
            elif right_line is not None:
                rx_t = right_line[2]
                off  = int(self.lane_width_px/2) if self.lane_width_px is not None else int(w * 0.16)
                lane_center = rx_t - off
                cv2.line(vis, (right_line[0], right_line[1]), (right_line[2], right_line[3]), (0,255,0),3)

        # 시각화
        cv2.polylines(vis, [roi_poly], True, (255,255,0), 2)
        cv2.line(vis, (lane_center, top_y), (lane_center, bottom_y), (0,0,255), 2)
        cv2.line(vis, (w//2, top_y), (w//2, bottom_y), (255,0,0), 2)

        # P 제어
        err = lane_center - (w // 2 - 20)
        self.twist.angular.z = -float(err) * self.Kp
        if (left_line is not None) or (right_line is not None):
            self.twist.linear.x = self.v_cruise if self.stage in (MissionStage.BOTH_PRE, MissionStage.BOTH_POST) else self.v_slow
        else:
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0

        self.pub_cmd.publish(self.twist)
        self.pub_lane.publish(self.bridge.cv2_to_imgmsg(vis, "bgr8"))
        self.pub_hough.publish(self.bridge.cv2_to_imgmsg(vis_h, "bgr8"))

    # ===================== 주차 FSM =====================
    def start_parking(self):
        self.parking_state = ParkingState.DRIVING_PAST
        self.parking_state_ts = time.time()
        self.get_logger().info("Starting T-Parking maneuver!")

    def change_parking_state(self, new_state: ParkingState):
        self.parking_state = new_state
        self.parking_state_ts = time.time()
        self.get_logger().info(f"[PARK] -> {new_state.name}")

    def parking_tick(self):
        # 오케스트레이션 게이트
        if not self.active:
            return

        now = time.time()

        # 정지 유지(1초)
        if now < self.stop_hold_until:
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0
            self.pub_cmd.publish(self.twist)
            return

        # 주차 단계에서만 동작
        if self.stage != MissionStage.PARKING:
            return

        # FINISHED → LEFT_TURN 전환
        if self.parking_state == ParkingState.FINISHED:
            if self.left_turn_ts == 0.0:
                # LEFT_TURN으로 전환
                self.stage = MissionStage.LEFT_TURN
                self.left_turn_ts = 0.0   # image_cb에서 now로 세팅
                self.get_logger().info("[PARK] Finished → LEFT_TURN(8s)")
            # 주차 FSM 종료 상태에선 정지
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0
            self.pub_cmd.publish(self.twist)
            return

        # ===== (기존) 주차 전개 로직 =====
        elapsed = time.time() - self.parking_state_ts

        if self.parking_state == ParkingState.IDLE:
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0

        elif self.parking_state == ParkingState.DRIVING_PAST:
            self.twist.linear.x = self.FORWARD_SPEED
            self.twist.angular.z = 0.0
            if elapsed > self.DRIVE_PAST_DURATION:
                self.change_parking_state(ParkingState.REVERSING_TURN_1)

        elif self.parking_state == ParkingState.REVERSING_TURN_1:
            self.twist.linear.x = self.REVERSE_SPEED
            self.twist.angular.z = self.TURN_ANGULAR_SPEED  # 오른쪽 턴
            if elapsed > self.TURN_1_DURATION:
                self.change_parking_state(ParkingState.FINAL_REVERSE)

        elif self.parking_state == ParkingState.FINAL_REVERSE:
            self.twist.linear.x = self.REVERSE_SPEED
            self.twist.angular.z = 0.0
            if elapsed > self.FINAL_REVERSE_DURATION:
                self.change_parking_state(ParkingState.FINISHED)
                self.get_logger().info("T-Parking maneuver finished!")

        else:
            pass

        self.pub_cmd.publish(self.twist)

def main(args=None):
    rclpy.init(args=args)
    node = T3MissionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
