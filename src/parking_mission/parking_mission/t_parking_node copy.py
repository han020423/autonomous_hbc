# -*- coding: utf-8 -*-
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from enum import Enum
import cv2
import numpy as np
import time

class MissionStage(Enum):
    RIGHT_ONLY = 0   # 시작 7초: 오른쪽 차선만 보고 주행(로타리 로직)
    BOTH_LANES = 1   # 이후: 양쪽 차선 주행(LaneDetector 로직)
    PARKING   = 2    # T-자 주차 상태머신

class ParkingState(Enum):
    IDLE = 0
    DRIVING_PAST = 1
    REVERSING_TURN_1 = 2
    STRAIGHTENING = 3
    REVERSING_TURN_2 = 4
    FINAL_REVERSE = 5
    FINISHED = 6

# === ADDED: 주차 이후 후처리 상태 정의
class PostParkingStage(Enum):
    IDLE = 0
    WAIT_3S = 1
    FORWARD_3S = 2  
    LEFT_TURN_4S = 3
    DONE = 4

class T3MissionNode(Node):
    def __init__(self):
        super().__init__('t3_mission_node')

        # Pub/Sub
        self.img_sub = self.create_subscription(Image, '/image_raw', self.image_cb, 10)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_lane = self.create_publisher(Image, '/lane_image', 10)
        self.pub_mask = self.create_publisher(Image, '/lane_mask', 10)
        self.pub_hough = self.create_publisher(Image, '/hough_lines', 10)

        self.bridge = CvBridge()
        self.twist = Twist()

        # ===== 공통 파라미터 =====
        self.Kp = 0.006
        self.v_cruise = 0.20
        self.v_slow = 0.20
        self.lane_width_px = None

        # ===== 미션 단계 관리 =====
        self.stage = MissionStage.RIGHT_ONLY
        self.stage_start_ts = time.time()
        self.RIGHT_ONLY_DURATION = 17.0  # 처음 7초

        # ===== 수평 노란 정지선 감지 파라미터 =====
        self.STOP_BAND_RATIO = 0.5
        self.STOP_DY_THRESH = 2
        self.STOP_MIN_LEN = 50
        self.STOP_YELLOW_MINCOUNT = 300

        # ===== T-Parking 상태머신 =====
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

        # === ADDED: 주차 이후 후처리 FSM 파라미터/상태
        self.post_stage = PostParkingStage.IDLE
        self.post_stage_ts = 0.0
        self.POST_WAIT_DURATION = 2.0       # 3초 정지
        self.POST_LEFT_TURN_DURATION = 8.0  # 4초 좌회전
        self.POST_TURN_LINEAR = 0.21         # 제자리 좌회전 (원하면 0.12 등으로 전진 회전 가능)
        self.POST_TURN_ANGULAR = +0.9       # 좌회전(양수)
        self.POST_FORWARD_DURATION = 3.0   # ← ADDED (3초 전진)
        self.POST_FORWARD_LINEAR = 0.21    # ← ADDED (전진 속도, 필요시 조정)

        # === ADDED: 주차 완료 여부 & 주차 이후 수평선 정지 래치
        self.has_completed_parking = False
        self.post_stop_latched = False

        self.right_only_locked = False

        # 주차 시에는 이미지 없이도 주기적으로 동작하도록 타이머 사용
        self.parking_timer = self.create_timer(0.1, self.parking_tick)

        self.get_logger().info("T3 mission node started: 7s RIGHT_ONLY → BOTH_LANES → stopline→ T-Parking")

    # ===================== Lane helpers =====================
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

    # ===================== Stop line (yellow, horizontal, bottom band) =====================
    def detect_stopline(self, yellow_mask, roi_poly, h, w, top_y, bottom_y):
        roi_mask = np.zeros_like(yellow_mask)
        cv2.fillPoly(roi_mask, roi_poly, 255)
        y_roi = cv2.bitwise_and(yellow_mask, roi_mask)

        band_top = int(top_y + (bottom_y - top_y) * (1.0 - self.STOP_BAND_RATIO))
        band_mask = np.zeros_like(y_roi)
        cv2.rectangle(band_mask, (0, band_top), (w, bottom_y), 255, -1)
        y_band = cv2.bitwise_and(y_roi, band_mask)

        # 중앙 60% (x: 30% ~ 70%)
        x_left  = int(w * 0.30)
        x_right = int(w * 0.70)
        center_mask = np.zeros_like(y_band)
        cv2.rectangle(center_mask, (x_left, 0), (x_right, h), 255, -1)
        y_band_center = cv2.bitwise_and(y_band, center_mask)

        if cv2.countNonZero(y_band_center) < self.STOP_YELLOW_MINCOUNT:
            return False

        edges = cv2.Canny(y_band_center, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180,
                                threshold=20, minLineLength=self.STOP_MIN_LEN, maxLineGap=20)
        if lines is None:
            return False

        for ln in lines:
            x1, y1, x2, y2 = ln[0]
            dy = abs(y2 - y1)
            if dy <= self.STOP_DY_THRESH and y1 >= band_top and y2 >= band_top:
                return True
        return False

    # ===================== Image callback =====================
    def image_cb(self, msg: Image):
        # PARKING 단계면 카메라 기반 제어는 중지(주차/후처리 타이머가 제어)
        if self.stage == MissionStage.PARKING:
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f"cv_bridge error: {e}")
            return

        h, w, _ = frame.shape

        # 1) 색상 마스크
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_yellow, upper_yellow = np.array([20,100,100]), np.array([35,255,255])
        lower_white,  upper_white  = np.array([0,0,200]),   np.array([180,25,255])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        white_mask  = cv2.inRange(hsv, lower_white, upper_white)
        mask = yellow_mask

        # ROI (스테이지별 top_y 다르게)
        if self.stage == MissionStage.RIGHT_ONLY:
            top_y = int(h * 0.70)
        else:
            top_y = int(h * 0.55)
        bottom_y = h

        # 2) ROI (사다리꼴)
        top_x_left  = int(w//2 - w*0.30)
        top_x_right = int(w//2 + w*0.30)
        bottom_x_left, bottom_x_right = 0, w
        roi_poly = np.array([[(bottom_x_left, bottom_y), (top_x_left, top_y),
                              (top_x_right, top_y), (bottom_x_right, bottom_y)]], dtype=np.int32)
        roi_mask = np.zeros_like(mask)
        cv2.fillPoly(roi_mask, roi_poly, 255)
        masked = cv2.bitwise_and(mask, roi_mask)

        # 디버그 마스크 발행
        self.pub_mask.publish(self.bridge.cv2_to_imgmsg(masked, "mono8"))

        # 3) 에지 + 허프로 좌/우 포인트 모으기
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
                if abs(dy) < 10:  # 수평 노이즈 강화 제거
                    continue
                mid_x = (x1+x2)//2
                if mid_x < cx:
                    left_pts += [(x1,y1),(x2,y2)]
                else:
                    right_pts += [(x1,y1),(x2,y2)]

        left_line  = self.fit_line(left_pts,  top_y, bottom_y)
        right_line = self.fit_line(right_pts, top_y, bottom_y)

        # ====== 단계 전환(7초) ======
        if (self.stage == MissionStage.RIGHT_ONLY 
            and (time.time() - self.stage_start_ts) >= self.RIGHT_ONLY_DURATION
            and not self.right_only_locked):   # ← ADDED
            self.stage = MissionStage.BOTH_LANES
            self.get_logger().info("[STAGE] RIGHT_ONLY finished → BOTH_LANES")

        # ====== 정지선 감지 (양쪽 차선 주행에서만) ======
        if self.stage == MissionStage.BOTH_LANES:
            stop_seen = self.detect_stopline(yellow_mask, roi_poly, h, w, top_y, bottom_y)

            # (A) 주차 이전: 감지되면 즉시 주차로 진입
            if (not self.has_completed_parking) and stop_seen:
                self.twist.linear.x = 0.0
                self.twist.angular.z = 0.0
                self.pub_cmd.publish(self.twist)
                self.stage = MissionStage.PARKING
                self.start_parking()
                self.get_logger().info("[STOPLINE→PARK] Yellow horizontal line detected → ENTER PARKING")
                return

            # (B) 주차 이후: 감지되면 '정지'만 (주차 FSM으로는 안 감)
            if self.has_completed_parking and stop_seen:
                if not self.post_stop_latched:
                    self.get_logger().info("[STOPLINE AFTER PARK] Yellow line detected → STOP")
                    self.post_stop_latched = True
                self.twist.linear.x = 0.0
                self.twist.angular.z = 0.0
                self.pub_cmd.publish(self.twist)
                return
            else:
                # 수평선이 사라지면 래치 해제 (다시 보이면 또 멈추도록)
                if self.has_completed_parking and self.post_stop_latched and (not stop_seen):
                    self.post_stop_latched = False

        # ====== 차선 중심 계산 ======
        lane_center = w // 2
        if self.stage == MissionStage.RIGHT_ONLY:
            if right_line is not None:
                rx_t = right_line[2]
                off  = int(self.lane_width_px/2) if self.lane_width_px is not None else int(w*0.18)
                lane_center = rx_t - off
                cv2.line(vis, (right_line[0], right_line[1]), (right_line[2], right_line[3]), (0,255,0),3)
            elif left_line is not None:
                lx_t = left_line[2]
                off  = int(self.lane_width_px/2) if self.lane_width_px is not None else int(w*0.18)
                lane_center = lx_t + off
                cv2.line(vis, (left_line[0], left_line[1]), (left_line[2], left_line[3]), (0,255,0),3)
        else:
            if left_line is not None and right_line is not None:
                lx_t, rx_t = left_line[2], right_line[2]
                lane_center = (lx_t + rx_t)//2
                cur_width = abs(rx_t - lx_t)
                if cur_width > 10:
                    self.lane_width_px = cur_width if self.lane_width_px is None else 0.9*self.lane_width_px + 0.1*cur_width
                cv2.line(vis, (left_line[0],left_line[1]),(left_line[2],left_line[3]),(0,255,0),3)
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

        # P제어
        err = lane_center - (w//2 - 20)
        self.twist.angular.z = -float(err) * self.Kp
        if left_line is not None or right_line is not None:
            self.twist.linear.x = self.v_cruise if self.stage == MissionStage.BOTH_LANES else self.v_slow
        else:
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0

        self.pub_cmd.publish(self.twist)
        self.pub_lane.publish(self.bridge.cv2_to_imgmsg(vis, "bgr8"))
        self.pub_hough.publish(self.bridge.cv2_to_imgmsg(vis_h, "bgr8"))

    # ===================== Parking (네 코드 이식 + 후처리 FSM) =====================
    def start_parking(self):
        self.parking_state = ParkingState.DRIVING_PAST
        self.parking_state_ts = time.time()
        self.get_logger().info("Starting T-Parking maneuver!")

    def change_parking_state(self, new_state: ParkingState):
        self.parking_state = new_state
        self.parking_state_ts = time.time()
        self.get_logger().info(f"[PARK] -> {new_state.name}")

    def parking_tick(self):
        if self.stage != MissionStage.PARKING:
            return

        # === ADDED: 주차 완료 이후 후처리 FSM 처리 (WAIT_3S → LEFT_TURN_4S → BOTH_LANES 전환)
        if self.parking_state == ParkingState.FINISHED:
            now = time.time()
            # 초기 진입 시 WAIT_3S로 전환
            if self.post_stage == PostParkingStage.IDLE:
                self.post_stage = PostParkingStage.WAIT_3S
                self.post_stage_ts = now
                self.get_logger().info("[POST] Enter WAIT_3S (3s stop)")
                # 정지 유지
                self.twist.linear.x = 0.0
                self.twist.angular.z = 0.0
                self.pub_cmd.publish(self.twist)
                return

            # 3초 정지
            if self.post_stage == PostParkingStage.WAIT_3S:
                self.twist.linear.x = 0.0
                self.twist.angular.z = 0.0
                if (now - self.post_stage_ts) >= self.POST_WAIT_DURATION:
                    self.post_stage = PostParkingStage.FORWARD_3S   
                    self.post_stage_ts = now
                    self.get_logger().info("[POST] Enter FORWARD_3S (3s forward)")
                self.pub_cmd.publish(self.twist)
                return

            # === : 3초 전진 단계
            if self.post_stage == PostParkingStage.FORWARD_3S:    
                self.twist.linear.x = self.POST_FORWARD_LINEAR     
                self.twist.angular.z = 0.0                          
                if (now - self.post_stage_ts) >= self.POST_FORWARD_DURATION:  
                    self.post_stage = PostParkingStage.LEFT_TURN_4S 
                    self.post_stage_ts = now                        
                    self.get_logger().info("[POST] Enter LEFT_TURN_4S (4s left turn)") 
                self.pub_cmd.publish(self.twist)                  
                return        

            # 4초 좌회전(제자리)
            if self.post_stage == PostParkingStage.LEFT_TURN_4S:
                self.twist.linear.x = self.POST_TURN_LINEAR
                self.twist.angular.z = self.POST_TURN_ANGULAR
                if (now - self.post_stage_ts) >= self.POST_LEFT_TURN_DURATION:
                    # 정지
                    self.twist.linear.x = 0.0
                    self.twist.angular.z = 0.0
                    self.pub_cmd.publish(self.twist)

                    self.post_stage = PostParkingStage.DONE

                    # === CHANGED: 주차 이후 복귀는 RIGHT_ONLY 로
                    self.stage = MissionStage.RIGHT_ONLY          # ← CHANGED
                    self.stage_start_ts = time.time()

                    # === ADDED: 이후 RIGHT_ONLY 유지(자동 BOTH_LANES 전환 금지)
                    self.right_only_locked = True                 # ← ADDED

                    # === 유지: 주차 완료 플래그 (주차 후 수평선은 정지만, 지금은 RIGHT_ONLY라 체크 자체 없음)
                    self.has_completed_parking = True
                    self.post_stop_latched = False

                    self.get_logger().info("[POST] Left turn done → switch to RIGHT_ONLY (locked)")
                    return

                self.pub_cmd.publish(self.twist)
                return

            # DONE이면 여기서 더 안 함 (이미 BOTH_LANES로 넘어감)
            return

        # FINISHED 전, 원래 주차 FSM
        if self.parking_state in (ParkingState.IDLE,):
            self.twist.linear.x = 0.0
            self.twist.angular.z = 0.0
            self.pub_cmd.publish(self.twist)
            return

        elapsed = time.time() - self.parking_state_ts

        if self.parking_state == ParkingState.DRIVING_PAST:
            self.twist.linear.x = self.FORWARD_SPEED
            self.twist.angular.z = 0.0
            if elapsed > self.DRIVE_PAST_DURATION:
                self.change_parking_state(ParkingState.REVERSING_TURN_1)

        elif self.parking_state == ParkingState.REVERSING_TURN_1:
            self.twist.linear.x = self.REVERSE_SPEED
            self.twist.angular.z = self.TURN_ANGULAR_SPEED  # 오른쪽으로 턴
            if elapsed > self.TURN_1_DURATION:
                self.change_parking_state(ParkingState.FINAL_REVERSE)

        # elif self.parking_state == ParkingState.STRAIGHTENING:
        #     self.twist.linear.x = self.FORWARD_SPEED
        #     self.twist.angular.z = -self.TURN_ANGULAR_SPEED
        #     if elapsed > self.STRAIGHTEN_DURATION:
        #         self.change_parking_state(ParkingState.REVERSING_TURN_2)

        # elif self.parking_state == ParkingState.REVERSING_TURN_2:
        #     self.twist.linear.x = self.REVERSE_SPEED
        #     self.twist.angular.z = self.TURN_ANGULAR_SPEED
        #     if elapsed > self.TURN_2_DURATION:
        #         self.change_parking_state(ParkingState.FINAL_REVERSE)

        elif self.parking_state == ParkingState.FINAL_REVERSE:
            self.twist.linear.x = self.REVERSE_SPEED
            self.twist.angular.z = 0.0
            if elapsed > self.FINAL_REVERSE_DURATION:
                self.change_parking_state(ParkingState.FINISHED)
                self.get_logger().info("T-Parking maneuver finished!")

        self.pub_cmd.publish(self.twist)

def main(args=None):
    rclpy.init(args=args)
    node = T3MissionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
