# -*- coding: utf-8 -*-
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan  # [ADD] LaserScan
from geometry_msgs.msg import Twist
from std_msgs.msg import Int32, String
from cv_bridge import CvBridge
from rclpy.qos import qos_profile_sensor_data  # [ADD] LiDAR QoS
import cv2
import numpy as np
import math  # [ADD]

class LaneDetector(Node):
    def __init__(self):
        super().__init__('lane_detector')

        # ===== 오케스트레이션 연동 =====
        self.ACCEPTED_STATE_IDS = {0, 2, 7}
        self.active = False
        self.inactive_stop_sent = False
        self.done_published = False
        self.current_state_id = None  # [ADD] 현재 미션 상태 기억
        
        self.sub_state = self.create_subscription(
            Int32, '/mission/state', self.state_cb, 10
        )
        self.pub_done = self.create_publisher(String, '/mission/done', 10)

        # ===== 기존 Pub/Sub =====
        self.subscription = self.create_subscription(
            Image, '/image_raw', self.image_callback, 10
        )
        self.publisher_lane = self.create_publisher(Image, '/lane_image', 10)
        self.publisher_cmd  = self.create_publisher(Twist, '/cmd_vel', 10)
        self.publisher_mask = self.create_publisher(Image, '/lane_mask', 10)
        self.publisher_hough= self.create_publisher(Image, '/hough_lines', 10)

        # [ADD] LiDAR 구독
        self.lidar_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, qos_profile=qos_profile_sensor_data
        )

        self.bridge = CvBridge()
        self.twist_msg = Twist()

        # ===== 차선 폭 추정(EMA) =====
        self.lane_width_px = None

        # ===== 피니시 라인(하얀 수평선) 파라미터 =====
        self.FINISH_BAND_RATIO     = 0.2
        self.FINISH_DY_THRESH_PX   = 2
        self.FINISH_MIN_LEN_PX     = 50
        self.FINISH_WHITE_MINCOUNT = 300

        # 제어 이득
        self.Kp = 0.008
        self.hold_after_done = False
        self.right_only_offset_scale = 0.88


        # ===== [ADD] LiDAR 장애물 정지 파라미터 =====
        self.obstacle_detected = False        # 전방 장애물 플래그
        self.front_deg = 15.0                 # 전방 섹터 각도(±front_deg)
        self.obstacle_check_distance = 0.5    # 전방 0.5m 이내면 정지

    # ===================== Orchestrator state handler =====================
    def state_cb(self, msg: Int32):
        self.current_state_id = msg.data  # [ADD] 현재 상태 갱신
        should_active = (msg.data in self.ACCEPTED_STATE_IDS)

        if should_active and not self.active:
            self.active = True
            self.done_published = False
            self.inactive_stop_sent = False
            self.hold_after_done = False 
            self.get_logger().info(f"[LANE] Activated (state={msg.data})")

        elif (not should_active) and self.active:
            self.active = False
            self.send_stop_once()
            self.get_logger().info(f"[LANE] Deactivated (state={msg.data})")

        elif (not should_active) and (not self.inactive_stop_sent):
            self.send_stop_once()

    def send_stop_once(self):
        self.twist_msg.linear.x = 0.0
        self.twist_msg.angular.z = 0.0
        self.publisher_cmd.publish(self.twist_msg)
        self.inactive_stop_sent = True

    # ===================== [ADD] LiDAR 콜백 =====================
    def scan_callback(self, msg: LaserScan):
        # 비활성 시엔 침묵
        if not self.active:
            return

        # ranges 정리
        ranges = np.array(msg.ranges, dtype=np.float32)
        ranges[~np.isfinite(ranges)] = msg.range_max
        ranges[ranges < msg.range_min] = msg.range_max

        # 전방 섹터 샘플 개수 (±front_deg)
        samples = int(round(math.radians(self.front_deg) / msg.angle_increment))
        samples = max(1, min(samples, len(ranges)//2))

        # 전방 = 배열 경계(끝↔처음) 합치기
        front_slice = np.concatenate((ranges[-samples:], ranges[:samples]))
        front_min = float(np.min(front_slice))

        # 0.5m 이내면 장애물 감지
        self.obstacle_detected = (front_min < self.obstacle_check_distance)

    # ===================== Robust line fit helper =====================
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

    # ===================== White horizontal finish line detector =====================
    def detect_white_finishline(self, white_mask, roi_poly, h, w, top_y, bottom_y):
        roi_mask = np.zeros_like(white_mask)
        cv2.fillPoly(roi_mask, roi_poly, 255)
        w_roi = cv2.bitwise_and(white_mask, roi_mask)

        band_top = int(top_y + (bottom_y - top_y) * (1.0 - self.FINISH_BAND_RATIO))
        band_mask = np.zeros_like(w_roi)
        cv2.rectangle(band_mask, (0, band_top), (w, bottom_y), 255, -1)
        w_band = cv2.bitwise_and(w_roi, band_mask)

        x_left  = int(w * 0.20)
        x_right = int(w * 0.80)
        c_mask = np.zeros_like(w_band)
        cv2.rectangle(c_mask, (x_left, 0), (x_right, h), 255, -1)
        w_band_center = cv2.bitwise_and(w_band, c_mask)

        if cv2.countNonZero(w_band_center) < self.FINISH_WHITE_MINCOUNT:
            return False

        edges = cv2.Canny(w_band_center, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180,
                                threshold=20,
                                minLineLength=self.FINISH_MIN_LEN_PX,
                                maxLineGap=20)
        if lines is None:
            return False

        for ln in lines:
            x1, y1, x2, y2 = ln[0]
            dy = abs(y2 - y1)
            if dy <= self.FINISH_DY_THRESH_PX and y1 >= band_top and y2 >= band_top:
                return True
        return False

    # ===================== Main image callback =====================
    def image_callback(self, msg):
        # 비활성 단계면 완전 침묵
        if not self.active:
            return

        # [ADD] 라이다 장애물 게이트: 0.5m 이내면 정지, 아니면 기존 로직 수행
        if (self.current_state_id != 7) and self.obstacle_detected:
            self.twist_msg.linear.x = 0.0
            self.twist_msg.angular.z = 0.0
            self.publisher_cmd.publish(self.twist_msg)
            return

        if self.hold_after_done:
            self.twist_msg.linear.x = 0.0
            self.twist_msg.angular.z = 0.0
            self.publisher_cmd.publish(self.twist_msg)
            return

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            height, width, _ = cv_image.shape
        except Exception as e:
            self.get_logger().error(f'Image conversion failed: {e}')
            return

        # 1) 색상 마스크
        hsv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2HSV)
        lower_yellow = np.array([20, 100, 100]); upper_yellow = np.array([35, 255, 255])
        lower_white  = np.array([0, 0, 200]);   upper_white  = np.array([180, 25, 255])
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        white_mask  = cv2.inRange(hsv, lower_white, upper_white)
        mask = yellow_mask

        # 2) ROI (사다리꼴)
        top_y, bottom_y = int(height * 0.55), height   #기존 0.55
        top_x_left  = int(width // 2 - width * 0.30)
        top_x_right = int(width // 2 + width * 0.30)
        bottom_x_left, bottom_x_right = 0, width
        roi_vertices = np.array([[
            (bottom_x_left, bottom_y),
            (top_x_left,    top_y),
            (top_x_right,   top_y),
            (bottom_x_right,bottom_y)
        ]], dtype=np.int32)

        roi_mask = np.zeros_like(mask)
        cv2.fillPoly(roi_mask, roi_vertices, 255)
        masked_image = cv2.bitwise_and(mask, roi_mask)

        # 디버그 마스크 발행
        self.publisher_mask.publish(self.bridge.cv2_to_imgmsg(masked_image, encoding='mono8'))

        # ===== (A) 종료 조건: 하얀 수평선 감지 → 정지 + done 원샷 =====
        if (not self.done_published) and self.detect_white_finishline(
            white_mask, roi_vertices, height, width, top_y, bottom_y
        ):
            self.twist_msg.linear.x = 0.0
            self.twist_msg.angular.z = 0.0
            self.publisher_cmd.publish(self.twist_msg)

            self.pub_done.publish(String(data="lane"))
            self.done_published = True

            self.hold_after_done = True
            self.get_logger().info("[LANE] White horizontal finish line detected → DONE('lane')")
            return

        # 3) 에지/허프
        blurred_image = cv2.GaussianBlur(masked_image, (5, 5), 0)
        edges = cv2.Canny(blurred_image, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=20, minLineLength=20, maxLineGap=40)

        lane_visualization = cv_image.copy()
        hough_visualization = np.zeros_like(cv_image)

        left_points, right_points = [], []
        if lines is not None:
            cx = width // 2
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(hough_visualization, (x1, y1), (x2, y2), (0, 255, 0), 2)
                if (x2 - x1) == 0:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if slope < -0.3 and x1 < cx and x2 < cx:
                    left_points  += [(x1, y1), (x2, y2)]
                elif slope > 0.3 and x1 > cx and x2 > cx:
                    right_points += [(x1, y1), (x2, y2)]

        left_lane  = self.fit_line(left_points,  top_y, bottom_y)
        right_lane = self.fit_line(right_points, top_y, bottom_y)

        # 4) 주행 경로 계산
        lane_center = width // 2
        if left_lane is not None and right_lane is not None:
            lx_t, rx_t = left_lane[2], right_lane[2]
            lane_center = (lx_t + rx_t) // 2
            cur_width = abs(rx_t - lx_t)
            if cur_width > 10:
                self.lane_width_px = cur_width if self.lane_width_px is None else (0.9*self.lane_width_px + 0.1*cur_width)
            cv2.line(lane_visualization, (left_lane[0], left_lane[1]), (left_lane[2], left_lane[3]), (0,255,0),3)
            cv2.line(lane_visualization, (right_lane[0], right_lane[1]), (right_lane[2], right_lane[3]), (0,255,0),3)

        elif left_lane is not None:
            lx_t = left_lane[2]
            lane_center = int(lx_t + (self.lane_width_px/2 if self.lane_width_px is not None else width*0.16))
            cv2.line(lane_visualization, (left_lane[0], left_lane[1]), (left_lane[2], left_lane[3]), (0,255,0),3)

        elif right_lane is not None:
            rx_t = right_lane[2]
            base_offset = (self.lane_width_px/2 if self.lane_width_px is not None else width*0.16)

            # [ADD] 오른쪽 라인만 있을 때 오프셋을 줄여 더 오른쪽으로 치우치게
            offset = base_offset * self.right_only_offset_scale

            lane_center = int(rx_t - offset)
            cv2.line(lane_visualization, (right_lane[0], right_lane[1]), (right_lane[2], right_lane[3]), (0,255,0),3)

        # 5) P 제어 + 시각화
        cv2.line(lane_visualization, (lane_center, top_y), (lane_center, bottom_y), (0,0,255), 2)
        cv2.polylines(lane_visualization, [roi_vertices], True, (255,255,0), 2)
        cv2.line(lane_visualization, (width//2, top_y), (width//2, bottom_y), (255,0,0), 2)

        error = lane_center - (width // 2 -20)
        self.twist_msg.angular.z = -float(error) * self.Kp

        if left_lane is not None or right_lane is not None:
            self.twist_msg.linear.x = 0.2
        else:
            self.twist_msg.linear.x = 0.0
            self.twist_msg.angular.z = 0.0

        self.publisher_cmd.publish(self.twist_msg)
        self.publisher_lane.publish(self.bridge.cv2_to_imgmsg(lane_visualization, "bgr8"))
        self.publisher_hough.publish(self.bridge.cv2_to_imgmsg(hough_visualization, "bgr8"))

def main(args=None):
    rclpy.init(args=args)
    node = LaneDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
