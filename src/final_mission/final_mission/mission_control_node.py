# orchestrator_node.py (no-timeout, event-driven, with heartbeat)
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, String
from geometry_msgs.msg import Twist

MISSION_ORDER = [
    (0, "lane"),
    (1, "rotary"),
    (2, "lane"),
    (3, "overtake"),
    (4, "cup"),
    (7, "lane"),
    (5, "t_parking"),
    (6, "wall"),
    (7, "lane"),
    (8, "intersection"),
]

class Orchestrator(Node):
    def __init__(self):
        super().__init__('mission_orchestrator')
        self.pub_state = self.create_publisher(Int32, '/mission/state', 10)
        self.sub_done  = self.create_subscription(String, '/mission/done', self.done_cb, 10)
        self.cmd_pub   = self.create_publisher(Twist, '/cmd_vel', 10)

        self.idx = 0
        self.expect_name = MISSION_ORDER[self.idx][1]
        self.current_state_id = MISSION_ORDER[self.idx][0]

        self.push_state(self.current_state_id)

        # Heartbeat: 현재 state를 2Hz로 재방송 + 2초마다 로그
        self.hb_timer  = self.create_timer(0.5, self.heartbeat_publish)
        self.log_timer = self.create_timer(2.0, self.heartbeat_log)

    def heartbeat_publish(self):
        msg = Int32(); msg.data = self.current_state_id
        self.pub_state.publish(msg)

    def heartbeat_log(self):
        self.get_logger().info(f"[ORCH] Waiting for done: {self.expect_name}")

    def push_state(self, state_id: int):
        msg = Int32(); msg.data = state_id
        self.pub_state.publish(msg)
        self.get_logger().info(f"[ORCH] >>> Start mission {state_id}:{self.expect_name}")
        self.stop_robot()  # 잔류 명령 제거 (전환 순간 안전정지)

    def done_cb(self, m: String):
        if m.data != self.expect_name:
            self.get_logger().warn(f"[ORCH] Ignoring unexpected done: '{m.data}' (expect '{self.expect_name}')")
            return
        self.advance()

    def advance(self):
        self.idx += 1
        if self.idx >= len(MISSION_ORDER):
            self.stop_robot()
            self.get_logger().info("[ORCH] All missions done. Shutting down.")
            rclpy.shutdown()
            return

        self.expect_name = MISSION_ORDER[self.idx][1]
        self.current_state_id = MISSION_ORDER[self.idx][0]
        self.push_state(self.current_state_id)

    def stop_robot(self):
        t = Twist()  # zero
        self.cmd_pub.publish(t)

def main():
    rclpy.init()
    node = Orchestrator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.stop_robot()
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
