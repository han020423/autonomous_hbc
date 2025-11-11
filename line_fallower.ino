#define MICRO_ROS_TRANSPORT_SERIAL 

#include <micro_ros_arduino.h>
#include <rcl/rcl.h>
#include <rclc/rclc.h>
#include <rclc/executor.h>

#include <geometry_msgs/msg/twist.h>
#include <ESP32Servo.h> // ESP32 전용 서보 라이브러리

// --- 설정값 (사용자님의 테스트 코드 기준) ---
// 모터 드라이버 핀
const int M1A_PIN = 32;
const int M1B_PIN = 33;

// 서보모터 핀
const int SERVO_PIN = 13;

// 서보모터 각도 제한
const int SERVO_CENTER = 90;
const int SERVO_MIN = 20;
const int SERVO_MAX = 160;

// ESP32 PWM 설정
const int LEDC_FREQ = 5000;       // 모터 PWM 주파수
const int LEDC_RESOLUTION = 8;    // 모터 PWM 해상도 (0-255)
const int M1A_CHANNEL = 8;        // 모터 A 채널 (High-speed 채널과 분리)
const int M1B_CHANNEL = 9;        // 모터 B 채널 (High-speed 채널과 분리)
// --- 설정 끝 ---

rclc_executor_t executor;
rclc_support_t support;
rcl_allocator_t allocator;
rcl_node_t node;
rcl_subscription_t subscriber;

geometry_msgs__msg__Twist twist_msg;
Servo myServo;

// /cmd_vel 토픽 메시지를 받았을 때 호출될 콜백 함수
void subscription_callback(const void *msgin) {
  const geometry_msgs__msg__Twist *msg = (const geometry_msgs__msg__Twist *)msgin;

  // 1. 직진 속도를 DC 모터 PWM 값으로 변환
  int motor_speed = (int)(abs(msg->linear.x) * 400);
  motor_speed = constrain(motor_speed, 0, 255);
  
  // 속도 방향에 따라 모터 제어
  if (msg->linear.x > 0.05) { // 정방향
    ledcWrite(M1A_CHANNEL, 0);
    ledcWrite(M1B_CHANNEL, motor_speed);
  } else if (msg->linear.x < -0.05) { // 역방향
    ledcWrite(M1B_CHANNEL, 0);
    ledcWrite(M1A_CHANNEL, motor_speed);
  } else { // 정지
    ledcWrite(M1A_CHANNEL, 0);
    ledcWrite(M1B_CHANNEL, 0);
  }

  // 2. 회전 속도를 서보모터 각도로 변환
  int servo_angle = (int)map(msg->angular.z * 100, -100, 100, SERVO_MAX, SERVO_MIN);
  servo_angle = constrain(servo_angle, SERVO_MIN, SERVO_MAX);

  myServo.write(servo_angle);
}

void setup() {
  Serial.begin(115200); 
  delay(50);
  // ***** 서보모터 먼저 설정 (타이머 우선 확보) *****
  myServo.setPeriodHertz(50); // ESP32Servo 전용 주파수 설정 (타이머 충돌 방지)
  myServo.attach(SERVO_PIN, 500, 2400); // 최소/최대 펄스폭 지정
  myServo.write(SERVO_CENTER);
  delay(300);

  // ***** DC 모터 PWM 설정 (서보와 다른 채널 사용) *****
  ledcSetup(M1A_CHANNEL, LEDC_FREQ, LEDC_RESOLUTION);
  ledcSetup(M1B_CHANNEL, LEDC_FREQ, LEDC_RESOLUTION);
  ledcAttachPin(M1A_PIN, M1A_CHANNEL);
  ledcAttachPin(M1B_PIN, M1B_CHANNEL);

  // micro-ROS 설정
  set_microros_transports();
  delay(2000);

  allocator = rcl_get_default_allocator();
  rclc_support_init(&support, 0, NULL, &allocator);
  rclc_node_init_default(&node, "motor_controller_node", "", &support);

  rclc_subscription_init_default(
    &subscriber,
    &node,
    ROSIDL_GET_MSG_TYPE_SUPPORT(geometry_msgs, msg, Twist),
    "/cmd_vel");

  rclc_executor_init(&executor, &support.context, 1, &allocator);
  rclc_executor_add_subscription(&executor, &subscriber, &twist_msg, &subscription_callback, ON_NEW_DATA);
}

void loop() {
  rclc_executor_spin_some(&executor, RCL_MS_TO_NS(100));
}