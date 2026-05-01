#!/usr/bin/env python3
import rospy
import numpy as np
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose, PoseStamped
from std_msgs.msg import Float64MultiArray
from tf.transformations import euler_from_quaternion, quaternion_matrix

class BlueROV2SixDOFController:
    def __init__(self):
        rospy.init_node("bluerov2_sixdof_controller")

        # PID参数
        self.kp_xyz = np.array([5.0, 5.0, 0.3])
        self.ki_xyz = np.array([0.0, 0.0, 0.0])
        self.kd_xyz = np.array([4.0, 4.0, 1.0])
        self.kp_rpy = np.array([1.0, 0.1, 1.0])
        self.ki_rpy = np.array([0.5, 0.3, 0.001])
        self.kd_rpy = np.array([0.0, 0.01, 0.0])

        self.max_xyz_integral = np.array([0.3, 0.2, 0.1])
        # self.max_rpy_integral = np.array([1.0, 1.5, 1.0])
        # self.max_xyz_thrust = np.array([0.4, 0.4, 0.4])
        # self.max_rpy_thrust = np.array([0.4, 0.4, 0.4])

        # 状态变量
        self.current_xyz = np.zeros(3)
        self.current_rpy = np.zeros(3)
        self.prev_error_xyz = np.zeros(3)
        self.prev_error_rpy = np.zeros(3)
        self.integral_xyz = np.zeros(3)
        self.integral_rpy = np.zeros(3)
        self.last_time = rospy.Time.now()

        self.target_xyz = np.zeros(3)
        self.target_rpy = np.zeros(3)
        self.target_set = False

        rospy.Subscriber('/bluerov2/odometry', Odometry, self.odom_callback)
        rospy.Subscriber('/bluerov2/target_pose', Pose, self.target_callback)
        self.pub_pwm = rospy.Publisher('/bluerov2/setpoint/pwm', Float64MultiArray, queue_size=10)
        self.control_rate = rospy.Rate(10)

    def odom_callback(self, msg):
        self.current_xyz[0] = msg.pose.pose.position.x
        self.current_xyz[1] = msg.pose.pose.position.y
        self.current_xyz[2] = msg.pose.pose.position.z
        self.current_orientation = msg.pose.pose.orientation
        orientation_list = [self.current_orientation.x, self.current_orientation.y, self.current_orientation.z, self.current_orientation.w]
        roll, pitch, yaw = euler_from_quaternion(orientation_list)
        self.current_rpy[:] = [roll, pitch, yaw]
        # rospy.loginfo(f"Current state: x={self.current_xyz[0]:.2f}, y={self.current_xyz[1]:.2f}, z={self.current_xyz[2]:.2f}, rpy=({roll:.2f},{pitch:.2f},{yaw:.2f})")

    def target_callback(self, msg):
        self.target_xyz[0] = msg.position.x
        self.target_xyz[1] = msg.position.y
        self.target_xyz[2] = msg.position.z
        orientation_list = [msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w]
        roll, pitch, yaw = euler_from_quaternion(orientation_list)
        self.target_rpy[:] = [roll, pitch, yaw]
        self.target_set = True
        self.integral_xyz[:] = 0
        self.integral_rpy[:] = 0
        # rospy.loginfo(f"New 6D target set: x={msg.position.x:.2f}, y={msg.position.y:.2f}, z={msg.position.z:.2f}, rpy=({roll:.2f},{pitch:.2f},{yaw:.2f})")

    def run(self):
        while not rospy.is_shutdown():
            if self.target_set:
                self.control_loop()
            self.control_rate.sleep()

    def control_loop(self):
        if not hasattr(self, "current_xyz"):
            return
        if not hasattr(self, "current_orientation"):
            return

        current_time = rospy.Time.now()
        dt = (current_time - self.last_time).to_sec()
        if dt <= 0 or dt > 0.5:
            dt = 0.1
        self.last_time = current_time

        # 世界坐标系下的位置误差
        error_xyz = self.target_xyz - self.current_xyz
        # 世界坐标系下的姿态误差（yaw做环绕处理）
        error_rpy = self.target_rpy - self.current_rpy
        error_rpy[2] = (error_rpy[2] + np.pi) % (2 * np.pi) - np.pi
        
        # rospy.loginfo(f"Control errors: x={error_xyz[0]:.2f}, y={error_xyz[1]:.2f}, z={error_xyz[2]:.2f}, roll={error_rpy[0]:.2f}, pitch={error_rpy[1]:.2f}, yaw={error_rpy[2]:.2f}")

        # === 坐标变换：世界误差 -> 本体误差 ===
        orientation_list = [self.current_orientation.x, self.current_orientation.y, self.current_orientation.z, self.current_orientation.w]
        rot_mat = quaternion_matrix(orientation_list)[:3, :3]
        body_error_xyz = np.dot(rot_mat.T, error_xyz)  # 世界误差转本体误差

        # 积分项
        self.integral_xyz += body_error_xyz * dt
        self.integral_rpy += error_rpy * dt
        # self.integral_xyz = np.clip(self.integral_xyz, -self.max_xyz_integral, self.max_xyz_integral)
        # self.integral_rpy = np.clip(self.integral_rpy, -self.max_rpy_integral, self.max_rpy_integral)
        # rospy.loginfo(f"self.integral_xyz: {self.integral_rpy}")

        # 微分项
        error_rate_xyz = (body_error_xyz - self.prev_error_xyz) / dt
        error_rate_rpy = (error_rpy - self.prev_error_rpy) / dt

        # PID控制
        thrust_xyz = (self.kp_xyz * body_error_xyz +
                      self.ki_xyz * self.integral_xyz +
                      self.kd_xyz * error_rate_xyz)
        thrust_rpy = (self.kp_rpy * error_rpy +
                      self.ki_rpy * self.integral_rpy +
                      self.kd_rpy * error_rate_rpy)

        # 限幅
        # thrust_xyz = np.clip(thrust_xyz, -self.max_xyz_thrust, self.max_xyz_thrust)
        # thrust_rpy = np.clip(thrust_rpy, -self.max_rpy_thrust, self.max_rpy_thrust)

        pwm_raw = self.sixdof_thrust_to_pwm(thrust_xyz, thrust_rpy)
        self.publish_pwm(pwm_raw)

        self.prev_error_xyz = body_error_xyz
        self.prev_error_rpy = error_rpy

    def sixdof_thrust_to_pwm(self, thrust_xyz, thrust_rpy):
        # 8通道PWM，前4为水平，后4为竖直
        pwm_norm = [0] * 8
        # 水平面分配（x, y, yaw）
        pwm_norm[0] -= thrust_xyz[0]  # x
        pwm_norm[1] -= thrust_xyz[0]
        pwm_norm[2] += thrust_xyz[0]
        pwm_norm[3] += thrust_xyz[0]

        pwm_norm[0] += thrust_xyz[1]  # y
        pwm_norm[2] += thrust_xyz[1]
        pwm_norm[1] -= thrust_xyz[1]
        pwm_norm[3] -= thrust_xyz[1]

        pwm_norm[0] += thrust_rpy[2]  # yaw
        pwm_norm[1] -= thrust_rpy[2]
        pwm_norm[2] -= thrust_rpy[2]
        pwm_norm[3] += thrust_rpy[2]

        # 垂直分配（z, roll, pitch）
        # 4:右前 5:左前 6:右后 7:左后
        pwm_norm[4] += thrust_xyz[2]  # z
        pwm_norm[5] += thrust_xyz[2]
        pwm_norm[6] += thrust_xyz[2]
        pwm_norm[7] += thrust_xyz[2]

        # roll（右侧推进器推力增加，左侧减少）
        pwm_norm[4] += thrust_rpy[0]  # roll
        pwm_norm[5] -= thrust_rpy[0]
        pwm_norm[6] += thrust_rpy[0]
        pwm_norm[7] -= thrust_rpy[0]

        # pitch（前推进器推力增加，后推进器减少）
        pwm_norm[4] -= thrust_rpy[1]  # pitch
        pwm_norm[5] -= thrust_rpy[1]
        pwm_norm[6] += thrust_rpy[1]
        pwm_norm[7] += thrust_rpy[1]

        # 限幅
        # rospy.loginfo(f"Thrust to PWM mapping: {pwm_norm}")
        for i in range(8):
            pwm_norm[i] = max(-1, min(1, pwm_norm[i]))
        return pwm_norm

    def publish_pwm(self, pwm_norm):
        pwm_msg = Float64MultiArray(data=pwm_norm)
        self.pub_pwm.publish(pwm_msg)
        # rospy.loginfo_throttle(1, f"PWM: {pwm_raw}")

if __name__ == "__main__":
    try:
        controller = BlueROV2SixDOFController()
        rospy.loginfo("Starting BlueROV2 6DOF controller...")
        controller.run()
    except rospy.ROSInterruptException:
        rospy.loginfo("Controller node terminated.")