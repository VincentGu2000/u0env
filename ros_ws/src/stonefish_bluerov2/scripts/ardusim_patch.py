#!/usr/bin/env python3
import rospy

import socket
import struct
import json
import time

from std_msgs.msg import Float64MultiArray
from sensor_msgs.msg import NavSatFix, Imu
from nav_msgs.msg import Odometry

from tf.transformations import quaternion_from_euler, euler_from_quaternion

import numpy as np

class Patch:
    def __init__(self):
        # 获取命名空间
        self.namespace = rospy.get_namespace().strip('/')

        # 订阅
        rospy.Subscriber("imu", Imu, self._imu_callback)
        rospy.Subscriber("gps", NavSatFix, self._gps_callback)
        rospy.Subscriber("odometry", Odometry, self._odom_callback)

        # 发布
        self.pub_pwm = rospy.Publisher("setpoint/pwm", Float64MultiArray, queue_size=1)

        # 定时器
        self.timer = rospy.Timer(rospy.Duration(1.0/50), self.looper)

        if self.namespace == 'bluerov2':
            PORT = 9002
        elif self.namespace == 'blueboat':
            PORT = 9002
        else:
            PORT = 9002

        self.sock_sitl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock_sitl.bind(('', PORT))
        self.sock_sitl.settimeout(0.1)

        self.imu = None
        self.gps = None
        self.odom = None

    def _imu_callback(self, msg):
        self.imu = msg

    def _gps_callback(self, msg):
        self.gps = msg

    def _odom_callback(self, msg):
        self.odom = msg

    def looper(self, event):
        if self.imu is None or self.odom is None:
            rospy.loginfo_throttle(5, "Waiting for callbacks")
            return

        try:
            data, address = self.sock_sitl.recvfrom(100)
        except Exception as ex:
            rospy.loginfo_throttle(5, "Socket receive failed, is SITL running?")
            return

        parse_format = 'HHI16H'
        magic = 18458

        if len(data) != struct.calcsize(parse_format):
            print("got packet of len %u, expected %u" % (len(data), struct.calcsize(parse_format)))
            return

        decoded = struct.unpack(parse_format, data)

        if magic != decoded[0]:
            print("Incorrect protocol magic %u should be %u" % (decoded[0], magic))
            return

        frame_rate_hz = decoded[1]
        frame_count = decoded[2]
        pwm = decoded[3:]

        if self.namespace == 'bluerov2':
            pwm_thrusters = pwm[0:8]
            pwm_setpoint = [(x-1500)/200 for x in pwm_thrusters]

        elif self.namespace == 'blueboat':
            pwm_setpoint = np.array([(pwm[0]-1500)/600, (pwm[2]-1500)/600])
            if abs(pwm[0]-1500) <= 10:
                pwm_setpoint[0] = 0
            if abs(pwm[2]-1500) <= 10:
                pwm_setpoint[1] = 0

        msg_pwm = Float64MultiArray(data=pwm_setpoint)
        self.pub_pwm.publish(msg_pwm)

        accel = (self.imu.linear_acceleration.x, self.imu.linear_acceleration.y, self.imu.linear_acceleration.z)
        gyro = (self.imu.angular_velocity.x, self.imu.angular_velocity.y, -self.imu.angular_velocity.z)

        pose_position = (
            self.odom.pose.pose.position.x,
            self.odom.pose.pose.position.y,
            self.odom.pose.pose.position.z
        )

        pose_attitude = euler_from_quaternion([
            self.odom.pose.pose.orientation.x,
            self.odom.pose.pose.orientation.y,
            self.odom.pose.pose.orientation.z,
            self.odom.pose.pose.orientation.w
        ])

        pose_attitude = [pose_attitude[0], pose_attitude[1], pose_attitude[2]]

        twist_linear = (
            self.odom.twist.twist.linear.x,
            self.odom.twist.twist.linear.y,
            self.odom.twist.twist.linear.z,
            self.odom.twist.twist.angular.x,
            self.odom.twist.twist.angular.y,
            -self.odom.twist.twist.angular.z,
        )

        c_time = rospy.Time.now().to_sec()

        IMU_fmt = {
            "gyro": gyro,
            "accel_body": accel
        }
        JSON_fmt = {
            "timestamp": c_time,
            "imu": IMU_fmt,
            "position": pose_position,
            "attitude": pose_attitude,
            "velocity": twist_linear,
        }
        JSON_string = "\n" + json.dumps(JSON_fmt, separators=(',', ':')) + "\n"

        self.sock_sitl.sendto(bytes(JSON_string, "ascii"), address)

def main():
    rospy.init_node("ardusim_patch", anonymous=False)
    patch = Patch()
    rospy.spin()

if __name__ == "__main__":
    main()