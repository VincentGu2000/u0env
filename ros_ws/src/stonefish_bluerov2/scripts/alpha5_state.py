#!/usr/bin/env python
import rospy
from sensor_msgs.msg import JointState
from geometry_msgs.msg import WrenchStamped

class JointStatesMerger:
    def __init__(self):
        self.joint_names = [
            'bluerov2/axis_a',
            'bluerov2/axis_b',
            'bluerov2/axis_c',
            'bluerov2/axis_d',
            'bluerov2/axis_e',
        ]
        self.gripper_torque_names = [
            'bluerov2/torque_rs1_130',
            'bluerov2/torque_rs1_139',
        ]
        self.joint_names_pure = [name.replace('bluerov2/', '') for name in self.joint_names]  # Remove 'bluerov2/' prefix
        self.joint_positions = {name: 0.0 for name in self.joint_names}
        self.joint_velocities = {name: 0.0 for name in self.joint_names}
        self.gripper_efforts = {name: 0.0 for name in self.gripper_torque_names}

        for name in self.joint_names:
            rospy.Subscriber(f"/bluerov2/alpha5/{name.split('/')[-1]}", JointState, self.joint_cb, callback_args=name)
        for name in self.gripper_torque_names:
            rospy.Subscriber(f"/bluerov2/gripper/{name.split('/')[-1]}", WrenchStamped, self.effort_cb, callback_args=name)

        self.pub = rospy.Publisher("/joint_states", JointState, queue_size=10)
        self.timer = rospy.Timer(rospy.Duration(0.02), self.publish_joint_states)  # 50Hz

    def joint_cb(self, msg, joint_name):
        if msg.position:
            self.joint_positions[joint_name] = msg.position[0]
        if msg.velocity:
            self.joint_velocities[joint_name] = msg.velocity[0]
    
    def effort_cb(self, msg, joint_name):
        if msg.wrench.torque.z:
            self.gripper_efforts[joint_name] = msg.wrench.torque.z
        else:
            self.gripper_efforts[joint_name] = 0.0

    def publish_joint_states(self, event):
        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        msg.name = self.joint_names_pure
        msg.position = [self.joint_positions[name] for name in self.joint_names]
        msg.velocity = [self.joint_velocities[name] for name in self.joint_names]
        msg.effort = [0.0] * len(self.joint_names)
        # 将夹爪力矩绝对值之和映射到axis_a
        total_effort = sum(abs(self.gripper_efforts[name]) for name in self.gripper_torque_names)
        msg.effort[0] = total_effort
        self.pub.publish(msg)

if __name__ == "__main__":
    rospy.init_node("joint_states_merger")
    JointStatesMerger()
    rospy.spin()