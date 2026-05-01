#!/usr/bin/env python
import rospy
from sensor_msgs.msg import JointState

def get_float_input(prompt, default=0.0):
    try:
        val = input(prompt)
        return float(val)
    except:
        return default

def main():
    rospy.init_node('keyboard_desired_joint_publisher', anonymous=True)
    pub = rospy.Publisher('/bluerov2/desired_joint_state', JointState, queue_size=10)
    rospy.sleep(1.0)

    joint_names = [
        'bluerov2/axis_a',
        'bluerov2/axis_b',
        'bluerov2/axis_c',
        'bluerov2/axis_d',
        'bluerov2/axis_e',
        'bluerov2/rs1_130_joint',
        'bluerov2/rs1_139_joint',
    ]

    while not rospy.is_shutdown():
        print("\nEach angle [rad]")

        positions = []
        for name in joint_names:
            if name == 'bluerov2/rs1_130_joint' or name == 'bluerov2/rs1_139_joint':
                angle = positions[0] * 51 + 0
            else:
                angle = get_float_input(f" {name}: ")
            positions.append(angle)

        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        msg.name = joint_names
        msg.position = positions
        msg.velocity = [0.0] * len(joint_names)
        msg.effort = [0.0] * len(joint_names)

        pub.publish(msg)
        rospy.loginfo("Published: %s -> %s", joint_names, positions)

        again = input("Continue?(y/n): ").strip().lower()
        if again != 'y':
            break

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
