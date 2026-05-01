#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Pose
from tf.transformations import quaternion_from_euler

def main():
    rospy.init_node("bluerov2_pose_input")
    pub = rospy.Publisher("/bluerov2/target_pose", Pose, queue_size=1)
    rospy.sleep(1.0)  # 等待发布器初始化

    while not rospy.is_shutdown():
        try:
            x = float(input("输入目标x (m): "))
            y = float(input("输入目标y (m): "))
            z = float(input("输入目标z (m): "))
            roll = float(input("输入目标roll (rad): "))
            pitch = float(input("输入目标pitch (rad): "))
            yaw = float(input("输入目标yaw (rad): "))
        except Exception as e:
            print("输入有误，请重新输入。")
            continue

        q = quaternion_from_euler(roll, pitch, yaw)
        pose = Pose()
        pose.position.x = x
        pose.position.y = y
        pose.position.z = z
        pose.orientation.x = q[0]
        pose.orientation.y = q[1]
        pose.orientation.z = q[2]
        pose.orientation.w = q[3]

        pub.publish(pose)
        print("已发送目标位姿。")

if __name__ == "__main__":
    main()