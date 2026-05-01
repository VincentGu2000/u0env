#!/usr/bin/env python3
import rospy
import moveit_commander
from geometry_msgs.msg import PoseStamped

def main():
    rospy.init_node('alpha_ee_state_publisher', anonymous=True)
    moveit_commander.roscpp_initialize([])

    group_name = "alpha5"
    try:
        group = moveit_commander.MoveGroupCommander(group_name)
    except Exception as e:
        rospy.logerr(f"Failed to initialize MoveGroupCommander for {group_name}: {e}")
        return
    
    pub = rospy.Publisher('/alpha_ee_pose', PoseStamped, queue_size=10)
    rate = rospy.Rate(10)  # 10Hz

    rospy.sleep(2.0)  # 等待 MoveIt 初始化

    rospy.loginfo(f"Publishing end effector state for group: {group_name}")

    while not rospy.is_shutdown():
        try:
            ee_pose = group.get_current_pose()
            pub.publish(ee_pose)
        except Exception as e:
            rospy.logerr(f"Failed to get or publish ee pose: {e}")
        rate.sleep()

    moveit_commander.roscpp_shutdown()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass