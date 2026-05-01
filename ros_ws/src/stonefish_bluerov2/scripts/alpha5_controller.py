#!/usr/bin/env python
import rospy
import actionlib
from sensor_msgs.msg import JointState
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryResult

class MoveItToStonefishBridge:
    def __init__(self):
        rospy.init_node('moveit_to_stonefish_bridge_combined',
                        log_level=rospy.WARN)

        self.robot_type = rospy.get_param("~robot_type", "bluerov2_alpha5")

        # 统一的关节状态发布
        self.joint_state_pub = rospy.Publisher('/bluerov2/desired_joint_state', JointState, queue_size=10)

        # 机械臂 action server
        self.arm_server = actionlib.SimpleActionServer(
            '/alpha5_controller/follow_joint_trajectory',
            FollowJointTrajectoryAction,
            execute_cb=self.arm_execute_cb,
            auto_start=False
        )
        self.arm_server.start()
        rospy.loginfo("Started MoveIt-to-Stonefish bridge for arm.")

        # 夹爪 action server
        self.gripper_server = actionlib.SimpleActionServer(
            '/gripper_controller/follow_joint_trajectory',
            FollowJointTrajectoryAction,
            execute_cb=self.gripper_execute_cb,
            auto_start=False
        )
        self.gripper_server.start()
        rospy.loginfo("Started MoveIt-to-Stonefish bridge for gripper.")

    def publish_full_trajectory(self, goal):
        prefix = "bluerov2/"
        joint_names = [prefix + name if not name.startswith(prefix) else name for name in goal.trajectory.joint_names]
        points = goal.trajectory.points

        # 判断是否为夹爪控制（只包含axis_a）
        is_gripper = (len(joint_names) == 1 and joint_names[0].endswith("axis_a"))

        for i, point in enumerate(points):
            # 计算应该等待的时间（与前一个点的 time_from_start 差值）
            if i == 0:
                sleep_duration = point.time_from_start.to_sec()
            else:
                sleep_duration = (point.time_from_start - points[i - 1].time_from_start).to_sec()

            rospy.sleep(sleep_duration)  # 控制节奏

            js = JointState()
            js.header.stamp = rospy.Time.now()

            if is_gripper:
                # 夹爪：自动添加两个被动关节
                axis_a_pos = point.positions[0]
                js.name = [
                    joint_names[0],
                    prefix + "rs1_130_joint",
                    prefix + "rs1_139_joint"
                ]
                amplification = 0.83 if self.robot_type == "bluerov2_alpha5_robotiq" else 51
                js.position = [
                    axis_a_pos,
                    axis_a_pos * amplification,
                    axis_a_pos * amplification
                ]
                js.velocity = [point.velocities[0] if point.velocities else 0.0] * 3
                js.effort = [0.0] * 3
            else:
                js.name = joint_names
                js.position = point.positions
                js.velocity = point.velocities if point.velocities else [0.0] * len(js.name)
                js.effort = [0.0] * len(js.name)

            self.joint_state_pub.publish(js)
            # rospy.loginfo("Published trajectory point %d/%d", i+1, len(points))

    def arm_execute_cb(self, goal):
        rospy.loginfo("Received arm trajectory goal from MoveIt.")
        if not goal.trajectory.points:
            rospy.logwarn("Empty trajectory received.")
            result = FollowJointTrajectoryResult()
            result.error_code = FollowJointTrajectoryResult.INVALID_GOAL
            self.arm_server.set_aborted(result)
            return

        self.publish_full_trajectory(goal)
        result = FollowJointTrajectoryResult()
        result.error_code = FollowJointTrajectoryResult.SUCCESSFUL
        self.arm_server.set_succeeded(result)
        rospy.loginfo("Reported arm success to MoveIt.")

    def gripper_execute_cb(self, goal):
        rospy.loginfo("Received gripper trajectory goal from MoveIt.")
        if not goal.trajectory.points:
            rospy.logwarn("Empty gripper trajectory received.")
            result = FollowJointTrajectoryResult()
            result.error_code = FollowJointTrajectoryResult.INVALID_GOAL
            self.gripper_server.set_aborted(result)
            return

        self.publish_full_trajectory(goal)
        result = FollowJointTrajectoryResult()
        result.error_code = FollowJointTrajectoryResult.SUCCESSFUL
        self.gripper_server.set_succeeded(result)
        rospy.loginfo("Reported gripper success to MoveIt.")

if __name__ == '__main__':
    MoveItToStonefishBridge()
    rospy.spin()