import rospy
import moveit_commander
from moveit_commander import RobotCommander
from std_msgs.msg import Float64MultiArray
import numpy as np

class AlphaBridge:
    def __init__(self):
        rospy.init_node("alpha_bridge", anonymous=True)
        moveit_commander.roscpp_initialize([])

        self.arm_group = moveit_commander.MoveGroupCommander("alpha5")
        self.gripper_group = moveit_commander.MoveGroupCommander("gripper")

        # 初始化 joint_cmd 变量
        self.joint_cmd = None
        self.joint_cmd_updated = False  # 标志位，指示是否有新的 joint_cmd

        # 初始化 RobotCommander
        self.robot = RobotCommander()

        # 订阅 /joint_cmd 话题
        rospy.Subscriber("/joint_cmd", Float64MultiArray, self.joint_cmd_callback)
    
    def joint_cmd_callback(self, msg):
        """接收 /joint_cmd 的回调函数"""
        self.joint_cmd = np.array(msg.data, dtype=np.float32)
        self.joint_cmd_updated = True  # 设置标志位
        # rospy.loginfo(f"[AlphaBridge] 接收到 joint_cmd: {self.joint_cmd}")

    def run(self):
        rate = rospy.Rate(50)
        while not rospy.is_shutdown():
            if self.joint_cmd_updated:
                self.joint_cmd_updated = False  # 重置标志位
                joint_cmd = self.joint_cmd

                arm_joint_names = self.arm_group.get_active_joints()      # ['axis_e','axis_d','axis_c','axis_b']
                gripper_joint_names = self.gripper_group.get_active_joints()  # ['axis_a']

                # 映射：joint_cmd[1:5][::-1] → [axis_b, axis_c, axis_d, axis_e]
                joint_cmd_no_gripper = joint_cmd[1:5][::-1]
                joint_cmd_gripper = [joint_cmd[0]]  

                # ---------- Arm 截断 ----------
                clipped_arm_cmd = []
                for j, val in zip(arm_joint_names, joint_cmd_no_gripper):
                    joint = self.robot.get_joint(j)
                    limits = joint.bounds()  # (lower, upper)
                    clipped_val = np.clip(val, limits[0], limits[1])
                    # if clipped_val != val:
                    #     rospy.logwarn(f"[AlphaBridge] Arm joint {j} 超出范围 {limits}, 限为 {clipped_val:.4f}")
                    clipped_arm_cmd.append(clipped_val)

                # ---------- Gripper 截断 ----------
                clipped_gripper_cmd = []
                for j, val in zip(gripper_joint_names, joint_cmd_gripper):
                    joint = self.robot.get_joint(j)
                    limits = joint.bounds()
                    clipped_val = np.clip(val, limits[0], limits[1])
                    # if clipped_val != val:
                    #     rospy.logwarn(f"[AlphaBridge] Gripper joint {j} 超出范围 {limits}, 已截断为 {clipped_val:.4f}")
                    clipped_gripper_cmd.append(clipped_val)

                # ---------- 发送控制 ----------
                self.gripper_group.set_joint_value_target(clipped_gripper_cmd)
                self.gripper_group.go(wait=True)
                self.arm_group.set_joint_value_target(clipped_arm_cmd)
                self.arm_group.go(wait=True)
                # rospy.loginfo(f"[AlphaBridge] 发布 joint pose: {clipped_arm_cmd}, {clipped_gripper_cmd}")

            rate.sleep()

    def shutdown(self):
        """释放资源"""
        rospy.loginfo("[AlphaBridge] 正在关闭节点...")
        moveit_commander.roscpp_shutdown()
        rospy.loginfo("[AlphaBridge] 节点已关闭")

if __name__ == "__main__":
    try:
        bridge = AlphaBridge()
        bridge.run()  # 启动运行
    except rospy.ROSInterruptException:
        pass
    finally:
        bridge.shutdown()  # 确保资源释放