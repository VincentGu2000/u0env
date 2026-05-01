#!/usr/bin/env python3
import rospy
from nav_msgs.msg import Odometry
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from tf.transformations import euler_from_quaternion

class OdomPlotter6:
    def __init__(self):
        rospy.init_node("odom_plotter_6dof", anonymous=True)
        self.t, self.x, self.y, self.z, self.roll, self.pitch, self.yaw = [], [], [], [], [], [], []
        self.start_time = rospy.Time.now().to_sec()

        rospy.Subscriber('/bluerov2/odometry', Odometry, self.odom_callback)

        # 初始化6个子图
        self.fig, self.axs = plt.subplots(6, 1, figsize=(8, 12), sharex=True)
        self.axs = self.axs.flatten()
        self.lines = []
        labels = ['x (m)', 'y (m)', 'z (m)', 'roll (rad)', 'pitch (rad)', 'yaw (rad)']
        for i, ax in enumerate(self.axs):
            line, = ax.plot([], [], label=labels[i])
            ax.set_ylabel(labels[i])
            ax.grid()
            if i < 2:
                ax.set_ylim(-0.5, 1.5)
            elif i == 2:
                ax.set_ylim(0.0, 2.0)
            elif i > 2 and i <5:
                ax.set_ylim(-1, 1)
            else:
                ax.set_ylim(-3.14, 3.14)
            ax.legend(loc="upper right")
            self.lines.append(line)
        self.axs[-1].set_xlabel("Time (s)")

        # 动画
        self.ani = animation.FuncAnimation(self.fig, self.update_plot, interval=100)
        plt.tight_layout()
        plt.show()

    def odom_callback(self, msg: Odometry):
        t_now = rospy.Time.now().to_sec() - self.start_time
        self.t.append(t_now)

        # 位置
        self.x.append(msg.pose.pose.position.x)
        self.y.append(msg.pose.pose.position.y)
        self.z.append(msg.pose.pose.position.z)

        # 姿态 (四元数 → 欧拉角)
        q = msg.pose.pose.orientation
        quat = [q.x, q.y, q.z, q.w]
        r, p, y = euler_from_quaternion(quat)
        self.roll.append(r)
        self.pitch.append(p)
        self.yaw.append(y)

        # 限制数据长度
        if len(self.t) > 1000:
            self.t = self.t[-1000:]
            self.x = self.x[-1000:]
            self.y = self.y[-1000:]
            self.z = self.z[-1000:]
            self.roll = self.roll[-1000:]
            self.pitch = self.pitch[-1000:]
            self.yaw = self.yaw[-1000:]

    def update_plot(self, frame):
        data_lists = [self.x, self.y, self.z, self.roll, self.pitch, self.yaw]
        for i, line in enumerate(self.lines):
            # 取对齐后的最小长度
            min_len = min(len(self.t), len(data_lists[i]))
            if min_len == 0:
                continue  # 还没数据就跳过
            line.set_data(self.t[:min_len], data_lists[i][:min_len])
            self.axs[i].relim()
            self.axs[i].autoscale_view()
        return self.lines


if __name__ == '__main__':
    try:
        OdomPlotter6()
    except rospy.ROSInterruptException:
        pass
