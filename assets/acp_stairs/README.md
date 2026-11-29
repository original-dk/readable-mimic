# ACP 楼梯播放资产

楼梯和灯光来自 acp-test/output/scene.xml，机器人使用本项目 data/g1_description/g1_29dof.xml。场景引用项目现有 meshes，保留 29 关节模型。

reference.npz 复制自 acp-test/data/processed/genesis_stairs.npz，包含已旋转和修正高度的 50 Hz 参考轨迹及接触标签。qpos 四元数为 wxyz，播放时直接使用，无需再次旋转。

运行 python tools/play_motion.py --scene assets/acp_stairs/scene.xml --motion assets/acp_stairs/reference.npz --loop

楼梯相对原始场景沿 +X 整体后移 0.06 m，增大参考 motion 与台阶的初始间距；第一级前沿为 x=1.42 m。motion 轨迹保持原坐标，最终双脚参考落点仍位于顶层平台内。

接触标注已由 readable-mimic 的 tools/label_contacts.py 针对当前偏移后的楼梯与 29DoF 机器人重新生成；
qpos/qvel 保持原数据。当前接触帧数为左脚 274、右脚 266，其他部位为 0。
旧膝盖标签中的无效距离见证点被剔除。几何标注包含速度与最短接触段检查，不代表动态承重真值。
修改楼梯或机器人后须重新运行标注工具。
