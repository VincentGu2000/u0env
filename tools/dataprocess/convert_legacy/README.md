# 存量旧数据转换工具

旧版 episode（逐帧 pkl + jpg/png/npy）转 episode-v2（frames.pkl 流 + mp4 + 声呐逐帧嵌入），
以及转换后深度图的 8 位量化。仅服务存量旧数据；线上采集器已直接产出 episode-v2，
深度图在采集时即完成 8 位量化，新数据不再需要本目录任何步骤。

## 文件说明
- convert_v1_to_v2.py：单条或批量转换加核验，含视频 PSNR 抽样、深度与声呐逐字节比对
- convert_inplace_batch.py：原地批量驱动，转一条验一条、通过即删源，支持断点续跑
- requant_dcam_8bit.py：深度量化，uint16 毫米转 uint8 8mm 级，就地覆盖
- scan_dtype.py：深度 png dtype 审计，快速抽查量化覆盖情况
- episode_writer_snapshot.py：采集器快照（原 vla_data_collector.py），供转换器 import EpisodeWriter；
  与主仓采集器已分叉，保留 dcam_file 搬移旧深度 png 的离线转换入口，主仓已删除该入口

## 使用顺序
原地批量转换（convert_inplace_batch.py），之后对产物做深度量化（requant_dcam_8bit.py）。
