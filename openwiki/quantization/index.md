# 文件

- [在线 INT8 与量化数学参考](other-paths.md) - 区分在线 INT8 对照路径、RTN/SmoothQuant 数学参考实现与 compressed-tensors 正式 W8A8 的生产边界，并界定独立 W4A16 Triton 路径与已删除 Marlin 的关系。
- [compressed-tensors W8A8 INT8/FP8 工件与执行契约](w8a8.md) - 描述正式 W8A8 的 compressed-tensors 唯一血缘、QuantScheme 匹配、INT8/FP8 工件预检、producer fusion 与 GEMM 后端选择。
