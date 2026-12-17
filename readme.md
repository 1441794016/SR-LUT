# 1. 论文原文

《Practical Single-Image Super-Resolution Using Look-Up Table》

# 2. 复现进度

**Training Deep SR Network**  ***√*** 

**Transferring to LUT**   ***√***

**Testing Using SR-LUT**   ***√***

# 3. 实验结果

在仓库自带的 Set14 ×4 数据上评估平均 PSNR（HR 与 SR 按左上角对齐裁剪）：

| 方法 | PSNR (dB) |
| --- | --- |
| 修复前的 `LUT.npy` | 19.21 |
| 旋转感知 SR-LUT（当前 `LUT.npy`） | 24.74 |
| SRNet 直接推理（`compute_sr`，4 方向旋转集成） | 24.74 |
| 双三次插值（PIL bicubic） | 24.23 |

# 4. 主要修复

- `getLUT.py`：构造 LUT 时输入的采样像素是 0–255，而训练时图像归一化到 [0, 1]，导致 LUT 完全失真；现在先除以 255 再送入网络，并把输出还原到 0–255 像素单位。改为批量构造，并保存 4 个方向的 LUT（shape `(4, 17, 17, 17, 17, 4, 4)`），以准确复现 `compute_sr` 的旋转集成。
- `testLUT.py`：修复 `np.resize` 把 HR 平铺错位的问题（改为对齐裁剪）；修复 255 端点的插值区间；向量化推理并输出平均 PSNR。
- `train_SR.py`：修复 PSNR 在 uint8 上计算溢出的问题（原来测试 PSNR 约为 861 dB）；测试时不再 resize HR 而是对齐裁剪；按平均 PSNR 保存最优模型；导入时不再依赖 matplotlib。
- `model/SR.py`：将 `compute_sr` 移入模型模块，训练与 LUT 转换共用。

注：仓库中的 `SRtest.png` 是旧代码用错误的 PSNR 计算得到的曲线；重新训练时会被正确的测试 PSNR 覆盖。

# 5. 使用方法

```bash
python getLUT.py --model best.pth --output LUT.npy
python testLUT.py --lut LUT.npy --no-save
```

# 6. 后续优化建议

当前 SRNet 在 Set14 上的直接推理为 24.74 dB，仅略高于双三次插值的 24.23 dB，模型本身的泛化能力仍有较大提升空间（例如在 DIV2K 上更充分地训练、调整学习率/训练轮数、使用更强的网络结构等）。
