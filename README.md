# TireTire · 钢帘线–橡胶界面脱粘与轮胎带束层脱层

TireTire 提供一套经过分层核验的轮胎钢帘线–橡胶力学求解与交互实验平台，覆盖**单根钢帘线抽出**（含黏合胶层、试验机柔度、温湿度、库仑摩擦滞回、泊松收缩与热失配径向耦合）以及独立建模的**真空胎断面平衡**与**交叉带束层端部周向剪切脱层**。

> **想快速看懂全部物理模型与准确性验证？**
> - 一键运行全套 13 项准确性核验：`python -m cord_debond.verify`
> - 完整图文版 PDF 手册：[TireTire 物理模型与准确性核验说明 (PDF)](docs/TireTire_Physical_Model_and_Verification.pdf)
> - 单帘线抽出试验的[四页补充报告](results/physics/TireTire-0.4.0.pdf)与[双端传力、有限抽出和保持试验推导](PHYSICS.md)
> - 详细推导与文献对照：[MODEL.md](MODEL.md)

[模型总览与选用](#模型总览与选用) · [单帘线试验](#单帘线试验) · [快速开始](#快速开始) · [准确性核验](#准确性核验) · [径向耦合与胶料标定](#径向耦合与胶料标定) · [整胎断面与带束脱层](#整胎断面与带束脱层) · [经典求解器与算例](#经典求解器)

---

## 模型总览与选用

仓库包含四组职责清晰的独立物理模块，避免不同假设混在一起：

| 你想分析的问题 | 使用模块 / 页面 | 核心控制方程与边界条件 | 准确性核验方式 |
| --- | --- | --- | --- |
| **单根帘线单调抽出**（含双端试样、机架和外露段柔度、有限抽出与拉力上限） | `LayeredPullout` / 主页 `/` | 分段解析剪滞 + 横梁位移控制 $D = u(L) + C_e F$ + 可选 Gao–Mai–Cotterell 径向耦合 | 24 点 Gauss–Legendre 力平衡 ($<10^{-7}$ N)、功守恒 ($<5\times 10^{-5}$)、独立 161 节点弹簧 FEM ($<0.03$ N) |
| **单根帘线往返卸载、弧长回弹与滑移控制**（含软橡胶起裂折返） | `CordPullout` / 经典页 `/classic` | Alfano–Sacco 双线性内聚 + 滞回库仑摩擦 + Chen–Yan 橡胶剪切，Crisfield 弧长法（过折点 + 防负位移） | 弹性/软化/脱粘/四分之一波/有柔度尾流卸载再加载/折返后闭式场对照 |
| **泊松收缩、热失配附加压力与真实胶料标定** | `RadialCoupling`、`calibrate_compound` | 轴对称 Lamé 厚壁圆筒径向相容 + Gao–Mai–Cotterell 指数滑移尾流 + 最小二乘参数反演 | 独立径向 FDM 核对 Lamé 刚度 ($<2\times 10^{-4}$)、闭式尾力误差 $<10^{-6}$ |
| **真空胎整胎断面平衡与带束层端部周向剪切脱层** | `TubelessTireSection`、`BeltEdgeDelamination` / 主页「整胎与带束脱层」页签 | 独立控制方程：Day–Gehman 胎体膜平衡 $r N_\phi\sin\psi = \frac{p_i}{2}(r^2 - r_m^2)$ + Puppo–Evensen/Ebbott $\pm\theta$ 交叉带束剪滞 $A_{66} u'' = \frac{2G_s}{h_s}u$ | 断面平衡残差 $<10^{-10}$ N、$G(a) = -\partial\Pi/\partial a$ ($<10^{-8}$)、独立 1D FEM ($<2\times 10^{-4}$) |

---

## 快速开始

准备 **Python 3.11+** 与 **NumPy 2.0+**（求解器使用 [`numpy.trapezoid`](https://numpy.org/doc/stable/reference/generated/numpy.trapezoid.html)）：

```bash
git clone https://github.com/8cheh/TireTire.git
cd TireTire
python -m pip install "numpy>=2.0"
python -m cord_debond.platform
```

在浏览器打开 [http://localhost:8765](http://localhost:8765)。计算在本机运行，结束时按 `Ctrl+C`。

1. **抽出试验**（首页默认）：选择 **基准 · 含黏合胶层** 或 **试验机 · 外露 50 mm**，可在左侧开启 **径向压力耦合（外壁夹持 / 外壁自由 Lamé）**，查看横梁位移分解、沿埋长局部分布、24 点高斯力平衡误差并导出 CSV。
2. **整胎与带束脱层**（顶部第二个页签）：切换 **295/80R22.5 全钢载重胎** 或 **205/55R16 轿车胎**，查看真空胎半断面膜平衡轮廓、$\pm\theta$ 交叉带束层间周向剪应力 $\tau_{xz}(y)$ 以及端部脱层能量释放率 $G(a)$ 与韧性 $G_c$。
3. **保持试验**沿用最近计算成功的试样。在起裂前锁定横梁，查看拉力松弛、能量耗散和支承端位移。
4. **文献对照**提供 Jiang、Li、Fujita 的公开试验，以及 Chen 的 H 形抽出与 Yang 的松弛数据。实测读图点、标定和留出点分开标注。
5. **经典求解器**（[http://localhost:8765/classic](http://localhost:8765/classic)）：提供 **抽出 / 卸载再加载 / 刚性弧长 / 橡胶弧长 / 滑移回弹** 五条路径，**所有路径每一步均保留完整滑移分布**，曲线支持二维最近点点击，并明确显示回弹是否走完及终止原因。

## 单帘线试验

已安装 Python 和 NumPy 时，Windows 用户可以双击 [启动实验室.cmd](启动实验室.cmd)。启动器自动选择本机空闲端口并打开浏览器。只需看算例时，下载项目后用浏览器打开 [离线交互报告](results/physics/guide.html)，无需启动服务。

| 试验记录或目的 | 操作 | 适用范围 |
| --- | --- | --- |
| H 形两块胶之间的抽出试验 | 选择「H 形试样 · 25 / 50 mm」，切换试验端与支承端 | 两端同材质，支承端保持弹性。间隙只计一次 |
| 完全脱粘后继续抽离 | 选择「有限抽出 · 接触缩短」，对比半程和末步 | 以整段脱粘平衡态为基准，计入已抽离钢丝的伸长。可同时开启径向耦合 |
| 帘线可能先拉断 | 填入同批裸帘线的实测极限拉力 | 第一次达到上限即停止，填 0 表示未知 |
| 胶料松弛 | 进入「保持试验」，选择松弛谱和加载时间 | 只模拟起裂前的小变形保持，未把松弛外推到损伤阶段 |
| 峰值或摩擦尾段反演 | 关闭径向耦合，展开「从试验数据反演参数」 | 先核对峰值分支。尾段仅能识别恒定摩擦应力，不能分别识别压力和摩擦系数 |

**复核算例。** 选「有限抽出」，保持径向耦合关闭。在 8 MPa 的演示工况下，接触长度从 80 mm 缩至 40 mm 时，拉力从 361.91 N 降至 180.96 N，完全抽出后为 0 N。开启外壁夹持后，泊松收缩使整段滑动力变为 361.61 N。查看[七组算例](results/physics/cases.csv)、[全路径数据](results/physics/paths.csv)、[保持试验数据](results/physics/hold.csv)和[数值复核方法](PHYSICS.md)。

### 分层求解器与试验机柔度 Python 示例

```python
from cord_debond import LayeredPullout, Specimen, TestRig

rig = TestRig(free_length=50, frame_compliance=0.1)  # mm、mm/kN
model = LayeredPullout(Specimen(layer=0.1, layer_g=4.0), rig=rig)
for side in ("before", "after"):
    p = model.at(model.fold.travel, side=side)
    print(f"{side}  横梁 {p.travel:.4f} mm  试样端 {p.end:.4f} mm  {p.force:.2f} N")
```

同一横梁位置 `2.1595 mm`，试样端位移从 `1.4698` 跳至 `2.1595 mm`，力从 `572.30` 降到 `0 N`。多标距裸帘线拉伸标定可使用 `TestRig.from_gauge_tests(free_length, gauges, stiffness)`。

---

## 准确性核验

直接运行内置核验脚本，复现全部三层核对（数学守恒 + 独立网格收敛 + 公开文献留出）：

```bash
python -m cord_debond.verify
```

- **第一层（数学与守恒核对，9 项）**：覆盖含橡胶剪切弹性解、有橡胶柔度扩展尾流卸载/再加载与前沿力变化、软橡胶起裂折返后弧长路径 vs 闭式场、服务柔度 Griffith 等功守恒与突跳审计、热湿有压刚性弧长防负位移保护、分层 + 试验机功守恒、Lamé 径向耦合 Gao–Mai–Cotterell 尾力、真空胎断面膜平衡以及带束层端部脱层 $G(a) = -\partial\Pi/\partial a$ 与独立 FEM。
- **第二层（独立网格收敛，1 项）**：独立组装 41 → 81 → 161 节点弹簧有限元，反力误差按 $O(h^2)$ 从 `0.422 N → 0.109 N → 0.0255 N` 收敛。
- **第三层（公开试验留出对照，3 项）**：
  - [Fujita 等裸帘线拉伸（图 8、9）](https://www.nipponsteel.com/en/tech/report/nsc/pdf/103-21.pdf#page=3)：7 个留出点单段 / 两段 / 三段 MAE 分别为 `64.11` / `10.13` / `3.01 N`。
  - [Jiang 等轮胎水热浸泡（图 11）](https://www.mdpi.com/2073-4360/14/15/3098)：11 个留出点表观剪切强度 MAE `0.270 MPa`（MAPE `6.15%`），仅代表同序列已知端点间插值。
  - [Li 等输送带埋长（表 1）](https://doi.org/10.1155/2019/6926413)：50 mm 单点标定外推 70 / 80 / 100 mm，MAPE `3.85%`，MAE `230 N`（优于正比外推 `329 N`）。

---

## 径向耦合与胶料标定

默认参数均为**示意值**（`ILLUSTRATIVE_COMPOUND.calibrated == False`）。如需计入钢帘线泊松收缩与热膨胀失配附加压力，或按实测胶料数据标定参数：

```python
from cord_debond import (
    RadialCoupling,
    ServiceCondition,
    calibrate_compound,
    effective_interface_pressure,
    LayeredPullout,
    Specimen,
)

rc = RadialCoupling(outer_boundary="fixed")  # 或 "free"
cond = ServiceCondition(temperature_c=100, pressure_mpa=8.0, relative_humidity=0.0)
print(effective_interface_pressure(cond, radial=rc, axial_force_n=362.0))
model = LayeredPullout(Specimen(), cond, radial=rc)  # 滑移区自动切换为 Gao–Mai–Cotterell 指数解

# 按实测多埋长峰值、压力残余滑移力和温湿度峰值反演胶料参数
compound, report = calibrate_compound(
    name="MyCompound",
    source="lab pull-out series",
    peak_forces_by_length=[(25.0, 320.0), (50.0, 410.0), (80.0, 425.0)],
    sliding_forces_by_pressure=[(2.0, 90.5, 80.0), (8.0, 361.9, 80.0)],
)
```

核对结果：在 25 → 100 °C、362–1325 N 轴力下，泊松收缩压降约 `0.007–0.039 MPa`，热失配附加压力约 `-0.021 MPa`（外壁自由）至 `+0.077 MPa`（外壁夹持），与既有量级估计一致且已直接写入两套抽出求解器。

---

## 整胎断面与带束脱层

整胎断面平衡与带束层端部周向剪切脱层采用完全独立的几何、本构与边界条件，不从单根帘线抽出解直接外推。其中轴对称断面薄膜平衡由充气内压与离心载荷控制（`vertical_load_kn` 仅用于估算接地印痕面积，不改变轴对称断面合力）；脱层裂面在法向压 `interlaminar_pressure_mpa`（API 省略时默认取胎冠双带束均衡法向压）下按有界库仑粘滑平衡求解：

```python
from cord_debond import analyze_tire_structure

res = analyze_tire_structure(delamination_mm=10.0)
print("单根胎体帘线张力 (N):", res["section"]["summary"]["carcass_cord_tension_n"])
print("带束周向张力 Nθ (N/mm):", res["section"]["summary"]["belt_hoop_resultant_n_per_mm"])
print("带束边缘层间剪应力 (MPa):", res["belt_edge"]["peak_interlaminar_shear_mpa"])
print("端部脱层能量释放率 G (N/mm):", res["belt_edge"]["energy_release_rate_n_per_mm"])
```

---

## 经典求解器

经典求解器（`cord_debond/pullout.py` 与 `/classic`）使用 Alfano–Sacco 双线性内聚 + 滞回库仑摩擦及 Chen–Yan 橡胶剪切柔度。

```python
import numpy as np
from cord_debond import ServiceCondition, make_pullout, solve_pullout

displacements = np.linspace(0.0, 3.0, 13)  # mm
for pressure in (0, 2, 8):
    state = ServiceCondition(temperature_c=25, pressure_mpa=pressure, relative_humidity=0)
    curve = solve_pullout(make_pullout(state), displacements)
    print(f"{pressure} MPa  {curve.force[-1]:.2f} N  {curve.debond_length[-1]:.1f} mm")
```

```text
0 MPa  0.00 N  80.0 mm
2 MPa  90.48 N  80.0 mm
8 MPa  361.91 N  80.0 mm
```

需要每一步滑移分布时，传入空列表 `profiles = []` 即可用于 `solve_pullout`、`solve_arc_length` 和 `solve_interface_slip`。

### 全部经典算例与存档

![25 °C、干燥时，界面压力为 0、2、8 MPa 的抽出力随端位移变化的曲线](results/pressure_pullout.svg)

| 想观察的现象 | 页面模式 / Python 函数 | 示例曲线 |
| --- | --- | --- |
| 橡胶剪切对抽出力的影响 | [导出脚本](cord_debond/export_curves.py) / `solve_pullout` | [橡胶与刚性基体](results/baseline_pullout.svg) |
| 单个环境参数对抽出曲线的影响 | 抽出 / `solve_pullout` | [温度](results/temperature_pullout.svg) · [界面压力](results/pressure_pullout.svg) · [湿度](results/humidity_pullout.svg) |
| 脱粘后往返抽拉时的摩擦换向 | 卸载再加载 / `solve_pullout` | [往返路径](results/reversal_pullout.svg) |
| 刚性 / 软橡胶基体下的弧长回弹路径 | 刚性弧长 · 橡胶弧长 / `solve_arc_length` | [弧长路径](results/arc_length_pullout.svg) |
| 界面继续滑动时，抽出端位移如何折返 | 滑移回弹 / `solve_interface_slip` | [软化段回弹](results/softening_pullout.svg) |

在仓库根目录运行 `python -m cord_debond.export_curves` 可重新生成 [`results/index.html`](results/index.html) 及全部 CSV/SVG。

## 运行测试与重生成 PDF 手册

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m cord_debond.verify
```

如需从源码重新生成图文版 PDF 手册 [docs/TireTire_Physical_Model_and_Verification.pdf](docs/TireTire_Physical_Model_and_Verification.pdf)（核心求解器与 Web 服务本身不依赖 Playwright）：

```bash
python -m pip install -e ".[pdf]"
python -m playwright install chromium
python scripts/build_model_pdf.py
```
