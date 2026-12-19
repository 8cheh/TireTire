# TireTire · 帘线与橡胶的界面脱粘

TireTire 模拟一根钢帘线从橡胶中沿轴向抽出的过程。改变温度、界面压力和相对湿度，可以比较抽出力、脱粘长度和沿帘线的界面滑移分布。

**分层求解器**把横梁位移拆成界面滑移、黏合胶剪切、主体橡胶剪切、外露帘线伸长和机架变形。可逐步查看起裂、峰值、软化和突跳，导出曲线与局部分布。需要反复抽拉和弧长路径时可切换到经典求解器。

[快速开始](#快速开始) · [模型推导与适用范围](MODEL.md) · [文献对照](#文献对照) · [经典算例](#全部算例)

## 快速开始

准备 **Python 3.11+**，建议先激活虚拟环境。求解器用 [`numpy.trapezoid`](https://numpy.org/doc/stable/reference/generated/numpy.trapezoid.html) 积分，需要 **NumPy 2.0+**。

```bash
git clone https://github.com/8cheh/TireTire.git
cd TireTire
python -m pip install "numpy>=2.0"
python -m cord_debond.platform
```

在浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。计算在本机运行，使用期间请保持终端开启，结束时按 `Ctrl+C`。

1. 选择 **基准 · 含黏合胶层**，点 **峰值**。默认峰值为 **692.91 N**，对应端位移 **1.169 mm**。下方可以查看轴力、滑移或界面剪应力沿埋长的变化。
2. 点 **固定对比曲线**，切换到 **加压 · 摩擦滑移**。在 8 MPa 接触压力下，整段滑移后仍有 **361.91 N** 阻力。接触压力与轮胎充气压力不同。
3. 点 **重置**，拖动滑块到竖向虚线附近。用左右箭头查看同一位移下突跳前后的两个状态。**导出 CSV** 保存力–位移路径，**导出此步** 保存当前局部分布。

### 试验机位移和抽出端位移有多大区别？

保持基准试样，先点 **固定对比曲线**，再选 **试验机 · 外露 50 mm**。外露段和机架使初始表观刚度从 629.73 降到 358.01 N/mm。在这两个预设中，峰值力同为 692.91 N，峰值横梁位移从 1.169 增至 2.004 mm。跳前力也会改变。图的横轴始终表示横梁位移，图下方同时显示试样端位移。

```python
from cord_debond import LayeredPullout, TestRig

rig = TestRig(free_length=50, frame_compliance=0.1)  # mm、mm/kN
model = LayeredPullout(rig=rig)
for side in ("before", "after"):
    p = model.at(model.fold.travel, side=side)
    print(f"{side}  横梁 {p.travel:.4f} mm  试样端 {p.end:.4f} mm  {p.force:.2f} N")
```

同一横梁位置 2.1595 mm，试样端位移从 1.4698 增至 2.1595 mm，力从 572.30 降到 0 N。只用横梁行程估计界面滑移会高估起裂前的滑移。导出 CSV 中的 `end_mm` 仍表示试样端位移，`travel_mm` 是横梁行程。

有裸帘线多标距拉伸记录时，可用 `TestRig.from_gauge_tests(free_length, gauges, stiffness)` 从标距（mm）和对应的拉直段力–横梁位移斜率（N/mm）估计外露段 EA 和机架柔度。见 [模型和标定方法](MODEL.md#从试样端到试验机横梁)。

### 默认刚性装置下按试样端位移查询

```python
from cord_debond import LayeredPullout, Specimen

model = LayeredPullout(Specimen(layer=0.1, layer_g=4.0))
point = model.at(1.36)  # 单调加载至 1.36 mm
print(f"{point.force:.2f} N，完全脱粘 {model.L - point.b:.2f} mm")
print(model.fields(point, [0, 40, 80])["axial"])  # 三处的轴力，单位 N

for side in ("before", "after"):
    state = model.at(model.fold.end, side=side)
    print(f"{side}  {state.end:.4f} mm  {state.force:.2f} N")
```

基准算例在 1.36 mm 时为 637.73 N，已完全脱粘 9.17 mm。到 1.5433 mm 时，力从 436.55 N 跳到 0 N。查询跳点两侧请使用未舍入的 `model.fold.end`。`at` 不保留卸载历史。

## 文献对照

点击页面的 **文献对照**，或运行 `python -m cord_debond.benchmarks`。固定算例单独计算，不随首页试样参数变化。

- [裸帘线拉伸试验，图 8、9](https://www.nipponsteel.com/en/tech/report/nsc/pdf/103-21.pdf#page=3) 比较了单段、两段和三段刚度。7 个留出读图点的拉力平均绝对误差分别为 64.11、10.13、3.01 N。该对照只描述裸帘线加载，未用它替代硫化后的埋入段参数。
- [轮胎钢帘线水热试验，图 11](https://www.mdpi.com/2073-4360/14/15/3098) 的 11 个留出读图点，表观界面剪切强度平均绝对误差为 0.270 MPa。这里检验已知日期之间的插值，在 90 °C 组直接对强度插值更准。
- [输送带钢帘线试验，表 1](https://doi.org/10.1155/2019/6926413) 用 50 mm 埋长标定，在另外三个长度上峰值力平均绝对百分比误差为 3.85%。该试验只能作为埋长趋势的参考。

首页预设用于演示。几何假设、原始图表、标定方法、对照基线和测试见 [MODEL.md](MODEL.md)。特别是，以上误差不能代表新胶料的预测精度。

## 经典求解器

下文的命令行示例和归档图使用原版参数及求解路径。与分层预设相比，金属面积、强度、断裂能和摩擦动员规律均有区别，峰值不能直接比较。打开 [经典页面](http://127.0.0.1:8765/classic) 可复现这些算例。

**整段界面都脱粘了，为什么还要用力抽？** 下图中，抽出端位移达到 3 mm 时，三组算例的 80 mm 埋入段都已完全脱粘。界面压力为零时，抽出力降到零。压力为 8 MPa 时，滑动摩擦仍提供约 **362 N** 的阻力。

![25 °C、干燥时，界面压力为 0、2、8 MPa 的抽出力随端位移变化的曲线](results/pressure_pullout.svg)

[查看图中数据](results/pressure_pullout.csv) · [用 Python 复现](#用-python-复现)

1. 保持 **抽出** 模式、25 °C 和相对湿度 0，将界面压力调到 **8 MPa**。
2. 勾选 **叠上 25 °C 干燥无压力**，点击 **计算**，对比两条曲线脱粘前后的差异。
3. 分别点击横坐标约为 2 mm 和 3 mm 的位置，查看抽出力、脱粘长度和下方的滑移分布。

页面可调范围为 0–150 °C、0–12 MPa 和相对湿度 0–1（例如 `0.8` 表示 80%）。**界面压力**指橡胶作用在帘线表面的法向压力，不能直接用轮胎充气压力代替。

### 在命令行查看经典基准结果

```bash
python -m cord_debond
```

程序输出抽出端位移（mm）、抽出力（N）和脱粘长度（mm）。基准工况下，位移从 2.00 mm 增至 2.25 mm 时，抽出力从 1222.02 N 降到 0 N，脱粘长度从 0 增至 80 mm。

**为什么命令行和图中的峰值不同？** `peak_force` 取已保存各点中的最大值。命令行每隔 0.25 mm 取一点，得到 1222.02 N。[基准曲线](results/baseline_pullout.csv) 在极限位移的 99.5% 处多取了一点（约 2.158 mm），记录到 1318.44 N。比较峰值时，请先对齐采样位置。

## 用 Python 复现

在仓库根目录运行下面的代码。保持温度和湿度不变，只改变界面压力，比较图中三条曲线的终点。

```python
import numpy as np

from cord_debond import ServiceCondition, make_pullout, solve_pullout

displacements = np.linspace(0.0, 3.0, 13)  # mm
for pressure in (0, 2, 8):
    state = ServiceCondition(
        temperature_c=25, pressure_mpa=pressure, relative_humidity=0
    )
    curve = solve_pullout(make_pullout(state), displacements)
    print(f"{pressure} MPa  {curve.force[-1]:.2f} N  {curve.debond_length[-1]:.1f} mm")
```

```text
0 MPa  0.00 N  80.0 mm
2 MPa  90.48 N  80.0 mm
8 MPa  361.91 N  80.0 mm
```

可以用摩擦力核对最后一行。完全脱粘且整段正向滑动时，抽出力等于接触面积 `2πrL` 乘以残余剪应力 `μp`。代入帘线半径 0.3 mm、埋入长度 80 mm、摩擦系数 0.3 和压力 8 MPa，得到 **2π × 0.3 × 80 × 0.3 × 8 ≈ 361.91 N**。

### 区分端位移和界面滑移

橡胶也会发生剪切变形，因此抽出端移动 1 mm，并不意味着界面滑动了 1 mm。两者的关系为 `u = δ + cτ`，其中 `u` 是帘线位移，`δ` 是界面滑移，`c` 是橡胶剪切柔度，`τ` 是界面剪应力。刚性基体取 `c = 0`。

| `PulloutCurve` 字段 | 含义 |
| --- | --- |
| `end_slip` | 每一步的帘线抽出端位移（mm），包括滑移控制的结果 |
| `force` | 每一步的抽出力（N），反向滑动时可以为负 |
| `debond_length` | 每一步已完全脱粘的长度（mm），不含部分损伤区 |
| `z`、`slip` | 沿埋入段的坐标与最后一步的界面滑移（mm），`z[-1]` 对应抽出端 |

需要每一步的滑移分布时，先创建空列表 `profiles = []`，再调用 `solve_pullout(make_pullout(state), displacements, profiles=profiles)`。`profiles[i]` 对应第 `i` 个位移点。

## 全部算例

| 想观察的现象 | 页面模式 / Python 函数 | 示例曲线 |
| --- | --- | --- |
| 橡胶剪切对抽出力的影响 | [导出脚本](cord_debond/export_curves.py) / `solve_pullout` | [橡胶与刚性基体](results/baseline_pullout.svg) |
| 单个环境参数对抽出曲线的影响 | 抽出 / `solve_pullout` | [温度](results/temperature_pullout.svg) · [界面压力](results/pressure_pullout.svg) · [湿度](results/humidity_pullout.svg) |
| 脱粘后往返抽拉时的摩擦换向 | 卸载再加载 / `solve_pullout` | [往返路径](results/reversal_pullout.svg) |
| 刚性基体下的平衡路径 | 刚性弧长 / `solve_arc_length` | [弧长路径](results/arc_length_pullout.svg) |
| 界面继续滑动时，抽出端位移如何折返 | 滑移回弹 / `solve_interface_slip` | [软化段回弹](results/softening_pullout.svg) |

相邻两步的脱粘长度增量超过埋入长度的 20% 时，绘图程序会断开折线，避免把突跳画成连续过渡。页面的「刚性弧长」和「滑移回弹」只保留最后一步的滑移分布。

仓库已附带七组 SVG 图和同名 CSV 数据。下载后可直接在浏览器打开 [`results/index.html`](results/index.html) 浏览。要重新生成并覆盖这些文件，在仓库根目录运行 `python -m cord_debond.export_curves`。

## 经典模型与测试

[求解器](cord_debond/pullout.py) 用一维剪滞模型描述单根帘线，埋入端自由，另一端受拉。[界面模型](cord_debond/cohesive.py) 用双线性内聚律描述黏结和软化，库仑摩擦只作用于已损伤的部分。

在这组[环境参数](cord_debond/environment.py)下，升温或提高相对湿度都会降低橡胶剪切模量、界面强度和断裂能。**这些系数用于演示，尚未针对特定胶料标定。** 要预测实际试样的抽出力，需先用对应材料的试验数据标定参数。

运行[测试](tests)可检查界面本构、求解路径、环境响应、绘图和本地服务。

```bash
python -m pip install pytest
python -m pytest -q
```
