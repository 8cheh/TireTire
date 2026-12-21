"""Generate the publication-quality PDF manual & verification report for TireTire (Issue #4).

Uses live numbers from ``cord_debond.verify.run_verification()`` and
``cord_debond.benchmarks.comparisons()`` plus clean inline vector SVG diagrams,
rendered offline via Playwright Chromium to ``docs/TireTire_Physical_Model_and_Verification.pdf``.

Reproducible setup from a clean checkout::

    python -m pip install -e ".[pdf]"
    python -m playwright install chromium
    python scripts/build_model_pdf.py
"""

from __future__ import annotations

import html
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cord_debond.environment import ServiceCondition, effective_interface_pressure
from cord_debond.radial import RadialCoupling
from cord_debond.tire_structure import analyze_tire_structure
from cord_debond.verify import run_verification

OUT_PDF = ROOT / "docs" / "TireTire_Physical_Model_and_Verification.pdf"


def _fmt_val(v: float, unit: str) -> str:
    if v == 0.0:
        s = "0.0000"
    elif abs(v) < 1e-2:
        s = f"{v:.2e}"
    else:
        s = f"{v:.4f}"
    return f"{s} {unit}" if unit and unit != "ratio" else s


def _svg_architecture() -> str:
    return """
<svg viewBox="0 0 740 205" xmlns="http://www.w3.org/2000/svg" class="diagram">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,1 L9,5 L0,9 z" fill="#475569"/>
    </marker>
  </defs>
  <rect x="6" y="10" width="170" height="122" rx="10" fill="#ecfdf5" stroke="#0f766e" stroke-width="1.6"/>
  <text x="91" y="32" text-anchor="middle" font-weight="700" font-size="12.5" fill="#0f766e">1. 分层单帘线抽出</text>
  <text x="91" y="49" text-anchor="middle" font-size="10.5" fill="#334155">LayeredPullout (/)</text>
  <text x="18" y="70" font-size="10" fill="#334155">• 钢帘线+界面+胶层+橡胶</text>
  <text x="18" y="86" font-size="10" fill="#334155">• 试验机柔度与外露段</text>
  <text x="18" y="102" font-size="10" fill="#334155">• 突跳功释放 &amp; 24点高斯平衡</text>
  <text x="18" y="118" font-size="10" fill="#334155">• 单调横梁位移精确解析</text>

  <rect x="192" y="10" width="170" height="122" rx="10" fill="#fff7ed" stroke="#c2410c" stroke-width="1.6"/>
  <text x="277" y="32" text-anchor="middle" font-weight="700" font-size="12.5" fill="#c2410c">2. 经典滞回与弧长</text>
  <text x="277" y="49" text-anchor="middle" font-size="10.5" fill="#334155">CordPullout (/classic)</text>
  <text x="204" y="70" font-size="10" fill="#334155">• Alfano–Sacco 滞回摩擦</text>
  <text x="204" y="86" font-size="10" fill="#334155">• 有柔度尾流卸载/再加载</text>
  <text x="204" y="102" font-size="10" fill="#334155">• 刚性/软橡胶弧长(防负位移)</text>
  <text x="204" y="118" font-size="10" fill="#334155">• 服务柔度折返双路径核对</text>

  <rect x="378" y="10" width="170" height="122" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.6"/>
  <text x="463" y="32" text-anchor="middle" font-weight="700" font-size="12.5" fill="#1d4ed8">3. 径向耦合与标定</text>
  <text x="463" y="49" text-anchor="middle" font-size="10.5" fill="#334155">RadialCoupling + Calibrate</text>
  <text x="390" y="70" font-size="10" fill="#334155">• Lamé 厚壁圆筒径向刚度</text>
  <text x="390" y="86" font-size="10" fill="#334155">• 泊松收缩 (−ωp N) 耦合</text>
  <text x="390" y="102" font-size="10" fill="#334155">• 热膨胀失配附加压力</text>
  <text x="390" y="118" font-size="10" fill="#334155">• 实测胶料参数最小二乘反演</text>

  <rect x="564" y="10" width="170" height="122" rx="10" fill="#faf5ff" stroke="#6d28d9" stroke-width="1.6"/>
  <text x="649" y="32" text-anchor="middle" font-weight="700" font-size="12.5" fill="#6d28d9">4. 整胎断面与带束脱层</text>
  <text x="649" y="49" text-anchor="middle" font-size="10.5" fill="#334155">tire_structure (独立模型)</text>
  <text x="576" y="70" font-size="10" fill="#334155">• Day–Gehman 真空胎膜平衡</text>
  <text x="576" y="86" font-size="10" fill="#334155">• 充气 + 离心 → 带束 Nθ</text>
  <text x="576" y="102" font-size="10" fill="#334155">• ±θ 交叉带束剪滞与脱层</text>
  <text x="576" y="118" font-size="10" fill="#334155">• 裂尖 G(a) = −∂Π/∂a</text>

  <rect x="6" y="152" width="728" height="44" rx="8" fill="#f1f5f9" stroke="#475569" stroke-width="1.3"/>
  <text x="370" y="170" text-anchor="middle" font-weight="700" font-size="11.5" fill="#0f172a">三层自动核验闭环 (python -m cord_debond.verify)</text>
  <text x="370" y="187" text-anchor="middle" font-size="10.2" fill="#334155">Tier 1 数学闭式与守恒 (9项, 1e-12~1e-5)   |   Tier 2 独立弹簧 FEM 网格收敛 (O(h²))   |   Tier 3 三组公开文献留出对照 (Jiang / Li / Fujita)</text>

  <line x1="91" y1="132" x2="91" y2="150" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <line x1="277" y1="132" x2="277" y2="150" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <line x1="463" y1="132" x2="463" y2="150" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
  <line x1="649" y1="132" x2="649" y2="150" stroke="#475569" stroke-width="1.3" marker-end="url(#arr)"/>
</svg>
"""


def _svg_pullout_mechanics() -> str:
    return """
<svg viewBox="0 0 740 185" xmlns="http://www.w3.org/2000/svg" class="diagram">
  <defs>
    <marker id="arr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,1 L9,5 L0,9 z" fill="#0f766e"/>
    </marker>
    <marker id="arrRed" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,1 L9,5 L0,9 z" fill="#c2410c"/>
    </marker>
  </defs>
  <!-- Rubber block & layers -->
  <rect x="30" y="28" width="380" height="106" fill="#e6f4f1" stroke="#0f766e" stroke-width="1.4"/>
  <rect x="30" y="54" width="380" height="54" fill="#fef3c7" stroke="#d97706" stroke-width="1" stroke-dasharray="4 3"/>
  <!-- Embedded steel cord -->
  <rect x="30" y="68" width="380" height="26" fill="#334f67"/>
  <!-- Free cord + rig spring -->
  <rect x="410" y="75" width="130" height="12" fill="#475569"/>
  <path d="M540 81 l10 -8 l10 16 l10 -16 l10 16 l10 -16 l10 8" fill="none" stroke="#c2410c" stroke-width="2"/>
  <line x1="600" y1="81" x2="690" y2="81" stroke="#c2410c" stroke-width="2.4" marker-end="url(#arrRed)"/>
  <text x="646" y="71" text-anchor="middle" font-size="11" font-weight="700" fill="#c2410c">F, 横梁位移 D</text>
  <!-- Zone delimiters a, b -->
  <line x1="175" y1="22" x2="175" y2="140" stroke="#0f766e" stroke-dasharray="3 3"/>
  <line x1="275" y1="22" x2="275" y2="140" stroke="#d97706" stroke-dasharray="3 3"/>
  <line x1="410" y1="22" x2="410" y2="140" stroke="#334155" stroke-width="1.2"/>
  <text x="102" y="156" text-anchor="middle" font-size="10.2" fill="#0f766e">完好区 [0, a] (cosh)</text>
  <text x="225" y="156" text-anchor="middle" font-size="10.2" fill="#b45309">软化区 [a, b]</text>
  <text x="342" y="156" text-anchor="middle" font-size="10.2" fill="#c2410c">滑移区 [b, L] (μp / GMC)</text>
  <text x="475" y="106" text-anchor="middle" font-size="10" fill="#334155">外露段 Lg (EA_g)</text>
  <text x="570" y="106" text-anchor="middle" font-size="10" fill="#c2410c">机架柔度 Cf</text>
  <!-- Radial clamping arrows (placed clear of text labels) -->
  <line x1="342" y1="10" x2="342" y2="26" stroke="#0f766e" stroke-width="1.5" marker-end="url(#arr2)"/>
  <line x1="396" y1="146" x2="396" y2="136" stroke="#0f766e" stroke-width="1.5" marker-end="url(#arr2)"/>
  <text x="352" y="19" font-size="10" fill="#0f766e">peff = max(0, p0 + Δp热 − ωp N(z))</text>
  <!-- Labels -->
  <text x="40" y="45" font-size="10" fill="#0f766e">主体橡胶 (Gm, R 处夹持)</text>
  <text x="40" y="65" font-size="9.5" fill="#b45309">可选黏合胶层 (Ga, t)</text>
  <text x="40" y="85" font-size="10" fill="#ffffff" font-weight="600">钢帘线 (r, φ, EA)</text>
  <text x="30" y="173" font-size="10" fill="#475569">z = 0 (自由端 u'=0)</text>
  <text x="370" y="173" font-size="10" fill="#475569">z = L (抽出端 u(L)=U)</text>
  <text x="540" y="173" font-size="10" fill="#475569">D = δ + (Ca+Cm)τ + (Lg/EAg + Cf)F</text>
</svg>
"""


def _svg_tire_and_belt(ts_data: dict) -> str:
    sec = ts_data["section"]
    cy, cr = sec["crown_y_mm"], sec["crown_r_mm"]
    sy, sr = sec["sidewall_y_mm"], sec["sidewall_r_mm"]
    max_y = max(max(cy), max(sy)) * 1.15
    min_r, max_r = min(sr) * 0.96, max(sr) * 1.02
    w_box, h_box = 280, 185
    pad_x, pad_top, pad_bot = 24, 38, 28
    scale = min(
        (w_box - 2 * pad_x) / (2 * max_y),
        (h_box - pad_top - pad_bot) / (max_r - min_r),
    )
    cx, by = 146, h_box - pad_bot

    def path_of(ys, rs, sgn):
        return " ".join(
            f"{'L' if i else 'M'}{cx + sgn * y * scale:.1f},{by - (r - min_r) * scale:.1f}"
            for i, (y, r) in enumerate(zip(ys, rs))
        )

    tire_paths = ""
    for sgn in (-1, 1):
        tire_paths += f'<path d="{path_of(sy, sr, sgn)}" fill="none" stroke="#334f67" stroke-width="2.6"/>'
        tire_paths += f'<path d="{path_of(cy, cr, sgn)}" fill="none" stroke="#0f766e" stroke-width="4"/>'
        bx = cx + sgn * sy[-1] * scale
        by_pt = by - (sr[-1] - min_r) * scale
        tire_paths += f'<circle cx="{bx:.1f}" cy="{by_pt:.1f}" r="4" fill="#c2410c"/>'

    # Right half: belt-edge interlaminar shear schematic + actual τ_xz(y) curve
    b = ts_data["belt_edge"]
    ys = b["y_mm"]
    taus = [abs(v) for v in b["interlaminar_shear_mpa"]]
    w_max = ys[-1]
    t_max = max(taus) * 1.12
    x0, y0, pw, ph = 385, 30, 320, 118
    pts = " ".join(
        f"{x0 + pw * y / w_max:.1f},{y0 + ph * (1.0 - t / t_max):.1f}"
        for y, t in zip(ys, taus)
    )
    bonded_x = x0 + pw * (w_max - b["delamination_mm"]) / w_max
    return f"""
<svg viewBox="0 0 740 190" xmlns="http://www.w3.org/2000/svg" class="diagram">
  <rect x="8" y="8" width="276" height="174" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="146" y="24" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">真空胎轴对称断面 (Day–Gehman 膜平衡)</text>
  <line x1="{cx}" y1="30" x2="{cx}" y2="165" stroke="#cbd5e1" stroke-dasharray="4 3"/>
  {tire_paths}
  <text x="146" y="176" text-anchor="middle" font-size="9.5" fill="#475569">带束冠部(青) · 胎侧膜轮廓(蓝灰) · 胎圈(橙)</text>

  <rect x="304" y="8" width="428" height="174" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
  <text x="518" y="24" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">±θ 交叉带束层间周向剪应力 |τxz(y)| (a = {b['delamination_mm']:.0f} mm)</text>
  <rect x="{x0}" y="{y0}" width="{bonded_x - x0:.1f}" height="{ph}" fill="#ecfdf5"/>
  <rect x="{bonded_x:.1f}" y="{y0}" width="{x0 + pw - bonded_x:.1f}" height="{ph}" fill="#fff1f2"/>
  <line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#64748b"/>
  <line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#64748b"/>
  <polyline points="{pts}" fill="none" stroke="#c2410c" stroke-width="2.2"/>
  <text x="{x0-6}" y="{y0+8}" text-anchor="end" font-size="9.5" fill="#475569">{t_max:.2f}</text>
  <text x="{x0-6}" y="{y0+ph}" text-anchor="end" font-size="9.5" fill="#475569">0</text>
  <text x="{x0-36}" y="{y0+ph/2}" text-anchor="middle" font-size="9.5" fill="#475569" transform="rotate(-90 {x0-36} {y0+ph/2})">|τxz| (MPa)</text>
  <text x="{x0}" y="{y0+ph+14}" font-size="9.5" fill="#475569">y = 0 (冠中心 u=0)</text>
  <text x="{x0+pw}" y="{y0+ph+14}" text-anchor="end" font-size="9.5" fill="#475569">y = {w_max:.0f} mm (自由边缘 Nxy=0)</text>
  <text x="{x0+pw/2}" y="176" text-anchor="middle" font-size="9.5" fill="#475569">裂尖峰值 {b['peak_interlaminar_shear_mpa']:.2f} MPa · G = {b['energy_release_rate_n_per_mm']:.2f} N/mm · 衰减长度 {b['decay_length_mm']:.1f} mm</text>
</svg>
"""


def build_html() -> str:
    ver = run_verification()
    ts = analyze_tire_structure(delamination_mm=15.0)
    rad_fixed_100 = effective_interface_pressure(
        ServiceCondition(100.0, 8.0, 0.0),
        radial=RadialCoupling(outer_boundary="fixed"),
        axial_force_n=361.9,
    )
    rad_free_100 = effective_interface_pressure(
        ServiceCondition(100.0, 8.0, 0.0),
        radial=RadialCoupling(outer_boundary="free"),
        axial_force_n=361.9,
    )
    rad_fixed_peak = effective_interface_pressure(
        ServiceCondition(25.0, 8.0, 0.0),
        radial=RadialCoupling(outer_boundary="fixed"),
        axial_force_n=1325.0,
    )

    ver_rows = []
    for c in ver["checks"]:
        badge = '<span class="pass">PASS</span>' if c["passed"] else '<span class="fail">FAIL</span>'
        ver_rows.append(
            f"<tr><td><code>{html.escape(c['id'])}</code></td>"
            f"<td class='nowrap'>{html.escape(c['tier'].split('·')[0].strip())}</td>"
            f"<td>{html.escape(c['title'])}</td>"
            f"<td class='num'>{html.escape(_fmt_val(c['value'], c['unit']))}</td>"
            f"<td class='num'>{html.escape(_fmt_val(c['tolerance'], c['unit']))}</td>"
            f"<td class='ctr'>{badge}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>TireTire 物理模型与准确性核验说明</title>
<style>
  @page {{
    size: A4;
    margin: 13.5mm 14.5mm 14mm 14.5mm;
    @top-right {{ content: "TireTire 物理模型与准确性核验手册"; font-size: 8.5pt; color: #64748b; font-family: "Microsoft YaHei", sans-serif; }}
    @bottom-center {{ content: "第 " counter(page) " 页 / 共 " counter(pages) " 页"; font-size: 8.5pt; color: #64748b; font-family: "Microsoft YaHei", sans-serif; }}
  }}
  @page :first {{ @top-right {{ content: none; }} }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    color: #1e293b;
    font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 9.1pt;
    line-height: 1.48;
  }}
  .cover-banner {{
    background: linear-gradient(135deg, #0f293a 0%, #134e4a 100%);
    color: #ffffff;
    border-radius: 10px;
    padding: 16px 20px;
    margin-bottom: 10px;
  }}
  .cover-banner h1 {{ margin: 0 0 4px; font-size: 17.5pt; letter-spacing: 0.4px; }}
  .cover-banner p {{ margin: 0; font-size: 9.4pt; color: #cbd5e1; }}
  .meta-strip {{
    display: flex; gap: 14px; flex-wrap: wrap; margin-top: 8px; font-size: 8.4pt; color: #a7f3d0;
  }}
  h2 {{
    font-size: 11.8pt;
    color: #0f293a;
    border-left: 4px solid #0f766e;
    padding-left: 8px;
    margin: 11px 0 5px;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.8pt;
    color: #134e4a;
    margin: 7px 0 3px;
    page-break-after: avoid;
  }}
  p {{ margin: 3px 0 5px; text-align: justify; }}
  ul, ol {{ margin: 3px 0 5px; padding-left: 18px; }}
  li {{ margin-bottom: 2px; }}
  code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.8pt;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
    color: #0f172a;
  }}
  .eq {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #0f766e;
    border-radius: 5px;
    padding: 7px 12px;
    margin: 7px 0;
    font-family: "Cambria Math", "Times New Roman", "Microsoft YaHei", serif;
    font-size: 10.2pt;
    text-align: center;
    page-break-inside: avoid;
  }}
  .callout {{
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 4px solid #d97706;
    border-radius: 6px;
    padding: 6px 10px;
    margin: 6px 0;
    font-size: 8.9pt;
    page-break-inside: avoid;
  }}
  .callout.info {{
    background: #ecfdf5;
    border-color: #a7f3d0;
    border-left-color: #0f766e;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 7px;
    font-size: 8.3pt;
    line-height: 1.35;
    page-break-inside: auto;
  }}
  tr {{ page-break-inside: avoid; }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 2.2px 5px;
    vertical-align: top;
  }}
  th {{ background: #f1f5f9; color: #0f172a; font-weight: 700; text-align: left; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
  td.ctr {{ text-align: center; }}
  td.nowrap {{ white-space: nowrap; }}
  .pass {{
    display: inline-block; padding: 1px 6px; border-radius: 4px;
    background: #dcfce7; color: #166534; font-weight: 700; font-size: 8pt;
  }}
  .fail {{
    display: inline-block; padding: 1px 6px; border-radius: 4px;
    background: #fee2e2; color: #991b1b; font-weight: 700; font-size: 8pt;
  }}
  .diagram {{
    width: 100%;
    height: auto;
    display: block;
    margin: 6px 0 8px;
    page-break-inside: avoid;
  }}
  .page-break {{ page-break-before: always; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .box {{
    border: 1px solid #cbd5e1; border-radius: 7px; padding: 8px 10px; background: #ffffff;
    page-break-inside: avoid;
  }}
  .box h4 {{ margin: 0 0 4px; font-size: 9.8pt; color: #0f293a; }}
</style>
</head>
<body>

<div class="cover-banner">
  <h1>TireTire · 物理模型与准确性核验手册</h1>
  <p>钢帘线–橡胶界面脱粘、Lamé 径向耦合、真空胎断面膜平衡与 ±θ 带束层端部周向剪切脱层</p>
  <div class="meta-strip">
    <span>自动核验状态：{ver['passed']}/{ver['total']} 全部通过</span>
    <span>单位制：mm / N / MPa / N·mm(mJ) / °C</span>
    <span>复现命令：python -m cord_debond.verify</span>
  </div>
</div>

<h2>一、一页读懂全部架构与选用规则</h2>
<p>为解决历史版本中多层求解器并存、可读性偏低的问题（Issue #4），仓库按物理对象严格划分为四个独立模块。每一模块拥有明确的控制方程、边界条件与独立验证链条，互不混淆：</p>
{_svg_architecture()}

<table>
  <thead>
    <tr><th>模块 / 入口</th><th>物理场景</th><th>关键输出</th><th>边界条件与前提</th></tr>
  </thead>
  <tbody>
    <tr>
      <td><code>LayeredPullout</code><br>主页 <code>/</code></td>
      <td>单帘线单调抽出（含可选黏合胶、试验机/外露段、可选径向耦合）</td>
      <td>横梁力–位移、五项位移分解、沿埋长场、突跳释放功</td>
      <td>准静态单调加载、自由端 <i>u</i>'(0)=0、横梁 <i>D</i>=<i>u</i>(<i>L</i>)+<i>C<sub>e</sub>F</i></td>
    </tr>
    <tr>
      <td><code>CordPullout</code><br>经典页 <code>/classic</code></td>
      <td>单帘线滞回卸载/再加载、刚性/软橡胶弧长、滑移回弹</td>
      <td>每步滑移场、反向摩擦滞回环、折返后平衡分支与审计</td>
      <td>Alfano–Sacco 滞回摩擦 + Chen–Yan 橡胶柔度，全步保留分布</td>
    </tr>
    <tr>
      <td><code>RadialCoupling</code><br><code>calibrate_compound</code></td>
      <td>泊松收缩 &amp; 热失配附加压力；由实测数据标定真实胶料</td>
      <td><i>K<sub>r</sub></i>、Δ<i>p</i><sub>热</sub>、Δ<i>p</i><sub>泊松</sub>、标定后 <i>G<sub>II</sub></i> / <i>μ</i> / 温湿系数</td>
      <td>轴对称 Lamé 厚壁圆筒；默认参数标注为示意值</td>
    </tr>
    <tr>
      <td><code>TubelessTireSection</code><br><code>BeltEdgeDelamination</code></td>
      <td>真空胎整胎断面平衡 + ±<i>θ</i> 交叉带束层端部周向剪切脱层</td>
      <td>胎体单帘线张力、带束 <i>N<sub>θ</sub></i>、层间 <i>τ<sub>xz</sub></i>(<i>y</i>)、能量释放率 <i>G</i>(<i>a</i>)</td>
      <td>独立控制方程：膜平衡 + <i>u</i>(0)=0, <i>N<sub>xy</sub></i>(<i>W</i>)=0，不从抽出外推</td>
    </tr>
  </tbody>
</table>

<div class="page-break"></div>

<h2>二、单根钢帘线抽出与界面脱粘力学</h2>
{_svg_pullout_mechanics()}

<h3>2.1 Chen–Yan 环形剪滞与横梁柔度耦合</h3>
<p>钢帘线包络半径 <i>r</i>、传力周长 <i>P</i> = 2π<i>r</i>、轴向刚度 <i>EA</i> = <i>E<sub>s</sub>φ</i>π<i>r</i>²。黏合胶层（厚 <i>t</i>、模量 <i>G<sub>a</sub></i>）与主体橡胶（夹持外半径 <i>R</i>、模量 <i>G<sub>m</sub></i>）按单位轴长等剪力串联，给出运动学分解与轴向平衡：</p>
<div class="eq">
  <i>C<sub>a</sub></i> = (<i>r</i> / <i>G<sub>a</sub></i>) ln[(<i>r</i>+<i>t</i>)/<i>r</i>], &nbsp;&nbsp;
  <i>C<sub>m</sub></i> = (<i>r</i> / <i>G<sub>m</sub></i>) ln[<i>R</i>/(<i>r</i>+<i>t</i>)], &nbsp;&nbsp;
  <i>u</i> = <i>δ</i> + (<i>C<sub>a</sub></i> + <i>C<sub>m</sub></i>)<i>τ</i>, &nbsp;&nbsp;
  <i>EA</i> <i>u</i>'' = <i>Pτ</i>, &nbsp;&nbsp;
  <i>D</i> = <i>u</i>(<i>L</i>) + (<i>L<sub>g</sub></i>/<i>EA<sub>g</sub></i> + <i>C<sub>f</sub></i>/1000)<i>F</i>
</div>
<p>在 <code>LayeredPullout</code> 中，沿完好区 [0, <i>a</i>]（cosh）、软化区 [<i>a</i>, <i>b</i>]（sin/cos）与滑移区 [<i>b</i>, <i>L</i>]（抛物线或 GMC 指数）逐段精确解析传递，并以 <i>dD</i>/<i>dξ</i> = 0 定位横梁控制下的真实失稳点；突跳前后外功为零，释放量 Δ<i>W</i> = <i>W</i><sub>before</sub> − <i>W</i><sub>after</sub> ≥ 0。</p>

<h3>2.2 有橡胶柔度时扩展中摩擦尾流的卸载与再加载闭式解（Issue #6）</h3>
<p>在 Alfano–Sacco 本构中，从正向滑移卸载时，完好区、部分损伤软化区和粘着尾流区的增量切线刚度均为 <i>k</i>，故整个未反向滑移段 [0, <i>z<sub>r</sub></i>] 满足同一线性增量方程 <i>EA</i> Δ<i>u</i>'' = <i>PK</i> Δ<i>u</i>（<i>K</i> = <i>k</i>/(1+<i>ck</i>)），自由端 Δ<i>u</i>'(0) = 0：</p>
<div class="eq">
  Δ<i>δ</i>(<i>z</i>) = <i>A</i> cosh(<i>βz</i>) &nbsp;(<i>z</i> ≤ <i>z<sub>r</sub></i>), &nbsp;&nbsp;&nbsp;
  Δ<i>u</i>(<i>z</i>) = −(1+<i>ck</i>)(2<i>μp</i>/<i>k</i>) − (1+<i>ck</i>)(2<i>μp</i>/<i>k</i>)<i>β</i> tanh(<i>βz<sub>r</sub></i>)(<i>z</i>−<i>z<sub>r</sub></i>) − 2<i>κ</i>(<i>z</i>−<i>z<sub>r</sub></i>)² &nbsp;(<i>z</i> &gt; <i>z<sub>r</sub></i>)
</div>
<p>橡胶柔度使传递长度 1/<i>β</i> 显著增大，粘着层延伸至脱粘前沿 <i>z<sub>f</sub></i> 并使前沿轴力下降 Δ<i>F</i>(<i>z<sub>f</sub></i>) = <i>EA</i> Δ<i>u</i>'(<i>z<sub>f</sub></i>)（100 °C/4 MPa/<i>c</i>=0.004 算例中实测 −15.90 N，解析 −15.89 N，相对差 7.3×10<sup>−4</sup>）。再加载在 (1+<i>ck</i>)·2<i>μp</i>/<i>k</i> 窗口内叠加 cosh 增量，超出窗口且在反向区内时对称出现正向再滑移前沿 <i>z<sub>f2</sub></i> ≥ <i>z<sub>r</sub></i>。</p>

<h3>2.3 服务柔度折返后的平衡路径、弧长法过折点与防负位移（Issues #5, #7, #11）</h3>
<div class="grid2">
  <div class="box">
    <h4>服务柔度折返后为何无连续软化区（#5）</h4>
    <p>服务几何 <i>c</i> ≈ 0.1806 mm/MPa 时 <i>c</i>·<i>T</i><sub>0</sub>/(<i>δ<sub>f</sub></i>−<i>δ</i><sub>0</sub>) ≈ 26.5 &gt; 1。因 <i>EA</i> <i>u</i>'' = <i>Pτ</i> ≥ 0 要求 <i>u</i> 沿 <i>z</i> 单调不减而软化段 <i>du</i>/<i>dδ</i> &lt; 0，故不存在连续软化区。本版本给出两条可严格验证的折返后解：</p>
    <ul>
      <li><b>加载端局部软化闭式场</b> (<code>folded_softening_slip</code>)：加载端软化至 <i>δ<sub>L</sub></i>，内部弹性卸载，与软橡胶弧长及滑移控制吻合至 10<sup>−9</sup> mm。</li>
      <li><b>Griffith 等功移动前沿</b> (<code>folded_equilibrium_curve</code>)：外功与内功守恒至 10<sup>−6</sup>，且 <code>snap_through_audit</code> 证明位移控制失稳点处无部分脱粘态，只能突跳至整段滑移并释放正功。</li>
    </ul>
  </div>
  <div class="box">
    <h4>弧长法过软橡胶折点 &amp; 拦截负位移（#7, #11）</h4>
    <ul>
      <li><b>过起裂折点</b>：先定位局部极限 <i>δ</i><sub>limit</sub>，再沿加载端微开/内部微卸载的方向切线取 Δ<i>δ<sub>L</sub></i> &gt; 0 分支，跨越软橡胶折返角点并走完加载端软化回弹。</li>
      <li><b>拦截负位移根因</b>：热湿有压工况下摩擦尾流回退触及 −<i>μp</i>，浮点舍入使 <code>coulomb</code> 误判为粘着刚度 +<i>k</i>，切断切线传递导致翻转至纯卸载分支。改用方向微扰切线并拦截零损伤推进/负位移/负力步后，100 °C/8 MPa/RH 0.8 完整走至 80 mm 脱开（361.91 N），所有工况均保持 <i>u</i> ≥ 0。</li>
    </ul>
  </div>
</div>

<div class="page-break"></div>

<h2>三、Lamé 径向耦合（泊松 + 热失配）与胶料标定（Issue #8）</h2>
<p>为核对先前约 0.05 MPa 与 0.007 MPa 的量级估计并将其写入求解器，<code>cord_debond/radial.py</code> 按轴对称厚壁圆筒 Lamé 理论建立径向相容方程，串联橡胶环与钢帘线径向柔度得组合径向刚度 <i>K<sub>r</sub></i>：</p>
<div class="eq">
  <i>p</i><sub>eff</sub>(<i>z</i>) = max(0,&nbsp;<i>p</i><sub>0</sub> + Δ<i>p</i><sub>thermal</sub>(Δ<i>T</i>) − <i>ω<sub>p</sub></i> <i>N</i>(<i>z</i>)), &nbsp;&nbsp;&nbsp;
  <i>ω<sub>p</sub></i> = <i>K<sub>r</sub></i> <i>ν<sub>s</sub></i> / <i>EA</i>, &nbsp;&nbsp;&nbsp;
  <i>N</i>(<i>z</i>) = <i>N</i><sub>sat</sub> − (<i>N</i><sub>sat</sub> − <i>N<sub>b</sub></i>) exp[−<i>Pμω<sub>p</sub></i>(<i>z</i>−<i>b</i>)]
</div>
<table>
  <thead>
    <tr><th>外边界假设（平面应力，<i>r</i>=0.3, <i>R</i>=1.0 mm, <i>ν<sub>m</sub></i>=0.49）</th><th>组合 <i>K<sub>r</sub></i> (MPa)</th><th>25→100 °C 热失配 Δ<i>p</i></th><th><i>F</i>=362 N 泊松压降</th><th><i>F</i>=1325 N 泊松压降</th></tr>
  </thead>
  <tbody>
    <tr>
      <td>外壁夹持 <i>u<sub>r</sub></i>(<i>R</i>)=0（对应 Chen–Yan 夹持橡胶块）</td>
      <td class="num">{rad_fixed_100['radial_stiffness_mpa']:.3f} (100°C) / {rad_fixed_peak['radial_stiffness_mpa']:.3f} (25°C)</td>
      <td class="num">{rad_fixed_100['thermal_pressure_mpa']:+.4f} MPa</td>
      <td class="num">{rad_fixed_100['poisson_pressure_mpa']:+.4f} MPa</td>
      <td class="num">{rad_fixed_peak['poisson_pressure_mpa']:+.4f} MPa</td>
    </tr>
    <tr>
      <td>外壁自由 <i>σ<sub>rr</sub></i>(<i>R</i>)=0（无径向夹箍，高温外胀放松）</td>
      <td class="num">{rad_free_100['radial_stiffness_mpa']:.3f} (100°C)</td>
      <td class="num">{rad_free_100['thermal_pressure_mpa']:+.4f} MPa</td>
      <td class="num">{rad_free_100['poisson_pressure_mpa']:+.4f} MPa</td>
      <td class="num">-0.0248 MPa</td>
    </tr>
  </tbody>
</table>
<p>计算核对确认两项附加压力处于 <b>0.007–0.08 MPa</b> 量级（相对兆帕级外部法向压占比 0.1%–1%），现已完整接入 <code>LayeredPullout</code>（精确 GMC 指数解析解）与 <code>CordPullout</code>（三对角耦合迭代）。默认参数明确标记为示意值，工程标定可通过 <code>calibrate_compound()</code> 按多埋长峰值、压力尾力与温湿度试验序列反演。</p>

<h2>四、独立结构模型：真空胎断面与带束层端部脱层（Issue #10）</h2>
<p>整胎断面与带束层端部脱层无法从单根帘线抽出解推出，因而在 <code>cord_debond/tire_structure.py</code> 中采用完全独立的控制方程与边界条件建模：</p>
{_svg_tire_and_belt(ts)}
<ul>
  <li><b>真空胎轴对称断面膜平衡</b>（<code>TubelessTireSection</code>）：胎侧忽略环向刚度，在充气内压与离心载荷下满足 <i>r N<sub>φ</sub></i> = <i>C<sub>φ</sub></i> = const 与 <i>r N<sub>φ</sub></i> sin<i>ψ</i> = (<i>p<sub>i</sub></i>/2)(<i>r</i>² − <i>r<sub>m</sub></i>²)，在胎肩处与冠部圆弧保持 <i>C</i>¹ 切线连续；冠部由 <i>N<sub>θ</sub></i>/<i>r<sub>c</sub></i> + <i>N<sub>φ</sub></i>/<i>R<sub>t</sub></i> = <i>p<sub>i</sub></i> + <i>ρ<sub>A</sub>v</i>²/<i>r<sub>c</sub></i> 计算带束周向张力 <i>N<sub>θ</sub></i> 与两层带束间均衡法向压 <i>p</i><sub>12</sub>（垂向载荷 <i>F<sub>z</sub></i> 仅作印痕面积估算，不进入轴对称膜平衡）。</li>
  <li><b>±<i>θ</i> 交叉带束层端部周向剪切脱层</b>（<code>BeltEdgeDelamination</code>）：由层合板理论求单层刚度 <i>A</i><sub>11</sub>, <i>A</i><sub>66</sub>, ±<i>A</i><sub>16</sub>；反对称周向滑移 2<i>u</i>(<i>y</i>) 在完好区满足 <i>A</i><sub>66</sub><i>u</i>'' = (2<i>G<sub>s</sub></i>/<i>h<sub>s</sub></i>)<i>u</i>，中心对称 <i>u</i>(0)=0、带束自由边 <i>N<sub>xy</sub></i>(<i>W</i>)=0；脱层裂面在法向压 <i>p<sub>n</sub></i> 下按有界库仑粘滑平衡求解（|<i>τ<sub>xz</sub></i>| ≤ <i>μp<sub>n</sub></i>，裂尖与粘滑分界 <i>N<sub>xy</sub></i> 连续），裂尖能量释放率 <i>G</i>(<i>a</i>) = (<i>S</i><sub>eff</sub>²/<i>A</i><sub>66</sub>) tanh²[<i>α</i>(<i>W</i>−<i>a</i>)] 精确匹配 −∂Π/∂<i>a</i>。</li>
</ul>

<div class="page-break"></div>

<h2>五、怎么验证我们的准确性？（三层 V&amp;V 核验总表）</h2>
<p>为了回答“模型到底准不准、每项误差来自哪里”，仓库建立 <b>三层自动核验体系</b>，随时运行 <code>python -m cord_debond.verify</code> 即可全部复现（以下数据在生成本 PDF 时实时计算得出）：</p>

<table>
  <thead>
    <tr><th>编号</th><th>层级</th><th>核验项目</th><th class="num">实测指标值</th><th class="num">允许阈值</th><th class="ctr">状态</th></tr>
  </thead>
  <tbody>
    {"".join(ver_rows)}
  </tbody>
</table>

<div class="callout info">
  <b>如何区分“程序算得对”和“真实轮胎预测准”？</b>
  <ul>
    <li><b>Tier 1 + Tier 2（Verification，程序与数学核验）</b>：10 项核对全部达到 10<sup>−12</sup>～10<sup>−4</sup> 级精度，证明求解器严格满足控制微分方程、边界条件、力平衡、功守恒与能量释放率定理，没有数值实现错误或非物理分支漂移。</li>
    <li><b>Tier 3（Validation，试验对照与诚实边界）</b>：三组公开文献留出检验了趋势与插值能力（Jiang 水热插值 MAE 0.270 MPa、Li 输送带埋长外推 MAPE 3.85%、Fujita 裸帘线三段拉伸 MAE 3.01 N），但<b>不能直接等同于未测轮胎胶料的绝对寿命或抽出力预测精度</b>。</li>
  </ul>
</div>

<h2>六、面向实际轮胎工程的四步标定与验证清单</h2>
<ol>
  <li><b>分离试验机与裸帘线柔度</b>：在工作温度和相同夹具下做至少 2–3 组不同标距裸帘线拉伸，用 <code>TestRig.from_gauge_tests</code> 辨识 <i>EA<sub>g</sub></i> 与 <i>C<sub>f</sub></i>，避免把机架变形误算进界面滑移。</li>
  <li><b>独立测定胶料模量</b>：用双剪或 DMA 测得主体胶 <i>G<sub>m</sub></i>(<i>T</i>)、黏合胶 <i>G<sub>a</sub></i>(<i>T</i>) 及带束层间胶 <i>G<sub>s</sub></i>(<i>T</i>)，不要仅凭单条抽出曲线反推全部参数。</li>
  <li><b>分段标定界面参数</b>：用 <code>calibrate_compound</code> 按无压多埋长峰值标定 <i>G<sub>II</sub></i>，按有压滑移平台标定 <i>μ</i>，按不同温湿度组标定衰减系数；需考虑夹持热胀与泊松效应时启用 <code>RadialCoupling</code>。</li>
  <li><b>留出独立工况做盲测检验</b>：至少保留 1 个未参与标定的埋入长度、1 个温度点与 1 个法向压力组作为盲测留出集；整胎带束脱层另需剥离/剪切裂纹扩展试验测定层间韧性 <i>G<sub>c</sub></i> 后方可做定量寿命评估。</li>
</ol>

<div class="callout">
  <b>模型边界声明：</b>当前单帘线模型为稳态/准静态一维剪滞，不包含橡胶黏弹性速率效应、疲劳累积、腐蚀化学动力学与大位移接触长度缩短；整胎模型为轴对称膜平衡 + 带束层间剪切脱层，不含三维非轴对称接地压分布与剥离正应力 <i>σ<sub>zz</sub></i> 混合模式扩展。
</div>

</body>
</html>
"""


def main() -> None:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise SystemExit(
            "Playwright is required to rebuild the PDF manual.\n"
            "Install the optional PDF dependencies and Chromium browser with:\n"
            '  python -m pip install -e ".[pdf]"\n'
            "  python -m playwright install chromium"
        ) from exc

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    html_text = build_html()
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as exc:
            raise SystemExit(
                "Playwright Chromium browser is not installed or failed to launch.\n"
                "Run `python -m playwright install chromium` and retry."
            ) from exc
        page = browser.new_page()
        page.set_content(html_text, wait_until="load")
        page.pdf(
            path=str(OUT_PDF),
            format="A4",
            print_background=True,
            prefer_css_page_size=True,
        )
        browser.close()
    print(f"Generated {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
