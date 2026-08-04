from pathlib import Path
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.util import Inches, Pt

EMU_PER_INCH = 914400

ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "template_assets" / "PPT模板_转换版.pptx"
OUTPUT = ROOT / "PPT_刘锦潼_局部避障与路径重规划.pptx"

COLORS = {
    "blue": "0046A5",
    "red": "C00000",
    "black": "080808",
    "gray": "D9D9D9",
    "light": "F5F7FA",
    "blue_light": "EAF2FC",
    "orange_light": "FFF4E5",
    "green_light": "E8F6F0",
    "red_light": "FCEEEF",
    "green": "008F6B",
    "orange": "E58A16",
    "white": "FFFFFF",
    "dark": "102F50",
}


def rgb(value):
    return RGBColor.from_string(value)


def inches(value):
    return Inches(value)


def top_in(shape):
    return shape.top / EMU_PER_INCH


def left_in(shape):
    return shape.left / EMU_PER_INCH


def set_run_font(run, size, color="black", bold=False, name="Microsoft YaHei"):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = rgb(COLORS[color] if color in COLORS else color)


def set_shape_text(shape, text, size=18, color="black", bold=True,
                   align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE,
                   name="Microsoft YaHei"):
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.10)
    tf.margin_right = Inches(0.10)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_after = Pt(0)
    run = p.add_run()
    run.text = text
    set_run_font(run, size, color, bold, name)


def add_text(slide, text, x, y, w, h, size=14, color="black", bold=False,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE, name="Microsoft YaHei"):
    shape = slide.shapes.add_textbox(inches(x), inches(y), inches(w), inches(h))
    set_shape_text(shape, text, size, color, bold, align, valign, name)
    return shape


def style_shape(shape, fill="white", line="gray", width=1.0):
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(COLORS[fill] if fill in COLORS else fill)
    shape.line.color.rgb = rgb(COLORS[line] if line in COLORS else line)
    shape.line.width = Pt(width)
    return shape


def add_box(slide, x, y, w, h, title, detail="", fill="white", line="blue",
            title_color="blue", title_size=13, detail_size=9.5,
            title_bold=True):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                   inches(x), inches(y), inches(w), inches(h))
    style_shape(shape, fill, line, 0.9)
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.space_after = Pt(0)
    r = p.add_run()
    r.text = title
    set_run_font(r, title_size, title_color, title_bold)
    if detail:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        p2.space_before = Pt(1)
        p2.space_after = Pt(0)
        r2 = p2.add_run()
        r2.text = detail
        set_run_font(r2, detail_size, "black", False)
    return shape


def add_band(slide, x, y, w, h, text, fill="blue_light", color="blue", size=12):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                   inches(x), inches(y), inches(w), inches(h))
    style_shape(shape, fill, fill, 0.0)
    set_shape_text(shape, text, size, color, True, PP_ALIGN.LEFT)
    return shape


def add_arrow_h(slide, x, y, w=0.28, color="blue"):
    shape = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,
                                   inches(x), inches(y), inches(w), inches(0.16))
    style_shape(shape, color, color, 0.0)
    return shape


def add_arrow_down(slide, x, y, h=0.24, color="blue"):
    shape = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW,
                                   inches(x), inches(y), inches(0.18), inches(h))
    style_shape(shape, color, color, 0.0)
    return shape


def add_panel(slide, x, y, w, h, fill="white", line="gray", dash=False):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                   inches(x), inches(y), inches(w), inches(h))
    style_shape(shape, fill, line, 0.8)
    if dash:
        shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return shape


def delete_shape(shape):
    parent = shape._element.getparent()
    parent.remove(shape._element)


def find_header_shapes(slide):
    number = title = desc = None
    for shape in list(slide.shapes):
        text = shape.text.strip() if shape.has_text_frame else ""
        top = top_in(shape)
        left = left_in(shape)
        width = shape.width / EMU_PER_INCH
        if text and top < 0.75 and left < 1.35 and width < 1.1:
            number = shape
        elif text and top < 0.75 and left > 1.25:
            title = shape
        elif text and 0.95 < top < 1.25 and width > 10:
            desc = shape
    return number, title, desc


def prepare_template_slide(slide, page_no, title, description):
    number, title_shape, desc_shape = find_header_shapes(slide)
    if number is None or title_shape is None or desc_shape is None:
        raise RuntimeError("无法识别模板页的编号、标题或说明框")

    tf = number.text_frame
    tf.clear()
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.space_after = Pt(0)
    run = p.add_run()
    run.text = page_no
    set_run_font(run, 24, "white", False, "Arial Black")
    title_shape.width = inches(11.15)
    set_shape_text(title_shape, title, size=32, color="blue", bold=True,
                   align=PP_ALIGN.LEFT, name="思源黑体 CN Heavy")
    set_shape_text(desc_shape, description, size=23, color="black", bold=True,
                   align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.MIDDLE,
                   name="思源黑体 CN Bold")

    # 模板上方的说明框与页眉保留；原模板技术内容全部删除。
    for shape in list(slide.shapes):
        if shape in (number, title_shape, desc_shape):
            continue
        top = top_in(shape)
        if top >= 2.30 and top < 7.30:
            delete_shape(shape)


def add_small_caption(slide, text, x, y, w, color="blue", size=10):
    return add_text(slide, text, x, y, w, 0.22, size=size, color=color,
                    bold=True, align=PP_ALIGN.CENTER)

# Slide 1: clean two-layer module positioning.
def build_slide_one(slide):
    prepare_template_slide(
        slide,
        "3.1",
        "局部避障与路径重规划",
        "在环境障碍与节点失效并存时，实现局部安全运动与任务级目标接管。",
    )
    add_panel(slide, 0.65, 2.38, 7.78, 4.72, fill="white", line="gray")
    add_band(slide, 0.86, 2.58, 6.95, 0.32, "上层：任务级目标重规划", fill="orange_light", color="red", size=12)
    y_top = 3.08
    nodes_top = [
        (0.90, "故障 / 环境事件", "触发"),
        (2.52, "活跃集合更新", "剔除失效节点"),
        (4.14, "目标队列", "重新接管"),
    ]
    for x, title, detail in nodes_top:
        add_box(slide, x, y_top, 1.42, 0.70, title, detail,
                fill="orange_light", line="orange", title_color="red", title_size=11, detail_size=8.5)
    add_arrow_h(slide, 2.27, y_top + 0.27, 0.22, "orange")
    add_arrow_h(slide, 3.89, y_top + 0.27, 0.22, "orange")

    add_band(slide, 0.86, 4.05, 6.95, 0.32, "下层：反应式局部避障", fill="blue_light", color="blue", size=12)
    y_bottom = 4.55
    nodes_bottom = [
        (0.90, "状态输入", "位置 / 目标 / 障碍"),
        (2.52, "EAPF 合力", "引力 + 斥力 + 切向"),
        (4.14, "PID 执行", "短时位置指令"),
        (5.76, "UAV 运动", "避障与到达"),
    ]
    for x, title, detail in nodes_bottom:
        add_box(slide, x, y_bottom, 1.42, 0.70, title, detail,
                fill="blue_light", line="blue", title_color="blue", title_size=11, detail_size=8.3)
    for x in (2.27, 3.89, 5.51):
        add_arrow_h(slide, x, y_bottom + 0.27, 0.22, "blue")
    add_arrow_down(slide, 4.76, 3.82, 0.31, "red")
    add_text(slide, "任务队列只决定“去哪个目标”；EAPF决定“如何安全到达”。",
             0.95, 5.72, 6.80, 0.34, size=11, color="blue", bold=True, align=PP_ALIGN.CENTER)

    add_text(slide, "模块作用", 8.72, 2.48, 3.30, 0.28, size=16, color="blue", bold=True)
    add_box(slide, 8.72, 2.88, 3.62, 0.78, "环境变化", "静态 / 动态障碍 + CAV 穿行",
            fill="blue_light", line="blue", title_color="blue", title_size=13, detail_size=9.5)
    add_box(slide, 8.72, 3.86, 3.62, 0.78, "集群变化", "节点失效 → 原目标无人执行",
            fill="red_light", line="red", title_color="red", title_size=13, detail_size=9.5)
    add_box(slide, 8.72, 4.84, 3.62, 0.78, "输出结果", "安全运动指令 + 新目标队列",
            fill="green_light", line="green", title_color="green", title_size=13, detail_size=9.5)
    add_panel(slide, 8.72, 5.90, 3.62, 0.62, fill="dark", line="dark")
    add_text(slide, "3 UAV + 3 CAV + 3 GOAL  |  PyBullet", 8.86, 6.08, 3.34, 0.22,
             size=10, color="white", bold=True, align=PP_ALIGN.CENTER)


# Slide 2: clean two-layer replanning pipeline.
def build_slide_two(slide):
    prepare_template_slide(
        slide,
        "3.2",
        "方法链路：上层重规划，下层持续避障",
        "故障触发后，先重建“由谁执行哪个目标”，再由 EAPF 生成安全运动指令。",
    )
    add_panel(slide, 0.65, 2.72, 8.35, 4.38, fill="white", line="gray")
    add_band(slide, 0.88, 2.92, 7.88, 0.32, "上层：故障触发与目标队列重建", fill="orange_light", color="red", size=12)
    y_main = 3.42
    main_nodes = [
        (0.90, "故障检测", "UAV2 / t=7 s"),
        (2.86, "代价矩阵 C_ij", "当前 UAV → 目标"),
        (4.82, "匈牙利匹配", "一对一分配"),
        (6.78, "目标队列", "排序后执行"),
    ]
    for x, title, detail in main_nodes:
        add_box(slide, x, y_main, 1.52, 0.78, title, detail,
                fill="orange_light", line="orange", title_color="red", title_size=11, detail_size=8.4)
    for x in (2.57, 4.53, 6.49):
        add_arrow_h(slide, x, y_main + 0.31, 0.25, "orange")

    add_band(slide, 0.88, 4.56, 7.88, 0.32, "下层：当前目标的反应式运动闭环", fill="blue_light", color="blue", size=12)
    y_lower = 5.06
    lower_nodes = [
        (0.90, "剔除故障节点", "保留未完成目标"),
        (2.86, "一对一绑定", "活跃 UAV 接管"),
        (4.82, "未匹配追加", "最近原则"),
        (6.78, "EAPF 闭环", "合力 → PID"),
    ]
    for x, title, detail in lower_nodes:
        add_box(slide, x, y_lower, 1.52, 0.78, title, detail,
                fill="blue_light", line="blue", title_color="blue", title_size=10.8, detail_size=8.4)
    for x in (2.57, 4.53, 6.49):
        add_arrow_h(slide, x, y_lower + 0.31, 0.25, "blue")
    for x in (1.57, 3.53, 5.49, 7.45):
        add_arrow_down(slide, x, y_main + 0.87, 0.28, "blue")
    add_text(slide, "状态反馈 → 下一控制周期", 5.02, 6.18, 2.92, 0.24,
             size=10, color="blue", bold=True, align=PP_ALIGN.CENTER)

    add_text(slide, "机制说明", 9.28, 2.84, 3.00, 0.28, size=16, color="blue", bold=True)
    add_box(slide, 9.28, 3.24, 3.45, 0.90, "一对一匹配", "C_ij 为当前活跃 UAV 到目标 j 的距离。",
            fill="blue_light", line="blue", title_color="blue", title_size=13, detail_size=9.0)
    add_box(slide, 9.28, 4.34, 3.45, 0.90, "队列接管", "未匹配目标按最近原则追加，再按距离排序。",
            fill="orange_light", line="orange", title_color="red", title_size=13, detail_size=9.0)
    add_box(slide, 9.28, 5.44, 3.45, 0.90, "准确边界", "这是任务级目标 / 队列重规划，不是 A*/RRT 地图路径重算。",
            fill="red_light", line="red", title_color="red", title_size=13, detail_size=8.6)
    add_panel(slide, 9.28, 6.52, 3.45, 0.48, fill="dark", line="dark")
    add_text(slide, "EAPF：引力 + 斥力 + 切向 + 地面", 9.40, 6.64, 3.20, 0.18,
             size=9.5, color="white", bold=True, align=PP_ALIGN.CENTER)


# Slide 3: results and a reserved video slot.
def add_stat(slide, x, y, w, h, value, label, fill, color):
    add_panel(slide, x, y, w, h, fill=fill, line=fill)
    add_text(slide, value, x + 0.08, y + 0.10, w - 0.16, 0.36,
             size=22 if len(value) < 6 else 15, color=color, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, label, x + 0.08, y + 0.49, w - 0.16, 0.18,
             size=9.2, color="black", bold=True, align=PP_ALIGN.CENTER)


# Slide 3: results and a reserved video slot.
def build_slide_three(slide):
    prepare_template_slide(
        slide,
        "3.3",
        "仿真验证：安全绕行，任务不丢失",
        "通过两组对比验证 EAPF 局部避障和节点故障后的任务接管能力。",
    )
    apf = ROOT / "evidence" / "apf_trajectory.png"
    replan = ROOT / "evidence" / "replan_trajectory.png"
    slide.shapes.add_picture(str(apf), inches(0.72), inches(2.48), inches(6.04), inches(2.62))
    slide.shapes.add_picture(str(replan), inches(6.94), inches(2.48), inches(5.68), inches(2.62))
    add_small_caption(slide, "EAPF vs 经典 APF｜狭窄闸门", 0.82, 5.12, 5.82, color="blue", size=10)
    add_small_caption(slide, "节点故障容错｜UAV2 在 t=7 s 故障", 7.04, 5.12, 5.48, color="blue", size=10)

    y = 5.46
    add_stat(slide, 0.72, y, 2.16, 0.76, "3/3", "EAPF 到达", "blue_light", "blue")
    add_stat(slide, 3.04, y, 2.16, 0.76, "0/3", "EAPF 坠毁", "green_light", "green")
    add_stat(slide, 5.36, y, 2.46, 0.76, "2/3 → 1/3", "经典 APF：到达 / 坠毁", "red_light", "red")
    add_stat(slide, 7.98, y, 2.16, 0.76, "3/3", "有重规划：目标覆盖", "green_light", "green")
    add_stat(slide, 10.30, y, 2.30, 0.76, "2/3", "无重规划：目标覆盖", "red_light", "red")

    add_panel(slide, 0.72, 6.42, 11.88, 0.56, fill="dark", line="dark")
    add_text(slide, "演示视频位置：待嵌入“第二次仿真视频--刘锦潼.mp4”",
             0.90, 6.57, 5.80, 0.20, size=11, color="white", bold=True)
    add_text(slide, "故障触发 → UAV2 迫降 → 剩余 UAV 切换目标",
             7.10, 6.57, 5.20, 0.20, size=10, color="white", bold=True, align=PP_ALIGN.RIGHT)


def select_template_slides(prs):
    # 原模板第9、10、11页正好对应第二节 2.1、2.2、2.3 的实际内容页。
    keep_indices = {8, 9, 10}
    sld_id_lst = prs.slides._sldIdLst
    for idx in range(len(sld_id_lst) - 1, -1, -1):
        if idx not in keep_indices:
            sld_id = sld_id_lst[idx]
            prs.part.drop_rel(sld_id.rId)
            del sld_id_lst[idx]
    return list(prs.slides)


def main():
    if not TEMPLATE.exists():
        raise FileNotFoundError(f"模板转换版不存在: {TEMPLATE}")
    prs = Presentation(str(TEMPLATE))
    slides = select_template_slides(prs)
    if len(slides) != 3:
        raise RuntimeError(f"模板筛选后页数异常: {len(slides)}")
    build_slide_one(slides[0])
    build_slide_two(slides[1])
    build_slide_three(slides[2])
    prs.core_properties.title = "智协同控——局部避障与路径重规划"
    prs.core_properties.subject = "刘锦潼第三次任务PPT"
    prs.core_properties.author = "刘锦潼"
    prs.save(str(OUTPUT))
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
