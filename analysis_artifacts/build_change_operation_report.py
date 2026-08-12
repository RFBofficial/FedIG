from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(r"D:\codex\fedig-matching")
OUT = ROOT / "FedIG_逐层余弦检测改动说明与操作手册.docx"

FONT_CN = "Microsoft YaHei"
FONT_MONO = "Consolas"
BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 78, 121)
NAVY = RGBColor(20, 43, 67)
BLACK = RGBColor(0, 0, 0)
GRAY = RGBColor(95, 99, 104)
GREEN = RGBColor(27, 107, 69)
RED = RGBColor(155, 28, 28)
GOLD = RGBColor(122, 90, 0)
LIGHT_BLUE = "E8EEF5"
LIGHT_GRAY = "F2F4F7"
PALE_BLUE = "F4F7FB"
PALE_GOLD = "FFF6DF"
PALE_RED = "FDECEC"
PALE_GREEN = "EAF6EF"


def set_run_font(run, name=FONT_CN, size=11, color=BLACK, bold=None, italic=None):
    run.font.name = name
    r_pr = run._element.get_or_add_rPr()
    r_fonts = r_pr.get_or_add_rFonts()
    r_fonts.set(qn("w:ascii"), name)
    r_fonts.set(qn("w:hAnsi"), name)
    r_fonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.font.color.rgb = color
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for tag, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{tag}"))
        if node is None:
            node = OxmlElement(f"w:{tag}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def prevent_row_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:tblHeader")) is not None:
        return
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def set_table_geometry(table, widths_dxa, indent_dxa=120):
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    if table.rows:
        repeat_header(table.rows[0])
    tbl_pr = table._tbl.tblPr

    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths_dxa)))
    tbl_w.set(qn("w:type"), "dxa")

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(indent_dxa))
    tbl_ind.set(qn("w:type"), "dxa")

    layout = tbl_pr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths_dxa:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)

    for row in table.rows:
        prevent_row_split(row)
        for index, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(widths_dxa[index]))
            tc_w.set(qn("w:type"), "dxa")
            cell.width = Inches(widths_dxa[index] / 1440)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)


def set_paragraph_border_bottom(paragraph, color="AAB4BE", size="8", space="6"):
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = p_pr.find(qn("w:pBdr"))
    if p_bdr is None:
        p_bdr = OxmlElement("w:pBdr")
        p_pr.append(p_bdr)
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), space)
    bottom.set(qn("w:color"), color)
    p_bdr.append(bottom)


def add_page_field(paragraph):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instruction, end])
    set_run_font(run, size=9, color=GRAY)


def set_styles(doc):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = FONT_CN
    normal._element.rPr.rFonts.set(qn("w:ascii"), FONT_CN)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_CN)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
    normal.font.size = Pt(11)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    heading_tokens = {
        "Heading 1": (16, BLUE, 18, 10),
        "Heading 2": (13, BLUE, 14, 7),
        "Heading 3": (12, DARK_BLUE, 10, 5),
    }
    for name, (size, color, before, after) in heading_tokens.items():
        style = styles[name]
        style.font.name = FONT_CN
        style._element.rPr.rFonts.set(qn("w:ascii"), FONT_CN)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_CN)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Number"):
        style = styles[name]
        style.font.name = FONT_CN
        style._element.rPr.rFonts.set(qn("w:ascii"), FONT_CN)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_CN)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
        style.font.size = Pt(11)
        style.paragraph_format.left_indent = Inches(0.375)
        style.paragraph_format.first_line_indent = Inches(-0.188)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.25


def add_body(doc, text="", bold_prefix=None, color=BLACK):
    p = doc.add_paragraph(style="Normal")
    if bold_prefix and text.startswith(bold_prefix):
        r1 = p.add_run(bold_prefix)
        set_run_font(r1, bold=True, color=color)
        r2 = p.add_run(text[len(bold_prefix):])
        set_run_font(r2, color=color)
    else:
        r = p.add_run(text)
        set_run_font(r, color=color)
    return p


def add_bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    r = p.add_run(text)
    set_run_font(r)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    r = p.add_run(text)
    set_run_font(
        r,
        size={1: 16, 2: 13, 3: 12}[level],
        color={1: BLUE, 2: BLUE, 3: DARK_BLUE}[level],
        bold=True,
    )
    return p


def add_callout(doc, label, text, fill=PALE_GOLD, label_color=GOLD):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    set_table_geometry(table, [9360])
    cell = table.cell(0, 0)
    set_cell_shading(cell, fill)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    label_run = p.add_run(f"{label}：")
    set_run_font(label_run, size=10.5, bold=True, color=label_color)
    text_run = p.add_run(text)
    set_run_font(text_run, size=10.5)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)
    return table


def add_formula(doc, formula, note):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    set_table_geometry(table, [9360])
    cell = table.cell(0, 0)
    set_cell_shading(cell, PALE_BLUE)
    p = cell.paragraphs[0]
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(formula)
    set_run_font(r, name="Cambria Math", size=11, color=NAVY)
    p2 = cell.add_paragraph()
    p2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(0)
    r2 = p2.add_run(note)
    set_run_font(r2, size=9.2, color=GRAY)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_code(doc, text):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    set_table_geometry(table, [9360])
    cell = table.cell(0, 0)
    set_cell_shading(cell, "F7F8FA")
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.05
    for index, line in enumerate(text.splitlines()):
        if index:
            p.add_run().add_break()
        r = p.add_run(line)
        set_run_font(r, name=FONT_MONO, size=9, color=NAVY)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_table(doc, headers, rows, widths, header_fill=LIGHT_BLUE, font_size=9.2):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    header = table.rows[0]
    repeat_header(header)
    for index, text in enumerate(headers):
        cell = header.cells[index]
        set_cell_shading(cell, header_fill)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        set_run_font(r, size=font_size, bold=True, color=NAVY)
    for row_data in rows:
        row = table.add_row()
        for index, text in enumerate(row_data):
            cell = row.cells[index]
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            if index == 0 and len(headers) > 2:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(text))
            set_run_font(r, size=font_size)
    set_table_geometry(table, widths)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_step(doc, number, title, body):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r1 = p.add_run(f"步骤 {number}  ")
    set_run_font(r1, size=11.5, bold=True, color=BLUE)
    r2 = p.add_run(title)
    set_run_font(r2, size=11.5, bold=True, color=NAVY)
    add_body(doc, body)


def configure_page(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    header = section.header
    p = header.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    left = p.add_run("FedIG 逐层余弦检测")
    set_run_font(left, size=9, color=GRAY, bold=True)
    p.add_run("\t")
    right = p.add_run("变更说明与操作手册")
    set_run_font(right, size=9, color=GRAY)
    set_paragraph_border_bottom(p, color="D7DDE3", size="4", space="3")

    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    label = p.add_run("第 ")
    set_run_font(label, size=9, color=GRAY)
    add_page_field(p)
    suffix = p.add_run(" 页")
    set_run_font(suffix, size=9, color=GRAY)


def add_cover(doc):
    for _ in range(4):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)

    kicker = doc.add_paragraph()
    kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    kicker.paragraph_format.space_after = Pt(8)
    r = kicker.add_run("ENGINEERING CHANGE & OPERATION GUIDE")
    set_run_font(r, size=10, bold=True, color=BLUE)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(8)
    r = title.add_run("FedIG")
    set_run_font(r, size=28, bold=True, color=NAVY)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(10)
    r = subtitle.add_run("逐层余弦相似度检测改动说明与操作手册")
    set_run_font(r, size=18, bold=True, color=BLUE)

    lead = doc.add_paragraph()
    lead.alignment = WD_ALIGN_PARAGRAPH.CENTER
    lead.paragraph_format.space_after = Pt(26)
    r = lead.add_run("保留原有 FedIG 流程，仅替换重建损失与检测评分")
    set_run_font(r, size=11.5, color=GRAY)

    rule = doc.add_paragraph()
    rule.paragraph_format.space_after = Pt(18)
    set_paragraph_border_bottom(rule, color="2E74B5", size="14", space="8")

    metadata = [
        ("代码目录", r"D:\codex\fedig-matching"),
        ("报告日期", "2026 年 6 月 5 日"),
        ("默认聚合", "layerwise_cosine_reduction = mean"),
        ("适用对象", "FashionMNIST / CIFAR-10 / CINIC-10 实验"),
    ]
    table = doc.add_table(rows=0, cols=2)
    table.style = "Table Grid"
    for label, value in metadata:
        row = table.add_row()
        set_cell_shading(row.cells[0], LIGHT_BLUE)
        p1 = row.cells[0].paragraphs[0]
        p1.paragraph_format.space_after = Pt(0)
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = p1.add_run(label)
        set_run_font(r1, size=9.5, bold=True, color=NAVY)
        p2 = row.cells[1].paragraphs[0]
        p2.paragraph_format.space_after = Pt(0)
        r2 = p2.add_run(value)
        set_run_font(r2, size=9.5)
    set_table_geometry(table, [1700, 7660])

    doc.add_page_break()


def build_report():
    doc = Document()
    configure_page(doc)
    set_styles(doc)
    add_cover(doc)

    add_heading(doc, "1. 执行摘要", 1)
    add_callout(
        doc,
        "改动结论",
        "FedIG 的客户端训练、服务端聚合、恶意客户端模拟、双层合成优化、早停和阈值判定流程均被保留。"
        "本次只把“模型重建误差”由归一化参数均方误差替换为论文式的逐层余弦距离，并同步修改了 TESLA 反向递推的终端梯度。",
        fill=PALE_GREEN,
        label_color=GREEN,
    )
    add_body(
        doc,
        "改动后的检测分数衡量“合成数据产生的模型更新方向”与“待检测客户端上传更新方向”的一致程度。"
        "分数越小，方向越一致；分数越大，方向差异越明显。当前判定逻辑仍为 loss > detection_threshold 时判为恶意。"
    )
    add_callout(
        doc,
        "必须注意",
        "旧版阈值 0.6/0.7 是针对原重建损失设置的，换成余弦距离后没有统计可比性。"
        "脚本中暂时保留这些数值只是为了兼容运行，正式实验前必须用新分数重新标定。",
        fill=PALE_RED,
        label_color=RED,
    )

    add_heading(doc, "2. 本次具体改动", 1)
    add_table(
        doc,
        ["文件", "位置", "改动内容", "作用"],
        [
            (
                "codes/layerwise_cosine.py",
                "新文件",
                "实现逐参数层拆分、逐输出通道余弦距离、mean/sum 聚合和零向量处理。",
                "提供统一、可微的检测损失。",
            ),
            (
                "codes/image_synthesizer.py",
                "约 17、246–253、649–674、725–733、955 行",
                "导入新损失；记录参数形状；将参数 MSE 替换为模型更新的逐层余弦距离；修改 TESLA 终端伴随梯度。",
                "让双层优化和最终检测都使用同一个新目标。",
            ),
            (
                "codes/run_ours.py",
                "约 44–60、257–269、572–588 行",
                "增加聚合方式配置及 CSV 记录字段。",
                "实验结果可追溯，便于阈值分析。",
            ),
            (
                "scripts/*/ours.sh",
                "三套数据集脚本",
                '显式加入 "layerwise_cosine_reduction": ["mean"]。',
                "默认采用跨模型较稳定的均值聚合。",
            ),
            (
                "tests/test_layerwise_cosine.py",
                "新文件",
                "覆盖相同、正交、反向、同比例缩放、双零向量、sum 聚合和梯度有限性。",
                "用于验证数学边界和反向传播。",
            ),
        ],
        [1900, 1500, 3600, 2360],
        font_size=8.6,
    )

    add_heading(doc, "2.1 未被改变的 FedIG 功能", 2)
    for item in [
        "客户端本地训练与模型更新上传逻辑未改变。",
        "服务端聚合、攻击设置、数据划分和训练轮次控制未改变。",
        "合成图像、合成标签和合成学习率的优化框架未改变。",
        "双层优化迭代次数、早停机制和最终阈值分类接口未改变。",
        "原有结果保存、模型保存及检测指标统计流程未改变。",
    ]:
        add_bullet(doc, item)

    add_heading(doc, "3. 新损失的计算逻辑", 1)
    add_heading(doc, "3.1 比较对象从“模型参数”改为“模型更新”", 2)
    add_body(
        doc,
        "设起始模型参数为 θ0，合成数据训练后的参数为 θsyn，客户端上传后的目标参数为 θtarget。"
        "代码先计算两个更新向量，再比较它们的方向："
    )
    add_formula(
        doc,
        "Δθsyn = θsyn − θ0        Δθtarget = θtarget − θ0",
        "这样比较的是客户端训练造成的变化，而不是模型参数本身的绝对位置。",
    )

    add_heading(doc, "3.2 按层、按输出通道计算余弦距离", 2)
    add_body(
        doc,
        "每个二维及以上权重张量会被整理为 [输出通道数, -1]。对每个输出通道分别计算 1 − cosine_similarity，"
        "最后再聚合所有有效通道。与数据集凝聚论文的实现习惯一致，一维参数（偏置和归一化仿射参数）不参与评分。"
    )
    add_formula(
        doc,
        "d(i,j) = 1 − <Δθsyn(i,j), Δθtarget(i,j)> / (||Δθsyn(i,j)||₂ ||Δθtarget(i,j)||₂ + ε)",
        "同方向接近 0；正交接近 1；反方向接近 2。两个向量都为零时按完全匹配处理，距离为 0。",
    )

    add_heading(doc, "3.3 mean 与 sum 的区别", 2)
    add_table(
        doc,
        ["配置值", "含义", "优点", "代价/风险", "建议"],
        [
            (
                "mean",
                "对所有有效输出通道取均值",
                "分数量级不随模型宽度直接增长，较便于跨轮次和同架构实验标定。",
                "与论文中直接求和的数值尺度不同。",
                "当前默认，推荐用于检测。",
            ),
            (
                "sum",
                "对所有有效输出通道求和",
                "更接近论文中的原始聚合表达。",
                "阈值随网络结构、层宽和有效通道数量变化，不能沿用 mean 阈值。",
                "仅在复现实验且重新标定阈值时使用。",
            ),
        ],
        [1000, 1900, 2100, 2600, 1760],
        font_size=8.8,
    )

    add_heading(doc, "4. 如何操作修改后的代码", 1)
    add_step(
        doc,
        1,
        "准备运行环境",
        "该项目当前依赖 PyTorch/CUDA，并使用 Linux 的 resource 模块和 Bash 脚本。建议在 Linux、WSL2 或 GPU 服务器中运行。"
        "原生 Windows PowerShell 直接执行 run_ours.py 很可能因 resource 模块和 CUDA 环境失败。",
    )
    add_callout(
        doc,
        "环境现状",
        "当前工作区没有 requirements.txt，且本机已发现的 Python 环境均未安装 PyTorch。"
        "因此本次完成了语法编译检查，但未在本机执行带张量运算的单元测试和完整训练。",
        fill=PALE_GOLD,
        label_color=GOLD,
    )

    add_step(
        doc,
        2,
        "检查数据和输出目录",
        "三个脚本默认使用 results/、../data/ 和 checkpoints/。FashionMNIST 与 CIFAR-10 由 torchvision 数据加载逻辑处理；"
        "CINIC-10 当前在 codes/data.py 中固定读取 ../data/cinic10，需要预先准备该目录。",
    )
    add_code(
        doc,
        """项目目录/
├─ codes/
├─ scripts/
├─ results/
├─ checkpoints/
└─ ../data/
   └─ cinic10/        # 仅运行 CINIC-10 时必须准备""",
    )

    add_step(
        doc,
        3,
        "确认余弦聚合配置",
        "在对应的 ours.sh 超参数 JSON 中确认下列字段。当前三个脚本已经设置为 mean；除非你明确要复现求和尺度，否则不建议改成 sum。",
    )
    add_code(doc, '"layerwise_cosine_reduction": ["mean"]')

    add_step(
        doc,
        4,
        "先做小规模冒烟运行",
        "正式大规模实验前，建议把模型数量、通信轮数和双层迭代数临时调小，例如 models=10、rounds=3、Iteration=50 或 100。"
        "目标是确认数据能加载、CUDA 正常、CSV 能生成、reconstruction_losses 为有限数值。",
    )

    add_step(doc, 5, "执行数据集脚本", "在项目根目录中使用 Bash 运行对应脚本：")
    add_code(
        doc,
        """bash ./scripts/FashionMNIST/ours.sh
bash ./scripts/cifar10/ours.sh
bash ./scripts/cinic/ours.sh""",
    )
    add_body(
        doc,
        "如果使用 WSL，请先进入挂载后的项目目录；如果使用远程 Linux GPU 服务器，请将整个工程目录和数据目录放到服务器后再运行。"
    )

    add_step(
        doc,
        6,
        "查看输出并判断运行是否正常",
        "普通实验输出保存在 results/<随机编号>/；检测明细保存在 exper_results/<时间戳目录>/。"
        "重点查看 detection_round_metrics_xp_*.csv 中的 reconstruction_loss、layerwise_cosine_reduction、"
        "benign_avg_reconstruction_loss、malicious_avg_reconstruction_loss 和 reconstruction_losses。",
    )

    add_heading(doc, "5. 配置项说明", 1)
    add_table(
        doc,
        ["配置项", "当前作用", "操作建议"],
        [
            (
                "layerwise_cosine_reduction",
                "选择 mean 或 sum 聚合逐层余弦距离。",
                "默认使用 mean；切换后必须重新标定全部阈值。",
            ),
            (
                "bilevel_stop_threshold",
                "合成优化的早停阈值；当前 loss 低于该值时可提前停止。",
                "它不直接负责恶意判定。先观察优化曲线，再设置为可稳定达到的值。",
            ),
            (
                "detection_threshold",
                "最终客户端检测阈值；loss 大于该值时判为恶意。",
                "必须基于新 loss 的良性/恶意分布重新标定。",
            ),
            (
                "Iteration",
                "双层合成优化最大迭代次数。",
                "冒烟测试可调低；正式实验需观察 loss 是否已经收敛。",
            ),
            (
                "syn_lr",
                "合成数据展开训练所使用/优化的学习率。",
                "纯余弦对幅值不敏感，需额外观察其数值是否漂移。",
            ),
        ],
        [2100, 3400, 3860],
        font_size=9,
    )

    add_heading(doc, "6. 阈值重新标定方法", 1)
    add_callout(
        doc,
        "核心原则",
        "先用良性实验建立新分数的基线，再用含攻击实验评估可分性。不要直接把旧版 MSE 阈值迁移到余弦距离。",
        fill=PALE_BLUE,
        label_color=BLUE,
    )
    add_step(
        doc,
        1,
        "收集纯良性分数",
        "在相同数据集、模型结构、客户端数量和训练超参数下运行多组无攻击实验，汇总每轮 reconstruction_losses。"
        "计算良性分数的中位数、95% 分位数、99% 分位数和轮间波动。",
    )
    add_step(
        doc,
        2,
        "收集攻击分数",
        "用计划评估的每种攻击分别运行实验，比较 benign_avg_reconstruction_loss 与 malicious_avg_reconstruction_loss，"
        "并检查两类分布是否有稳定间隔。",
    )
    add_step(
        doc,
        3,
        "扫描 detection_threshold",
        "可以先在 0.1–1.2 的范围内粗扫，再围绕最佳区域细扫。这个范围只用于启动实验，不是已验证的最终阈值。"
        "应以验证集上的召回率、误报率和 F1/平衡准确率选择阈值。",
    )
    add_step(
        doc,
        4,
        "单独设置早停阈值",
        "bilevel_stop_threshold 应根据合成优化能达到的最低 loss 设置。若设置过高，优化会过早停止；"
        "若设置过低，则每个客户端都会跑满 Iteration，显著增加计算时间。",
    )
    add_step(
        doc,
        5,
        "固定阈值后再做正式测试",
        "阈值必须在独立验证运行上选定，再用于最终测试。不要用测试集结果反复调阈值，否则检测指标会偏乐观。",
    )

    add_heading(doc, "7. 如何解读新检测分数", 1)
    add_table(
        doc,
        ["观察结果", "可能含义", "建议检查"],
        [
            (
                "良性和恶意分数明显分离",
                "更新方向特征对当前攻击有效。",
                "用验证集扫描阈值，并检查多随机种子稳定性。",
            ),
            (
                "两类分数大量重叠",
                "攻击主要改变更新幅值，或合成优化误差大于攻击差异。",
                "检查迭代是否收敛；考虑加入幅值项或混合损失。",
            ),
            (
                "所有分数都接近 0",
                "方向高度一致，也可能存在正比例缩放攻击。",
                "比较更新范数；检查客户端是否仅放大/缩小更新。",
            ),
            (
                "所有分数都偏高",
                "合成数据未能重建更新方向，或早停/迭代设置不合适。",
                "增大 Iteration，检查 syn_lr、合成样本数和梯度稳定性。",
            ),
            (
                "出现 NaN/Inf",
                "上游参数、学习率或反向递推发生数值异常。",
                "检查 CUDA 日志、学习率、目标更新和每轮 loss；零向量本身已在新函数中处理。",
            ),
        ],
        [2100, 3600, 3660],
        font_size=8.8,
    )

    add_heading(doc, "8. 验证与测试", 1)
    add_heading(doc, "8.1 已完成的检查", 2)
    for item in [
        "新模块、修改后的合成器、运行入口和测试文件已通过 Python 语法编译检查。",
        "测试用例已覆盖余弦距离的关键数学边界和可微性。",
        "三个 ours.sh 脚本均已显式记录 mean 聚合方式。",
        "每轮 CSV 已增加损失类型和聚合方式，便于复现实验。",
    ]:
        add_bullet(doc, item)

    add_heading(doc, "8.2 在安装 PyTorch 的环境中运行测试", 2)
    add_code(
        doc,
        """python -m unittest tests.test_layerwise_cosine

# 或
python tests/test_layerwise_cosine.py""",
    )
    add_body(
        doc,
        "测试通过后仍需要至少完成一次小规模 GPU 端到端运行。单元测试只能证明损失函数的局部行为，不能证明检测阈值和攻击可分性。"
    )

    add_heading(doc, "9. 可行性与已知问题", 1)
    add_table(
        doc,
        ["风险", "原因", "可能影响", "缓解措施"],
        [
            (
                "对幅值缩放不敏感",
                "余弦只比较方向。正比例放大或缩小更新时，距离仍接近 0。",
                "缩放型攻击可能绕过检测；syn_lr 的幅值约束变弱。",
                "同时记录更新范数；必要时增加范数差或混合 MSE 项。",
            ),
            (
                "旧阈值失效",
                "新旧 loss 的定义和数值范围不同。",
                "误报率或漏报率可能显著上升。",
                "按第 6 节重新标定。",
            ),
            (
                "忽略一维参数",
                "为贴近论文梯度匹配实现，偏置和归一化仿射参数不参与。",
                "依赖这些参数变化的攻击信号会丢失。",
                "做消融实验，对比包含和不包含一维参数。",
            ),
            (
                "mean 与论文 sum 不同",
                "mean 为了检测尺度稳定而归一化。",
                "不能直接与论文损失绝对值对比。",
                "复现论文时改用 sum，并独立标定。",
            ),
            (
                "计算资源仍较高",
                "FedIG 的双层优化和 TESLA 反向递推保持不变。",
                "每客户端每轮检测耗时仍可能较大。",
                "先小规模试跑；再调整 Iteration、合成样本数和早停。",
            ),
            (
                "工程可移植性限制",
                "代码包含 .cuda()、resource、Bash 脚本和硬编码 result_memory 路径。",
                "原生 Windows 或不同服务器目录可能失败。",
                "优先在 Linux/WSL 运行，并按环境修正硬编码路径。",
            ),
        ],
        [1600, 2500, 2500, 2760],
        font_size=8.35,
    )

    add_heading(doc, "10. 推荐的首次运行流程", 1)
    add_table(
        doc,
        ["阶段", "操作", "通过标准"],
        [
            (
                "1. 静态检查",
                "确认脚本使用 mean，数据路径存在，CUDA 可用。",
                "无导入错误和路径错误。",
            ),
            (
                "2. 单元测试",
                "运行 tests.test_layerwise_cosine。",
                "7 个测试全部通过。",
            ),
            (
                "3. 冒烟实验",
                "10 个模型、3 轮、Iteration 50–100。",
                "CSV 生成，loss 有限，训练不中断。",
            ),
            (
                "4. 良性基线",
                "多随机种子、无攻击运行。",
                "得到稳定的良性分数分布。",
            ),
            (
                "5. 攻击验证",
                "逐攻击类型运行并扫描阈值。",
                "误报率、召回率满足实验目标。",
            ),
            (
                "6. 正式实验",
                "固定配置和阈值后扩大轮数与模型数。",
                "不再使用测试结果调阈值。",
            ),
        ],
        [1400, 4700, 3260],
        font_size=8.8,
    )

    add_heading(doc, "11. 最终操作清单", 1)
    checklist = [
        "在 Linux、WSL2 或 GPU 服务器中准备带 CUDA 的 PyTorch 环境。",
        "确认 ../data/、results/、checkpoints/ 和 exper_results/ 可写。",
        "运行 CINIC-10 前准备 ../data/cinic10。",
        "保持 layerwise_cosine_reduction=mean 作为首轮实验默认值。",
        "先运行单元测试，再运行小规模端到端实验。",
        "检查 reconstruction_losses 是否为有限数值并具有良恶性区分。",
        "重新标定 bilevel_stop_threshold 和 detection_threshold。",
        "额外记录更新范数，防范纯余弦无法识别的缩放行为。",
        "阈值固定后再开展正式测试和论文指标汇报。",
    ]
    for item in checklist:
        add_bullet(doc, "□ " + item)

    add_callout(
        doc,
        "当前状态",
        "代码层面的损失替换已经完成，工程上可以进入带 PyTorch/CUDA 环境的小规模验证阶段。"
        "在完成阈值标定和攻击覆盖实验前，不应把当前检测准确率视为已验证结论。",
        fill=PALE_GREEN,
        label_color=GREEN,
    )

    core = doc.core_properties
    core.title = "FedIG 逐层余弦检测改动说明与操作手册"
    core.subject = "代码变更、运行操作、阈值标定与风险分析"
    core.author = "Codex"
    core.keywords = "FedIG, layerwise cosine, gradient matching, operation guide"
    core.comments = "Preset: compact_reference_guide; Header: editorial_cover"

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build_report()
