from pathlib import Path
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(r"D:\codex\fedig-matching")
OUT = ROOT / "FedIG_工程与算法替换可行性分析报告.docx"

FONT_CN = "Microsoft YaHei"
FONT_MONO = "Consolas"
BLUE = RGBColor(46, 116, 181)
DARK_BLUE = RGBColor(31, 78, 121)
NAVY = RGBColor(20, 43, 67)
GRAY = RGBColor(95, 99, 104)
LIGHT_GRAY = "F2F4F7"
LIGHT_BLUE = "E8EEF5"
PALE_BLUE = "F4F7FB"
PALE_GOLD = "FFF6DF"
PALE_RED = "FDECEC"
GREEN = RGBColor(27, 107, 69)
RED = RGBColor(155, 28, 28)
GOLD = RGBColor(122, 90, 0)
BLACK = RGBColor(0, 0, 0)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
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


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def prevent_row_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def set_table_geometry(table, widths_dxa, indent_dxa=120):
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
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

    tbl_layout = tbl_pr.find(qn("w:tblLayout"))
    if tbl_layout is None:
        tbl_layout = OxmlElement("w:tblLayout")
        tbl_pr.append(tbl_layout)
    tbl_layout.set(qn("w:type"), "fixed")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths_dxa:
        grid_col = OxmlElement("w:gridCol")
        grid_col.set(qn("w:w"), str(width))
        grid.append(grid_col)

    for row in table.rows:
        prevent_row_split(row)
        for idx, cell in enumerate(row.cells):
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_w = tc_pr.find(qn("w:tcW"))
            if tc_w is None:
                tc_w = OxmlElement("w:tcW")
                tc_pr.append(tc_w)
            tc_w.set(qn("w:w"), str(widths_dxa[idx]))
            tc_w.set(qn("w:type"), "dxa")
            cell.width = Inches(widths_dxa[idx] / 1440)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell)


def set_run_font(run, name=FONT_CN, size=11, color=BLACK, bold=None, italic=None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.font.color.rgb = color
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_paragraph_border_bottom(paragraph, color="9AA6B2", size="8", space="6"):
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
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)
    set_run_font(run, size=9, color=GRAY)


def add_hyperlink(paragraph, text, url):
    part = paragraph.part
    relation_id = part.relate_to(
        url,
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
        is_external=True,
    )
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), relation_id)
    new_run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "2E74B5")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:ascii"), FONT_CN)
    fonts.set(qn("w:hAnsi"), FONT_CN)
    fonts.set(qn("w:eastAsia"), FONT_CN)
    r_pr.extend([fonts, color, underline])
    new_run.append(r_pr)
    text_node = OxmlElement("w:t")
    text_node.text = text
    new_run.append(text_node)
    hyperlink.append(new_run)
    paragraph._p.append(hyperlink)


def add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    return p


def add_body(doc, text="", bold_prefix=None, italic=False, color=BLACK):
    p = doc.add_paragraph(style="Normal")
    if bold_prefix and text.startswith(bold_prefix):
        r1 = p.add_run(bold_prefix)
        set_run_font(r1, bold=True, color=color)
        r2 = p.add_run(text[len(bold_prefix):])
        set_run_font(r2, italic=italic, color=color)
    else:
        r = p.add_run(text)
        set_run_font(r, italic=italic, color=color)
    return p


def add_bullet(doc, text, level=0):
    style = "List Bullet" if level == 0 else "List Bullet 2"
    p = doc.add_paragraph(style=style)
    r = p.add_run(text)
    set_run_font(r)
    return p


def add_number(doc, text):
    p = doc.add_paragraph(style="List Number")
    r = p.add_run(text)
    set_run_font(r)
    return p


def add_formula(doc, text, note=None):
    table = doc.add_table(rows=1, cols=1)
    set_table_geometry(table, [9360])
    set_cell_shading(table.cell(0, 0), PALE_BLUE)
    p = table.cell(0, 0).paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    set_run_font(r, name="Cambria Math", size=10.5, color=NAVY)
    if note:
        p2 = table.cell(0, 0).add_paragraph()
        p2.paragraph_format.space_before = Pt(4)
        p2.paragraph_format.space_after = Pt(0)
        r2 = p2.add_run(note)
        set_run_font(r2, size=9, color=GRAY)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)
    return table


def add_callout(doc, label, text, fill=PALE_GOLD, label_color=GOLD):
    table = doc.add_table(rows=1, cols=1)
    set_table_geometry(table, [9360])
    set_cell_shading(table.cell(0, 0), fill)
    p = table.cell(0, 0).paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r1 = p.add_run(f"{label}：")
    set_run_font(r1, size=10.5, bold=True, color=label_color)
    r2 = p.add_run(text)
    set_run_font(r2, size=10.5, color=BLACK)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_table(doc, headers, rows, widths, header_fill=LIGHT_BLUE, font_size=9.2):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    set_table_geometry(table, widths)
    set_repeat_table_header(table.rows[0])
    for idx, header in enumerate(headers):
        cell = table.cell(0, idx)
        set_cell_shading(cell, header_fill)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(header)
        set_run_font(r, size=font_size, bold=True, color=NAVY)
    for row_data in rows:
        cells = table.add_row().cells
        prevent_row_split(table.rows[-1])
        for idx, value in enumerate(row_data):
            p = cells[idx].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            if idx == 0 and len(headers) <= 3:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(value))
            set_run_font(r, size=font_size)
            cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cells[idx], top=95, bottom=95)
    set_table_geometry(table, widths)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def setup_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = FONT_CN
    normal._element.rPr.rFonts.set(qn("w:ascii"), FONT_CN)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_CN)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
    normal.font.size = Pt(11)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1

    heading_specs = {
        "Heading 1": (16, BLUE, 16, 8),
        "Heading 2": (13, BLUE, 12, 6),
        "Heading 3": (12, DARK_BLUE, 8, 4),
    }
    for name, (size, color, before, after) in heading_specs.items():
        style = doc.styles[name]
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

    for name in ("List Bullet", "List Bullet 2", "List Number"):
        style = doc.styles[name]
        style.font.name = FONT_CN
        style._element.rPr.rFonts.set(qn("w:ascii"), FONT_CN)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_CN)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN)
        style.font.size = Pt(11)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.line_spacing = 1.1


def setup_page(doc):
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
    hp = header.paragraphs[0]
    hp.paragraph_format.space_after = Pt(0)
    left = hp.add_run("技术评审报告")
    set_run_font(left, size=9, color=GRAY, bold=True)
    right = hp.add_run("  |  FedIG")
    set_run_font(right, size=9, color=GRAY)
    set_paragraph_border_bottom(hp, color="D7DBE2", size="5", space="4")

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fp.paragraph_format.space_after = Pt(0)
    r = fp.add_run("第 ")
    set_run_font(r, size=9, color=GRAY)
    add_page_field(fp)
    r2 = fp.add_run(" 页")
    set_run_font(r2, size=9, color=GRAY)


def build():
    doc = Document()
    setup_styles(doc)
    setup_page(doc)
    doc.core_properties.title = "FedIG 工程与算法替换可行性分析报告"
    doc.core_properties.subject = "代码工程说明、可信性审计、梯度匹配与分层余弦损失替换评估"
    doc.core_properties.author = "Codex"
    doc.core_properties.keywords = "FedIG, federated learning, gradient matching, dataset condensation"

    # Memo masthead
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(20)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run("技术评审与决策报告")
    set_run_font(r, size=11, bold=True, color=BLUE)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run("FedIG 工程说明、可信性审计与算法替换可行性分析")
    set_run_font(r, size=23, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(15)
    r = p.add_run("评估“轨迹重构双层优化 → 梯度匹配”及“归一化参数 MSE → 逐层逐输出通道余弦距离”")
    set_run_font(r, size=12.5, color=GRAY)

    metadata = [
        ("评估对象", r"D:\codex\fedig-matching 当前工作区"),
        ("参考论文", "FedIG（ICML 2024）与 Dataset Condensation with Gradient Matching（ICLR 2021）"),
        ("报告日期", "2026 年 6 月 5 日"),
        ("报告性质", "工程审计与研究可行性分析；不等同于生产安全认证"),
    ]
    for label, value in metadata:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        r1 = p.add_run(f"{label}：")
        set_run_font(r1, size=10.5, bold=True, color=NAVY)
        r2 = p.add_run(value)
        set_run_font(r2, size=10.5, color=BLACK)
    rule = doc.add_paragraph()
    rule.paragraph_format.space_after = Pt(14)
    set_paragraph_border_bottom(rule, color="2E74B5", size="12", space="5")

    add_callout(
        doc,
        "最终判断",
        "当前代码适合作为研究原型继续实验，但现有实现与日志不足以支持“已可靠防御多种投毒攻击”的工程结论。"
        "不建议直接用梯度匹配完全替换轨迹重构，也不建议把检测 loss 纯粹改成分层余弦距离。"
        "推荐路线是：梯度匹配用于初始化或低成本预筛，轨迹重构保留为最终验证；余弦方向项与幅值项、当前相对 MSE 组合使用。",
        fill=PALE_GOLD,
        label_color=GOLD,
    )

    add_heading(doc, "1. 执行摘要", 1)
    add_table(
        doc,
        ["评估项", "结论", "可信度 / 建议"],
        [
            ("代码做什么", "用少量可学习合成数据模拟客户端本地训练；若无法重构客户端模型更新，则把该客户端视为可疑并在聚合前过滤。", "源码证据充分"),
            ("当前实现可信性", "核心思路有同行评审论文与官方代码支撑，但当前分支包含较大改动、无测试、配置与日志不完全一致，并存在采样和指标解释风险。", "中等偏低；研究原型"),
            ("完全替换为梯度匹配", "工程上可实现“模型更新代理梯度匹配”，但服务器没有真实客户端数据/真实梯度，因此不等价于论文算法，并会弱化对“更新可由正常训练产生”的验证。", "不建议直接替换；3/10 科学等价性"),
            ("梯度匹配作为混合模块", "可作为冷启动、预筛或辅助目标，减少双层优化迭代，并保留轨迹重构判据。当前代码的 iDLG 预处理已经是一个近似雏形。", "推荐；8/10 工程可行性"),
            ("纯分层余弦 loss", "可编码，但会忽略更新幅值；Scaling/模型替换攻击可在方向不变时获得近零余弦距离。", "不推荐；高安全风险"),
            ("组合 loss", "保留相对 MSE，并加入逐层余弦方向项和显式范数误差；检测阈值重新标定。", "推荐；7/10"),
        ],
        [1750, 4800, 2810],
    )

    add_heading(doc, "2. 评估范围与证据边界", 1)
    add_body(
        doc,
        "本报告依据四类证据：当前工作区源码、仓库中的实验输出、FedIG 正式论文与官方上游源码、"
        "以及用户提供的《Dataset Condensation with Gradient Matching》论文。仓库内的 FedIG.pdf 仅能提取到一页图示，"
        "因此方法细节以 ICML 2024 正式论文为准。"
    )
    add_bullet(doc, "源码事实：可由文件和行号直接核对，可信度最高。")
    add_bullet(doc, "论文事实：描述作者提出的方法与报告实验，不自动证明当前分支实现等价。")
    add_bullet(doc, "日志事实：证明某个配置曾产生某些结果，不证明跨数据集、跨攻击和跨随机种子的泛化。")
    add_bullet(doc, "工程推断：基于算法结构、威胁模型和数值性质给出的风险判断，需要消融实验确认。")

    add_heading(doc, "3. 系统做了什么", 1)
    add_heading(doc, "3.1 目标与威胁模型", 2)
    add_body(
        doc,
        "FedIG 的基本假设是：正常客户端上传的模型更新来自标准本地训练，因此存在一小组合成样本、软标签和学习率，"
        "能够从本轮全局模型出发，在少数合成 SGD 步骤后近似到达客户端模型；手工构造的恶意更新通常更难由这种训练过程重构。"
        "服务器据此使用“最小重构误差”作为异常分数。"
    )
    add_formula(
        doc,
        "ŵₙ = SyntheticSGD(w₀, Xsyn, Ysyn, ηsyn, N)",
        "w₀ 是本轮全局模型，ŵₙ 是在合成数据上训练 N 步后的模型。Xsyn、Ysyn、ηsyn 由外层优化学习。",
    )
    add_formula(
        doc,
        "L_RE = (‖ŵₙ − w_target‖² + ε) / (‖w₀ − w_target‖² + ε)",
        "当前代码的检测分数。完美重构时接近 0；完全不移动时接近 1。分母使不同更新幅值具备一定可比性。",
    )

    add_heading(doc, "3.2 一轮联邦训练的执行路径", 2)
    for item in [
        "加载 CIFAR-10、FashionMNIST 或 CINIC-10，并用 Dirichlet 分布划分 non-IID 客户端数据。",
        "服务器创建全局模型；客户端按攻击比例被构造成正常客户端或投毒客户端。",
        "参与客户端从服务器同步模型并执行本地训练或生成攻击更新。",
        "对每个参与客户端，记录训练前全局模型 w₀ 和训练后客户端模型 w_target。",
        "Synthesizer 优化合成图像、软标签和合成学习率，使合成训练轨迹逼近 w_target。",
        "重构误差超过 detection_threshold 的客户端被标记并从聚合集合移除。",
        "剩余客户端通过 FedAvg 或逐参数中位数聚合，随后评估主任务准确率和部分攻击成功率。",
        "保存每轮检测混淆矩阵、重构 loss、耗时、双层迭代次数和超参数。",
    ]:
        add_number(doc, item)

    add_heading(doc, "3.3 关键文件与职责", 2)
    add_table(
        doc,
        ["文件", "工程职责", "与本报告最相关的实现"],
        [
            ("codes/run_ours.py", "主实验编排、攻击客户端构造、检测、过滤、聚合和日志。", "第 392-616 行联邦轮次；第 444-580 行重构检测；第 215-233 行阈值判定。"),
            ("codes/image_synthesizer.py", "合成数据学习与重构分数计算。", "第 530-634 行合成 SGD 与相对 MSE；第 636-800 行 TESLA 反向；第 802-976 行外层循环。"),
            ("codes/reparam_module.py", "将模型参数展平，允许用指定 flat_param 做可微 forward。", "支撑轨迹展开和对合成数据的高阶梯度。"),
            ("codes/client.py", "正常客户端及 ACE、Fang、Min-Max、Min-Sum、MPAF、Scaling、DBA 等攻击。", "ACE 为当前分支新增的重要实验对象。"),
            ("codes/server.py", "客户端选择、聚合与模型评估。", "第 128-148 行参与者选择和 FedAvg；存在确定性选择风险。"),
            ("codes/data.py", "数据加载、平衡抽样和 Dirichlet 划分。", "CINIC-10 路径写死；split_dirichlet 在文件中重复定义。"),
            ("scripts/*/ours.sh", "论文式实验参数入口。", "当前 FashionMNIST 脚本启用 iDLG、ACE 和 0.7 阈值。"),
        ],
        [2200, 3150, 4010],
    )

    add_heading(doc, "3.4 当前分支相对原始实现的关键变化", 2)
    add_body(
        doc,
        "官方上游代码使用完整计算图展开合成 SGD，并直接对相对参数 MSE 反向传播。当前分支保留同一终点 loss，"
        "但增加了以下研究性改动："
    )
    add_bullet(doc, "TESLA 风格常量显存反向传播：先无图保存参数快照，再逆序计算伴随向量和合成数据梯度。")
    add_bullet(doc, "iDLG 名义的冷启动预处理：将客户端模型差分近似成梯度，再用 LBFGS 优化一组虚拟图像。")
    add_bullet(doc, "ACE-Full 攻击客户端及 L-BFGS 历史更新预测。")
    add_bullet(doc, "更细的逐轮检测、耗时、显存和双层迭代日志。")
    add_callout(
        doc,
        "重要区分",
        "当前 iDLG 预处理并不是严格的 iDLG：它使用固定的每类标签，并把多步本地模型差分除以单个 local_lr 当作梯度代理。"
        "它更接近“基于模型更新代理的梯度匹配初始化”。这恰好说明混合方案已有原型，但不能据此宣称已实现论文中的 Dataset Condensation 算法。",
        fill=PALE_BLUE,
        label_color=BLUE,
    )

    add_heading(doc, "4. 当前代码可信性分析", 1)
    add_heading(doc, "4.1 正面证据", 2)
    add_bullet(doc, "方法来源明确：FedIG 为 ICML 2024 正式论文，核心重构判据与当前代码的相对参数 MSE 一致。")
    add_bullet(doc, "当前 TESLA 反向的递推形式与 wₙ₊₁ = wₙ − η∇L 的离散伴随推导在公式层面一致。")
    add_bullet(doc, "代码可通过 Python 语法编译检查，核心日志字段足以复盘每轮检测行为。")
    add_bullet(doc, "完整的 100 轮 FashionMNIST 记录中，重构 loss 的恶意 ID 均值高于正常客户端均值，说明该配置存在可分离信号。")

    add_heading(doc, "4.2 高优先级可信性问题", 2)
    add_table(
        doc,
        ["级别", "问题", "影响"],
        [
            ("严重", "参与客户端不是随机采样。server.select_clients_masked() 对客户端按 ID 排序并取前 k 个；恶意客户端又被统一放在高 ID 区间。", "在默认 CIFAR-10 participation_rate=0.1、100 客户端、后 28 个为攻击者时，长期只选择 ID 0-9 的正常客户端，攻击实验可被结构性绕开。"),
            ("高", "检测后永久修改 clients_flags，客户端没有复核或恢复机制。", "一次误报会永久丢失正常数据；一旦攻击者被过滤，后续轮次不再包含攻击样本，平均检测准确率会被大量“全正常轮次”抬高。"),
            ("高", "ACE 客户端在历史不足时执行 benign fallback，但 real_labels 仍按恶意 ID 记为 1。", "前几轮的 FNR 并不等于漏掉实际攻击；指标混合了“恶意身份”和“本轮是否真正发起攻击”。"),
            ("高", "当前脚本与完整日志参数不一致。", "完整 100 轮运行使用阈值 0.65、Iteration=800；当前脚本使用阈值 0.7、Iteration=2000，无法由脚本直接复现实验。"),
            ("高", "没有单元测试、梯度等价测试、requirements/environment 锁定，也没有本地 Git 历史。", "无法确认 TESLA 改写与原始完整反向在数值上逐项等价，依赖版本和改动来源也难追踪。"),
            ("高", "聚合前没有对 filtered_clients 为空进行保护。", "极端轮次可能出现除零或空聚合，训练直接中断。"),
        ],
        [850, 3650, 4860],
        header_fill="F4DADA",
        font_size=8.9,
    )

    add_heading(doc, "4.3 中优先级工程问题", 2)
    add_bullet(doc, "GPU 与平台耦合：多处直接调用 .cuda()，run_ours.py 使用 Unix resource 模块，显存日志目录写死为 /home/pengchuang/...。")
    add_bullet(doc, "NumPy 兼容性：使用 np.long；在较新 NumPy 版本中可能报错。")
    add_bullet(doc, "模型泛化不足：Synthesizer 只按 clients[0] 的网络构造，且轨迹从 server.models[0] 采集；异构模型配置实际不安全。")
    add_bullet(doc, "BatchNorm 风险：轨迹使用 state_dict（含 buffer），ReparamModule 只展平参数；默认 ConvNet 使用 GroupNorm 因而暂时避开，但其他模型可能尺寸不一致。")
    add_bullet(doc, "真实客户端优化器必须与合成内环假设接近。当前合成内环固定为 SGD；若客户端使用 Adam、动量、权重衰减或多本地步，重构可达性会发生系统偏差。")
    add_bullet(doc, "threshold_detection() 在任一 loss 为 NaN 时，只把 NaN 标为恶意，其他有限 loss 不再执行阈值比较；这是不完整的异常处理。")
    add_bullet(doc, "若外层迭代耗尽，返回的是最后一次 optimizer.step() 之前计算的 loss，检测分数滞后一小步。")

    add_heading(doc, "4.4 现有实验日志审计", 2)
    add_body(
        doc,
        "工作区共有 25 个 exper_results 运行目录，其中 15 个 CSV 为 0 行；仅 1 个运行达到 100 轮，另有 1 个达到 83 轮，"
        "其余多数在 1-21 轮停止。完整运行集中于 FashionMNIST、seed=4、ACE、50 个 ConvNet 客户端，因此证据覆盖有限。"
    )
    add_table(
        doc,
        ["观察", "完整 100 轮运行（log 3212725）", "解释"],
        [
            ("配置", "FashionMNIST；50 客户端；30% 恶意 ID；ACE；全参与；α=0.1；阈值 0.65。", "仅代表单数据集、单种子、单攻击和单阈值。"),
            ("按每轮直接平均", "检测准确率约 99.35%，FPR 约 0.088%，FNR 约 1.93%。", "大量后续轮次已无攻击者参与，分母为 0 的 FNR 被记作 0，宏平均偏乐观。"),
            ("所有恶意 ID 机会合并", "TP=15、FN=28，按身份计算的 micro-FNR 约 65.1%。", "主要来自 ACE 历史不足时的 benign fallback，不能直接解释为漏检真实攻击。"),
            ("轮次动态", "第 1 轮 15 个恶意 ID，仅过滤 1 个；第 2 轮 14 个，全部保留；第 3 轮过滤 14 个；第 4 轮后无恶意 ID 参与。", "ace_min_history=3，按代码推断第 1-2 轮尚未真正执行 ACE，第 3 轮才具备攻击条件。"),
            ("误报累积", "最终剩余 32/50 客户端；15 个恶意 ID 与 3 个正常客户端被永久排除。", "后续 97 轮主要验证“已过滤后的正常池”，不是持续对抗检测。"),
            ("loss 分布", "正常均值约 0.6413；恶意 ID 均值约 0.7024。", "存在分离信号，但恶意分布前两轮包含 benign fallback，且阈值紧邻正常分布。"),
        ],
        [1550, 4050, 3760],
        font_size=8.9,
    )
    add_callout(
        doc,
        "可信性结论",
        "现有日志可以支持“在一个特定 FashionMNIST + ACE 配置中，第 3 轮出现了明显重构 loss 分离”这一窄结论；"
        "不能支持“长期持续检测准确率约 99%”或“方法已对多种攻击稳定有效”的宽结论。",
        fill=PALE_RED,
        label_color=RED,
    )

    add_heading(doc, "4.5 可信性评级", 2)
    add_table(
        doc,
        ["维度", "评级", "理由"],
        [
            ("方法理论依据", "中高", "同行评审论文、明确目标函数、与模型更新可达性假设一致。"),
            ("当前核心实现", "中", "loss 与原方法一致，TESLA 推导合理；但无等价性测试，存在边界条件和平台问题。"),
            ("实验可复现性", "低", "无环境锁定、当前脚本与完整日志不一致、单随机种子、许多中断运行。"),
            ("实验有效性", "中低", "有完整日志，但采样、永久过滤和 ACE 激活标签使宏指标容易误读。"),
            ("生产可用性", "低", "高计算成本、固定阈值、无恢复机制、无持续自适应攻击验证。"),
            ("总体", "研究原型：有价值但需重新基线化", "适合继续研究，不适合直接作安全保证或部署结论。"),
        ],
        [2000, 1650, 5710],
    )

    add_heading(doc, "5. 论文中的梯度匹配是什么", 1)
    add_body(
        doc,
        "《Dataset Condensation with Gradient Matching》把原始数据集 T 和合成数据集 S 在同一网络参数 θ 上产生的训练梯度进行匹配。"
        "它不要求把合成训练轨迹展开到最终参数，而是在一系列 θₜ 上直接缩小真实数据梯度与合成数据梯度的差异。"
    )
    add_formula(
        doc,
        "min_S  E_{θ₀}[ Σ_t D(∇θ L_S(θₜ), ∇θ L_T(θₜ)) ]",
        "论文式 (9)。外层更新合成数据；随后可在合成数据上更新 θ。论文通常按类别分别抽取真实和合成 mini-batch。",
    )
    add_body(
        doc,
        "论文的主要效率优势来自：不需要保存跨多个历史参数状态的递归计算图。它仍然需要对“梯度匹配 loss 关于合成图像”的梯度进行反向传播，"
        "因此包含二阶导数，但通常比长轨迹展开更省内存。"
    )

    add_heading(doc, "5.1 逐层逐输出通道余弦距离", 2)
    add_formula(
        doc,
        "D(A, B) = Σ_layer Σ_output [ 1 − ⟨Aᵢ, Bᵢ⟩ / (‖Aᵢ‖ ‖Bᵢ‖ + ε) ]",
        "论文式 (10)。卷积核按输出通道展平，FC 权重按输出神经元展平，再逐行计算余弦距离并求和。",
    )
    add_body(
        doc,
        "官方 DatasetCondensation 代码的 distance_wb() 对 2D、3D、4D 权重执行该分组余弦距离，但对 1D 张量直接返回 0。"
        "因此偏置、BatchNorm/GroupNorm 的一维仿射参数在官方实现中不参与该距离。"
    )

    add_heading(doc, "6. 可否用梯度匹配替换核心双层优化", 1)
    add_heading(doc, "6.1 直接替换面临的根本不等价", 2)
    add_body(
        doc,
        "原论文梯度匹配需要真实数据 batch B_T，才能计算 ∇θL_T。真实联邦学习服务器通常只有 w₀ 与客户端上传的 w_target，"
        "没有客户端本地样本，也没有每一步真实梯度。因此，严格的 Dataset Condensation 算法无法在不改变信息边界的情况下直接落地。"
    )
    add_formula(
        doc,
        "g_proxy = −(w_target − w₀) / η_eff",
        "只能把模型差分近似成目标梯度。该关系仅在单步、无动量、无权重衰减、已知学习率的梯度下降下近似成立。",
    )
    add_body(
        doc,
        "当客户端执行多个 mini-batch、本地 epoch、数据增强、动量或 Adam 时，模型差分是沿非线性训练路径积分后的结果，"
        "不是起点处某个真实 batch 梯度。使用 g_proxy 的方法是“更新方向代理匹配”，不是论文中的真实梯度匹配。"
    )

    add_heading(doc, "6.2 完全替换后检测语义会变化", 2)
    add_table(
        doc,
        ["比较维度", "当前轨迹重构", "代理梯度匹配"],
        [
            ("验证问题", "这个客户端更新能否由少量样本经过 N 步正常训练近似产生？", "在一个或少数参数点上，能否制造合成样本产生相似方向？"),
            ("约束强度", "同时约束多步更新后的终点与隐含训练动力学。", "主要约束局部一阶方向，约束更弱。"),
            ("服务器所需信息", "起点模型和终点客户端模型。", "严格算法还需真实数据/梯度；现实中只能使用代理。"),
            ("计算成本", "高；需多步 rollout 和反向。", "低到中；单点匹配无需长轨迹展开。"),
            ("攻击适应性", "攻击者需伪造可由训练轨迹解释的更新。", "攻击者更容易让恶意更新方向看起来像某个合成 batch 梯度。"),
            ("多步本地训练适配", "较自然，但 syn_steps 与真实训练仍可能不匹配。", "代理误差随本地步数、优化器状态和异质性增加。"),
        ],
        [1850, 3700, 3810],
        font_size=8.9,
    )

    add_heading(doc, "6.3 可行的三种改造方式", 2)
    add_table(
        doc,
        ["方案", "实现方式", "评价"],
        [
            ("A. 完全替换", "用 g_proxy 作为目标，只优化 D(∇L_syn(w₀), g_proxy)，最小值作为检测分数。", "工程可行、成本低；科学等价性弱，容易丢失幅值与多步动力学信息。不推荐作唯一判据。"),
            ("B. 梯度匹配预热", "先用代理梯度匹配快速初始化 Xsyn/Ysyn，再进入当前轨迹重构。", "推荐。当前 iDLG 预处理已经接近此路线，可把其平方欧氏梯度差改为论文式 (10) 并做消融。"),
            ("C. 双分数级联", "先用低成本梯度匹配筛出明显正常/异常；边界样本再运行轨迹重构。", "推荐。能控制算力，并保留较强验证；需要校准两级阈值和处理级联偏差。"),
        ],
        [1700, 4350, 3310],
    )

    add_heading(doc, "6.4 完全替换可能带来的问题", 2)
    add_bullet(doc, "威胁模型改变：若把客户端真实数据或梯度上传到服务器，FedIG“仅凭模型更新判断”的隐私和部署前提被破坏。")
    add_bullet(doc, "可辨识性降低：高维合成图像自由度很大，可能让正常与恶意更新都能找到低梯度匹配 loss，导致分布重叠。")
    add_bullet(doc, "攻击面扩大：自适应攻击者可显式优化恶意更新，使其接近某个正常梯度锥，同时保留后门或模型替换效果。")
    add_bullet(doc, "多步训练代理偏差：η_eff、batch 顺序、动量和局部数据量未知时，g_proxy 的尺度与方向都可能偏离真实梯度。")
    add_bullet(doc, "non-IID 类别缺失：梯度匹配论文按同类真实/合成 batch 匹配；服务器不知道客户端本轮有哪些类别，固定每类一张会引入错误约束。")
    add_bullet(doc, "检测阈值不可继承：梯度距离的值域、层数依赖和收敛速度与当前相对 MSE 完全不同。")
    add_bullet(doc, "一阶近似可能放过幅值攻击：只看方向时，Scaling 和模型替换最容易伪装。")

    add_heading(doc, "6.5 可行性结论", 2)
    add_callout(
        doc,
        "判定",
        "完全替换：工程可行性 6/10，理论/任务等价性 3/10，安全建议为“不作为唯一检测核心”。"
        "混合预热或级联：工程可行性 8/10，研究价值高，是优先实验方向。",
        fill=PALE_GOLD,
        label_color=GOLD,
    )

    add_heading(doc, "7. 可否把 loss 换成分层余弦相似度", 1)
    add_heading(doc, "7.1 必须先区分两种“换 loss”", 2)
    add_body(
        doc,
        "第一种是保留合成 SGD rollout，只把终点参数差从相对 MSE 改成分层余弦距离；这只是距离度量替换，仍然是轨迹重构。"
        "第二种是直接比较真实/代理梯度与合成梯度的分层余弦距离；这会同时改变算法结构，成为梯度匹配。两者的实现、风险和阈值都不同。"
    )

    add_heading(doc, "7.2 纯余弦距离的关键安全缺陷：忽略幅值", 2)
    add_formula(
        doc,
        "若 û = c·u 且 c > 0，则 cosine_distance(û, u) = 0；而当前相对 MSE = (c − 1)²。",
        "例如 c=3 的 Scaling 更新：纯余弦距离认为完全匹配，当前相对 MSE 为 4。方向相同并不表示更新安全。",
    )
    add_body(
        doc,
        "这不是一般数值小问题，而是与仓库现有 Scaling 攻击直接冲突。Scaling 和模型替换攻击常通过放大一个有害更新实现效果，"
        "纯余弦 loss 会主动删除最有价值的幅值证据。"
    )
    add_callout(
        doc,
        "禁止用法",
        "不要对绝对模型参数 ŵ 与 w_target 直接计算余弦。由于两者都包含巨大的共同基模型 w₀，小更新会被 w₀ 主导，"
        "正常与恶意客户端的余弦都可能非常接近 1。若使用方向项，至少应比较更新 û=ŵ−w₀ 与 u=w_target−w₀。",
        fill=PALE_RED,
        label_color=RED,
    )

    add_heading(doc, "7.3 其他问题", 2)
    add_table(
        doc,
        ["问题", "为什么发生", "可能后果"],
        [
            ("近零梯度不稳定", "某些输出通道的梯度范数接近 0，余弦分母依赖 ε。", "loss 对 ε 极其敏感，产生大梯度或无信息梯度。"),
            ("一维参数被忽略", "论文官方实现对 1D 张量返回 0。", "偏置或归一化参数上的投毒不可见；攻击者可向这些子空间转移。"),
            ("层宽决定量纲", "逐输出通道求和，宽层自然贡献更多项。", "不同模型、宽度和深度的 score 不可直接共用阈值。"),
            ("所有通道等权", "小通道与大卷积核通道被等权计数。", "未必符合参数量、Fisher 信息或攻击影响的重要性。"),
            ("负方向值域扩大", "每项 1−cos 的范围约为 [0,2]。", "总 loss 随层数增长；0.65/0.7 阈值完全失效。"),
            ("TESLA 终端梯度需重写", "当前 lambda_N 是相对 MSE 的解析梯度。", "不能只改 _compute_reconstruction_loss_value；必须同步修改伴随初值，否则优化目标与反向不一致。"),
            ("纯方向早停会过早", "方向先对齐、幅值尚未拟合时余弦已很小。", "合成轨迹停止更新，终点仍远离目标。"),
        ],
        [1900, 3550, 3910],
        font_size=8.8,
    )

    add_heading(doc, "7.4 推荐的组合 loss", 2)
    add_formula(
        doc,
        "L_hybrid = α·L_relMSE + β·L_layerCos(update) + γ·|log(‖û‖+ε) − log(‖u‖+ε)|",
        "L_layerCos 负责方向，L_relMSE 保留终点可达性，显式范数项防止 Scaling。α、β、γ 必须通过独立校准集选择。",
    )
    add_body(
        doc,
        "更保守的第一版是：仅把分层余弦作为外层优化的辅助项，但最终检测分数仍使用当前 L_RE；"
        "这样可以测试余弦是否加快合成数据收敛，而不会立刻改变防御判据。"
    )

    add_heading(doc, "7.5 实现影响", 2)
    add_bullet(doc, "需要保存 ReparamModule 中每个参数片段的形状和层名，将 flat update 还原为权重张量。")
    add_bullet(doc, "明确处理 Conv/Linear 权重、3D 张量、1D 偏置和归一化参数；不能静默忽略。")
    add_bullet(doc, "TESLA 的终端伴随向量应由 autograd 对新终点 loss 求 ∂L/∂ŵₙ，或重新推导每层余弦解析梯度。")
    add_bullet(doc, "训练早停阈值与检测阈值必须分离；当前二者数值接近并不代表新 loss 下仍合理。")
    add_bullet(doc, "日志中应同时记录 MSE、方向余弦、更新范数误差和最终组合分数，避免无法解释误报来源。")

    add_heading(doc, "7.6 可行性结论", 2)
    add_callout(
        doc,
        "判定",
        "纯分层余弦替换：工程可行性 7/10，但安全适配性 2/10，不建议。"
        "分层余弦作为辅助项并保留幅值：工程可行性 7/10，推荐先做小规模消融。",
        fill=PALE_GOLD,
        label_color=GOLD,
    )

    add_heading(doc, "8. 推荐改造路线", 1)
    add_heading(doc, "阶段 0：先修复实验混杂因素", 2)
    for item in [
        "恢复真正的随机参与者采样，并使用可记录的独立 RNG；确保不同 ID 区间的攻击者有相同入选概率。",
        "把“恶意身份”和“本轮攻击已激活”分开记录；ACE fallback 轮次不应作为实际攻击漏检计算。",
        "将永久过滤改为隔离窗口、信誉衰减或定期复核；至少提供误报恢复机制。",
        "为空聚合、NaN、客户端池耗尽和不同模型 shape 增加显式保护。",
        "以每个运行保存的配置文件作为唯一配置源，当前脚本应能精确重现实验。",
        "增加原始完整反向与 TESLA 反向的数值等价测试：loss、image grad、label grad、syn_lr grad 都要比较。",
        "建立 requirements/conda 环境、完整随机种子与 CUDA 确定性设置。",
    ]:
        add_number(doc, item)

    add_heading(doc, "阶段 1：低风险算法实验", 2)
    add_bullet(doc, "保留当前轨迹重构和 L_RE 作为基线。")
    add_bullet(doc, "在现有 iDLG 预处理位置加入论文式逐输出通道余弦梯度距离，比较与平方欧氏梯度差的冷启动速度。")
    add_bullet(doc, "最终检测仍使用 L_RE，先回答“梯度匹配能否减少 Iteration/Max_Iter”而不是立即改变安全判据。")
    add_bullet(doc, "记录达到相同重构误差所需迭代、耗时、峰值显存、检测 AUROC/AUPRC 和主任务准确率。")

    add_heading(doc, "阶段 2：组合 loss", 2)
    add_bullet(doc, "对更新而非绝对参数计算分层余弦。")
    add_bullet(doc, "保留相对 MSE，并加入显式范数误差；禁止只使用纯余弦分数。")
    add_bullet(doc, "用正常客户端校准集确定阈值，测试 TPR@固定 FPR，而不是复用 0.65/0.7。")
    add_bullet(doc, "对 Scaling、模型替换、bias-only/normalization-only 投毒做专项测试。")

    add_heading(doc, "阶段 3：级联检测", 2)
    add_bullet(doc, "梯度匹配分数非常低：快速放行；非常高：快速隔离；边界区间运行轨迹重构。")
    add_bullet(doc, "级联阈值必须用独立验证攻击与正常数据选择，并报告边界样本比例。")
    add_bullet(doc, "对自适应攻击者进行白盒优化，使其同时最小化梯度匹配和轨迹重构分数。")

    add_heading(doc, "9. 建议的验证矩阵", 1)
    add_table(
        doc,
        ["维度", "最低建议覆盖"],
        [
            ("方法变体", "A 当前 L_RE；B 代理梯度+欧氏；C 代理梯度+分层余弦；D 轨迹 MSE+余弦+范数；E 梯度预筛→轨迹复核。"),
            ("数据集", "FashionMNIST、CIFAR-10、CINIC-10；先小规模，再论文规模。"),
            ("攻击", "Fang、Min-Max、Min-Sum、MPAF、Scaling、DBA、label flip、ACE；增加方向保持幅值攻击和偏置子空间攻击。"),
            ("non-IID", "Dirichlet α ∈ {0.1, 0.5, 1.0}。"),
            ("参与率", "0.1 与 1.0；修复采样后确认每类客户端入选概率。"),
            ("随机性", "至少 5 个种子，报告均值、标准差和置信区间。"),
            ("检测指标", "AUROC、AUPRC、TPR@1%FPR、FNR、time-to-detection、攻击激活条件下的混淆矩阵。"),
            ("系统指标", "全局准确率、攻击成功率、每客户端检测耗时、每轮总耗时、峰值显存、永久/临时误过滤数量。"),
            ("阈值协议", "训练/校准/测试严格分离；阈值仅用正常校准集或指定验证集确定。"),
        ],
        [1800, 7560],
    )

    add_heading(doc, "10. 建议验收标准", 1)
    add_body(doc, "以下是工程建议阈值，不是两篇论文给出的保证，可根据业务风险调整：")
    add_bullet(doc, "在所有测试种子与攻击中，TPR@1%FPR 不低于当前修复后基线。")
    add_bullet(doc, "Scaling 与模型替换攻击下，组合 loss 不得出现“方向高度一致但攻击成功率显著上升”的退化。")
    add_bullet(doc, "梯度匹配预热若不能降低至少 30% 的中位检测耗时，则不值得增加复杂度。")
    add_bullet(doc, "TESLA 与完整反向在固定小模型上：loss 相对误差 < 1e-6，三类合成变量梯度余弦 > 0.999。")
    add_bullet(doc, "当前脚本、保存配置和结果目录三者必须一一对应，可从零复现。")
    add_bullet(doc, "误报客户端能够恢复；连续 100 轮后正常客户端保留率应作为核心指标报告。")

    add_heading(doc, "11. 最终建议", 1)
    add_body(
        doc,
        "从研究价值看，梯度匹配值得加入；从防御语义看，它不应直接替代轨迹重构。最有价值的实验不是“把旧算法整块删掉”，"
        "而是验证它能否作为更便宜的方向先验，降低合成数据冷启动成本，同时由轨迹重构和幅值项继续承担安全判别。"
    )
    add_body(
        doc,
        "对于 loss，论文的逐层逐输出通道余弦距离非常适合指导梯度方向，但不适合作为当前仓库的唯一异常分数。"
        "尤其仓库明确包含 Scaling 攻击，纯余弦会在数学上丢失这类攻击的核心信号。"
    )
    add_callout(
        doc,
        "推荐决策",
        "先修复采样、指标和复现问题；再实现“分层余弦梯度预热 + 现有轨迹相对 MSE 检测”；"
        "最后才评估带范数约束的组合 loss 和级联检测。不要直接上线纯梯度匹配或纯余弦版本。",
        fill=PALE_BLUE,
        label_color=BLUE,
    )

    add_heading(doc, "附录 A：建议修改点定位", 1)
    add_table(
        doc,
        ["位置", "建议"],
        [
            ("codes/server.py:128-141", "使用 random.sample 或 torch.randperm 对 available_clients 真随机采样；k 应基于策略明确定义并记录种子。"),
            ("codes/run_ours.py:215-233", "NaN 与有限值分别处理；删除不透明的全标签翻转启发式或提供严格依据。"),
            ("codes/run_ours.py:444-580", "记录 attack_active；增加空 filtered_clients 保护；将永久 mask 改为可恢复隔离。"),
            ("codes/image_synthesizer.py:603-634", "保留 L_RE；新增 update-layer-cos 与 norm loss 时，分项记录。"),
            ("codes/image_synthesizer.py:636-800", "新终点 loss 必须同步改变 lambda_N；优先用 autograd 生成终端伴随以减少手工推导错误。"),
            ("codes/image_synthesizer.py:402-524", "把“iDLG”重命名为 gradient-proxy warm start；可替换为论文式 distance_wb 做对照。"),
            ("codes/image_synthesizer.py:973-975", "显存日志目录改为 args.RESULTS_PATH/result_memory。"),
            ("codes/data.py:45-51", "CINIC-10 使用传入 path；移除重复 split_dirichlet 定义。"),
            ("新增 tests/", "增加 sampling、loss scaling、layer reshape、TESLA 等价、空聚合、NaN 和异构模型测试。"),
        ],
        [3000, 6360],
        font_size=8.8,
    )

    add_heading(doc, "附录 B：资料来源", 1)
    refs = [
        ("Xie et al., FedIG, ICML 2024 / PMLR 235", "https://proceedings.mlr.press/v235/xie24c.html"),
        ("FedIG 官方上游源码", "https://github.com/xyq7/FedIG"),
        ("Zhao et al., Dataset Condensation with Gradient Matching, ICLR 2021", "https://arxiv.org/abs/2006.05929"),
        ("Dataset Condensation 官方源码", "https://github.com/VICO-UoE/DatasetCondensation"),
    ]
    for title, url in refs:
        p = doc.add_paragraph(style="Normal")
        r = p.add_run(f"{title}：")
        set_run_font(r, bold=True)
        add_hyperlink(p, url, url)
    add_body(doc, "本地论文文件：D:\\新论文\\对于当前来说很重要\\DATASET CONDENSATION WITH GRADIENT MATCHING.pdf")
    add_body(doc, "本地代码与日志：D:\\codex\\fedig-matching")

    # Final paragraph spacing cleanup
    for paragraph in doc.paragraphs:
        if paragraph.style.name.startswith("Heading"):
            paragraph.paragraph_format.keep_with_next = True

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
