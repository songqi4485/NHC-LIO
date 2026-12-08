#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从论文 PDF 提取纯文本，便于公式定位与逐项分析（阶段 2 工具）。

纪律：
    1. 输出为本地派生物，**不入库**（论文原文与提取文本均为受版权保护的输入数据，见 .gitignore）。
    2. 只读 PDF，不修改原文。
    3. 所有参数在 main() 中显式设置（项目强约束 2）。

用法：
    python scripts/extract_paper_text.py
    python scripts/extract_paper_text.py --pdf docs/paper/xxx.pdf --output docs/paper/论文全文提取.txt
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

项目根 = Path(__file__).resolve().parents[1]

#: 默认论文路径（第一阶段使用者放入 docs/paper/）
默认PDF = (
    项目根
    / "docs"
    / "paper"
    / "NHC-LIO_A_Novel_Vehicle_Lidar-Inertial_Odometry_LIO_With_Reliable_Nonholonomic_Constraint_NHC_Factor.pdf"
)
#: 默认输出路径（本地派生物，已加入 .gitignore）
默认输出 = 项目根 / "docs" / "paper" / "论文全文提取.txt"


def extract(pdf_path: Path, output_path: Path) -> int:
    """提取全文并写出，返回页数。"""
    try:
        from pypdf import PdfReader
    except ImportError:
        print("错误：缺少依赖 pypdf，请先执行 python -m pip install pypdf", file=sys.stderr)
        return -1

    if not pdf_path.is_file():
        print(f"错误：未找到论文 PDF：{pdf_path}", file=sys.stderr)
        return -1

    reader = PdfReader(str(pdf_path))
    分页: list[str] = []
    for 序号, 页 in enumerate(reader.pages, start=1):
        分页.append(f"\n\n===== 第 {序号} 页 =====\n{页.extract_text() or ''}")

    全文 = "".join(分页)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(全文, encoding="utf-8", newline="\n")

    编号 = {int(x) for x in re.findall(r"\((\d{1,2})\)", 全文) if int(x) <= 21}
    print(f"论文页数：{len(reader.pages)}")
    print(f"提取字符数：{len(全文)}")
    print(f"定位到的公式编号：{sorted(编号)}")
    print(f"输出文件：{output_path}")
    print("提示：该文件为本地派生物，已由 .gitignore 排除，请勿提交。")
    return len(reader.pages)


def main() -> int:
    parser = argparse.ArgumentParser(description="提取论文 PDF 文本（阶段 2 工具）")
    parser.add_argument("--pdf", type=Path, default=默认PDF, help="论文 PDF 路径")
    parser.add_argument("--output", type=Path, default=默认输出, help="输出文本路径")
    args = parser.parse_args()

    if not args.pdf.is_file():
        print(f"提示：未找到论文 PDF（{args.pdf}），跳过提取。")
        return 1
    return 0 if extract(args.pdf, args.output) > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
