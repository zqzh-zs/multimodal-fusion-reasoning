from __future__ import annotations

import re

from .schemas import Material, PageDocument


class MaterialStructurer:
    """Rule-first material boundary detection, with deterministic page metadata."""

    TITLE_PATTERN = re.compile(r"《([^》]{2,80})》")
    FORM_PATTERN = re.compile(r"(?:^|\n)([^\n]{2,50}(?:审批表|清单|报告|任免审批表|履历文件)[^\n]{0,20})")

    def structure(self, pages: list[PageDocument]) -> list[Material]:
        materials: list[Material] = []
        current: Material | None = None
        for page in pages:
            candidate = self._title(page.ocr_text)
            if candidate:
                current = Material(
                    material_id=f"material-{len(materials) + 1:03d}",
                    material_name=candidate,
                    pages=[page.page_no],
                    material_type=self._material_type(candidate),
                )
                materials.append(current)
            elif current:
                current.pages.append(page.page_no)
            else:
                current = Material(
                    material_id=f"material-{len(materials) + 1:03d}",
                    material_name=f"第{page.page_no}页材料",
                    pages=[page.page_no],
                )
                materials.append(current)
            page.material_id = current.material_id
            page.material_name = current.material_name
        return materials

    def _title(self, text: str) -> str | None:
        quoted = self.TITLE_PATTERN.search(text)
        if quoted:
            return f"《{quoted.group(1).strip()}》"
        form = self.FORM_PATTERN.search(text)
        if form:
            compact = re.sub(r"\s+", "", form.group(1))
            return f"《{compact}》"
        return None

    @staticmethod
    def _material_type(name: str) -> str:
        for keyword, kind in (("清单", "清单"), ("履历", "履历"), ("任免", "任免表"), ("审批", "审批表"), ("报告", "报告")):
            if keyword in name:
                return kind
        return "未知材料"
