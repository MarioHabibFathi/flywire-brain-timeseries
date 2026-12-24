"""Read .xlsx sheets with the standard library only (an .xlsx file is a zip of XML parts)."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def _column_index(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref).group(0)
    index = 0
    for ch in letters:
        index = index * 26 + ord(ch) - 64
    return index - 1


def read_sheets(path: str | Path) -> dict[str, list[list[str | float | None]]]:
    """Every sheet as a list of rows; numbers become floats, empty cells None."""
    with zipfile.ZipFile(path) as zf:
        shared = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root = ElementTree.fromstring(zf.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")) for si in root.findall("m:si", _NS)]
        book = ElementTree.fromstring(zf.read("xl/workbook.xml"))
        rels = ElementTree.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        target = {r.get("Id"): r.get("Target") for r in rels}
        sheets = {}
        for sheet in book.find("m:sheets", _NS):
            part = target[sheet.get(f"{{{_NS['r']}}}id")].lstrip("/")
            part = part if part.startswith("xl/") else f"xl/{part}"
            rows: list[list[str | float | None]] = []
            for row in ElementTree.fromstring(zf.read(part)).iter(f"{{{_NS['m']}}}row"):
                cells: dict[int, str | float | None] = {}
                for c in row.findall("m:c", _NS):
                    v = c.find("m:v", _NS)
                    text = None if v is None else v.text
                    if c.get("t") == "s" and text is not None:
                        value: str | float | None = shared[int(text)]
                    elif c.get("t") == "inlineStr":
                        value = "".join(t.text or "" for t in c.iter(f"{{{_NS['m']}}}t"))
                    elif text is None:
                        value = None
                    else:
                        try:
                            value = float(text)
                        except ValueError:
                            value = text
                    cells[_column_index(c.get("r"))] = value
                rows.append([cells.get(i) for i in range(max(cells, default=-1) + 1)])
            sheets[sheet.get("name")] = rows
    return sheets
