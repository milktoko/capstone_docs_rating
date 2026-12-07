"""Strip a finished 심의서 (data/2024.xlsx of the original project) down to its layout so exports reuse the exact
심의서 styles: python scripts/make_form_template.py <2024.xlsx>  ->  data/form_template.xlsx

전체목록: rows 1-3 (title, two header rows) + row 4 kept as the style prototype for data rows.
현황표:   rows 1-3 + row 4 (department prototype) + row 5 (합계 prototype).
"""
import sys
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
wb = openpyxl.load_workbook(sys.argv[1])

ws = wb['전체목록']
ws.delete_rows(5, ws.max_row)
ws.data_validations.dataValidation = []
for cell in ws[4]:
    cell.value = None

ws = wb['현황표']
total_row = ws.max_row
assert ws.cell(total_row, 2).value.replace(' ', '') == '합계'
ws.delete_rows(5, total_row - 5)
assert ws.cell(5, 2).value.replace(' ', '') == '합계'
for cell in list(ws[4]) + list(ws[5]):
    if cell.coordinate not in ('B5', 'J5'):
        cell.value = None

wb.save(ROOT / 'data/form_template.xlsx')
print('saved', ROOT / 'data/form_template.xlsx')
