import json
for cell in json.load(open('QFRAME.ipynb'))['cells']:
 if cell['cell_type']=='code':exec(''.join(cell['source']))
