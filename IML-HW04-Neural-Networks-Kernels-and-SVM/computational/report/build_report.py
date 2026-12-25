import shutil
import subprocess
from pathlib import Path
import fitz

root = Path(__file__).resolve().parent
source = root / 'IML_HW4_Report_402101996.tex'
pdf = source.with_suffix('.pdf')
if shutil.which('tectonic'):
    subprocess.run(['tectonic', source.name], cwd=root, check=True)
else:
    for _ in range(2):
        subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error', source.name], cwd=root, check=True)

document = fitz.open(pdf)
for xref in range(1, document.xref_length()):
    if document.xref_get_key(xref, 'Subtype') != ('name', '/CIDFontType2'):
        continue
    name = document.xref_get_key(xref, 'BaseFont')[1].lstrip('/')
    if name not in ('Arad-Regular', 'Arad-Bold'):
        continue
    descriptor = int(document.xref_get_key(xref, 'FontDescriptor')[1].split()[0])
    font = (root / 'fonts' / (name + '.ttf')).read_bytes()
    stream = document.get_new_xref()
    document.update_object(stream, f'<< /Length1 {len(font)} >>')
    document.update_stream(stream, font, compress=True)
    document.xref_set_key(descriptor, 'FontFile2', f'{stream} 0 R')
temporary = pdf.with_suffix('.embedded.pdf')
document.save(temporary, garbage=4, deflate=True)
document.close()
temporary.replace(pdf)
print(pdf)
