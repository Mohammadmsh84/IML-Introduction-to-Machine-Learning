import os
import sys
from pathlib import Path
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import matplotlib
from matplotlib_inline.backend_inline import configure_inline_support

root = Path(__file__).resolve().parents[1]
path = root / 'IML_CHW4.ipynb'
notebook = nbformat.read(path, as_version=4)
os.chdir(root)
shell = InteractiveShell.instance()
matplotlib.use('module://matplotlib_inline.backend_inline')
configure_inline_support(shell, 'inline')
count = 0
for i, cell in enumerate(notebook.cells):
    if cell.cell_type != 'code':
        continue
    count += 1
    with capture_output() as captured:
        result = shell.run_cell(cell.source, store_history=True)
    cell.outputs = []
    for name, text in [('stdout', captured.stdout), ('stderr', captured.stderr)]:
        if text:
            cell.outputs.append(nbformat.v4.new_output('stream', name=name, text=text))
    for output in captured.outputs:
        cell.outputs.append(nbformat.v4.new_output('display_data', data=output.data, metadata=output.metadata))
    cell.execution_count = count
    nbformat.write(notebook, path)
    print(f'Completed original cell {i}')
    if not result.success:
        raise RuntimeError(captured.stdout + captured.stderr)
notebook.metadata.language_info.version = sys.version.split()[0]
nbformat.write(notebook, path)
