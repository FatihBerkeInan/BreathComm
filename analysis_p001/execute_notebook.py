"""Execute and checkpoint the P001 notebook using the installed Anaconda kernel."""
import os
import tempfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root=Path(__file__).resolve().parents[1]
runtime=root/'tmp'/'notebook-runtime'
runtime.mkdir(parents=True,exist_ok=True)
tempfile.tempdir=str(runtime)
os.environ['TEMP']=os.environ['TMP']=str(runtime)
os.environ['JUPYTER_RUNTIME_DIR']=str(runtime)
os.environ['IPYTHONDIR']=str(runtime/'ipython')
os.environ['MPLCONFIGDIR']=str(runtime/'matplotlib')
path=root/'analysis_p001'/'P001_signal_to_words.ipynb'
nb=nbformat.read(path,as_version=4)
def checkpoint(cell,cell_index,**kwargs):
    nbformat.write(nb,path)
    print(f'Finished cell {cell_index+1}/{len(nb.cells)}',flush=True)
client=NotebookClient(nb,timeout=1200,kernel_name='python3',
    resources={'metadata':{'path':str(root)}},on_cell_executed=checkpoint)
try:
    client.execute()
finally:
    nbformat.write(nb,path)
errors=[(i,o.get('evalue')) for i,c in enumerate(nb.cells) for o in c.get('outputs',[]) if o.output_type=='error']
assert not errors,errors
print('EXECUTED:',path,flush=True)
