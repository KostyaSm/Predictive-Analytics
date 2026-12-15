"""Полное воспроизведение: python dz3/run_lab.py (без глобального kernelspec)."""
from pathlib import Path
import argparse
import json
import sys
import tempfile
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager


def main():
    parser=argparse.ArgumentParser(description='Выполнить лабораторную №3 или один из её ноутбуков.')
    parser.add_argument('--notebook',default='lab3.ipynb',help='Имя ноутбука внутри dz3, по умолчанию полный lab3.ipynb')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    path=(root/args.notebook).resolve()
    if path.parent!=root or path.suffix!='.ipynb' or not path.is_file():
        parser.error('Укажите существующий .ipynb непосредственно в dz3.')
    notebook=nbformat.read(path,as_version=4)
    with tempfile.TemporaryDirectory(prefix='lab3-run-') as tmp:
        # Временный kernelspec, чтобы запуск не зависел от установленного Jupyter.
        kernels=Path(tmp)/'kernels';spec=kernels/'current_python';spec.mkdir(parents=True)
        # Ядро — тот же интерпретатор, из которого запущен скрипт.
        (spec/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Current Python',language='python')), encoding="utf-8")
        km=KernelManager(kernel_name='current_python',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]))
        client=NotebookClient(notebook,km=km,timeout=1200,resources={'metadata':{'path':str(root)}})
        print('Выполняется:',path,flush=True)
        # Ноутбук сохраняем в любом случае, чтобы при ошибке было видно, где упало.
        try:client.execute(cleanup_kc=True)
        finally:nbformat.write(notebook,path)
    print('Готово:',path,flush=True)


if __name__=='__main__':main()
