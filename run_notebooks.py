"""Пересчитать результаты и сохранить вывод всех ноутбуков."""

from pathlib import Path
import sys

from jupyter_client import KernelManager
from nbclient import NotebookClient
import nbformat


def main():
    root = Path(__file__).resolve().parent
    for path in sorted(root.glob("0[1-6]_*.ipynb")):
        print(f"Выполняется {path.name}", flush=True)
        notebook = nbformat.read(path, as_version=4)
        kernel = KernelManager(kernel_name="python3")
        # Запускать Jupyter-ядро из того же виртуального окружения, что и скрипт.
        kernel.kernel_spec.argv[0] = sys.executable
        NotebookClient(
            notebook, km=kernel, timeout=600, resources={"metadata": {"path": str(root)}}
        ).execute()
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
        print(f"Сохранён {path.name}", flush=True)


if __name__ == "__main__":
    main()
