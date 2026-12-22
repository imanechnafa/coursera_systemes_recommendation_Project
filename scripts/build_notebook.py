"""Construit le .ipynb à partir de 09_src.py en y recopiant les régions de src/recsys_core.py."""
import re, sys, nbformat
src, core, out = sys.argv[1:4]
core_txt = open(core).read()
regions = dict(re.findall(r"# region (\w+)\n(.*?)# endregion", core_txt, re.S))
cells = []
for block in re.split(r"^# %%", open(src).read(), flags=re.M)[1:]:
    head, _, body = block.partition("\n")
    if head.strip().startswith("[markdown]"):
        md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
        cells.append(nbformat.v4.new_markdown_cell(md))
    elif head.strip().startswith("include"):
        name = head.split()[1]; cells.append(nbformat.v4.new_code_cell(regions[name].strip()))
    else:
        cells.append(nbformat.v4.new_code_cell(body.strip()))
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                      "colab": {"provenance": []}, "accelerator": "GPU"})
nbformat.write(nb, out); print(len(cells), "cellules ->", out)
