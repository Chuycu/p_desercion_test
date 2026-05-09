import json
import re
import sys
from pathlib import Path

def extraer_modulo(source):
    match = re.search(r"@module:\s*([\w/]+)", "".join(source[:3]))
    return match.group(1) if match else None

def extraer_imports_del_try(source):
    codigo    = "".join(source)
    imports   = []
    limpio    = []
    en_try    = False
    en_except = False

    for linea in codigo.splitlines(keepends=True):
        if linea.strip().startswith("try:"):
            en_try = True
            continue
        if en_try and linea.strip().startswith("except"):
            en_try    = False
            en_except = True
            continue
        if en_except:
            en_except = False  # solo salta el pass
            continue
        if en_try:
            imports.append(linea.strip())
            continue
        limpio.append(linea)

    return imports, limpio

def extraer_docs_markdown(nb) -> dict:
    """Lee celdas markdown con <!-- @doc: modulo --> del notebook."""
    docs = {}
    for celda in nb["cells"]:
        if celda["cell_type"] != "markdown":
            continue
        source = "".join(celda["source"])
        match  = re.search(r"<!--\s*@doc:\s*([\w/]+)\s*-->", source)
        if not match:
            continue
        modulo    = match.group(1)
        contenido = re.sub(r"<!--.*?-->", "", source).strip()
        docs[modulo] = contenido
    return docs

def generar_readme(docs: dict, base_path="docs/readme_base.md"):
    """
    Fusiona readme_base.md con los @doc del notebook.
    Inyecta entre <!-- MODULOS_INICIO --> y <!-- MODULOS_FIN -->.
    """
    base = Path(base_path)
    if not base.exists():
        print(f"ADVERTENCIA: no se encontró {base_path}, README no generado.")
        return

    contenido_base = base.read_text(encoding="utf-8")

    # Construye la sección de módulos
    seccion = ["## 🧩 Módulos\n"]
    for modulo, doc in docs.items():
        seccion.append(doc)
        seccion.append("")

    bloque_modulos = "\n".join(seccion)

    # Inyecta entre los marcadores
    readme_final = re.sub(
        r"<!-- MODULOS_INICIO -->.*?<!-- MODULOS_FIN -->",
        f"<!-- MODULOS_INICIO -->\n{bloque_modulos}\n<!-- MODULOS_FIN -->",
        contenido_base,
        flags=re.DOTALL,
    )

    with open("README.md", "w", encoding="utf-8") as f:
        f.write(readme_final)
    print("✓ README.md generado")


def convertir(ruta_notebook):
    with open(ruta_notebook, encoding="utf-8") as f:
        nb = json.load(f)

    buffers = {}
    docs    = extraer_docs_markdown(nb)

    for celda in nb["cells"]:
        if celda["cell_type"] != "code":
            continue

        source = celda["source"]
        modulo = extraer_modulo(source)
        if not modulo:
            continue

        imports, limpio = extraer_imports_del_try(source)
        codigo          = "".join(
            l for l in limpio
            if "@module:" not in l and "@doc:" not in l
        )

        if modulo not in buffers:
            buffers[modulo] = {"imports": [], "bloques": []}

        for imp in imports:
            if imp and imp not in buffers[modulo]["imports"]:
                buffers[modulo]["imports"].append(imp)

        if codigo.strip():
            buffers[modulo]["bloques"].append(codigo)

    # Genera src/
    for modulo, contenido in buffers.items():
        ruta = Path("src") / f"{modulo}.py"
        ruta.parent.mkdir(parents=True, exist_ok=True)

        init = ruta.parent / "__init__.py"
        if not init.exists():
            init.touch()
            print(f"  + {init}")

        imports_str = "\n".join(contenido["imports"])
        codigo_str  = "\n\n".join(contenido["bloques"])

        final = ""
        if imports_str:
            final += imports_str + "\n\n"
        final += codigo_str

        with open(ruta, "w", encoding="utf-8") as f:
            f.write(final)
        print(f"✓ {ruta}")

    # Genera README.md
    generar_readme(docs)


convertir(sys.argv[1])
