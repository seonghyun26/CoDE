"""Extract the original vector panels from the ICLR submission."""
import argparse
from pathlib import Path

from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

PANELS = {
    2: (1,), 5: (3,), 6: (1,), 7: (2,), 8: (6,), 9: (2, 1), 30: (1,),
    35: (1, 1), 36: (1,), 37: (4,), 38: (2,), 39: (2, 2), 40: (4,),
    41: (2, 1), 42: (3, 1), 43: (2, 1, 1), 44: (1, 1), 45: (1, 2),
    46: (1,), 47: (3,),
}


def panels(page):
    matrix = Transformation()
    stack = []
    for args, op in page.get_contents().operations:
        if op == b"q":
            stack.append(matrix)
        elif op == b"Q":
            matrix = stack.pop()
        elif op == b"cm":
            matrix = Transformation(tuple(args)).transform(matrix)
        elif op == b"Do":
            form = page["/Resources"]["/XObject"][args[0]]
            if form["/Subtype"] != "/Form":
                raise ValueError("Expected vector panels in the original submission")
            left, bottom, right, top = form["/BBox"]
            yield (form, matrix, matrix.apply_on((left, bottom)), matrix.apply_on((right, top)))


def write_figure(parts, path):
    x = min(part[2][0] for part in parts)
    y = min(part[2][1] for part in parts)
    writer = PdfWriter()
    page = writer.add_blank_page(max(p[3][0] for p in parts) - x, max(p[3][1] for p in parts) - y)
    resources = DictionaryObject()
    page["/Resources"][NameObject("/XObject")] = resources
    commands = []
    for i, (form, matrix, _, _) in enumerate(parts):
        name = NameObject(f"/Panel{i}")
        for key in list(form):
            if key.startswith("/PTEX.") or key == "/Metadata":
                del form[key]
        resources[name] = form.clone(writer).indirect_reference
        transform = " ".join(f"{v:.8f}" for v in matrix.translate(-x, -y).ctm)
        commands.append(f"q {transform} cm {name} Do Q")
    stream = DecodedStreamObject()
    stream.set_data("\n".join(commands).encode())
    page.replace_contents(stream)
    writer.write(path)


def extract(source, output):
    reader = PdfReader(source)
    figures = []
    for number, counts in PANELS.items():
        page = reader.pages[number - 1]
        parts = list(panels(page))
        if len(parts) != sum(counts):
            raise ValueError(f"Unexpected figure layout on page {number}")
        for count in counts:
            figures.append(parts[:count])
            parts = parts[count:]
    output.mkdir(parents=True, exist_ok=True)
    for i, parts in enumerate(figures, 1):
        write_figure(parts, output / f"figure-{i:02}.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "paper")
    args = parser.parse_args()
    extract(args.pdf, args.out)
