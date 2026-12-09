"""Build the logo's PDF, PNG and Photoshop files from the drawings in svg/.

Each logo drawing becomes a vector PDF in pdf/, transparent PNGs in png/ and
a Photoshop file in psd/ with one layer per part. The social preview becomes
a PNG only. The docs' header logo and favicon come from the same drawings,
so rerun this after changing one:

    pip install cairosvg pillow "psd-tools[composite]"
    python logo/build.py
"""

from __future__ import annotations

import copy
import io
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cairocffi
import cairosvg
from cairosvg.surface import PDFSurface
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import Group, PixelLayer
from psd_tools.constants import Compression

HERE = Path(__file__).resolve().parent
DOCS_ASSETS = HERE.parent / "docs" / "assets"
SVG_NS = "http://www.w3.org/2000/svg"
SOCIAL = "beamfeat-social-preview"
PNG_HEIGHTS = (256, 1024)
PSD_HEIGHT = 1024
FAVICON_SIZE = 48
# The PDFs' creation date, fixed so that a rebuild changes only what was redrawn.
PDF_DATE = "2026-12-08T12:00:00Z"
# The parts of a drawing, by element id, and their layer names in Photoshop.
LAYERS = {
    "background": "Background",
    "beam": "Beam",
    "unlit-features": "Unlit features",
    "torch": "Torch",
    "lit-features": "Lit features",
    "wordmark": "Wordmark",
}

ET.register_namespace("", SVG_NS)


class DatedPDF(cairocffi.PDFSurface):
    """cairo's PDF surface, dated PDF_DATE."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.set_metadata(cairocffi.PDF_METADATA_CREATE_DATE, PDF_DATE)


class PDF(PDFSurface):
    """CairoSVG's PDF output on that surface."""

    surface_class = DatedPDF


def render(svg: bytes, height: int) -> Image.Image:
    """Draw an SVG as an RGBA image of the given height."""
    png = cairosvg.svg2png(bytestring=svg, output_height=height)
    return Image.open(io.BytesIO(png)).convert("RGBA")


def only(root: ET.Element, keep: str) -> bytes:
    """The drawing with every part but one taken out."""
    tree = copy.deepcopy(root)
    parent_of = {child: parent for parent in tree.iter() for child in parent}
    for element in list(tree.iter()):
        if element.get("id") in LAYERS and element.get("id") != keep:
            parent_of[element].remove(element)
    return ET.tostring(tree)


def write_psd(root: ET.Element, path: Path) -> None:
    """Save one layer per part, the mark's parts grouped when there is more."""
    width = round(float(root.get("width")) * PSD_HEIGHT / float(root.get("height")))
    psd = PSDImage.new("RGBA", (width, PSD_HEIGHT), color=(0, 0, 0, 0), compression=Compression.RLE)
    # The merged preview that viewers show keeps its transparency only under a
    # negative layer count, as Photoshop writes it; psd-tools has no public
    # switch for that, so the result is checked once saved.
    psd.background_color = None
    psd._merged_alpha = True
    mark = root.find(f".//{{{SVG_NS}}}g[@id='mark']")
    in_mark = set(mark.iter()) if mark is not None else set()
    group = None
    for element in root.iter():
        part = element.get("id")
        if part not in LAYERS:
            continue
        image = render(only(root, part), PSD_HEIGHT)
        box = image.getbbox()
        parent = psd
        if element in in_mark:
            if group is None:
                group = Group.new(psd, name="Mark")
            parent = group
        PixelLayer.frompil(image.crop(box), parent, LAYERS[part], top=box[1], left=box[0])
    psd.save(path)
    if PSDImage.open(path).topil().mode != "RGBA":
        raise RuntimeError(f"{path.name}: the merged preview lost its transparency")


def main() -> None:
    for folder in ("pdf", "png", "psd"):
        shutil.rmtree(HERE / folder, ignore_errors=True)
        (HERE / folder).mkdir()
    for drawing in sorted((HERE / "svg").glob("*.svg")):
        name, svg = drawing.stem, drawing.read_bytes()
        if name == SOCIAL:
            render(svg, 640).convert("RGB").save(HERE / "png" / f"{name}.png", optimize=True)
            continue
        PDF.convert(bytestring=svg, write_to=str(HERE / "pdf" / f"{name}.pdf"))
        for height in PNG_HEIGHTS:
            render(svg, height).save(HERE / "png" / f"{name}-{height}.png", optimize=True)
        write_psd(ET.fromstring(svg), HERE / "psd" / f"{name}.psd")
    shutil.copyfile(HERE / "svg" / "beamfeat-mark-white.svg", DOCS_ASSETS / "logo.svg")
    icon = (HERE / "svg" / "beamfeat-icon.svg").read_bytes()
    render(icon, FAVICON_SIZE).save(DOCS_ASSETS / "favicon.png", optimize=True)


if __name__ == "__main__":
    main()
